"""Resource measurements, independent parameter variants and engineering quality tables."""
from dataclasses import asdict
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from stable_baselines3.common.env_checker import check_env

from ..experiments import write_json
from ..phase12_2.dataset import altered_mechanics
from ..phase12_2.simulation import nominal
from .environment import SwingEnv
from .evaluation import COLUMNS, aggregate, checkpoint, evaluation_job, play, summarize
from .handover import early_region, REGION_FILE
from ..model import load_config
from .training import ground_cases
from .plant import MODES, SEEDS, Start, balance, frozen_actor, make_plant, protocol


def benchmark(out):
    torch.set_num_threads(1)
    rows=[]
    p=protocol()
    for a in MODES:
        for physics in ("planar","3d"):
            check_env(SwingEnv(a,physics,stage=3),warn=False)
        for workers in (1,8,16):
            envs=[SwingEnv(a,stage=3) for _ in range(workers)]
            for j,e in enumerate(envs):
                e.reset(seed=175+j)
            commands=np.random.default_rng(532).uniform(-.55,.55,(150,workers)).astype(np.float32)
            start=perf_counter()
            for cmd in commands:
                for i,e in enumerate(envs):
                    _,_,term,cut,_=e.step([cmd[i]])
                    if term or cut:
                        e.reset()
            elapsed=perf_counter()-start
            rows.append(dict(actuator=a,envs=workers,seconds=elapsed,steps=commands.size,steps_s=commands.size/elapsed))
    dest=out/"benchmark"
    dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/"throughput.csv",index=False)
    from ..phase12_3.environment import frozen_network
    f=frozen_network()
    x=np.zeros((4,60),np.float32)
    t=perf_counter()
    for _ in range(5000):
        f.predict(x)
    learned_ms=(perf_counter()-t)/5
    env=make_plant("true","planar",Start(29.92),seed=2026)
    t=perf_counter()
    info=balance(env,10.,frozen_actor(42))
    capture_elapsed=perf_counter()-t
    write_json(dest/"compute.json",{"torch_cuda":torch.cuda.is_available(),"torch_threads":torch.get_num_threads(),
               "learned_B_ms_per_4_wheel_inference":learned_ms,"capture_seconds_measured":info["seconds"],
               "capture_wall_s":capture_elapsed,"episode_natural_s":p["swing_seconds"]})
    return rows


def variants():
    p,_,a=nominal()
    for seconds in (0,.04,.06,.08,.10,.12,.14,.16):
        yield f"delay_{round(seconds*1000):03d}ms","planar",{"actuator":{**a,"delay":seconds}},{},None
    for x in (0,.03,.06,.09,.12):
        yield f"deadzone_{x:.2f}","planar",{"actuator":{**a,"deadzone":x}},{},None
    for mass in (18,20,22,24):
        yield f"mass_{mass}kg","planar",{"mechanics":altered_mechanics(p,mass/20)},{},None
    for x in (-.025,.025):
        for ax in (0,2):
            ballast=p["ballast"].copy()
            ballast[ax]+=x
            yield f"com_{'x' if ax==0 else 'z'}_{x:+.3f}m","planar",{"mechanics":{**p,"ballast":ballast}},{},None
    for mu in (.55,.70):
        yield f"friction_{mu:.2f}","planar",{"mechanics":altered_mechanics(p,friction=mu)},{},None
    yield "split_friction","3d",{"split_friction":[.68,.99,.68,.99]},{},None
    for s in (-.20,0.,.20):
        yield f"initial_v_{s:+.2f}","planar",{},{"speed":s},None
    for label,t,force in (("early",.19,9.),("lift",.62,-12.),("approach",.86,9.)):
        yield f"force_{label}","planar",{},{"forces":((t,.10,force,0.),)},None
    yield "force_after_capture","planar",{},{},(2.,.12,10.,0.)
    yield "joint_mass_delay","planar",{"mechanics":altered_mechanics(p,1.18),"actuator":{**a,"delay":.105}},{},None
    yield "joint_com_deadzone","planar",{"mechanics":altered_mechanics(p,ballast_x=.025),
          "actuator":{**a,"deadzone":.11}},{},None
    yield "joint_friction_speed","planar",{"mechanics":altered_mechanics(p,friction=.60)},{"speed":-.17},None
    yield ("joint_slow_force","planar",{"actuator":{**a,"rise_tau":.105,"fall_tau":.17}},
           {"forces":((.8,.12,8.,0.),)},None)


def full_task(out):
    folder=out/"full_task"
    folder.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(out/"transfer/episodes.csv",dtype={"testing_actuator":str})
    data=data[(data.testing_actuator.str.lower()=="true")&(data.variant=="nominal")]
    data.to_csv(folder/"episodes.csv",index=False)
    aggregate(data,["group"]).to_csv(folder/"summary.csv",index=False)
    aggregate(data,["group","training_seed"]).to_csv(folder/"by_seed.csv",index=False)
    selected=data[data.balance_60].copy()
    if len(selected):
        selected["abs_net_displacement"]=selected.balance_net_displacement.abs()
        selected.groupby(["group","training_seed"],as_index=False).agg(episodes=("case_id","size"),
            mean_absolute_displacement_m=("abs_net_displacement","mean"),
            tail_velocity_rms_m_s=("balance_tail_velocity_rms","mean"),
            pitch_rmse_deg=("balance_pitch_rmse","mean")).to_csv(folder/"low_speed_60.csv",index=False)


def supplementary_a(out):
    """Independent legal two-wheel reconstruction, kept outside continuous-capture counts."""
    rng=np.random.default_rng(protocol()["development_seed"]+28331)
    trials=[Start(29.92+float(rng.uniform(-3.,3.)),float(rng.uniform(-.24,.24)),
                  float(rng.uniform(-.10,.10))) for _ in range(12)]
    result=[]
    for seed in SEEDS:
        for j,s in enumerate(trials):
            b=make_plant("true","planar",s,seed=j+8211)
            stats=balance(b,10.,frozen_actor(seed))
            result.append(dict(balance_seed=seed,case_id=j,initial_pitch=s.pitch_deg,initial_rate=s.rate,
                               initial_speed=s.speed,success_10=stats["reason"]=="time_limit",**stats))
    pd.DataFrame(result).to_csv(out/"handover/artificial_start_diagnostic.csv",index=False)


def exploratory_window(out,root):
    spec=load_config(REGION_FILE.with_name("early_capture_region.yaml"))
    folder=out/"exploratory_window"
    folder.mkdir(exist_ok=True)
    cases=ground_cases(spec["holdout_seed"],20)
    write_json(folder/"initial_early.json",{"seed":spec["holdout_seed"],"starts":[asdict(c) for c in cases]})
    for g in ("S3","S2"):
        rows=evaluation_job(root,folder,g,spec["policy_seed"],"true",study="supplemental_early_window",
               variant="early_last",starts=cases,settings={"bound":early_region()},tag="last")
        if rows:
            print(f"Early window {g}: {sum(r['eligible'] for r in rows)}/{len(rows)} switches; "
                  f"{sum(r['balance_60'] for r in rows)} complete 60 s",flush=True)
    extra=out/"exploratory_spatial"
    evaluation_job(root,extra,"S3",spec["policy_seed"],"true","3d",tag="last",
                   study="supplemental_early_window",variant="early_last_3d",starts=cases,
                   settings={"bound":early_region()})
    from dataclasses import replace
    stress=[replace(c,roll_deg=(-1)**i*.018,yaw_rate=(-1)**i*.04,forces=((.43,.12,0.,(-1)**i*3.),))
            for i,c in enumerate(cases)]
    evaluation_job(root,extra,"S3",spec["policy_seed"],"true","3d",tag="last",
                   study="supplemental_early_window",variant="early_last_3d_stress",starts=stress,
                   settings={"bound":early_region()})
    summarize(extra)
    return summarize(folder)


def matched_commands(out,root):
    folder=out/"matched_commands"
    folder.mkdir(exist_ok=True)
    start=Start()
    paths={}
    for group,test in (("S2","learned_reference"),("S3","true")):
        model=checkpoint(root,group,42,"last")
        if not model.exists():
            continue
        _,a,_=play(group,test,[start],model=model,swing_only=True)
        commands=a[0][1:,COLUMNS.index("u")]
        for backend in MODES:
            _,c,_=play("MATCH",backend,[start],commands=commands,swing_only=True)
            paths[f"{group}_{backend}"]=c[0]
    np.savez_compressed(folder/"traces.npz",columns=np.array(COLUMNS),**paths)
    pd.DataFrame([{"trace":name,"duration_s":float(z[-1,0]),"max_pitch_deg":float(z[:,2].max()),
                   "initial_case":"four-wheel rest","samples":len(z)} for name,z in paths.items()]).to_csv(folder/"summary.csv",index=False)
