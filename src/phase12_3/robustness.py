"""Independent True Synthetic perturbation suite and spatial transfer."""
from dataclasses import replace
from itertools import product
import json

import numpy as np
import pandas as pd

from ..phase12_2.dataset import altered_mechanics
from ..phase12_2.simulation import nominal
from .environment import Case, GROUPS, get_protocol
from .evaluation import DATA_COLS, policy_path, run_batch, paired_cases, aggregate
from .training import case_list


def variants():
    p,_,a=nominal()
    changes=[]
    for key, values in (
        ("delay",[0,.04,.06,.08,.10,.12,.14,.16]),
        ("deadzone",[0,.03,.06,.09,.12]),
        ("valve_tau",[.75,1.,1.25,1.5]),
        ("rise_tau",[.75,1.,1.25,1.5]),
        ("fall_tau",[.75,1.,1.25,1.5]),
        ("reverse_tau",[.75,1.,1.25,1.5])):
        for x in values:
            real=x*a[key] if key.endswith("tau") else x
            limits=get_protocol()["domain"]
            if key=="delay":bounds=limits["true_delay"]
            elif key=="deadzone":bounds=limits["true_deadzone"]
            else:bounds=limits["true_tau_factor"]
            changes.append((key,x,{"act_config":{**a,key:real}},(),bounds[0]<=x<=bounds[1]))
    for x in (.9,1.1,1.2):
        changes.append(("mass",x,{"mechanical":altered_mechanics(p,x)},(),.9<=x<=1.1))
    for direction in ("x","z"):
        for x in (-.025,.025):
            loc=p["ballast"].copy()
            loc[0 if direction=="x" else 2]+=x
            for goal in ("nominal","free","oracle"):
                changes.append((f"ballast_{direction}_{goal}",x,{"mechanical":{**p,"ballast":loc},"goal_mode":goal},(),False))
    for x in (.50,.65,.75,1.05):
        changes.append(("friction",x,{"mechanical":altered_mechanics(p,friction=x)},(),.75<=x<=1.05))
    for force in (2.,5.,10.,16.,22.):
        changes.append(("force",force,{},((5.,.12,force,0.),(8.,.10,-force,0.)),force<=10))
    changes.extend([
        ("joint_actuator",1.,{"act_config":{**a,"delay":.12,"deadzone":.105}},(),False),
        ("joint_mass_slow",1.,{"mechanical":altered_mechanics(p,1.15),"act_config":{**a,"rise_tau":.11,"fall_tau":.17}},(),False),
        ("joint_com_force",1.,{"mechanical":altered_mechanics(p,ballast_x=-.025)},((5., .12,14.,0.),),False),
        ("joint_friction_noise",1.,{"mechanical":altered_mechanics(p,friction=.62),"force_noise":True},(),False),
        ("split_friction",1.,{"extra_tire_friction":[.68,.99,.68,.99]},((5.,.12,10.,3.),),False)])
    return changes


def sweep(root,out,group,seed,case_count=None):
    out.mkdir(parents=True,exist_ok=True)
    p=get_protocol()
    case_count=case_count or p["evaluation"]["sweep_episodes"]
    starts=case_list(p["sweep_seed"],case_count,p["curriculum"][1])
    path=None if group=="G0" else policy_path(root,group,seed)
    if path and not path.exists():
        return
    rows,logs=[],{}
    for name,value,settings,forces,range_in in variants():
        start=[replace(c,forces=forces) for c in starts]
        spatial=name=="split_friction"
        if spatial:
            start=[replace(c,yaw_rate=.04) for c in start]
        modes,traces,_=run_batch(path,group,"true",start,duration=10.,settings=settings,feedback=group=="G0",
                                physics="3d" if spatial else "planar")
        for result in modes:
            rows.append(dict(group=group,training_seed=seed,physics="3d" if spatial else "planar",parameter=name,
                             value=value,within_true_dr_range=range_in,**result))
        key=f"{name}_{value:g}"
        for i,x in enumerate(traces):
            logs[f"{key}_{i}"]=x.astype(np.float32)
    basename=out/f"{group}_{seed}"
    pd.DataFrame(rows).to_csv(basename.with_suffix(".csv"),index=False)
    np.savez_compressed(basename.with_suffix(".npz"),columns=np.array(DATA_COLS),**logs)
    print(f"robustness {group} seed {seed}: {len(rows)} completed",flush=True)


def summary(out):
    frames=[pd.read_csv(f) for f in sorted(out.glob("G*_*.csv"))+sorted(out.glob("H10_*.csv"))]
    x=pd.concat(frames,ignore_index=True)
    x.to_csv(out/"episodes.csv",index=False)
    result=aggregate(x,["group","parameter","value"])
    result.to_csv(out/"summary.csv",index=False)
    if "recovered" in x:
        z=x[x.parameter.isin(("force","joint_com_force","split_friction"))].copy()
        z["recovered"]=z.recovered.eq(True)
        z["force_injected"]=z.force_injected.eq(True)
        z.groupby(["group","parameter","value"],as_index=False).agg(
            episodes=("case_id","count"), recovered=("recovered","sum"), exposed=("force_injected","sum"),
            mean_recovery_time_success_s=("recovery_s","mean")).to_csv(out/"recovery.csv",index=False)
    return result


def spatial(root,dest,group,seed):
    dest.mkdir(parents=True,exist_ok=True)
    normal,stress=paired_cases(dest)
    path=None if group=="G0" else policy_path(root,group,seed)
    if path and not path.exists():
        return
    data,files=[],{}
    for setting,cases in (("longitudinal_3d",normal),("spatial_perturbations",stress)):
        rows,logs,_=run_batch(path,group,"true",cases,physics="3d",feedback=group=="G0")
        for row in rows:
            data.append(dict(group=group,training_seed=seed,scenario=setting,testing_actuator="true",
                             initial_protocol="independent_v1",**row))
        for j,l in enumerate(logs):
            files[f"{setting}_{j}"]=l.astype(np.float32)
    stem=dest/f"{group}_{seed}"
    pd.DataFrame(data).to_csv(stem.with_suffix(".csv"),index=False)
    np.savez_compressed(stem.with_suffix(".npz"),columns=np.array(DATA_COLS),**files)


def spatial_summary(dest):
    paths=sorted(dest.glob("G*_*.csv"))+sorted(dest.glob("S3_*.csv"))
    df=pd.concat([pd.read_csv(f) for f in paths],ignore_index=True)
    df.to_csv(dest/"episodes.csv",index=False)
    aggregate(df,["group","scenario","testing_actuator","training_seed"]).to_csv(dest/"by_seed.csv",index=False)
    aggregate(df,["group","scenario","testing_actuator"]).to_csv(dest/"summary.csv",index=False)


def envelope(root, dest):
    """Measure a local Planar handoff grid using validation-selected seeds."""
    starts = [Case(pitch, rate, speed) for pitch, rate, speed in product(
        (-5, -3, -1, 0, 1, 3, 5), (-.40, -.20, 0, .20, .40), (-.15, 0, .15)
    )]
    starts += [Case(pitch, rate, speed) for pitch, rate, speed in product(
        (-12,-8,8,12),(-.65,.65),(-.30,0,.30)
    )]
    rows = []
    for group in ("G2", "G7"):
        candidates = []
        for seed in get_protocol()["seeds"]:
            checkpoint = policy_path(root, group, seed)
            metrics = checkpoint.with_name("best_validation.json")
            if checkpoint.exists() and metrics.exists():
                with metrics.open(encoding="utf-8") as file:
                    val = json.load(file)
                candidates.append((val["success"], val["seconds"], -val["pitch_rmse_deg"]
                                   - 8*val["velocity_rms_m_s"], seed))
        if not candidates:
            continue
        seed = max(candidates)[-1]
        for offset in range(0, len(starts), 21):
            block = starts[offset:offset+21]
            metrics, _, _ = run_batch(policy_path(root,group,seed), group, "true", block, duration=10.)
            for case, row in zip(block, metrics):
                row["case_id"] += offset
                rows.append(dict(group=group, training_seed=seed, pitch_deg=case.pitch_error_deg,
                                 pitch_rate=case.pitch_rate, speed=case.speed, **row))
    if rows:
        pd.DataFrame(rows).to_csv(dest/"recovery_envelope.csv", index=False)


def zero_bias(root,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    initial=[Case()]
    for test in ("ideal","true","learned_reference"):
        _,logs,_=run_batch(None,"G1",test,initial,duration=10.,which="zero")
        f=pd.DataFrame(logs[0],columns=DATA_COLS)
        f.to_csv(out/f"zero_{test}.csv",index=False)
        rows.append({"testing_actuator":test,"support_run_s":len(f)/50,"final_x_m":f.x.iloc[-1],
                     "mean_ref_rad_s":f[["ref_fl","ref_fr","ref_rl","ref_rr"]].to_numpy().mean(),
                     "mean_speed_m_s":f.vx.mean()})
    pd.DataFrame(rows).to_csv(out/"zero_bias.csv",index=False)
