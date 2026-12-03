"""Paired independent ground trials, transfer controls and outcome accounting."""
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from ..experiments import write_json
from ..model import load_config
from ..phase12_3.evaluation import policy_path
from ..phase12_4.evaluation import checkpoint
from ..phase12_4.plant import Start
from ..phase12_4.training import ground_cases
from ..phase12_4_1.coordination import play, setup_job, summ
from ..phase12_4_1.guards import get_guard
from .common import MODE, OUT, PREVIOUS, ROOT, SEEDS, capture, cfg, digest, evaluator, original

METRICS=("eligible","success_10","success_60","low_speed_10")


def models(out):
    return ROOT/"models/phase12_4_2" if out==OUT else out/"models"


def paired(out):
    s=cfg()
    bank=out/"formal_protocol.json"
    if bank.exists():
        f=load_config(bank)
        if f["test_seed"]!=s["test_seed"] or len(f["starts"])!=s["test_n"]:
            raise RuntimeError("Existing test protocol is frozen to different initial conditions")
        return [Start(**r) for r in f["starts"]]
    starts=ground_cases(s["test_seed"],s["test_n"],.046)
    write_json(bank,dict(test_seed=s["test_seed"],starts=[asdict(x) for x in starts],ground_only=True,
        rule=asdict(get_guard(PREVIOUS)),sensor=asdict(get_guard(PREVIOUS,"sensor")),seeds=list(SEEDS),
        evaluation_seconds=60,same_seed_pair=True,selection="Independent fixed development cohort",
        horizon_strategy="All trials included in denominator and paired across cells",target=s["goal_success_60"]))
    return starts


def ready(out,mode,seed):
    p=models(out)/("T2" if mode=="true" else "L2")/str(seed)
    if (p/"run.json").is_file() and (p/"best.zip").is_file():
        return p/"best.zip"
    return None


def matched_job(p,name,mode,test,seed,cap_seed,swing,cap,starts,variant="common",duration=60.,
                layout="planar",conditions=None):
    spec=(p,name,mode,test,seed,cap_seed,swing,cap,get_guard(PREVIOUS,"sensor" if variant=="sensor" else "common"),
          starts,layout,duration,variant)
    return spec if conditions is None else (*spec,*conditions)


def rows_for(folder):
    ignore={"summary.csv","by_seed.csv","episodes.csv","contributions.csv","lateral_quality.csv","failure_classes.csv"}
    paths=[p for p in folder.glob("*.csv") if p.name not in ignore]
    if not paths:
        return pd.DataFrame()
    raw=pd.concat([pd.read_csv(f,dtype={"train_actuator":str,"test_actuator":str}) for f in paths],ignore_index=True)
    raw["test_actuator"]=raw.test_actuator.str.lower()
    raw["train_actuator"]=raw.train_actuator.str.lower()
    return raw


def metrics(folder,data):
    if not len(data):
        return pd.DataFrame()
    keys=["combo","train_actuator","test_actuator","layout","variant","guard"]
    data.to_csv(folder/"episodes.csv",index=False)
    summary=summ(data,keys)
    summary.to_csv(folder/"summary.csv",index=False)
    summ(data,[*keys,"seed","capture_seed"]).to_csv(folder/"by_seed.csv",index=False)
    return summary


def collect(out,jobs,execute,a,worker=setup_job):
    if a.skip_completed:
        def verified(spec):
            dest,name,trained,test,seed,cseed,swing,cap,_,_,layout,_,tag,*_=spec
            p=dest/f"{name}_{trained}_{test}_{seed}_{cseed}_{tag}_{layout}.csv"
            if not p.exists() or not p.with_suffix(".npz").exists():
                return False
            row=pd.read_csv(p,usecols=["swing_checkpoint","capture_checkpoint"],nrows=1).iloc[0]
            return row.swing_checkpoint==(digest(swing) if swing else "fixed") and (
                row.capture_checkpoint==(digest(cap) if cap else "feedback"))
        jobs=[x for x in jobs if not verified(x)]
    if jobs:
        execute(worker,jobs)


def coordination(a,out,execute,baseline_only=False):
    dst=out/"coordination"
    dst.mkdir(exist_ok=True)
    starts=paired(out)
    jobs=[]
    seeds=(a.seed,) if a.seed else SEEDS
    families=(a.actuator,) if a.actuator else (
        ("true",) if a.group=="T2" else ("learned_reference",) if a.group=="L2" else MODE)
    for mode,seed in product(families,seeds):
        pre="T-" if mode=="true" else ""
        old=original(mode,seed)
        new=None if baseline_only else ready(out,mode,seed)
        current=capture(mode,seed)
        previous=capture(mode,seed,False)
        setup=(("A",old,previous),("B",old,current),("C",new,previous),("D",new,current))
        domains=("true","learned_reference") if mode=="learned_reference" else ("true",)
        for (cell,swing,cap),testing in product(setup,domains):
            if swing is not None:
                jobs.append(matched_job(dst,pre+cell,mode,testing,seed,seed,swing,cap,starts))
            if swing is not None and testing=="true":
                jobs.append(matched_job(dst,pre+cell,mode,testing,seed,seed,swing,cap,starts,"sensor"))
        initializer=out/"initialization"/f"{mode}_selected.json"
        if initializer.exists():
            p=Path(load_config(initializer)[str(seed)]["checkpoint"])
            for test in domains:
                jobs.append(matched_job(dst,pre+"InitNewCap",mode,test,seed,seed,p,current,starts))
        if mode=="true" and new:
            jobs.append(matched_job(dst,"T-G3",mode,"true",seed,seed,new,policy_path(ROOT,"G3",seed),starts))
    jobs.append(matched_job(dst,"B0","fixed","true",-1,-1,None,None,starts))
    collect(out,jobs,execute,a)
    data=rows_for(dst)
    s=metrics(dst,data)
    deltas=[]
    for m,test in product(MODE,("true","learned_reference")):
        pre="T-" if m=="true" else ""
        x=data[(data.variant=="common")&(data.train_actuator==m)&(data.test_actuator==test)]
        if any(len(x[x.combo==pre+c])!=cfg()["test_n"]*len(SEEDS) for c in "ABCD"):
            continue
        for which in METRICS:
            g=x.groupby("combo")[which].mean()
            aa,b,c,d=[float(g[pre+k]) for k in "ABCD"]
            deltas.append(dict(train=m,test=test,metric=which,capture_pp=100*(b-aa),
                          swing_pp=100*(c-aa),combined_pp=100*(d-aa),interaction_pp=100*(d-c-b+aa)))
    pd.DataFrame(deltas,columns=["train","test","metric","capture_pp","swing_pp","combined_pp","interaction_pp"]).to_csv(
        dst/"contributions.csv",index=False)
    return s


def transfer(a,out,execute):
    directory=out/"transfer"
    directory.mkdir(exist_ok=True)
    starts=paired(out)
    jobs=[]
    for seed in SEEDS:
        p=checkpoint(ROOT,"S1",seed)
        jobs.append(matched_job(directory,"I0","ideal","true",seed,seed,p,policy_path(ROOT,"G1",seed),starts))
    for mode in MODE:
        for swing_seed,cap_seed in product(SEEDS,SEEDS):
            path=ready(out,mode,swing_seed)
            if path is None:
                continue
            jobs.append(matched_job(directory,"T-D" if mode=="true" else "D",mode,"true",swing_seed,cap_seed,
                                    path,capture(mode,cap_seed),starts,"cross_seed"))
    collect(out,jobs,execute,a)
    data=rows_for(directory)
    metrics(directory,data)
    return data


def single(out,execute):
    from .e2e import single_trials
    directory=out/"end_to_end"
    directory.mkdir(exist_ok=True)
    cases=paired(out)
    results=[]
    for group,mode in (("E1","true"),("E3","true"),("E2","learned_reference"),("E4","learned_reference")):
        for seed in SEEDS:
            path=models(out)/group/str(seed)/"best.zip"
            if not path.exists():
                continue
            for testing in ("true",) if mode=="true" else ("learned_reference","true"):
                rows,_=single_trials(testing,evaluator(path),cases,duration=60.)
                results.extend(dict(combo=group,seed=seed,train_actuator=mode,test_actuator=testing,
                    capture_seed=-1,layout="planar",guard="sim_rise_evaluation_only",variant="single_actor",**r) for r in rows)
    return metrics(directory,pd.DataFrame(results))


def compare_training(a,out,execute):
    dest=out/"training_comparison"
    dest.mkdir(exist_ok=True)
    starts=paired(out)
    jobs=[]
    for group in ("T1","T2","T3","T4","L1","L2","L3","L4"):
        mode="true" if group.startswith("T") else "learned_reference"
        for seed in (42,):
            p=models(out)/group/str(seed)/"best.zip"
            if p.exists() and p.with_name("run.json").exists():
                jobs.append(matched_job(dest,group,mode,"true",seed,seed,p,capture(mode,seed),starts))
                if mode!="true":
                    jobs.append(matched_job(dest,group,mode,mode,seed,seed,p,capture(mode,seed),starts))
    collect(out,jobs,execute,a)
    return metrics(dest,rows_for(dest))


def reliable(out):
    p=out/"coordination/summary.csv"
    if not p.exists():
        return False
    tab=pd.read_csv(p,dtype={"test_actuator":str})
    a=tab[(tab.variant=="common")&(tab.test_actuator=="true")&tab.combo.isin(("D","T-D"))]
    return set(a.combo)=={"D","T-D"} and bool((a.episodes>=90).all() and (a.rate_success_60>=.8).all())


def spatial_detail(ep):
    frame=pd.DataFrame(r for r,_,_ in ep.replay)
    side_lift=[]
    for side in ("rl","rr"):
        t=frame[(frame[f"gap_{side}"]>=.002)&(frame[f"contact_force_{side}"]<1.)].time
        side_lift.append(float(t.iloc[0]) if len(t) else None)
    left=frame.contact_force_fl
    right=frame.contact_force_fr
    return dict(peak_roll_deg=float(frame.roll_deg.abs().max()),peak_roll_rate_rad_s=float(frame.roll_rate.abs().max()),
                yaw_change_deg=float(np.degrees(np.unwrap(frame.yaw.to_numpy())[-1]-frame.yaw.iloc[0])),
                lateral_displacement_m=float(frame.base_position_y.iloc[-1]-frame.base_position_y.iloc[0]),
                mean_left_front_load_N=float(left.mean()),mean_right_front_load_N=float(right.mean()),
                single_front_off_ticks=int(((left<1.)^(right<1.)).sum()),
                left_rear_lift_s=side_lift[0],right_rear_lift_s=side_lift[1],
                rear_lift_skew_s=abs(side_lift[0]-side_lift[1]) if None not in side_lift else None)


def spatial_job(item):
    dest,name,trained,test,seed,cseed,swing,cap,rule,starts,layout,duration,tag,settings,force=item
    actor=evaluator(swing) if swing else None
    catcher=evaluator(cap) if cap else None
    rows,traces,episodes=play(test,starts,actor,catcher,rule,layout=layout,duration=duration,baseline=name=="B0",
                              record=True,plant_options=settings,force_after=force)
    key=f"{name}_{trained}_{test}_{seed}_{cseed}_{tag}_{layout}"
    report=[dict(combo=name,train_actuator=trained,test_actuator=test,seed=seed,capture_seed=cseed,
                 guard=rule.name,variant=tag,layout=layout,swing_checkpoint=digest(swing) if swing else "fixed",
                 capture_checkpoint=digest(cap) if cap else "feedback",**r,**spatial_detail(ep))
            for r,ep in zip(rows,episodes)]
    pd.DataFrame(report).to_csv(dest/f"{key}.csv",index=False)
    np.savez_compressed(dest/f"{key}.npz",**{f"case_{i}":v for i,v in enumerate(traces)})
    telemetry=("time","roll_deg","pitch_deg","yaw_deg","roll_rate","base_position_y","contact_force_fl",
               "contact_force_fr","contact_force_rl","contact_force_rr","gap_rl","gap_rr")
    np.savez_compressed(dest/f"{key}_spatial_telemetry.npz",columns=np.asarray(telemetry),
        **{f"case_{i}":np.asarray([[r[k] for k in telemetry] for r,_,_ in ep.replay])
           for i,ep in enumerate(episodes)})
    print(f"{key}: {sum(r['success_60'] for r in rows)}/{len(rows)} through 60 s",flush=True)
    return report


def stress(stage,a,out,execute):
    dest=out/stage
    dest.mkdir(exist_ok=True)
    if not reliable(out):
        write_json(dest/"status.json",{"status":"NOT RUN","reason":"Both Planar complete-task families must reach 80% first."})
        return
    if stage=="spatial":
        from ..phase12_4_1.robustness import spatial_variants
        specs=list(spatial_variants())
    else:
        from ..phase12_4.study import variants
        specs=[i for i in variants() if i[1]=="planar" and (
            i[0].startswith(("delay_","mass_","com_x_","friction_","initial_v_","force_")) and
            i[0] not in ("delay_000ms","delay_140ms","delay_160ms"))]
    base=ground_cases(cfg()["test_seed"]+501,12 if stage=="spatial" else 6,.055)
    write_json(dest/"protocol.json",{"conditions":[x[0] for x in specs],"seed":cfg()["test_seed"]+501,
               "starts":[asdict(x) for x in base],"paired_across_controllers":True})
    jobs=[]
    for tag,layout,opts,overrides,force in specs:
        starts=[replace(r,**overrides) for r in base]
        for mode,seed in product(MODE,SEEDS):
            jobs.append(matched_job(dest,"T-D" if mode=="true" else "D",mode,"true",seed,seed,ready(out,mode,seed),
                              capture(mode,seed),starts,tag,layout=layout,conditions=(opts,force)))
        jobs.append(matched_job(dest,"B0","fixed","true",-1,-1,None,None,starts,tag,layout=layout,
                                conditions=(opts,force)))
    collect(out,jobs,execute,a,spatial_job if stage=="spatial" else setup_job)
    data=rows_for(dest)
    metrics(dest,data)
    failure=np.select([~data.two_wheel,~data.eligible,~data.switch,~data.success_10,~data.success_60,~data.low_speed_10],
                     ["no_two_wheel","no_candidate","no_switch","capture_failure","long_horizon_failure","low_speed_failure"],
                     default="complete_low_speed")
    data.assign(failure_class=failure).groupby(["variant","combo","failure_class"]).size().rename("trials").to_csv(
        dest/"failure_classes.csv")
    if stage=="spatial":
        names=["peak_roll_deg","peak_roll_rate_rad_s","yaw_change_deg","lateral_displacement_m",
               "mean_left_front_load_N","mean_right_front_load_N","single_front_off_ticks","rear_lift_skew_s"]
        data.groupby(["variant","combo"])[names].median().to_csv(dest/"lateral_quality.csv")


def run(a,out,execute,stage):
    if stage in ("coordination","baseline"):
        if a.physics=="3d":
            return stress("spatial",a,out,execute)
        return coordination(a,out,execute,baseline_only=stage=="baseline")
    if stage=="transfer":
        transfer(a,out,execute)
        compare_training(a,out,execute)
        single(out,execute)
    elif stage in ("robustness","spatial"):
        stress(stage,a,out,execute)
    elif stage=="render":
        from .media import render
        render(out,a.skip_completed)
    elif stage=="report":
        from .reporting import reports
        reports(out,a.word_python)
