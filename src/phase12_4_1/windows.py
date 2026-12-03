"""Paired experiments isolating the guard and checkpoint effects."""
from dataclasses import asdict, replace
from itertools import product

import pandas as pd

from ..experiments import write_json
from ..model import ROOT, load_config
from ..phase12_4.evaluation import checkpoint, play
from ..phase12_4.handover import Region, early_region, region
from ..phase12_4.plant import Start
from ..phase12_4.training import ground_cases
from .common import SEEDS, protocol


def rules():
    a=region()
    return {"W0":a,"W1":early_region(),"W2":replace(a,dwell=1),
            "W3":replace(a,pitch_min_deg=13.),
            "W4":replace(a,rate_min=-1.35,rate_max=2.4),
            "W5":replace(a,speed_max=.65),
            "W6":replace(a,max_pending=1.,max_reference=17.)}


def task(item):
    group,seed,tag,window,bound,starts,duration=item
    row,_,_=play(group,"true",starts,model=checkpoint(ROOT,group,seed,tag),
                 balance_seed=seed,settings={"bound":bound},duration=duration)
    return [{"group":group,"seed":seed,"checkpoint":tag,"window":window,**r} for r in row]


def summarize(df,by):
    columns=["rear_unload","two_wheel","eligible","capture_10","balance_30","balance_60","strict_60"]
    stats=df.groupby(by,as_index=False).agg(episodes=("case_id","size"),**{k:(k,"sum") for k in columns})
    for k in columns:
        stats[f"rate_{k}"]=stats[k]/stats.episodes
    return stats


def reproduce(out,execute,quick=False):
    dest=out/"handover_diagnostics"
    dest.mkdir(parents=True,exist_ok=True)
    spec=ROOT/"results/phase12_4"
    early=[Start(**x) for x in load_config(spec/"exploratory_window/initial_early.json")["starts"]]
    nominal=[Start(**x) for x in load_config(spec/"transfer/initial_nominal.json")["starts"]]
    jobs=[("S3",42,"last","W1",early_region(),early,60.)]
    jobs.extend((g,s,"best","W0",region(),nominal,60.) for g,s in product(("S2","S3"),SEEDS))
    if quick:
        jobs=[(*j[:5],j[5][:3],10.) for j in jobs[:2]]
    rows=pd.DataFrame(x for batch in execute(task,jobs) for x in batch)
    rows.to_csv(dest/"reproduction_episodes.csv",index=False)
    result=summarize(rows,["group","checkpoint","window"])
    result.to_csv(dest/"reproduction.csv",index=False)
    if not quick:
        actual={(x.group,x.window):int(x.balance_60) for x in result.itertuples()}
        expected={("S2","W0"):0,("S3","W0"):12,("S3","W1"):16}
        write_json(dest/"reproduction_check.json",{"matches":actual==expected,
                   "actual":[{"group":g,"window":w,"count":v} for (g,w),v in actual.items()]})
    print(result[["group","checkpoint","window","episodes","balance_60"]].to_string(index=False),flush=True)


def ablation(out,execute,quick=False):
    dest=out/"handover_diagnostics"
    dest.mkdir(parents=True,exist_ok=True)
    p=protocol()
    vals=ground_cases(p["guard_development_seed"],5 if quick else 8,.045)
    starts=ground_cases(p["test_seed"],5 if quick else p["task_eval_cases"],.04)
    choices=rules()
    a=choices["W0"]
    joint=[replace(a,pitch_min_deg=12.,rate_max=2.1,max_pending=1.,max_reference=13.,dwell=1),
           replace(a,pitch_min_deg=11.,rate_max=3.1,speed_max=.62,max_pending=1.,max_reference=20.,dwell=1),
           choices["W1"]]
    dev_jobs=[(g,42,"last",f"J{i}",b,vals,10.) for i,b in enumerate(joint) for g in ("S2","S3")]
    dev=pd.DataFrame(r for batch in execute(task,dev_jobs) for r in batch)
    dev.to_csv(dest/"joint_guard_development.csv",index=False)
    rank=dev.groupby("window").agg(s=("capture_10","sum"),f=("eligible","sum")).sort_values(["s","f"],ascending=[False,True])
    choice=rank.index[0]
    choices["W7"]=joint[int(choice[1:])]
    write_json(dest/"window_protocol.json",{"rules":{w:asdict(x) for w,x in choices.items()},"w7_selected":choice,
                "selection":"maximum development capture, then minimum false switches, deterministic order",
                "development_seed":p["guard_development_seed"],"test_seed":p["test_seed"],
                "target_environment_development":True,"test_starts":[asdict(c) for c in starts]})
    single=[(g,42,"last",w,b,starts,60. if not quick else 10.) for g in ("S2","S3") for w,b in choices.items()]
    factorial=[(g,s,tag,w,choices[w],starts,60. if not quick else 10.)
               for g,s,tag,w in product(("S2","S3"),SEEDS,("best","last"),("W0","W1"))
               if not(s==42 and tag=="last")]
    if quick:
        factorial=factorial[:2]
    rows=pd.DataFrame(r for batch in execute(task,single+factorial) for r in batch)
    rows.to_csv(dest/"window_episodes.csv",index=False)
    fac=rows[rows.window.isin(("W0","W1"))]
    summarize(fac,["group","seed","checkpoint","window"]).to_csv(dest/"checkpoint_window_factorial.csv",index=False)
    deltas=[]
    for (group,seed),frame in fac.groupby(["group","seed"]):
        values=frame.groupby(["checkpoint","window"]).balance_60.mean()
        if len(values)!=4:
            continue
        b0,b1,l0,l1=(float(values[t,w]) for t,w in (("best","W0"),("best","W1"),("last","W0"),("last","W1")))
        deltas.append(dict(group=group,seed=seed,window_effect_at_best_pp=100*(b1-b0),
                           window_effect_at_last_pp=100*(l1-l0),checkpoint_effect_at_W0_pp=100*(l0-b0),
                           checkpoint_effect_at_W1_pp=100*(l1-b1),interaction_pp=100*(l1-l0-b1+b0)))
    pd.DataFrame(deltas).to_csv(dest/"factorial_effects.csv",index=False)
    summarize(rows[(rows.seed==42)&(rows.checkpoint=="last")],["group","seed","checkpoint","window"]).to_csv(
        dest/"window_ablation.csv",index=False)
    print("Window ablation and checkpoint cross completed",flush=True)
