"""Prospective replication for the development-ranked alternative capture policy."""
from dataclasses import asdict
from pathlib import Path
import gzip
import pickle

import numpy as np
import pandas as pd

from ..experiments import write_json
from ..model import ROOT, load_config
from ..phase12_3.evaluation import policy_path
from ..phase12_4.plant import Start, baseline_actions
from .capture_study import evaluate_job
from .common import MODE, SEEDS, protocol
from .dataset import build_trace, instance


def confirm(root,out,execute):
    dest=out/"capture_confirmation"
    dest.mkdir(parents=True,exist_ok=True)
    frozen=load_config(out/"capture_evaluation/frozen_selection.json")
    winners=frozen["validation_group_ranking_winner"]
    case_seed=240427
    n=protocol()["capture_eval_cases"]
    chooser="Development ranking frozen before opening this prospective test bank"
    write_json(dest/"prospective_protocol.json",{"seed":case_seed,"frozen_development_winners":winners,"selection":chooser,
               "horizon_s":60,"target_actuator":"true","candidate_pitch_cycle_deg":[17,24,31],
               "comparison":"3 seeds with common 30 new physical trajectories; same Gate B delta and static threshold"})
    rng=np.random.default_rng(case_seed)
    tasks=[]
    for i in range(20):
        for g in ("B0","S2","S3"):
            seed=SEEDS[i%3] if g!="B0" else -1
            start=Start(speed=float(rng.uniform(-.07,.07)))
            row=dict(trajectory_id=f"confirm-{g}-{i:03d}",backend="true",source=g,seed=seed,
                     tag="open" if g=="B0" else "best",split="confirmation",start=start,
                     rng_seed=int(rng.integers(0,2**31-1)))
            if g=="B0":
                row["commands"]=baseline_actions()
            tasks.append(row)
    traces=execute(build_trace,tasks)
    with gzip.open(dest/"raw_trajectories.pkl.gz","wb",compresslevel=2) as f:
        pickle.dump(traces,f,protocol=5)
    starts=[]
    counts={g:0 for g in ("B0","S2","S3")}
    for t in traces:
        g=t["source"]
        if not t["states"] or counts[g]>=n//3:
            continue
        target=(17.,24.,31.)[counts[g]%3]
        s=min(t["states"],key=lambda v:(abs(v["pitch"]-target),v["tick"]))
        starts.append(instance(t,s))
        counts[g]+=1
    if len(starts)!=n:
        raise RuntimeError(f"Independent confirmation bank has {len(starts)} of {n} physical candidates")
    write_json(dest/"starts.json",[{"trajectory_id":s["trajectory_id"],"tick":s["record"]["tick"]} for s in starts])
    jobs=[(dest,g,m,"true",s,policy_path(ROOT,key,s),"confirmation",starts,60.)
          for g,m,key in (("C0","learned_reference","G2"),("G3","true","G3")) for s in SEEDS]
    for mode in MODE:
        info=winners[mode]
        jobs.extend((dest,r["group"],mode,"true",r["seed"],root/r["checkpoint"],"confirmation",starts,60.)
                    for r in info["seeds"])
    trials=pd.DataFrame(x for a in execute(evaluate_job,jobs) for x in a)
    trials.to_csv(dest/"episodes.csv",index=False)
    ag=trials.groupby(["group","train_actuator","seed"],as_index=False).agg(n=("success_10","size"),
             good10=("success_10","sum"),good60=("success_60","sum"),low=("low_speed_10","sum"))
    ag.to_csv(dest/"by_seed.csv",index=False)
    previous=pd.read_csv(out/"capture_evaluation/summary.csv",
                         dtype={"train_actuator":str,"test_actuator":str})
    tests={}
    for mode in MODE:
        name=winners[mode]["group"]
        x=ag[(ag.train_actuator==mode)&(ag.group==name)].set_index("seed")
        baseline=ag[ag.group==("C0" if mode=="learned_reference" else "G3")].set_index("seed")
        delta=x.good10-baseline.good10
        art=previous[(previous.group==name)&(previous.train_actuator==mode)&
                     (previous.test_actuator.str.lower()=="true")&(previous.subset=="artificial")].iloc[0]
        tests[mode]={"winner":name,"episodes":int(x.n.sum()),"baseline10":int(baseline.good10.sum()),
                     "capture10":int(x.good10.sum()),"capture60":int(x.good60.sum()),
                     "gains_by_seed":{str(seed):float(gain/n) for seed,gain in delta.items()},
                     "mean_gain":float(delta.sum()/x.n.sum()),"static_success":float(art.rate_success_10),
                     "passed":bool((delta>=0).all() and (delta>0).sum()>=2 and delta.sum()/x.n.sum()>=
                                protocol()["success"]["min_improvement"] and art.rate_success_10>=.95)}
    write_json(dest/"gate_b_replication.json",{"tests":tests,"independent_from_previous_formal_bank":True,
                "capture_targets_unchanged":True,"selection":chooser})
    print(tests,flush=True)
    return tests
