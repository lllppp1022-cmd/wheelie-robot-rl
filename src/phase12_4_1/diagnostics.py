"""Retrospective endpoint branches are kept separate from causal skill control."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from ..experiments import write_json
from ..model import ROOT, load_config
from ..phase12_3.evaluation import policy_path
from .capture import COLUMNS, evaluate
from .common import MODE, SEEDS, evaluator
from .dataset import instance, tracks
from .windows import rules


def qualifies(state,bound):
    if not (bound.pitch_min_deg<=state["pitch"]<=bound.pitch_max_deg and
            bound.rate_min<=state["rate"]<=bound.rate_max and abs(state["speed"])<=bound.speed_max and
            state["pending"]<=bound.max_pending and state["ref_peak"]<=bound.max_reference):
        return False
    return (not hasattr(bound,"reference_upper_rad_s") or
            state["ref"]<=bound.reference_upper_rad_s and state["previous_action"]>=bound.previous_command_min)


def first_trigger(states,bound):
    count=0
    last=-10
    for k,s in enumerate(states):
        count=(count+1 if s["tick"]==last+1 else 1) if qualifies(s,bound) else 0
        last=s["tick"]
        if count>=bound.dwell and s["support_ticks"]>=3:
            return k
    return None


def scan_one(job):
    track,dest,quick=job
    states=track["states"]
    hits={name:first_trigger(states,b) for name,b in rules().items() if name in ("W0","W1")}
    chosen=set(r for r in hits.values() if r is not None)
    if states:
        n=len(states)
        chosen.update(range(0,n,max(2,n//(5 if quick else 12))))
        chosen.update(min(range(n),key=lambda i:abs(states[i]["pitch"]-x)) for x in (13,17,22,29,35,41))
        chosen.add(n-1)
    selected=sorted(chosen)
    cases=[instance(track,states[i]) for i in selected]
    mode=track["backend"]
    seed=track["seed"] if track["seed"] in SEEDS else 42
    actor=evaluator(policy_path(ROOT,"G2",seed))
    records,arrays=[],[]
    if cases:
        data,arrays,_=evaluate(actor,mode,cases,10.)
        for j,(i,d) in enumerate(zip(selected,data)):
            s=states[i]
            row={k:v for k,v in s.items() if k!="state"}
            records.append(dict(trajectory_id=track["trajectory_id"],backend=mode,source=track["source"],
               source_seed=track["seed"],checkpoint=track["tag"],trajectory_split=track["split"],
               capture_seed=seed,candidate_index=i,trigger_W0=i==hits["W0"],trigger_W1=i==hits["W1"],
               measured_30=None,measured_60=None,**row,**d))
        anchor=next((n for n,x in enumerate(records) if x["success_10"]),None)
        if anchor is not None and not quick:
            full,tail,_=evaluate(actor,mode,[cases[anchor]],60.)
            records[anchor].update(measured_30=full[0]["success_30"],measured_60=full[0]["success_60"])
            arrays[anchor]=tail[0]
        if dest:
            np.savez_compressed(dest/f"{track['trajectory_id']}.npz",columns=np.asarray(COLUMNS),
                                **{f"candidate_{i}":a.astype(np.float32) for i,a in zip(selected,arrays)})
    return records,{"trajectory_id":track["trajectory_id"],"backend":mode,"source":track["source"],
              "source_seed":track["seed"],"checkpoint":track["tag"],"trajectory_split":track["split"],
              "eligible_physical_samples":len(states),"probed_count":len(records),
              "physical_lift":bool(track["metrics"]["two_wheel"]),
              "W0_trigger":hits["W0"] is not None,"W1_trigger":hits["W1"] is not None}


def choose_tracks(bank,quick=False):
    result=[]
    for backend in MODE:
        for group,seed in (*product(("S2","S3"),SEEDS),("B0",-1),("S6",42)):
            comparison=[]
            for split in ("test","perturbed_test","validation","unseen"):
                comparison.extend(t for t in tracks(bank,backend,split)
                                  if t["source"]==group and t["seed"]==seed and t["tag"]!="last")
            if not comparison and group=="S6":
                comparison=[t for t in tracks(bank,backend,"unseen") if t["source"]==group]
            result.extend(comparison[:(1 if quick else 5)])
        if not quick:
            result.extend([t for t in tracks(bank,backend,"validation") if t["source"]=="S3" and t["tag"]=="last"][:3])
    return result


def scan(out,bank,execute,quick=False):
    dest=out/"handover_diagnostics"
    raw=dest/"candidate_snapshots"
    raw.mkdir(parents=True,exist_ok=True)
    chosen=choose_tracks(bank,quick)
    jobs=[(t,raw,quick) for t in chosen]
    done=execute(scan_one,jobs)
    if not done:
        raise RuntimeError("No independent trajectories available for the recoverability scan")
    rows=pd.DataFrame(x for records,_ in done for x in records)
    rows.to_csv(dest/"candidate_rollouts.csv",index=False)
    traces=pd.DataFrame(row for _,row in done)
    traces.to_csv(dest/"scanned_tracks.csv",index=False)
    write_json(raw/"joint_snapshot_index.json",{"bank":str(bank),
       "joint_snapshot_files":[p.name for p in sorted(bank.glob("*.pkl.gz"))],
       "branch_traces":"Each trajectory NPZ contains real follow-on traces by candidate_index",
       "holdout_outcomes_used_for_policy_or_guard":False})
    return recoverability(out)


def recoverability(out):
    dest=out/"handover_diagnostics"
    rows=pd.read_csv(dest/"candidate_rollouts.csv")
    traces=pd.read_csv(dest/"scanned_tracks.csv")
    compiled=[]
    for item in traces.to_dict("records"):
        t=rows[rows.trajectory_id==item["trajectory_id"]]
        recovered=bool(t.success_10.any())
        for w in ("W0","W1"):
            exists=bool(item[f"{w}_trigger"])
            triggered=t[t[f"trigger_{w}"].eq(True)]
            actual=bool(triggered.success_10.any())
            missed=recovered and not exists
            mismatch=bool(item["physical_lift"]) and not recovered
            wrong=exists and not actual
            cause="success" if actual else "C_wrong_switch" if wrong else "A_missed" if missed else (
                  "B_unmatched" if mismatch else "no_lift")
            compiled.append({**item,"window":w,"oracle_measured_10":recovered,"guard_trigger":exists,
                             "guard_success_10":actual,"Type_A":missed,"Type_B":mismatch,"Type_C":wrong,
                             "primary_failure":cause})
    table=pd.DataFrame(compiled)
    table.to_csv(dest/"recoverability_by_trajectory.csv",index=False)
    keys=["backend","source","checkpoint","window"]
    group=table.groupby(keys,as_index=False).agg(trajectories=("trajectory_id","size"),
         recoverable=("oracle_measured_10","sum"),triggered=("guard_trigger","sum"),actual=("guard_success_10","sum"),
         missed=("Type_A","sum"),unmatched=("Type_B","sum"),wrong=("Type_C","sum"))
    group["measured_oracle_10"]=group.recoverable/group.trajectories
    group["missed_given_recoverable"]=group.missed/group.recoverable.replace(0,np.nan)
    group["wrong_given_triggered"]=group.wrong/group.triggered.replace(0,np.nan)
    group.to_csv(dest/"oracle_handover_upper_bound.csv",index=False)
    table.groupby([*keys,"primary_failure"]).size().rename("trajectories").to_csv(dest/"failure_taxonomy.csv")
    print(f"Scan: {len(rows)} branches on {len(traces)} independent trajectories",flush=True)
    return group


def gate_a(out):
    dest=out/"handover_diagnostics"
    replay=load_config(dest/"reproduction_check.json")
    measured=pd.read_csv(dest/"recoverability_by_trajectory.csv")
    s=measured[(measured.source=="S2")&(measured.backend=="true")&(measured.window=="W0")]
    passed=bool(replay["matches"] and len(s) and int(s.probed_count.sum())>0)
    a=dict(passed=passed,reproduced_previous=replay["matches"],s2_active_trajectories=len(s),
           s2_probed=int(s.probed_count.sum()),s2_empirical_candidates=int(s.oracle_measured_10.sum()),
           s2_missed=int(s.Type_A.sum()),s2_mismatch=int(s.Type_B.sum()),s2_wrong=int(s.Type_C.sum()),
           windows_and_checkpoints_compared=(dest/"checkpoint_window_factorial.csv").exists())
    a["passed"] &= a["windows_and_checkpoints_compared"]
    write_json(out/"gate_a.json",a)
    return a
