"""Collect and branch real MuJoCo endpoint states on independent trajectories."""
from dataclasses import asdict, dataclass
from enum import StrEnum
from functools import lru_cache
import gzip
from itertools import product
import json
import pickle

import numpy as np
import pandas as pd

from ..experiments import write_json
from ..model import ROOT, load_config
from ..phase12_2.dataset import altered_mechanics
from ..phase12_2.simulation import nominal
from .plant import (DT, MODES, SEEDS, Start, audit, balance, baseline_actions, feedback_from,
                    frame, frozen_actor, make_plant, observed_row, pending, protocol,
                    reset_plant, snapshot, swing_step)

REGION_FILE=ROOT/"configs/phase12_4/capture_region.yaml"


@dataclass(frozen=True)
class Region:
    pitch_min_deg: float
    pitch_max_deg: float
    rate_min: float
    rate_max: float
    speed_max: float
    max_pending: float
    max_reference: float
    dwell: int

    def within(self, plant, s):
        pitch=np.degrees(s.pitch)
        return (s.lifted and self.pitch_min_deg<=pitch<=self.pitch_max_deg
                and self.rate_min<=s.rate<=self.rate_max and abs(s.speed)<=self.speed_max
                and pending(plant)<=self.max_pending and abs(plant.robot.reference).max()<=self.max_reference)


@dataclass(frozen=True)
class EarlyRegion(Region):
    reference_upper_rad_s: float
    previous_command_min: float

    def within(self,plant,s):
        r=plant.robot
        return (super().within(plant,s) and r.reference.mean()<=self.reference_upper_rad_s
                and r.command[0]>=self.previous_command_min)


def early_region():
    spec=load_config(REGION_FILE.with_name("early_capture_region.yaml"))
    return EarlyRegion(**{name:spec[name] for name in EarlyRegion.__dataclass_fields__})


class Skill(StrEnum):
    INITIALIZE="INITIALIZE"
    SWING_UP="SWING_UP"
    CAPTURE_CANDIDATE="CAPTURE_CANDIDATE"
    STABILIZE="STABILIZE"
    SUCCESS="SUCCESS"
    FAILURE="FAILURE"


class SkillManager:
    def __init__(self,region):
        self.region=region
        self.state=Skill.INITIALIZE
        self.streak=0
        self.support_streak=0
        self.switch_s=None

    def start(self):
        self.state=Skill.SWING_UP

    def decide(self,plant,state):
        if self.state not in (Skill.SWING_UP,Skill.CAPTURE_CANDIDATE):
            return False
        self.streak=self.streak+1 if self.region.within(plant,state) else 0
        self.support_streak=self.support_streak+1 if state.lifted else 0
        self.state=Skill.CAPTURE_CANDIDATE if self.streak else Skill.SWING_UP
        if self.streak>=self.region.dwell and self.support_streak>=protocol()["contact"]["support_ticks"]:
            self.state=Skill.STABILIZE
            self.switch_s=float(plant.robot.data.time)
        return self.state==Skill.STABILIZE

    def finish(self,success):
        self.state=Skill.SUCCESS if success else Skill.FAILURE


@lru_cache(maxsize=1)
def region():
    return Region(**load_config(REGION_FILE)["rule"])


def open_loop_set(count,seed,variation):
    rng=np.random.default_rng(seed)
    tons=[]
    for i in range(count):
        # Mathematical anchors only belong to the named nominal run.
        speed=float(rng.uniform(-.03,.03))
        commands=baseline_actions()
        mu=nominal()[0]["friction"][0]
        if variation:
            first=13+int(rng.integers(-2,3))
            second=12+int(rng.integers(-2,3))
            commands=np.r_[np.full(first,rng.uniform(.84,.96)),np.full(second,rng.uniform(-1.,-.91)),np.zeros(21)]
            mu=float(rng.uniform(.84,.96))
            speed=float(rng.uniform(-.13,.13))
        tons.append({"trajectory_id":i,"start":Start(speed=speed),"commands":commands,"friction":mu})
    return tons


def collect_one(case,mode,physics,rule=None):
    mechanics=altered_mechanics(nominal()[0],friction=case["friction"])
    b=make_plant(mode,physics,case["start"],seed=case["trajectory_id"]+41682,mechanics=mechanics)
    snapshots,rows=[],[]
    commands=np.r_[case["commands"],np.zeros(14)]
    streak=0
    for k in range(len(commands)+1):
        s=frame(b) if k==0 else swing_step(b,commands[k-1])
        streak=streak+1 if s.lifted else 0
        snap=snapshot(b)
        rows.append(observed_row(b,tick=k,trajectory_id=case["trajectory_id"],strict_support=bool(s.lifted),
                                support_ticks=streak,numeric_collision=s.collision,body_speed=s.speed))
        snapshots.append(snap)
        if s.collision or not -18<=np.degrees(s.pitch)<=70:
            break
    return {"case":case,"snapshots":snapshots,"rows":rows,"physical_end_s":rows[-1]["time"]}


def collect(out,quick=False):
    dest=out/"handover"
    dest.mkdir(parents=True,exist_ok=True)
    p=protocol()
    dev=open_loop_set(12 if quick else p["evaluation"]["dev_handover"],p["development_seed"],True)
    nominal_test=open_loop_set(6 if quick else p["evaluation"]["nominal_handover"],p["holdout_seed"],False)
    ood=open_loop_set(8 if quick else 30,p["holdout_seed"]+823,True)
    jobs=[("development","true","planar",dev),("heldout","true","planar",nominal_test),
          ("heldout_perturbed","true","planar",ood)]
    for physics,mode in product(("planar","3d"),MODES):
        jobs.append(("nominal",mode,physics,[{"trajectory_id":0,"start":Start(),
                     "commands":baseline_actions(),"friction":nominal()[0]["friction"][0]}]))
    counts=[]
    for split,mode,physics,cases in jobs:
        set_name=f"{split}_{physics}_{mode}"
        results=[collect_one(c,mode,physics) for c in cases]
        table=pd.DataFrame(row for item in results for row in item["rows"])
        table.insert(0,"physical_model",physics)
        table.insert(0,"actuator",mode)
        table.insert(0,"split",split)
        table.to_csv(dest/f"{set_name}.csv",index=False)
        with gzip.open(dest/f"{set_name}.pkl.gz","wb",compresslevel=2) as stream:
            pickle.dump(results,stream,protocol=5)
        counts.append(dict(split=split,mode=mode,physics=physics,trajectories=len(results),snapshots=len(table)))
        print(set_name,len(results),len(table),flush=True)
    pd.DataFrame(counts).to_csv(dest/"collection_index.csv",index=False)


def read_traces(out,split,mode="true",physics="planar"):
    # This is our local checkpoint format. Only read files written by collect().
    with gzip.open(out/"handover"/f"{split}_{physics}_{mode}.pkl.gz","rb") as f:
        return pickle.load(f)


def verify_restoration(out):
    results=[]
    for mode,physics in product(MODES,("planar","3d")):
        trace=read_traces(out,"nominal",mode,physics)[0]
        b=make_plant(mode,physics,Start(),seed=1)
        index=min(32,len(trace["snapshots"])-6)
        saved=trace["snapshots"][index]
        b.robot.set_state(saved["robot"])
        diffs=np.zeros(5)
        exact=True
        for j in range(index+1,index+6):
            u=trace["rows"][j]["command_linear"]
            s=swing_step(b,u)
            reference=trace["snapshots"][j]
            row=trace["rows"][j]
            d=b.robot.data
            errors=[abs(d.qpos-reference["qpos"]).max(),abs(d.qvel-reference["qvel"]).max(),
                    abs(b.robot.reference-reference["robot"]["reference"]).max(),
                    abs(d.ctrl-reference["control"]).max(),abs(np.degrees(s.pitch)-row["pitch_deg"])]
            diffs=np.maximum(diffs,errors)
            exact &= np.array_equal(s.loaded,[row[f"contact_state_{n}"] for n in ("fl","fr","rl","rr")])
        results.append(dict(actuator=mode,physics=physics,error_qpos=diffs[0],error_qvel=diffs[1],
                            error_reference=diffs[2],error_torque=diffs[3],error_pitch_deg=diffs[4],
                            contact_match=bool(exact),passed=bool(exact and diffs.max()<1e-8)))
    pd.DataFrame(results).to_csv(out/"handover/restore.csv",index=False)
    return all(x["passed"] for x in results)


def row_within(bound,row):
    return (row["strict_support"] and bound.pitch_min_deg<=row["pitch_deg"]<=bound.pitch_max_deg
            and bound.rate_min<=row["pitch_rate"]<=bound.rate_max and abs(row["body_speed"])<=bound.speed_max
            and row["pending_max"]<=bound.max_pending
            and max(abs(row[f"wheel_ref_{w}"]) for w in ("fl","fr","rl","rr"))<=bound.max_reference)


def first_candidate(trace,bound):
    count=0
    for k,row in enumerate(trace["rows"]):
        count=count+1 if row_within(bound,row) else 0
        if count>=bound.dwell and row["support_ticks"]>=protocol()["contact"]["support_ticks"]:
            return k
    return None


def branch(trace,index,mode,physics,seed,kind="continuous",seconds=10.,record=None):
    case=trace["case"]
    state=trace["snapshots"][index]
    b=make_plant(mode,physics,case["start"],seed=case["trajectory_id"]+41682,
                  mechanics=state["mechanical"],actuator=state["actuator_config"])
    b.robot.set_state(state["robot"])
    np.testing.assert_allclose(b.robot.data.qvel,state["qvel"],atol=0,rtol=0)
    if kind=="history_reset":
        b.robot.actuator.reset(b.robot.speeds)
    replay=[r["command_linear"] for r in trace["rows"][1:index+1]]
    selected=trace["rows"][index]
    f=None if record is None else lambda r:record.append(r.sample())
    res=balance(b,seconds,actor=None if kind=="feedback" else frozen_actor(seed),
                feedback=feedback_from(replay) if kind=="feedback" else None,record=f)
    sup=res["seconds"]
    return {"trajectory_id":case["trajectory_id"],"seed":seed,"kind":kind,"physics":physics,"actuator":mode,
            "candidate_time_s":selected["time"],"pitch_deg":selected["pitch_deg"],"pitch_rate":selected["pitch_rate"],
            "body_speed":selected["body_speed"],"previous_action":state["previous_action"],
            "reference_mean":float(state["robot"]["reference"].mean()),"pending_max":selected["pending_max"],
            "rear_gap":selected["rear_gap"],"strict_support":selected["strict_support"],
            "success_10":sup>=10. and (res["reason"]=="time_limit" or sup>10.),
            "success_30":sup>=30. and (res["reason"]=="time_limit" or sup>30.),
            **res}


def develop_rule(out,quick=False):
    """Choose adjacent usable samples on the open-loop development trajectories only."""
    traces=read_traces(out,"development")
    bounds=[
      Region(22.,38.,-.95,1.60,.42,.62,10.,2),
      Region(25.,38.,-.95,1.35,.34,.45,8.,2),
      Region(28.,36.,-.85,1.15,.27,.25,5.,2),
    ]
    rows=[]
    summary=[]
    for i,bound in enumerate(bounds):
        tested=[]
        for trace in traces[:(6 if quick else 48)]:
            k=first_candidate(trace,bound)
            if k is not None:
                data=branch(trace,k,"true","planar",42)
                tested.append(data)
                rows.append(dict(rule_id=i,**data))
        n=len(tested)
        good=sum(x["success_10"] for x in tested)
        summary.append({"rule_id":i,"candidates":n,"success_10":good,"rate":good/max(n,1)})
    pd.DataFrame(rows).to_csv(out/"handover/development_regions.csv",index=False)
    pd.DataFrame(summary).to_csv(out/"handover/development_region_summary.csv",index=False)
    eligible=[x for x in summary if x["rate"]>=.90 and x["candidates"]>=3]
    selected=max(eligible or summary,key=lambda x:(x["success_10"],x["rate"],-x["rule_id"]))
    manifest={"version":"phase12.4-development-capture-v1","method":"largest independent development count at >=90% 10 s capture",
              "population":len(traces[:(6 if quick else 48)]),"selected":selected,"rule":asdict(bounds[selected["rule_id"]]),
              "candidates":[asdict(r) for r in bounds]}
    write_json(out/"capture_region.json",manifest)
    return bounds[selected["rule_id"]],manifest


def validate(out,bound,quick=False):
    dev=read_traces(out,"development")
    hold=read_traces(out,"heldout")
    data=[]
    for split,traces in (("heldout",hold),("heldout_perturbed",read_traces(out,"heldout_perturbed"))):
        for trace in traces:
            k=first_candidate(trace,bound)
            if k is None:
                data.extend(dict(split=split,trajectory_id=trace["case"]["trajectory_id"],seed=seed,
                          kind=kind,candidate_time_s=None,success_10=False,success_30=False,reason="no_candidate")
                          for seed in SEEDS for kind in ("continuous","feedback","history_reset")
                          if kind!="feedback" or seed==42)
                continue
            for seed in SEEDS:
                for kind in ("continuous","feedback","history_reset"):
                    if kind=="feedback" and seed!=42:
                        continue
                    data.append(dict(split=split,**branch(trace,k,"true","planar",seed,kind,10.)))
        pd.DataFrame(data).to_csv(out/"handover/heldout.csv",index=False)
        if split=="heldout":
            t=pd.DataFrame(data).query("kind=='continuous'")
            by=t.groupby("seed").agg(episodes=("success_10","size"),eligible=("candidate_time_s","count"),
                                      captures=("success_10","sum")).reset_index()
            by.to_csv(out/"handover/gate_a_by_seed.csv",index=False)
            gate=bool(all(by.captures>0) and verify_restoration(out))
            acceptance={"passed":gate,"eligible":int(by.eligible.sum()),"captures":int(by.captures.sum()),
                        "episodes":int(by.episodes.sum()),"independent_nominal_trajectories":len(hold),
                        "each_seed":by.to_dict(orient="records"),"region":asdict(bound)}
            write_json(out/"handover/gate_a.json",acceptance)
            print(f"Gate A: {int(by.captures.sum())}/{int(by.episodes.sum())} full-history captures",flush=True)
    scans=[]
    for split,traces in (("nominal",read_traces(out,"nominal")),("development",dev[:(3 if quick else 16)])):
        for trace in traces:
            for k,row in enumerate(trace["rows"]):
                if (row["strict_support"] and 14.<=row["pitch_deg"]<=54. and (split=="nominal" or k%4==0)) or (k==46 and split=="nominal"):
                    for seed in (SEEDS if split=="nominal" else (42,)):
                        scans.append(dict(split=split,**branch(trace,k,"true","planar",seed,seconds=30. if split=="nominal" else 10.)))
    pd.DataFrame(scans).to_csv(out/"handover/scan.csv",index=False)
    return acceptance
