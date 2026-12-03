"""Prospective causal guards selected using independent development endpoint branches."""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..experiments import write_json
from ..model import ROOT, load_config
from ..phase12_3.evaluation import policy_path
from ..phase12_4.plant import pending
from .capture import evaluate
from .capture_study import chosen_checkpoint
from .common import MODE, SEEDS, evaluator
from .dataset import instance, tracks


@dataclass(frozen=True)
class Guard:
    name: str
    mode: str
    pitch_min: float
    pitch_max: float
    rate_min: float
    rate_max: float
    speed_max: float
    max_ref: float
    max_pending: float
    max_previous: float
    dwell: int

    def match(self,pitch,rate,speed,reference,pending_cmd,previous,supported,wheels):
        if not (self.pitch_min<=pitch<=self.pitch_max and self.rate_min<=rate<=self.rate_max):
            return False
        if abs(previous)>self.max_previous:
            return False
        if self.mode=="sensor":
            # Encoder-only rolling proxy. No physical speed, loads, gaps, FIFO or reference.
            estimated_speed=.1*(float(np.mean(wheels[:2]))+rate)
            return abs(estimated_speed)<=self.speed_max
        return (supported and abs(speed)<=self.speed_max and reference<=self.max_ref
                and pending_cmd<=self.max_pending)

    def live(self,plant,s):
        r=plant.robot
        if self.mode=="sensor":
            return self.match(np.degrees(s.pitch),s.rate,0.,0.,0.,r.command[0],False,r.speeds)
        return self.match(np.degrees(s.pitch),s.rate,s.speed,abs(r.reference).max(),pending(plant),
                          r.command[0],s.lifted,r.speeds)

    def logged(self,s):
        return self.match(s["pitch"],s["rate"],s["speed"],s["ref_peak"],s["pending"],
                          s["previous_action"],s["support_ticks"]>=2,s["wheel_speed"])


def candidates():
    return (
        Guard("sim_tight","simulation",16.,35.,-1.1,1.65,.45,10.,.74,1.,2),
        Guard("sim_rise","simulation",13.,35.,-.85,2.30,.55,16.,1.,1.,1),
        Guard("sim_wide","simulation",10.,41.,-1.40,3.20,.76,20.,1.,1.,1),
        Guard("sim_delayed_rise","simulation",18.,38.,-1.20,3.5,.82,24.,1.,1.,2),
        Guard("sim_high","simulation",23.,43.,-1.65,4.0,.90,24.,1.,1.,1),
        Guard("sensor_tight","sensor",16.,35.,-.95,1.70,.46,0.,0.,.92,2),
        Guard("sensor_rise","sensor",13.,36.,-.8,2.40,.63,0.,0.,1.,2),
        Guard("sensor_wide","sensor",18.,42.,-1.50,3.6,1.,0.,0.,1.,2),
    )


def training_guard():
    return Guard("training_physical_candidate","simulation",10.,45.,-2.30,5.1,1.25,24.0001,1.,1.,1)


class Latch:
    def __init__(self,rule):
        self.rule=rule
        self.count=0
        self.support=0
        self.switched=False
        self.first_candidate_s=None

    def step(self,plant,state):
        if self.switched:
            return False
        real_support=state.lifted if self.rule.mode=="simulation" else False
        self.support=self.support+1 if real_support else 0
        admitted=self.rule.live(plant,state)
        self.count=self.count+1 if admitted else 0
        if admitted and self.first_candidate_s is None:
            self.first_candidate_s=plant.robot.data.time
        if self.count>=self.rule.dwell and (self.rule.mode=="sensor" or self.support>=2):
            self.switched=True
        return self.switched


def logged_trigger(track,rule):
    count=0
    last=-99
    for s in track["states"]:
        count=(count+1 if s["tick"]==last+1 else 1) if rule.logged(s) else 0
        last=s["tick"]
        if count>=rule.dwell:
            return s
    return None


def compare_trace(job):
    track,actor_path,actor_class,seed,rules=job
    found={g.name:logged_trigger(track,g) for g in rules}
    indexes={s["tick"]:s for s in found.values() if s is not None}
    # A fixed five-point additional scan estimates missed recoverable starts.
    for index in np.linspace(0,len(track["states"])-1,5,dtype=int):
        if len(track["states"]):
            s=track["states"][index]
            indexes[s["tick"]]=s
    chosen=list(indexes.values())
    observations={}
    samples=[]
    if chosen:
        results,_,_=evaluate(evaluator(actor_path),track["backend"],[instance(track,s) for s in chosen],10.)
        observations={s["tick"]:r for s,r in zip(chosen,results)}
        samples=[{"tick":s["tick"],"pitch":s["pitch"],"rate":s["rate"],"speed":s["speed"],"ref":s["ref"],
                 "pending":s["pending"],"policy":actor_class,"test_actuator":track["backend"],"seed":seed,
                 "trajectory_id":track["trajectory_id"],"success":r["success_10"]} for s,r in zip(chosen,results)]
    exists=any(r["success_10"] for r in observations.values())
    data=[]
    for g in rules:
        state=found[g.name]
        result=observations.get(state["tick"],{}) if state is not None else {}
        data.append(dict(trajectory_id=track["trajectory_id"],source=track["source"],seed=seed,policy=actor_class,
                         test_actuator=track["backend"],guard=g.name,mode=g.mode,recoverable=exists,triggered=state is not None,
                         switched_s=None if state is None else state["time"],success=bool(result.get("success_10",False)),
                         miss=bool(exists and state is None),wrong=bool(state is not None and not result.get("success_10",False))))
    return data,samples


def selection(root,out,bank,execute,quick=False):
    root,out=Path(root),Path(out)
    dest=out/"guard_selection"
    dest.mkdir(parents=True,exist_ok=True)
    tested=candidates()
    jobs=[]
    for mode in MODE:
        captures="learned_reference" if mode=="learned_reference" else "true"
        dev=tracks(bank,mode,"validation")
        for i,t in enumerate(dev[:(3 if quick else 16)]):
            seed=SEEDS[i%3]
            for kind,path in (("original",policy_path(ROOT,"G2",seed)),
                              ("new",chosen_checkpoint(root,out,captures,seed))):
                jobs.append((t,path,kind,seed,tested))
    results=execute(compare_trace,jobs)
    rows=pd.DataFrame(r for data,_ in results for r in data)
    pd.DataFrame(r for _,samples in results for r in samples).to_csv(dest/"recoverability_dev_samples.csv",index=False)
    rows.to_csv(dest/"development_guard_branches.csv",index=False)
    q=rows.groupby(["guard","mode","policy","test_actuator"],as_index=False).agg(n=("success","size"),
                 successes=("success","sum"),switches=("triggered","sum"),misses=("miss","sum"),
                 wrong=("wrong","sum"),oracle=("recoverable","sum"),median_switch_s=("switched_s","median"))
    q.to_csv(dest/"development_scores.csv",index=False)
    weights=rows.groupby(["mode","guard"],as_index=False).agg(success=("success","sum"),wrong=("wrong","sum"))
    best={}
    by_controller={}
    for mode in ("simulation","sensor"):
        x=weights[weights["mode"]==mode].sort_values(["success","wrong","guard"],ascending=[False,True,True]).iloc[0]
        best[mode]=next(g for g in tested if g.name==x.guard)
        for policy in ("original","new"):
            q=rows[(rows["mode"]==mode)&(rows.policy==policy)].groupby("guard",as_index=False).agg(
                    s=("success","sum"),f=("wrong","sum")).sort_values(["s","f","guard"],ascending=[False,True,True])
            by_controller[(mode,policy)]=next(g for g in tested if g.name==q.iloc[0].guard)
    blob={"common":asdict(best["simulation"]),"simulation":asdict(best["simulation"]),"sensor":asdict(best["sensor"]),
       "validated":{p:asdict(by_controller["simulation",p]) for p in ("original","new")},
       "all_rules":[asdict(x) for x in tested],"data_split":"validation trajectory bank only",
       "uses_target_development":True,"sensor_support":"encoder/IMU proxy, no contact truth"}
    write_json(dest/"frozen_guards.json",blob)
    return blob


def get_guard(out,key="common",new_capture=False):
    raw=load_config(out/"guard_selection/frozen_guards.json")
    return Guard(**(raw["validated"]["new" if new_capture else "original"] if key=="validated" else raw[key]))
