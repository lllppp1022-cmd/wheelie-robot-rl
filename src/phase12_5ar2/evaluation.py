"""Frozen paired starts, independent evaluation, and diagnostics on measured traces."""
from dataclasses import asdict
from itertools import product
import json
import math

import numpy as np
import pandas as pd

from ..phase12_5ar.common import DT, EQ, Start
from ..phase12_5ar.control import FULL_PROGRAM, fixed, full, swap
from ..phase12_5ar.evaluation import I, Trial, evaluate, save
from .common import GOALS, MIDDLE, OUT, config, read, write_json


def starts(split, count, label, speed=0., natural=False):
    rng = np.random.default_rng(config()["seed"][split] + 71 * sum(map(ord, label)))
    if natural:
        return [Start(float(p), float(w), float(v)) for p,w,v in
                rng.uniform([-.08,-.01,-.046], [.08,.01,.046], (count,3))]
    return [Start(float(np.degrees(EQ)+p), float(w), float(speed+v)) for p,w,v in
            rng.uniform([-.48,-.04,-.018], [.48,.04,.018], (count,3))]


def fixed_cases(split, goals, count, seconds=60., initial="balanced"):
    cases=[]
    for goal in goals:
        reset=starts(split,count,"nonmoving")
        moving=starts(split,count,"rolling",goal)
        cases.extend(Trial(moving[i] if initial=="balanced" and i%2==0 else st, fixed(goal), seconds,
                           "fixed", ((0.,seconds,goal),),target=goal) for i,st in enumerate(reset))
    return cases


def task(split, name, count=None):
    size=count or {"A":20,"B":10,"C":10,"D":5,"E":30,"F":30,"B-direct":30}[name]
    if name in ("A","B"):
        return fixed_cases(split,GOALS if name=="A" else MIDDLE,size)
    if name in ("C","D"):
        transitions=[(0., g) for g in GOALS if g] if name=="C" else [(g,-g) for g in GOALS if g]
        labels=(False,True) if name=="D" else (False,)
        return [Trial(start,swap(a,b,ramp,True),24.,name,((8.,15.,b),(17.,24.,0.)),target=b)
                for (a,b),ramp in product(transitions,labels)
                for start in starts(split,size,"change",a)]
    mode={"E":"A","F":"C","B-direct":"B"}[name]
    trials=[]
    for i,start in enumerate(starts(split,size,"full",natural=mode!="A")):
        sign=1 if i%2==0 else -1
        windows=tuple((a,b,sign*g) for (a,g),(b,h) in zip(FULL_PROGRAM,FULL_PROGRAM[1:])
                      if a>=8. and g==h)
        trials.append(Trial(start,full(sign),60., "E" if mode=="A" else "F",windows,mode!="A",mode))
    return trials


def freeze_evaluation():
    path=OUT/"evaluation_protocol.json"
    payload=dict(split_seeds=config()["seed"], thresholds=config()["thresholds"], task={}, goals=list(GOALS),
                 full_knots=FULL_PROGRAM, scope="Registration before PPO; 42 terrain holdouts excluded")
    for label in ("A","B","C","D","E","F","B-direct"):
        payload["task"][label]=[asdict(case) for case in task("test",label)]
    if path.exists():
        if read(path)!=json.loads(json.dumps(payload)):
            raise ValueError("The registered initial states or task protocol have changed")
        return
    write_json(path,payload)


def rms(values):
    return float(np.sqrt(np.mean(values**2))) if len(values) else math.nan


def zero_grades(trace, strict):
    """Grade the entire independent fixed-zero episode, including its transient."""
    if not len(trace) or not strict:
        return False, False
    velocity=trace[:,I["speed"]]
    grade4=bool(rms(velocity)<=.10 and rms(trace[:,I["pitch_deg"]])<=3.)
    grade5=bool(grade4 and rms(velocity)<=.05 and abs(velocity).max()<=.10 and abs(velocity.mean())<=.03)
    return grade4,grade5


def enrich(result,trials):
    summary,windows,arrays,*_=result
    for i,(trace,trial) in enumerate(zip(arrays,trials)):
        if not len(trace):
            continue
        v=trace[:,I["speed"]]
        tail=trace[-250:]
        pitch=trace[:,I["pitch_deg"]]
        summary.loc[i,"action_change_rms"]=rms(np.diff(trace[:,I["action"]]))
        summary.loc[i,"max_pitch_error_deg"]=float(abs(pitch).max())
        summary.loc[i,"torque_saturation_rate"]=float((abs(trace[:,I["torque"]])>=5.99).mean())
        measured=tail[:,I["speed"]]
        r=summary.iloc[i]
        if trial.program.name=="fixed" and trial.target==0:
            summary.loc[i,["passed","grade5"]]=zero_grades(trace,r.strict)
            summary.loc[i,"full_velocity_rms"]=rms(v)
            summary.loc[i,"full_pitch_rms"]=rms(pitch)
            summary.loc[i,"tail_velocity_rms"]=rms(measured)
        if trial.program.name=="fixed":
            continue
        target=trace[:,I["goal"]]
        summary.loc[i,"peak_error"]=float(abs(v-target).max())
        summary.loc[i,"overshoot"]=float(max(0.,(abs(v)-abs(target)).max()))
        # A tiny fluctuation about zero at reset is unrelated to a requested reversal.
        nonzero=np.flatnonzero(np.abs(target)>.001)
        if len(nonzero)>1:
            sign_changes=np.flatnonzero(np.sign(target[nonzero[1:]])!=np.sign(target[nonzero[:-1]]))
            if len(sign_changes):
                anchor=nonzero[sign_changes[0]+1]
                desired_sign=np.sign(target[anchor])
                moving=np.flatnonzero(v[anchor:]*desired_sign>0.)
                if len(moving):
                    summary.loc[i,"first_zero_crossing_s"]=(anchor+int(moving[0]))*DT
                    summary.loc[i,"reversal_latency_s"]=int(moving[0])*DT
        if trial.kind in ("C","D","E","F"):
            nonzero=np.flatnonzero(abs(target)>.009)
            if len(nonzero) and nonzero[-1]+1<len(v):
                start=nonzero[-1]+1
                brake=np.flatnonzero(abs(v[start:])<=.065)
                if len(brake):
                    end=start+int(brake[0])
                    summary.loc[i,"braking_s"]=float(end-start)*DT
                    summary.loc[i,"braking_distance_m"]=float(abs(trace[end,I["x"]]-trace[start,I["x"]]))
    return result


def validation_trials(split,parent_goal):
    parent=fixed_cases(split,(parent_goal,),4,60.)
    return dict(fixed=fixed_cases(split,GOALS,2,22.),
                accel=task(split,"C",1),reverse=task(split,"D",1),full=task(split,"E",1),parent=parent)


def validation(model, domain, parent_goal, split):
    by_kind=validation_trials(split,parent_goal)
    scenarios=[item for trials in by_kind.values() for item in trials]
    values=enrich(evaluate(scenarios,domain,2026,actor=model),scenarios)
    summary=values[0]
    summary["evaluation_suite"]=[label for label,trials in by_kind.items() for _ in trials]
    metrics=validation_stats(summary)
    return summary,metrics,int(summary.ticks.sum())


def validation_stats(df):
    fixed_=df[df.evaluation_suite.eq("fixed")]
    rates=fixed_.groupby("target").passed.mean()
    directions=[float(fixed_[fixed_.target.gt(0)].passed.mean()),
                float(fixed_[fixed_.target.lt(0)].passed.mean())]
    return dict(support=float(fixed_.strict.mean()), worst=float(rates[rates.index!=0].min()),
                positive=directions[0],negative=directions[1],zero=float(rates.loc[0.]),
                switch=float(df[df.evaluation_suite.eq("accel")].passed.mean()),
                reversal=float(df[df.evaluation_suite.eq("reverse")].passed.mean()),
                full=float(df[df.evaluation_suite.eq("full")].passed.mean()),
                parent=float(df[df.evaluation_suite.eq("parent")].passed.mean()),
                rmse=float(fixed_.last_rmse.fillna(2.).median()))


def rank(m):
    return (m["support"]>=.90,m["worst"],min(m["positive"],m["negative"]),
            m["reversal"],m["full"],m["parent"],-m["rmse"])


def save_evaluation(base, result, trials):
    result=enrich(result,trials)
    save(base,result)
    return result
