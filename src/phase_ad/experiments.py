"""Independent initial-condition scans, terrain traversals and landing controls."""
from dataclasses import asdict
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ..phase12_4_1.capture import encode
from ..phase12_5ar.common import DOMAINS,backend,evaluator,digest,atomic_csv,write_json
from ..phase12_5ar.control import fixed
from ..phase12_5ar.evaluation import Trial,evaluate,I
from ..phase12_5ar2.evaluation import starts
from ..phase12_5ar.reference import RollingFeedback
from .common import OUT,MODELS,read,parent
from .environment import Motion,GOALS
from .training import predict,rollout
OLD=("Z-Star","V-Plus","V-Minus","GC1")
def weights(name,domain="true",seed=1701):
    if name in OLD:return parent(name)
    return MODELS/name/domain/str(seed)/"validation_best.zip"
def action(name,model,env):
    x=env.observe()
    if name in OLD:
        h=encode(env.history,"H-Compact")
        fixed_goal={"V-Plus":.2,"V-Minus":-.2}.get(name,env.goal)
        x=h if name=="Z-Star" else np.r_[h,np.float32(env.est.values[1]/.35),np.float32(fixed_goal/.2)]
    return float(model.predict(x,deterministic=True)[0].item())
def cross():
    speeds=(-.2,-.1,0,.1,.2)
    rows=[]
    for name in OLD:
        actor=evaluator(parent(name))
        for v in speeds:
            trials=[Trial(start,fixed(g),30.,"cross",((0.,30.,g),),target=g) for g in speeds for start in starts("diagnostic",3,"ad_cross",v)]
            goal_input=(lambda x:.2) if name=="V-Plus" else (lambda x:-.2) if name=="V-Minus" else None
            result=evaluate(trials,"true",2026,actor=actor,legacy="Z-Star" if name=="Z-Star" else False,goal_input=goal_input)
            for i,(trial,trace) in enumerate(zip(trials,result[2])):
                vtail=trace[-250:,I["speed"]]
                rows.append(dict(policy=name,start=v,goal=trial.target,case=i%3,complete=result[0].iloc[i].complete,
                     final=vtail.mean(),rmse=np.sqrt(np.mean((vtail-trial.target)**2)),control_variation=np.abs(np.diff(trace[:,I["action"]])).mean(),reverse_workpoint=vtail.mean()*trial.target<0))
            atomic_csv(pd.DataFrame(rows),OUT/"diagnostics/cross.csv")
    rng=np.random.default_rng(12581)
    from ..phase12_5ar2.curriculum import CourseEnv
    sample=CourseEnv("true",1701,"Z-Star","direct")
    sample.stage_set(5)
    pairs=[]
    for _ in range(250):
        sample.reset(seed=int(rng.integers(2**30)))
        pairs.append((sample.previous_velocity,sample.goal))
    atomic_csv(pd.DataFrame(pairs,columns=["initial_speed","target"]),OUT/"diagnostics/recreated_r2_sampler.csv")
def trial(name,domain="true",training_domain=None,seed=1701,v=0.,g=.2,second=None,change=100000,ticks=1000,case=None,layout="planar",save=None,force=0.,rep=0,checkpoint=None):
    landing=name.startswith("SL")
    baseline=name in ("SL-B0","SL-B1","SL-B2","Reference")
    group=name if name not in OLD else "A-True-Error"
    if name.startswith("DR") or name in ("MT","MT-DR"):group="A-True-Error" # deployment in nominal physical conditions
    if name=="SL-DR":group="SL-True"
    path=None if baseline else Path(checkpoint or weights(name,training_domain or domain,seed))
    with backend(DOMAINS[domain]):
        env=Motion(group,domain,19181+rep,layout)
        opts=dict(speed=v,goal=g,second=g if second is None else second,change=change,ticks=ticks,terrain=case)
        env.reset(seed=19181+rep,options=opts)
        if force:
            from dataclasses import replace
            env.p.case=replace(env.p.case,forces=((3.,.16,force,0.),))
        fn=RollingFeedback(env.p) if name=="Reference" else None
        model=evaluator(path) if path else None
        rows=[]; poses=[]
        for k in range(ticks):
            if name=="SL-B0":u=0.
            elif name=="SL-B1":u=.24 if k<20 else 0.
            elif name=="SL-B2":u=.36 if k<15 else -.28 if k<35 else 0.
            elif fn:u=fn(env.goal)
            else:u=action(name,model,env)
            _,_,done,cut,info=env.step([u])
            robot=env.p.robot
            if save:
                rows.append(dict(robot.sample(),**{"actual_velocity":info["speed"],"estimated_velocity":env.est.values[1],"target_velocity":info["goal"],"skill":name,"status":"running","impact":env.peak,"impulse":env.impulse,"rebound":env.rebound,"preimpact":env.preimpact,"u":u,"strict":info["strict"]}))
                poses.append(robot.data.qpos.copy())
            else:rows.append(info)
            if done or cut:break
        frame=pd.DataFrame(rows)
        vel=frame.actual_velocity if save else frame.speed
        goals=frame.target_velocity if save else frame.goal
        error=(vel-goals).tail(250)
        tol=.08 if abs(goals.iloc[-1])>.4 else .06 if abs(goals.iloc[-1])>.2 else .05
        strict=bool(frame.strict.all() and len(frame)==ticks)
        distance=info["x"]-env.start_x
        crossing=bool(case and info["x"]*case.direction>=case.finish)
        landing_ok=env.stable>=100 and env.rebound<.025 and not info["collision"] and env.contact_at is not None and .5<=env.contact_at<=5
        result=dict(policy=name,domain=domain,training_domain=training_domain or domain,seed=seed,rep=rep,scenario=case.key if case else "flat",
                    terrain=case.kind if case else "T0",layout=layout,start=v,goal=g,second=second,force=force,ticks=len(frame),
                    strict=strict,final_velocity=float(vel.iloc[-1]),rmse=float(np.sqrt(np.mean(error**2))),
                    bias=float(error.mean()),distance=distance,crossing=crossing,strict_crossing=crossing and strict,
                    passed=bool(landing_ok if landing else strict and np.sqrt(np.mean(error**2))<=tol),
                    collision=info["collision"],impact=env.peak,impulse=env.impulse,rebound=env.rebound,
                    preimpact=env.preimpact,contact_at=env.contact_at,recontacts=env.recontacts,stable_seconds=env.stable*.02)
        if save:
            folder=OUT/"replays"/save
            folder.mkdir(parents=True,exist_ok=True)
            frame.to_csv(folder/"trace.csv.gz",index=False)
            np.savez_compressed(folder/"poses.npz",qpos=poses)
            from .environment import terrain_path
            write_json(folder/"meta.json",dict(result,checkpoint=str(path) if path else None,model=str(terrain_path(case,layout) if case else ROOT_MODEL(layout))))
        env.close()
        return result
def ROOT_MODEL(layout):
    from .common import ROOT
    return ROOT/f"assets/mjcf/wheelie_robot_{layout}.xml"
