"""Additional registered comparisons and development-only system runs."""
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ..phase12_5ar.common import atomic_csv,write_json,digest
from ..phase12_5a_terrain.geometry import catalog
from .common import OUT,MODELS,read
from .experiments import trial,weights
from .environment import Motion
from .stages import scenes,save
from .system import run

def terrain_missions():
    return save("rough_missions",[run(case=c,rep=i,save=f"mission_{c.kind}" if i==0 else None)
            for c,i in product(scenes()[-2:],range(3))])
def dynamics():
    rows=[]
    env=Motion("DR-Goal")
    for i in range(100):
        env.reset(seed=i+17365)
        p=env.p
        rows.append(dict(sample=i,randomized=p.randomized,mass=sum(p.robot.model.body_mass),
            friction=p.robot.p["friction"][0],delay=p._effective_actuator["delay"],deadzone=p._effective_actuator["deadzone"],
            ballast_x=p.robot.p["ballast"][0],ballast_z=p.robot.p["ballast"][2]))
    save("dr_diagnostic",rows)
def ablation():
    rows=[]
    for n in ("VE1","VE2","VE3","VE4","SL-NoImpact","SL-Impact","SL-True","SL-DR"):
        for g,i in product((-.6,-.2,0.,.2,.6),range(3)):
            land=n.startswith("SL")
            rows.append(trial(n,v=g,g=0 if land else -g,ticks=360 if land else 900,rep=i))
    return save("ablation",rows)
def main_extension():
    from .stages import representative
    from .training import train
    n="A-Main-Base" if "Base" in representative() else "A-Main-Error"
    winner=representative()
    train(n,budget=1048576,checkpoint=weights(winner))
    rows=[trial(n,v=v,g=g,ticks=900,rep=i) for v,g,i in product((-.4,0.,.4),(-.6,-.4,-.2,0.,.2,.4,.6),range(2))]
    return save("main_extension",rows)
def landing_handover():
    from .experiments import action
    from ..phase12_5ar.common import evaluator
    from .stages import representative
    rows=[]
    for n,i in product(("Z-Star","V-Plus","V-Minus",representative(),"MT"),range(3)):
        env=Motion("A-True-Error")
        goal={"Z-Star":0.,"V-Minus":-.2}.get(n,.2)
        env.reset(seed=881+i,options=dict(speed=0.,goal=goal,ticks=1800,terrain=scenes()[-1] if n=="MT" else None))
        env.change=2000
        policy=evaluator(weights(n))
        measured=[]
        for k in range(700):
            _,_,done,_,info=env.step([action(n,policy,env)])
            measured.append(info["speed"])
            if done:break
        if done:
            rows.append(dict(parent=n,rep=i,captured=False,passed=False))
            continue
        t0=env.p.robot.data.time
        initial=measured[-1]
        env.landing=True;env.size=35;env.goal=env.g2=0.
        policy=evaluator(weights("SL-True"))
        for k in range(360):
            _,_,done,_,info=env.step([action("SL-True",policy,env)])
            if done:break
        rows.append(dict(parent=n,rep=i,captured=True,start=initial,passed=bool(env.stable>=100 and env.rebound<.025),
                         peak=env.peak,impulse=env.impulse,duration=env.p.robot.data.time-t0,final=info["speed"]))
    return save("landing_handover",rows)

def matched_terrain():
    from .stages import representative
    from .common import write_json
    names=(representative(),"DR-Goal","MT-DR")
    lock=OUT/"ablation"/"terrain_conditioned_registration.json"
    registry={n:dict(checkpoint=str(weights(n)),sha256=digest(weights(n))) for n in names}
    if lock.exists() and read(lock)!=registry:raise ValueError("Locked terrain policies changed")
    write_json(lock,registry)
    return complete_holdout("conditioned_heldout",names)

def holdout_layouts():
    return [(c,layout,not(c.kind=="T5" and layout=="planar"))
            for c in catalog(split="heldout") for layout in ("planar","3d")]

def complete_holdout(area,names):
    from .common import write_json
    records=[]
    earlier=OUT/area/"episodes.csv"
    cached=pd.read_csv(earlier).fillna("") if earlier.exists() else pd.DataFrame()
    for c,layout,valid in holdout_layouts():
        for n in names:
            path=OUT/area/"cases"/(c.key+"_"+layout+"_"+n+".json")
            if path.exists():
                records.append(read(path));continue
            label=dict(policy=n,scenario=c.key,layout=layout,terrain=c.kind,eligible=valid)
            archived=cached[cached.scenario.eq(c.key)&cached.layout.eq(layout)&cached.policy.eq(n)] if len(cached) else cached
            if valid and len(archived)==1:
                label.update(archived.iloc[0].to_dict())
            elif valid:
                try:
                    result=trial(n,case=c,layout=layout,v=.2*c.direction,g=.2*c.direction,ticks=1800)
                    label.update(result)
                except ValueError as e:
                    label.update(passed=False,crossing=False,strict_crossing=False,error=str(e))
            else:
                label.update(excluded="Pre-registered asymmetric surface incompatible with planar degrees of freedom")
            write_json(path,label)
            records.append(label)
    return save(area,records)
