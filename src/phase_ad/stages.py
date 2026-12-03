from itertools import product,permutations
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ..phase12_5a_terrain.geometry import catalog
from ..phase12_5ar.common import atomic_csv,write_json,digest
from .common import OUT,MODELS,read,freeze
from .environment import GOALS,terrain_pool
from .experiments import trial,weights,cross
from .system import pair,run
from .training import train

def candidates():
    return ["A-True-Error","A-True-Base","A-True-Compact"]
def representative():
    ready=[n for n in candidates() if (weights(n).parent/"run.json").exists()]
    if not ready:raise FileNotFoundError("No validated True velocity checkpoint")
    return max(ready,key=lambda n:max(v["score"] for v in read(weights(n).parent/"run.json")["validation"]))
def scenes():
    pool=terrain_pool()
    return [next(c for c in pool if c.kind==f"T{i}") for i in range(1,7)]
def save(stage,rows):
    data=pd.DataFrame(rows)
    atomic_csv(data,OUT/stage/"episodes.csv")
    return data
def execute(stage,args):
    torch.set_num_threads(1)
    if stage=="freeze":
        from .audit import resources
        freeze();return resources()
    if stage=="velocity-diagnostic":
        cross()
        return save("feasibility",[trial("Reference",g=g,v=0.,ticks=800,rep=i) for g,i in product((-.6,-.4,.4,.6),range(2))])
    if stage in ("velocity-train","landing-train","terrain-train"):
        names={"velocity-train":["A-Ideal",*candidates()],"landing-train":["SL-True","SL-Ideal"],"terrain-train":["MT"]}[stage]
        for n in ([args.policy] if args.policy else names):
            domain=args.actuator or ("ideal" if "Ideal" in n else "true")
            train(n,domain,args.seed,args.timesteps or (524288 if n=="A-True-Error" else 262144),args.num_envs,args.checkpoint)
        if stage=="terrain-train":
            return save("terrain_training",[trial("MT",case=c,g=.2,v=.2,ticks=1700,save=f"MT_{c.kind}") for c in scenes()])
        if stage=="velocity-train":
            winner=representative()
            out=[]
            for g,i in product(GOALS,range(3)):
                for n in candidates()+["A-Ideal"]:
                    out.append(trial(n,"ideal" if n=="A-Ideal" else "true",v=0.,g=float(g),ticks=1000,rep=i,save=f"speed_{g:+.1f}" if i==0 and n==winner else None))
            for g in (-.6,.6):
                out.append(trial(winner,v=-g,g=-g,second=g,change=200,ticks=1000,save=f"switch_{g:+.1f}"))
            return save("velocity",out)
    if stage=="skill-handover":
        return save("skill_handover",[pair(a,b,i) for (a,b),i in product(permutations(("Z-Star","V-Plus","V-Minus"),2),range(3))])
    if stage=="domain-randomization":
        for n in ("DR-Zero","DR-Fixed","DR-Goal"):
            train(n,"true",args.seed,args.timesteps or (131072 if n=="DR-Zero" else 262144))
        tests=[("Z-Star",0.),("V-Plus",.2),("V-Minus",-.2),(representative(),.4),("DR-Zero",0.),("DR-Fixed",.2),("DR-Goal",.4)]
        return save("domain_randomization",[trial(n,v=g,g=g,force=force,ticks=650,save="push" if n=="DR-Fixed" and force==10 else None) for (n,g),force in product(tests,(-20,-10,0,10,20))])
    if stage=="terrain-zero-shot":
        return save("terrain_zero_shot",[trial(n,case=c,v=g,g=g,ticks=1650,save=f"terrain_{c.kind}" if n=="V-Plus" else None) for c,(n,g) in product(scenes(),(("V-Plus",.2),("V-Minus",-.2),("Z-Star",0.),("GC1",.2)))])
    if stage=="landing-diagnostic":
        names=["SL-B0","SL-B1","SL-B2"]+(["SL-True"] if weights("SL-True").exists() else [])
        return save("soft_landing",[trial(n,v=v,g=0.,ticks=360,rep=i,save=f"land_{n}_{v:+.1f}" if i==0 else None)
                for n,v,i in product(names,(-.6,-.2,0.,.2,.6),range(3))])
    if stage in ("full-system","spatial"):
        layout="3d" if stage=="spatial" else "planar"
        results=[]
        for mode,c,i in product(("D","C","T"),[None,*scenes()[:1]],range(3)):
            if mode=="T" and c is None:continue
            label=f"system_{layout}_{mode}_{c.kind if c else 'flat'}"
            results.append(run(mode if mode!="T" else "C",layout,c,i,label if i==0 else None,
                 speed_policy="MT" if mode=="T" else representative())|dict(configuration=mode))
        return save(stage.replace("-","_"),results)
    if stage=="transfer":
        rows=[]
        for n in (representative(),"SL-True"):
            for d in ("V1","V2","true","ideal"):
                train(n,d,args.seed,args.timesteps or 262144,args.num_envs)
                for test,g in product(("V1","V2","true","ideal"),(-.2,.2)):
                    # Compare the same additional PPO budget on every training backend.
                    ck=weights(n,d).parent/"262144.zip"
                    rows.append(trial(n,test,training_domain=d,v=g,g=0. if n.startswith("SL") else -g,ticks=360 if n.startswith("SL") else 650,
                        checkpoint=ck,save=f"transfer_{d}" if test=="true" and g>.0 and not n.startswith("SL") else None))
        return save("transfer",rows)
    if stage=="formal-validation":
        return formal(args)
    if stage=="extension":
        from .extension import additional
        from .supplement import dynamics,terrain_missions,landing_handover,main_extension
        additional();dynamics();terrain_missions();landing_handover();return main_extension()
    if stage=="program":
        from .program import run as program
        program()
        from .measurements import measure
        return measure()
    if stage=="ablation":
        from .supplement import ablation
        for name in ("VE1","VE2","VE3","VE4","SL-NoImpact","SL-Impact","SL-DR"):
            train(name,budget=262144,checkpoint=weights("SL-True") if name=="SL-DR" else None)
        return ablation()
    if stage=="terrain-comparison":
        from .supplement import matched_terrain
        train("MT-DR",budget=262144,checkpoint=weights("MT"))
        return matched_terrain()
    if stage in ("render","report","test"):
        from .delivery import deliver
        return deliver(stage,args)
    raise ValueError(stage)
def formal(args):
    names=(representative(),"DR-Fixed","MT","SL-True")
    rows=[]
    for name,seed in product(names,(42,73,2026)):
        train(name,"true",seed,args.timesteps or 262144,args.num_envs)
        for v,g in ((-.2,.2),(.2,-.2),(0.,0.)):
            rows.append(trial(name,seed=seed,v=v,g=0 if name.startswith("SL") else g,ticks=650))
    save("formal_validation",rows)
    # Lock all checkpoints before the first held-out simulation.
    compare=("V-Plus","DR-Fixed","MT")
    registry={n:dict(path=str(weights(n)),sha=digest(weights(n))) for n in compare}
    lock=OUT/"ablation/heldout_registration.json"
    if lock.exists() and read(lock)!=registry:raise RuntimeError("Registered comparison checkpoint changed")
    write_json(lock,registry)
    from .supplement import complete_holdout
    return complete_holdout("heldout",compare)
