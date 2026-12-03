"""Separate development extensions, perturbation trials, and three-seed system tests."""
from itertools import product
import numpy as np
import pandas as pd
from ..phase_ad import program,experiments
from ..phase_ad.environment import Motion
from ..phase12_5ar.common import evaluator,atomic_csv,write_json
from ..phase12_5a_terrain.geometry import catalog
from .baseline import OUT
from .refinement import checkpoint
from .evaluation import artifacts
from .course import Course
from .mission import run

def missions():
    rows=[]
    for seed,i in product((42,73,2026),range(20)):
        rows.append(run(Course(),i,True,seed,landing_seed=1271,save=f"formal_mission_{seed}" if i==0 else None))
        atomic_csv(pd.DataFrame(rows),OUT/"system_seeds/episodes.csv")

def extra(seed=1271):
    with artifacts(seed):
        paths=["T-Contact","SL-Extended","A-Extended"]
        rows=[]
        for name in paths:
            path=checkpoint(name,seed,"true")
            if not (path.parent/"run.json").exists():raise ValueError(f"{name} training incomplete")
            if name=="A-Extended":
                from unittest.mock import patch
                with patch.object(program,"weights",lambda n:path):
                    nine=[r for i in range(3) for r in program.evaluate_program(name,i,"nine_extended" if i==0 else None)]
                d=pd.DataFrame(nine)
                d["phase7_pass"]=d.passed & ((d.target!=0)|(d.rmse<=.05))
                atomic_csv(d,OUT/"extensions/nine_segments.csv")
                for v,g,i in product((-.6,0.,.6),(-.6,-.4,-.2,-.1,-.05,0.,.05,.1,.2,.4,.6),range(3)):
                    rows.append(experiments.trial(name,checkpoint=path,v=v,g=g,rep=i,ticks=800))
            elif name.startswith("SL"):
                for v,i in product((-.6,-.2,0.,.2,.6),range(3)):
                    rows.append(experiments.trial(name,checkpoint=path,v=v,g=0.,rep=i,ticks=360,save="landing_extended" if i==0 and v==0 else None))
            else:
                for c,i in product([c for c in catalog() if c.kind in ("T1","T2","T3") and c.difficulty=="basic"],range(3)):
                    rows.append(experiments.trial(name,checkpoint=path,case=c,v=.2,g=.2,rep=i,ticks=1350))
        atomic_csv(pd.DataFrame(rows),OUT/"extensions/episodes.csv")

def perturb():
    rows=[]
    for flag,i in product((False,True),range(3)):
        rows.append(run(Course(),i,True,save=f"push_{flag}" if i==0 else None,push=flag))
    atomic_csv(pd.DataFrame(rows),OUT/"perturb/episodes.csv")

def commands(seed=1271):
    cases=[(.6,-.6),(-.6,.6),(.4,-.2),(-.4,.2)]
    rows=[]
    for (a,b),ramp,rep in product(cases,(False,True),range(3)):
        env=Motion("A2")
        obs,_=env.reset(seed=19181+rep,options=dict(speed=a,goal=a,second=a,ticks=1000,change=99999))
        model=evaluator(checkpoint("A2",seed,"true"))
        for k in range(1000):
            factor=np.clip((k-200)/(150 if ramp else 1),0,1)
            env.goal=env.g2=a+(b-a)*factor
            u=model.predict(env.observe(),deterministic=True)[0]
            obs,_,end,cut,info=env.step(u)
            rows.append(dict(initial=a,target=b,ramp=ramp,rep=rep,time=(k+1)*.02,setpoint=env.goal,speed=info["speed"],x=info["x"],strict=info["strict"],action=u[0]))
            if end or cut:break
        env.close()
    atomic_csv(pd.DataFrame(rows),OUT/"velocity/ramps_steps.csv")
