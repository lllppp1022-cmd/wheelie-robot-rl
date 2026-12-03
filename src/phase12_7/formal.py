"""Independent PPO continuation seeds with paired evaluation initial states."""
from itertools import product
import pandas as pd
from ..phase12_5ar.common import atomic_csv,digest,write_json
from ..phase12_5a_terrain.geometry import catalog
from .baseline import OUT
from .refinement import train,checkpoint
from .evaluation import artifacts,trial
from . import system

def validate():
    cases=[next(c for c in catalog() if c.kind==k and (c.angle==3 if k=="T1" else c.height==.01)) for k in ("T1","T2","T3")]
    candidates=["A2","T-Mixed","SL-Impulse","SP-Terrain"]
    rules=dict(parent_seed=1271,seeds=[42,73,2026],steps_per_seed=16384,
               parents={n:digest(checkpoint(n,1271,"true")) for n in candidates},
               conditions=dict(velocity_targets=[-.6,-.4,-.2,0.,.2,.4,.6],velocity_trials=20,landing_trials=10,terrain_trials=10))
    lock=OUT/"formal_validation"/"registration.json"
    from .baseline import read
    if lock.exists() and read(lock)!=rules:raise ValueError("Formal registration mismatch")
    write_json(lock,rules)
    for seed in rules["seeds"]:
        with artifacts(seed):
            for n in candidates:
                folder=OUT/"formal_validation"/str(seed)
                file=folder/(n+".csv")
                if file.exists():continue
                train(n,16384,seed,parent=checkpoint(n,1271,"true"),resume=True)
                rows=[]
                if n=="A2":
                    for g,i in product(rules["conditions"]["velocity_targets"],range(20)):
                        rows.append(trial(n,seed,v=0.,g=g,rep=i,ticks=750))
                elif n.startswith("SL"):
                    for v,i in product((-.6,-.2,0.,.2,.6),range(10)):
                        rows.append(trial(n,seed,v=v,g=0,rep=i,ticks=360))
                else:
                    for case,i in product(cases,range(10)):
                        rows.append(trial(n,seed,case=case,layout="3d" if n.startswith("SP") else "planar",v=.2,g=.2,rep=i,ticks=1500))
                atomic_csv(pd.DataFrame(rows),file)
    files=sorted((OUT/"formal_validation").glob("*/*.csv"))
    atomic_csv(pd.concat([pd.read_csv(f) for f in files],ignore_index=True),OUT/"formal_validation/episodes.csv")
