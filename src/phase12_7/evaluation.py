"""Paired nominal rollouts and sealed terrain deployments."""
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ..phase12_5a_terrain.geometry import catalog,build,scene_path
from ..phase12_5ar.common import atomic_csv,write_json,digest
from ..phase_ad import environment,experiments,program,media
from .course import Course
from ..phase_ad.common import ROOT
from .baseline import OUT,MEDIA,read,reserved
from .refinement import checkpoint
from . import system

TRAINED="A1 A2 T-Ramp T-Wave T-Bump T-Mixed T-Mixed-DR SL-Decel SL-Impulse SP-Velocity SP-Terrain SP-Landing".split()

def artifacts(seed=1271):
    original=environment.terrain_path
    def path(case,layout):
        if getattr(case,"split",None)=="heldout" and case.seed>=127030:
            p=scene_path(case,layout,OUT/"scenes")
            return p if p.exists() else build(case,layout,OUT/"scenes")
        return original(case,layout)
    def weights(name):
        return checkpoint(name,seed,"true") if name in TRAINED else experiments.weights(name)
    ctx=ExitStack()
    for module in (experiments,program,media):ctx.enter_context(patch.object(module,"OUT",OUT))
    ctx.enter_context(patch.object(media,"MEDIA",MEDIA))
    ctx.enter_context(patch.object(program,"weights",weights))
    ctx.enter_context(patch.object(environment,"terrain_path",path))
    return ctx

def save(name,rows):
    atomic_csv(pd.DataFrame(rows),OUT/name/"episodes.csv")

def trial(name,seed=1271,**kwargs):
    alias="SL-True" if name=="SP-Landing" else name
    result=experiments.trial(alias,seed=seed,checkpoint=checkpoint(name,seed,"true") if name in TRAINED else experiments.weights(name) if name not in ("SL-B0","Reference") else None,**kwargs)
    result["policy"]=name
    if alias!=name and kwargs.get("save"):
        folder=OUT/"replays"/kwargs["save"]
        trace=pd.read_csv(folder/"trace.csv.gz");trace["skill"]=name;trace.to_csv(folder/"trace.csv.gz",index=False)
        write_json(folder/"meta.json",read(folder/"meta.json")|{"policy":name})
    return result

def velocity(seed):
    rows=[];segments=[]
    for name in ("A-Main-Error","A1","A2"):
        for rep in range(3):
            segments.extend(program.evaluate_program(name,rep,f"nine_{name}" if rep==0 else None))
            for v,g in [(0.,g) for g in (-.6,-.4,-.2,0.,.2,.4,.6)]+[(v,g) for v,g in ((.6,-.6),(-.6,.6),(.6,0.),(-.6,0.))]:
                rows.append(trial(name,seed,v=v,g=g,rep=rep,ticks=650,save=f"speed_{v}_{g}" if name=="A2" and rep==0 else None))
    d=pd.DataFrame(segments)
    d["phase7_pass"]=d.passed & ((d.target!=0)|(d.rmse<=.05))
    atomic_csv(d,OUT/"velocity"/"nine_segments.csv")
    save("velocity",rows)

def terrains(seed,heldout=False):
    rows=[]
    cases=reserved() if heldout else [c for c in catalog() if (c.kind=="T1" and c.angle in (3,5,8,-3,-5)) or (c.kind in ("T2","T3") and c.height<=.03)]
    selector={"T1":"T-Ramp","T2":"T-Wave","T3":"T-Bump"}
    if heldout:
        reg={n:digest(checkpoint(n,seed,"true")) for n in TRAINED if n.startswith("T-")}
        f=OUT/"formal_validation"/"terrain_policy_lock.json"
        if f.exists() and read(f)!=reg:raise ValueError("Frozen heldout registration differs")
        write_json(f,reg)
    for c in cases:
        for layout in (("planar","3d") if heldout else ("planar",)):
            for n in ("A-Main-Error",selector[c.kind],"T-Mixed","T-Mixed-DR"):
                replay=f"{c.kind}_{n}" if not heldout and not any(r["terrain"]==c.kind and r["policy"]==n for r in rows) else None
                rows.append(trial(n,seed,case=c,layout=layout,g=.2,v=.2,ticks=1500,save=replay))
    save("new_terrain" if heldout else "terrain",rows)

def landing(seed):
    rows=[]
    for n,v,i in product(("SL-B0","SL-True","SL-Decel","SL-Impulse","SP-Landing"),(-.6,-.2,0.,.2,.6),range(3)):
        rows.append(trial(n,seed,v=v,g=0.,rep=i,ticks=360,layout="3d" if n=="SP-Landing" else "planar",save=f"land_{n}_{v}" if i==0 else None))
    save("landing",rows)

def systems(seed,stage):
    rows=[]
    ramp=next(c for c in catalog() if c.kind=="T1" and c.angle==3)
    cases={"full-flat":[None],"full-terrain":[ramp,Course()],"full-spatial":[None,ramp]}[stage]
    for mode,case,i in product(("D0","SP7") if stage=="full-spatial" else ("D0","D7","C7"),cases,range(3)):
        label=case.kind if case else "flat"
        rows.append(system.run(mode,"3d" if stage=="full-spatial" else "planar",case,i,f"{stage}_{mode}_{label}" if i==0 else None,training_seed=seed))
    save(stage,rows)

def transfer(seed):
    rows=[]
    for name,domain,v in product(("A2","T-Mixed","SL-Impulse"),("V1","V2","true","ideal"),(-.2,0.,.2)):
        rows.append(trial(name,seed,domain=domain,training_domain="true",v=v,g=0. if name.startswith("SL") else .2,ticks=360 if name.startswith("SL") else 800))
    save("transfer",rows)

def render():
    specs=[(1,["nine_A-Main-Error","nine_A2"],"Before and after PPO",18),(3,["nine_A2"],"Nine commands, one actor",None),(4,["speed_0.6_-0.6","speed_-0.6_0.6"],"Direct reversal",None),(5,["speed_0.6_0.0","speed_-0.6_0.0"],"Brake to zero",None),(6,["T1_T-Ramp"],"Development ramp trial",None),(7,["T2_T-Wave"],"Wave trial",None),(8,["T3_T-Bump"],"Rounded obstacle trial",None),(9,["T1_A-Main-Error","T1_T-Ramp"],"Same ramp, frozen and trained",None),(13,["land_SL-True_0.0","land_SL-Impulse_0.0"],"Paired landing from rest",None),(15,["land_SL-Impulse_-0.2","land_SL-Impulse_0.2"],"Landing with initial velocity",None),(16,["land_SL-B0_0.0","land_SL-True_0.0","land_SL-Impulse_0.0"],"Passive and PPO landing",None),(18,["full-flat_D7_flat"],"Continuous flat mission",None),(19,["exit_3d_T1"],"Spatial 3 deg ramp, brake and land",None),(20,["exit_3d_compound"],"Continuous uphill, wave, bump, descent, brake and land",None),(21,["exit_3d_compound","exit_planar_compound"],"Spatial and planar course comparison",None),(22,["push_True","push_False"],"Paired 10 N disturbance",None),(23,["transfer_V1","transfer_V2","transfer_true"],"Equal-budget training deployed on True",None),(24,["full-terrain_D7_compound"],"Timed handover: terrain boundary failure",None)]
    specs.extend([(2,["speed_0.0_-0.6","speed_0.0_0.0","speed_0.0_0.6"],"Fixed commands, representative subset",None),(11,["reserved_wave"],"Sealed wave layout",None)])
    entries=[]
    for i,ids,title,limit in specs:
        result=media.movie(i,ids,title,limit)
        if result:entries.append(result)
        write_json(MEDIA/"manifest.json",entries)

def evaluate(stage,seed):
    with artifacts(seed):
        if stage=="velocity-evaluation":return velocity(seed)
        if stage in ("terrain-evaluation","terrain-generalization"):return terrains(seed,stage=="terrain-generalization")
        if stage=="landing-diagnostic":return landing(seed)
        if stage.startswith("full-"):return systems(seed,stage)
        if stage=="transfer":return transfer(seed)
        if stage=="render":return render()
        raise ValueError(stage)
