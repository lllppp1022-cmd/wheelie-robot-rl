"""Regenerate matched examples at distinct terrain dimensions for film and interpretation."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from ..phase12_5a_terrain.geometry import Terrain,scene_path,build,catalog
from ..phase_ad import environment,media
from .baseline import OUT,read,write_json
from .evaluation import MEDIA,artifacts,trial

def render_examples(seed=1271):
    cases=[(6,"Ramp","T-Ramp",[Terrain("T1",seed=12777,angle=a) for a in (3,5,8)]),
           (7,"Wave","T-Wave",[Terrain("T2",seed=12777,height=h,length=w) for h,w in ((.005,.6),(.01,1.),(.02,.6))]),
           (8,"Bump","T-Bump",[Terrain("T3",seed=12777,height=h,length=.48) for h in (.01,.02,.03)])]
    entries={v["number"]:v for v in read(MEDIA/"manifest.json")}
    with artifacts(seed):
        original=environment.terrain_path
        def path(c,l):
            if c.seed!=12777:return original(c,l)
            p=scene_path(c,l,OUT/"scenes")
            return p if p.exists() else build(c,l,OUT/"scenes")
        with patch.object(environment,"terrain_path",path):
            for num,title,n,geoms in cases:
                ids=[]
                for c in geoms:
                    label=f"{title}_{c.angle:g}deg" if num==6 else f"{title}_{1000*c.height:g}mm_{c.length:g}m"
                    ids.append(label)
                    trial(n,seed,case=c,v=.2,g=.2,ticks=1500,save=label)
                entries[num]=media.movie(num,ids,title+" geometry comparison",None)
            c=next(c for c in catalog() if c.kind=="T5" and c.difficulty=="basic")
            trial("SP-Terrain",seed,case=c,layout="3d",v=.2,g=.2,ticks=1500,save="rough_spatial")
            entries[10]=media.movie(10,["rough_spatial"],"Spatial random rough surface",None)
    write_json(MEDIA/"manifest.json",[entries[k] for k in sorted(entries)])
