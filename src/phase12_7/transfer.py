"""Equal-budget native spatial continuations from an identical True parent."""
from itertools import product
import pandas as pd
from ..phase12_5ar.common import atomic_csv,digest
from ..phase12_5a_terrain.geometry import catalog
from ..phase_ad.experiments import trial
from .baseline import OUT
from .refinement import train,checkpoint
from .evaluation import artifacts

def matched():
    seed=12773
    parent=checkpoint("SP-Terrain",1271,"true")
    ramp=next(c for c in catalog() if c.kind=="T1" and c.angle==3)
    rows=[]
    for domain in ("V1","V2","true"):
        train("SP-Terrain",16384,seed,domain,parent=parent,resume=True)
        path=checkpoint("SP-Terrain",seed,domain)
        with artifacts(seed):
            for test,rep in product(("V1","V2","true"),range(3)):
                rows.append(trial("SP-Terrain",test,training_domain=domain,seed=seed,checkpoint=path,v=.2,g=.2,rep=rep,ticks=1200,case=ramp,layout="3d",save=f"transfer_{domain}" if test=="true" and rep==0 else None)|dict(parent_sha256=digest(parent),steps=16384))
    atomic_csv(pd.DataFrame(rows),OUT/"matched_transfer/episodes.csv")
