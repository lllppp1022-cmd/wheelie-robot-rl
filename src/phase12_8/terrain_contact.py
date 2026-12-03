"""Measure true contact-point tangential slip on paired 3D terrain states."""
from itertools import product
import numpy as np
import pandas as pd
from ..phase12_5ar.common import backend,DOMAINS,evaluator,atomic_csv
from ..phase12_5ar.terrain import contact_metrics
from .core import OUT,selected
from .control import Spatial
from .terrain import development

def run():
    catalog=development()
    cases=[next(c for c in catalog if c.kind==k and (not hasattr(c,"angle") or c.kind!="T1" or c.angle==5))
           for k in ("T1","T2","T3","T-A1","T-A2","T-A3","T-A4","T-A5","T-A6")]
    rows=[]
    with backend(DOMAINS["true"]):
        for n,c in product(("Single","Diff"),cases):
            policy=evaluator(selected(n))
            env=Spatial(n)
            obs,_=env.reset(seed=128331,options=dict(case=c,speed=.2,goal=.2,ticks=1700))
            for k in range(1700):
                u=policy.predict(obs,deterministic=True)[0]
                obs,_,end,cut,info=env.step(u)
                if k%5==0 or end or cut or info["x"]>=c.finish+.25:
                    r=env.p.robot
                    m=contact_metrics(r)
                    rows.append(dict(policy=n,scenario=c.key,kind=c.kind,time=r.data.time,x=info["x"],
                        pitch=info["pitch"],roll=info["roll"],strict=info["strict"],v=info["speed"],estimated_velocity=env.est.values[1],
                        measured_wheels=list(r.speeds),torque_saturation=np.mean(np.abs(r.data.ctrl)>=5.999),
                        **{k:v for k,v in m.items() if k.startswith(("slip_m_s_","force_")) or k in ("rear_local_clearance","contact_depth_m")}))
                if end or cut or info["x"]>=c.finish+.25:break
            env.close()
    atomic_csv(pd.DataFrame(rows),OUT/"terrain"/"contact_diagnostics.csv")
