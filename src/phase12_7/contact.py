"""Substep landing telemetry for paired time-step convergence tests."""
from itertools import product
import numpy as np
import pandas as pd

from ..phase12_5ar.common import evaluator,atomic_csv
from ..phase_ad.environment import Motion
from ..phase_ad.experiments import weights
from .refinement import checkpoint
from .baseline import OUT

def impact(frame,dt):
    rear=frame.rear.to_numpy()
    indices=np.flatnonzero(rear>=2.)
    if not len(indices):return dict(contact=False,peak=np.nan,impulse=np.nan,approach=np.nan,rebound=np.nan)
    i=indices[0]
    window=rear[i:i+round(.12/dt)]
    return dict(contact=True,first=float(frame.t.iloc[i]),peak=float(max(window)),impulse=float(sum(window)*dt) if len(window)==round(.12/dt) else np.nan,
                approach=max(0.,-float(frame.vz.iloc[max(0,i-1)])),rebound=max(0.,float(frame.gap.iloc[i:].max())))

def convergence(seed):
    rows=[]
    for n,v,dt in product(("SL-B0","SL-True","SL-Decel","SL-Impulse"),(-.2,0.,.2),(.002,.001,.0005)):
        model=None if n=="SL-B0" else evaluator(weights(n) if n=="SL-True" else checkpoint(n,seed,"true"))
        env=Motion("SL-True")
        obs,_=env.reset(seed=19181,options=dict(speed=v,goal=0.,ticks=360))
        r=env.p.robot
        r.model.opt.timestep=r.dt=dt
        r.substeps=round(.02/dt)
        samples=[]
        original=r.contacts
        def contacts(gaps=None):
            values=original(gaps)
            if not samples or r.data.time>samples[-1][0]+dt/3:
                samples.append((r.data.time,float(sum(values[0][2:])),min(r.clearances()[0][2:]),min(r.velocity("wheel_rl")[5],r.velocity("wheel_rr")[5]),r.command[0]))
            return values
        r.contacts=contacts
        for _ in range(360):
            u=model.predict(obs,deterministic=True)[0] if model else [0.]
            obs,_,done,cut,info=env.step(u)
            if done or cut:break
        frame=pd.DataFrame(samples,columns=["t","rear","gap","vz","action"])
        dest=OUT/"contact_diagnostics"/f"{n}_{v}_{dt}.csv.gz"
        dest.parent.mkdir(parents=True,exist_ok=True)
        frame.to_csv(dest,index=False)
        rows.append(dict(policy=n,initial_speed=v,dt=dt,stable=env.stable>=100,**impact(frame,dt)))
        env.close()
    atomic_csv(pd.DataFrame(rows),OUT/"contact_diagnostics/episodes.csv")
