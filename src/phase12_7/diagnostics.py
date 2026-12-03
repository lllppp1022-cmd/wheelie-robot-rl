"""Measure rolling contact, finite-horizon reachability, and paired historical regression."""
from itertools import product
import pandas as pd
import numpy as np
from ..phase12_5a_terrain.geometry import Terrain,catalog,build,scene_path
from ..phase12_5ar.terrain import contact_metrics
from ..phase12_5ar.common import evaluator,atomic_csv
from ..phase12_5ar.reference import RollingFeedback
from ..phase_ad.environment import Motion
from ..phase_ad.experiments import action
from .evaluation import artifacts,trial
from .baseline import OUT
from .refinement import checkpoint
from unittest.mock import patch
from ..phase_ad import environment

def run(seed):
    cases=[Terrain("T1",seed=12777,angle=a) for a in (-10,-8,-5,-3,3,5,8,10)]
    cases += [Terrain("T2",seed=12777,height=h,length=w) for h,w in product((.005,.01,.02,.03),(.6,1.0))]
    cases += [Terrain("T3",seed=12777,height=h,length=w) for h,w in product((.01,.02,.03,.05),(.28,.48))]
    def path(c,l):
        p=scene_path(c,l,OUT/"scenes")
        return p if p.exists() else build(c,l,OUT/"scenes")
    rows=[];samples=[]
    with artifacts(seed),patch.object(environment,"terrain_path",path):
        for c in cases:
            n={"T1":"T-Ramp","T2":"T-Wave","T3":"T-Bump"}[c.kind]
            for ref in (True,False):
                env=Motion("A-Main-Error")
                g=.4 if ref else .2
                env.reset(seed=13579,options=dict(speed=.2,goal=g,second=g,ticks=2400,terrain=c))
                policy=RollingFeedback(env.p) if ref else evaluator(checkpoint(n,seed,"true"))
                supported=True;entered=False
                rows_contact=[]
                for k in range(2400):
                    u=policy(env.goal) if ref else action(n,policy,env)
                    _,_,done,cut,i=env.step([u])
                    entered |= i["x"]>=c.start
                    supported &= i["strict"]
                    if k%10==0:
                        m=contact_metrics(env.p.robot)
                        rows_contact.append(dict(key=c.key,name="reference" if ref else n,time=env.tick*.02,x=i["x"],speed=i["speed"],est=env.est.values[1],strict=i["strict"],
                             torque=max(abs(env.p.robot.data.ctrl)),**{key:m[key] for key in ("contact_depth_m","body_contact_present","slip_m_s_fl","slip_m_s_fr","rear_local_clearance")}))
                    if done or cut or i["x"]>=c.finish+.25:break
                crossed=i["x"]>=c.finish+.25
                rows.append(dict(key=c.key,kind=c.kind,angle=c.angle,height=c.height,length=c.length,policy="reference" if ref else n,goal=g,
                    entered=entered,crossed=crossed,strict=supported,strict_crossed=crossed and supported,distance=i["x"],time=env.tick*.02,
                    outcome="completed" if crossed and supported else "support_loss" if crossed else "horizon" if cut else "terminated"))
                samples.extend(rows_contact)
                env.close()
    atomic_csv(pd.DataFrame(samples),OUT/"terrain_diagnostics/contact_samples.csv")
    atomic_csv(pd.DataFrame(rows),OUT/"terrain_diagnostics/episodes.csv")

def history(seed):
    rows=[]
    with artifacts(seed):
        for c in catalog(split="heldout"):
            for l in ("planar","3d"):
                if c.kind=="T5" and l=="planar":continue
                for n in ("A-Main-Error","T-Mixed","T-Mixed-DR"):
                    rows.append(trial(n,seed,case=c,layout=l,v=.2,g=.2,ticks=1500))
    atomic_csv(pd.DataFrame(rows),OUT/"historical_terrain/episodes.csv")
