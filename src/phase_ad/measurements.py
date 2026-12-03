"""Contact-point and maneuver measurements from development trials."""
import numpy as np
import pandas as pd
from ..phase12_5ar.common import evaluator,atomic_csv
from ..phase12_5ar.terrain import contact_metrics
from .environment import Motion
from .experiments import action,weights
from .stages import scenes
from .common import OUT
def measure():
    actor=evaluator(weights("V-Plus"));rows=[]
    for c in scenes():
        env=Motion("A-True-Error")
        env.reset(seed=19181,options=dict(speed=.2,goal=.2,second=.2,terrain=c,ticks=1650))
        for k in range(1650):
            _,_,done,cut,info=env.step([action("V-Plus",actor,env)])
            if k%5==0 or done or cut:
                contact=contact_metrics(env.p.robot)
                rows.append(dict(kind=c.kind,t=env.tick*.02,x=info["x"],speed=info["speed"],pitch=info["pitch"],
                    front=info["front"],rear=info["rear"],**{k:v for k,v in contact.items() if k.startswith("slip_m_s_") or k in ("strict_new","body_contact_present","rear_local_clearance")}))
            if done or cut:break
    atomic_csv(pd.DataFrame(rows),OUT/"terrain_training"/"contact_point_traces.csv")
    rows=[]
    for name in ("single_actor","mission_T5","system_planar_D_flat","push","switch_-0.6","switch_+0.6"):
        frame=pd.read_csv(OUT/"replays"/name/"trace.csv.gz")
        groups=(frame.target_velocity.diff().abs().fillna(1)>1e-6).cumsum()
        for num,seg in frame.groupby(groups):
            g=seg.target_velocity.iloc[0];v=seg.actual_velocity.to_numpy();t=seg.time.to_numpy();x=seg.base_position_x.to_numpy()
            hit=np.nonzero(np.convolve((abs(v-g)<=.06).astype(int),np.ones(50,dtype=int),"valid")==50)[0] if len(v)>=50 else []
            rev=np.nonzero(v*np.sign(v[0])<=0)[0] if abs(v[0])>.04 else []
            rows.append(dict(log=name,segment=num,goal=g,duration=t[-1]-t[0],initial=v[0],final=v[-1],bias=np.mean(v[-150:]-g),
                  rmse=np.sqrt(np.mean((v[-150:]-g)**2)),settle_s=t[hit[0]]-t[0] if len(hit) else None,
                  brake_distance_m=abs(x[hit[0]]-x[0]) if len(hit) and g==0 else None,
                  first_crossing_s=t[rev[0]]-t[0] if len(rev) else None))
    atomic_csv(pd.DataFrame(rows),OUT/"velocity"/"maneuver_metrics.csv")
