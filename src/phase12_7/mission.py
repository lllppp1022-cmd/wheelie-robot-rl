"""Terminate forward travel after a causal course-exit event, then brake and land."""
from collections import deque
import gzip
import pickle
import numpy as np
import pandas as pd
from ..phase12_4.environment import SwingEnv
from ..phase12_4.plant import Start
from ..phase12_4_4.plant import swing_prefix,body_speed
from ..phase12_5ar.common import DOMAINS,PREVIOUS,actor_path,backend,evaluator,get_guard,mode_for,write_json,atomic_csv
from ..phase12_5a_terrain.evaluation import TerrainBalance
from ..phase12_5a_terrain.geometry import catalog
from ..phase_ad.environment import Motion
from ..phase_ad.experiments import action,weights
from .baseline import OUT
from .refinement import checkpoint
from .course import Course
from .system import terrain_path

def run(case,rep,spatial=False,seed=1271,save=None,domain="true",push=False,landing_seed=None):
    layout="3d" if spatial else "planar"
    names=["P2","Z-Star","SP-Terrain" if spatial else "T-Mixed","SP-Landing" if spatial else "SL-Impulse"]
    paths=[actor_path("P2",2026),weights("Z-Star"),checkpoint(names[2],seed,"true"),checkpoint(names[3],landing_seed or seed,"true")]
    actors=[evaluator(p) for p in paths]
    rows=[];poses=[];support=[];errors=[]
    def record(p,skill,est,g=0.,stage="SWING_UP",info=None):
        r=p.robot
        rows.append(dict(r.sample(),actual_velocity=body_speed(p),estimated_velocity=est.values[1],target_velocity=g,skill=skill,status=stage,
                         u=r.command[0],strict=(info or {}).get("strict",False),impact=env.peak if info else 0.,impulse=env.impulse if info else 0.,rebound=env.rebound if info else 0.))
        poses.append(r.data.qpos.copy())
    with backend(DOMAINS[domain]):
        swing=SwingEnv(mode_for(domain),layout,stage=3,permit_switch=False)
        swing.plant=TerrainBalance(case,terrain_path(case,layout),mode_for(domain),layout)
        initial=Start(speed=float(np.random.default_rng(24221+rep).uniform(-.035,.035)))
        p,h,est,_,flag=swing_prefix(domain,initial,2026,actors[0],get_guard(PREVIOUS),env=swing,record=record)
        crossed=stopped=landed=False
        brake_at=None;stationary=0;speed_window=deque(maxlen=50)
        if flag=="handover":
            env=Motion("A-Main-Error",domain,layout=layout)
            env.p,env.history,env.est=p,h,est
            env.goal=env.g2=0.;env.change=99999;env.horizon=4000;env.begin()
            if push:
                from dataclasses import replace
                p.case=replace(p.case,forces=((12.,.14,10.,0.),))
            last_stage=None
            for k in range(4000):
                if k<400:idx,g,stage=1,0.,"CAPTURE"
                elif not crossed:idx,g,stage=2,.2,"TERRAIN_TRAVERSAL"
                elif not stopped:idx,g,stage=1,0.,"BRAKING"
                else:idx,g,stage=3,0.,"SOFT_LANDING"
                if save and last_stage!=stage:
                    dest=OUT/"snapshots"/save/(stage+".pkl.gz")
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    with gzip.open(dest,"wb") as f:
                        pickle.dump(dict(time=p.robot.data.time,plant=p.robot.get_state(),history=list(h),estimator=est,stage=stage),f)
                last_stage=stage
                env.goal=env.g2=g
                env.landing=idx==3
                u=action(names[idx],actors[idx],env)
                _,_,done,cut,info=env.step([u])
                record(p,names[idx],est,g,stage,info)
                if idx==2:
                    support.append(info["strict"])
                    errors.append(info["speed"]-g)
                    if info["x"]>=case.finish+.30:
                        crossed=True
                        brake_at=p.robot.data.time
                if stage=="BRAKING":
                    speed_window.append(info["speed"])
                    stationary=stationary+1 if abs(info["speed"])<.05 and info["strict"] else 0
                    stopped=stationary>=75
                if done or cut:
                    landed=bool(idx==3 and env.stable>=100 and env.contact_at is not None and env.rebound<.025 and not info["collision"])
                    flag="four_wheel_stop" if landed else stage+"_failed"
                    break
            env.close()
        result=dict(policy="SP7-exit" if spatial else "D7-exit",layout=layout,seed=seed,rep=rep,scenario=case.key,domain=domain,push=push,crossed=crossed,
                    strict_traverse=bool(support and all(support)),stopped=stopped,landing=landed,passed=bool(crossed and support and all(support) and stopped and landed),
                    speed_rmse=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,reason=flag,
                    duration=rows[-1]["time"],brake_at=brake_at,impact=rows[-1]["impact"],impulse=rows[-1]["impulse"],resets=0)
        if save:
            dest=OUT/"replays"/save;dest.mkdir(parents=True,exist_ok=True)
            pd.DataFrame(rows).to_csv(dest/"trace.csv.gz",index=False)
            np.savez_compressed(dest/"poses.npz",qpos=poses)
            write_json(dest/"meta.json",dict(result,model=str(terrain_path(case,layout)),checkpoints={n:str(p) for n,p in zip(names,paths)}))
        return result

def evaluate():
    ramp=next(c for c in catalog() if c.kind=="T1" and c.angle==3)
    rows=[]
    for layout in ("planar","3d"):
        for case in (ramp,Course()):
            for i in range(20):
                result=run(case,i,layout=="3d",save=f"exit_{layout}_{case.kind}" if i==0 else None)
                rows.append(result)
                atomic_csv(pd.DataFrame(rows),OUT/"exit_missions/episodes.csv")
