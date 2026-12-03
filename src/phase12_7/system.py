"""One live plant through swing-up, driving, braking and rear-axle contact."""
import numpy as np
import pandas as pd
from ..phase12_4.environment import SwingEnv
from ..phase12_4.plant import Start
from ..phase12_4_4.plant import swing_prefix,body_speed
from ..phase12_5ar.common import DOMAINS,PREVIOUS,actor_path,backend,evaluator,get_guard,mode_for,write_json
from ..phase12_5a_terrain.evaluation import TerrainBalance
from .baseline import OUT
from .refinement import checkpoint
from ..phase_ad.environment import Motion,terrain_path as historical_path
from .course import Course,course_model

def terrain_path(case,layout):
    return course_model(layout) if isinstance(case,Course) else historical_path(case,layout)
from ..phase_ad.experiments import weights,action,ROOT_MODEL

def choose(t,mode,speed_policy,terrain_policy=False):
    if t<8:return "Z-Star",0.,"CAPTURE" if t<2 else "BALANCE"
    if t>=90:return {"D0":"SL-True","SP7":"SP-Landing"}.get(mode,"SL-Impulse"),0.,"SOFT_LANDING"
    if t>=81 or 42<=t<51:return "Z-Star",0.,"BRAKING"
    sign=1 if t<42 else -1
    if mode=="D0":return ("V-Plus" if sign>0 else "V-Minus"),sign*.2,"VELOCITY_TRACKING"
    if mode=="D7":return ("T-Mixed" if terrain_policy else "V-Plus") if sign>0 else "V-Minus",sign*.2,"TERRAIN_TRAVERSAL" if terrain_policy and sign>0 else "VELOCITY_TRACKING"
    if terrain_policy and sign>0:return ("SP-Terrain" if mode=="SP7" else "T-Mixed"),.2,"TERRAIN_TRAVERSAL"
    return speed_policy,sign*(.2 if t<18 or 51<=t<61 else .4 if t<29 or 61<=t<71 else .6),"VELOCITY_TRACKING"

def run(mode="D7",layout="planar",case=None,rep=0,save=None,speed_policy="A2",domain="true",training_seed=1271):
    if mode=="SP7":speed_policy="SP-Velocity"
    def weight(n):
        return weights(n,"true") if n in ("Z-Star","V-Plus","V-Minus","SL-True") else checkpoint(n,training_seed,"true")
    seed=2026
    rows=[];poses=[]
    def record(p,skill,est,g=0.,stage="SWING_UP",info=None):
        r=p.robot
        rows.append(dict(r.sample(),actual_velocity=body_speed(p),estimated_velocity=est.values[1],
            target_velocity=g,skill=skill,status=stage,u=r.command[0],impulse=(info or {}).get("impulse",0.),
            impact=(info or {}).get("peak",0.),rebound=(info or {}).get("rebound",0.),strict=(info or {}).get("strict",False)))
        poses.append(r.data.qpos.copy())
    with backend(DOMAINS[domain]):
        swing=SwingEnv(mode_for(domain),layout,stage=3,permit_switch=False)
        if case:swing.plant=TerrainBalance(case,terrain_path(case,layout),mode_for(domain),layout)
        initial=Start(speed=float(np.random.default_rng(24221+rep).uniform(-.035,.035)))
        p,h,est,_,flag=swing_prefix(domain,initial,seed,evaluator(actor_path("P2",seed)),get_guard(PREVIOUS),env=swing,record=record)
        prefix_t=p.robot.data.time
        start_x=float(p.robot.data.xpos[p.robot.base,0])
        actors={}
        switches=[]
        policy="P2"
        success=False; landing_done=False
        if flag=="handover":
            env=Motion(speed_policy if mode=="C" else "A-True-Error",domain,seed,layout)
            env.p,env.history,env.est=p,h,est
            env.goal=env.g2=0.;env.change=100000;env.horizon=5000;env.begin()
            for k in range(5000):
                name,g,stage=choose(k*.02,mode,speed_policy,case is not None)
                if name!=policy:
                    switches.append(dict(time=float(p.robot.data.time),old=policy,new=name))
                    policy=name
                if name not in actors:actors[name]=evaluator(weight(name))
                env.goal=env.g2=g
                env.landing=name in ("SL-True","SL-Impulse","SP-Landing")
                if env.landing:env.size=35
                u=action(name,actors[name],env)
                _,_,done,cut,info=env.step([u])
                record(p,name,est,g,stage,info)
                if done and env.landing and env.stable>=100 and not cut:
                    continue
                if done or cut:
                    landing_done=env.landing and env.stable>=100 and env.rebound<.025 and not info["collision"]
                    flag="four_wheel_stop" if landing_done else stage+"_failed"
                    break
            env.close()
        frame=pd.DataFrame(rows)
        elapsed=frame.time-prefix_t
        checks=[]
        for a,b in ((36,42),(45,51),(75,81),(85,90)):
            seg=frame[(elapsed>=a)&(elapsed<b)]
            checks.append(bool(len(seg)>=round((b-a)*49) and np.sqrt(np.mean((seg.actual_velocity-seg.target_velocity)**2))<=.08))
        crossed=bool(case and np.max(frame.base_position_x*case.direction)>=case.finish)
        drive=frame[(elapsed>=8)&(elapsed<90)]
        drive_support=bool(len(drive) and drive.strict.all())
        success=bool(landing_done and drive_support and all(checks) and (case is None or crossed))
        result=dict(mode=mode,layout=layout,scenario=case.key if case else "flat",domain=domain,rep=rep,reason=flag,
                    swing=bool(switches),landing=landing_done,tracking_segments=checks,drive_support=drive_support,passed=success,crossed=crossed,
                    duration=float(frame.time.iloc[-1]),resets_during_rollout=0,transitions=switches,final_speed=float(frame.actual_velocity.iloc[-1]))
        if save:
            folder=OUT/"replays"/save
            folder.mkdir(parents=True,exist_ok=True)
            frame.to_csv(folder/"trace.csv.gz",index=False)
            np.savez_compressed(folder/"poses.npz",qpos=poses)
            write_json(folder/"meta.json",dict(result,model=str(terrain_path(case,layout) if case else ROOT_MODEL(layout)),
                checkpoints={n:str(weight(n)) for n in actors}|{"P2":str(actor_path("P2",seed))}))
        return result
