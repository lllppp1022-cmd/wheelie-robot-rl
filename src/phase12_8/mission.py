"""Continuous 3D missions driven by observed target-zone and support events."""
from dataclasses import replace
import gzip
import pickle
from itertools import product

import numpy as np
from ..phase12_4.environment import SwingEnv
from ..phase12_4.plant import Start
from ..phase12_4_4.plant import swing_prefix,body_speed
from ..phase12_5ar.common import DOMAINS,PREVIOUS,actor_path,backend,evaluator,get_guard,mode_for
from ..phase12_5a_terrain.evaluation import TerrainBalance
from ..phase_ad.experiments import action,weights
from ..phase12_7.refinement import checkpoint
from .control import Spatial,sides
from .core import OUT,selected
from .evaluate import archive,save_csv
from .terrain import model,Surface

LONG=Surface("longitudinal",.026,.66,12880)
ASYM=Surface("T-A6",.012,.67,12881)
COMPARISON=Surface("course",.012,.67,12882)

def mission(version,case,rep=0,seed=1281,save=None,domain="true",turning=False,push=False,travel_path=None,landing_path=None,turn_angle=30.,target_speed=.2,turn_mode=None,turn_seed=None):
    mode={"SP7":"Single","SP8-Single":"Single","SP8-Diff":"Diff","SP8-Final":"Single"}[version]
    travel=travel_path or (checkpoint("SP-Terrain",1271,"true") if version=="SP7" else selected(mode,seed))
    land_name="SL-Frozen" if version=="SP7" else "SL-P3" if version=="SP8-Single" else "SL-P4"
    land=landing_path or (checkpoint("SP-Landing",1271,"true") if version=="SP7" else selected(land_name,seed))
    if turning:
        from .selection import turn_policy
        navigation=OUT/"systems"/"navigation_selection.json"
        if turn_mode is None and navigation.exists():
            from .core import read
            turn_name=read(navigation)["selected"]
        else:
            turn_name=turn_mode or turn_policy(seed)
        turning_policy=selected(turn_name,turn_seed or seed) if turn_name!="Turn-Mirrored" else selected("Turn",turn_seed or seed).parent/"131072.zip"
        turn_label=turn_name
        if turn_name=="Turn-Mirrored":turn_name="Turn-Symmetric"
    else:
        turn_name=None
        turn_label=None
        turning_policy=None
    rows=[];poses=[];terrain_support=[];drive_errors=[]
    transition=[]
    stage="SWING_UP"
    with backend(DOMAINS[domain]):
        swing=SwingEnv(mode_for(domain),"3d",stage=3,permit_switch=False)
        if case:swing.plant=TerrainBalance(case,model(case,stopping_zone=True),mode_for(domain),"3d")
        start=Start(speed=float(np.random.default_rng(24221+rep).uniform(-.035,.035)))
        def rec(p,n,est,g=0.,state="SWING_UP",data=None):
            r=p.robot
            command=sides(r.command)
            delayed=np.asarray(getattr(r.actuator,"delayed",np.full(4,np.nan)))
            rows.append(dict(r.sample(),skill=n,status=state,actual_velocity=body_speed(p),target_velocity=g,
                             estimated_velocity=est.values[1],u=r.command[0],u_differential=r.command[1],
                             command_left=command[0],command_right=command[1],delayed_left=delayed[0],delayed_right=delayed[1],
                             strict=(data or {}).get("strict",False),impact=(data or {}).get("peak",0.),
                             impulse=(data or {}).get("impulse",0.),rebound=(data or {}).get("rebound",0.)))
            poses.append(r.data.qpos.copy())
        p,h,est,_,flag=swing_prefix(domain,start,2026,evaluator(actor_path("P2",2026)),get_guard(PREVIOUS),env=swing,record=rec if save else None)
        crossed=stopped=landed=collision=False
        turned=not turning; resumed=not turning
        settled=0; ticks=0; distance=0.
        require_reverse=turning and case is None
        reverse_done=not require_reverse
        reverse_wait=0
        reverse_origin=None
        info={}
        if flag=="handover":
            envs={"CAPTURE":Spatial("Single",domain,seed),"TRAVERSE":Spatial(mode,domain,seed),"LANDING":Spatial(land_name,domain,seed)}
            if turning:envs["TURN"]=Spatial(turn_name,domain,seed)
            for e in envs.values():
                e.p,e.history,e.est=p,h,est
                e.goal=e.g2=0.;e.change=999999;e.horizon=4800;e.case=case;e.begin()
            controllers={"CAPTURE":evaluator(weights("Z-Star")),"TRAVERSE":evaluator(travel),"LANDING":evaluator(land)}
            if turning:controllers["TURN"]=evaluator(turning_policy)
            if require_reverse:controllers["REVERSE"]=evaluator(weights("V-Minus"))
            if push:p.case=replace(p.case,forces=((13.,.16,8.,6.),))
            last="";command_history=envs["TRAVERSE"].commands
            previous_xy=p.robot.data.xpos[p.robot.base,:2].copy()
            for k in range(4800):
                ticks=k+1
                xy=p.robot.data.xpos[p.robot.base,:2].copy()
                yaw=envs["TRAVERSE"].yaw()
                if k<400:key="CAPTURE";stage="CAPTURE";goal=0.;head=0.
                elif turning and not turned and (last=="TURN_LEFT" or xy[0]>.98 and body_speed(p)>.14):
                    key="TURN";stage="TURN_LEFT";goal=target_speed;head=np.radians(turn_angle)
                elif turning and turned and not resumed and distance>=1.35:
                    key="TURN";stage="TURN_BACK";goal=target_speed;head=0.
                elif not crossed:
                    key="TRAVERSE";stage="TRAVERSE";goal=target_speed;head=np.radians(turn_angle) if turned and not resumed else 0.
                elif not stopped:
                    key="CAPTURE";stage="BRAKING";goal=0.;head=0.
                elif not reverse_done:
                    key="REVERSE";stage="REVERSE";goal=-.2;head=0.
                else:
                    key="LANDING";stage="SOFT_LANDING";goal=0.;head=0.
                env=envs["CAPTURE"] if key=="REVERSE" else envs[key]
                env.commands=command_history
                env.goal=env.g2=goal
                env.heading=head
                env.yaw_target=np.clip(np.arctan2(np.sin(head-yaw),np.cos(head-yaw))*2,-.30,.30) if key=="TURN" else 0.
                if stage!=last:
                    transition.append(dict(time=p.robot.data.time,stage=stage))
                    if save:
                        target=OUT/"snapshots"/save/(stage+".pkl.gz")
                        target.parent.mkdir(exist_ok=True,parents=True)
                        with gzip.open(target,"wb") as f:pickle.dump(dict(plant=p.robot.get_state(),history=list(h),estimate=est),f)
                last=stage
                name={"CAPTURE":"Z-Star","REVERSE":"V-Minus"}.get(key,env.variant)
                u=np.array([action(name,controllers[key],env)]) if key in ("CAPTURE","REVERSE") else controllers[key].predict(env.observe(),deterministic=True)[0]
                _,_,done,cut,info=env.step(u)
                if save:rec(p,turn_label if key=="TURN" else name,est,goal,stage,info)
                collision |= info["collision"]
                new_xy=p.robot.data.xpos[p.robot.base,:2].copy()
                if key in ("TURN","TRAVERSE"):
                    distance+=float(np.linalg.norm(new_xy-previous_xy))
                    terrain_support.append(info["strict"])
                    drive_errors.append(info["speed"]-goal)
                    if stage=="TURN_LEFT" and abs(info["heading_error"])<np.radians(8):turned=True
                    if stage=="TURN_BACK" and abs(info["heading_error"])<np.radians(8):resumed=True
                    crossed=bool((new_xy[0]>=case.finish+.30 if case else distance>=3.) and turned and resumed)
                if key=="REVERSE":
                    if reverse_origin is None:reverse_origin=new_xy.copy()
                    reverse_wait+=1
                    terrain_support.append(info["strict"])
                    if (new_xy[0]-reverse_origin[0])<=-.45 and info["speed"]<-.08:
                        reverse_done=True
                        stopped=False
                        settled=0
                    elif reverse_wait>=550:
                        flag="REVERSE_timeout"
                        break
                previous_xy=new_xy
                if stage=="BRAKING":
                    settled=settled+1 if abs(info["speed"])<.05 and info["strict"] else 0
                    stopped=settled>=75
                if done or cut:
                    landed=key=="LANDING" and env.contact_at is not None and env.stable>=100 and env.rebound<.025 and not collision
                    flag="four_wheel_stop" if landed else stage+"_failed"
                    break
            else:
                flag=stage+"_timeout"
            for e in envs.values():e.close()
        functional=bool(crossed and stopped and landed and reverse_done and not collision)
        strict=bool(functional and terrain_support and all(terrain_support))
        result=dict(version=version,policy=version,seed=seed,rep=rep,domain=domain,scenario=case.key if case else "flat",turning=turning,
                    push=push,reverse_complete=reverse_done,crossed=crossed,turned=turned,resumed=resumed,stopped=stopped,landed=landed,collision=collision,
                    passed=functional,strict_pass=strict,steering_policy=turn_label,low_impact=bool(strict and info["impulse"]<=10. and info["peak"]<=800.),duration=float(p.robot.data.time),
                    impact=info.get("peak"),impulse=info.get("impulse"),reason=flag,strict_fraction=float(np.mean(terrain_support)) if terrain_support else 0.,
                    speed_rmse=float(np.sqrt(np.mean(np.square(drive_errors)))) if drive_errors else None,
                    path_length=distance,transitions=transition,resets=0,checkpoints=dict(travel=str(travel),landing=str(land),turn=str(turning_policy)))
        if save:archive(save,rows,poses,result,model(case,stopping_zone=True))
        return result

def evaluate(count=5):
    rows=[]
    development=OUT/"turn_mission_dev"/"episodes.csv"
    if not development.exists():
        comparison=[]
        for variant,angle in product(("Turn","Turn-Symmetric","Turn-Mirrored"),(30.,-30.)):
            comparison.append(mission("SP8-Final",ASYM,1,turning=True,turn_mode=variant,turn_angle=angle,
                save=f"development_{variant}_{angle}")|dict(variant=variant,heading=angle))
        save_csv("turn_mission_dev",comparison)
    if development.exists():
        import pandas as pd
        from .core import digest,write_json
        d=pd.read_csv(development)
        d=d[d.heading==30.]
        ranking=d.groupby("variant")[["strict_pass","passed","turned"]].mean().sort_values(["strict_pass","passed","turned"],ascending=False)
        choose=ranking.index[0]
        weights_for_navigation=selected("Turn").parent/"131072.zip" if choose=="Turn-Mirrored" else selected(choose)
        write_json(OUT/"systems"/"navigation_selection.json",dict(selected=choose,sha256=digest(weights_for_navigation),
                    checkpoint=str(weights_for_navigation),selection_source=str(development),development_initial_state=1))
    cases=[("long",LONG,False,False),("asym",ASYM,False,False),("flat_turn",None,True,False),
           ("terrain_turn",ASYM,True,False),("push",ASYM,False,True),("flat_straight",None,False,False),("baseline_course",COMPARISON,False,False)]
    for version,(label,case,turn,push) in product(("SP7","SP8-Single","SP8-Diff","SP8-Final"),cases):
        if turn and version!="SP8-Final":continue
        replay=f"mission_{version}_{label}"
        first_strict=False
        for i in range(count):
            rep=20+i
            result=mission(version,case,rep,save=replay if i==0 else None,turning=turn,push=push)
            if result["strict_pass"] and not first_strict:
                if i!=0:mission(version,case,rep,save=replay+"_success",turning=turn,push=push)
                first_strict=True
            rows.append(result|dict(task=label))
            save_csv("systems",rows)
