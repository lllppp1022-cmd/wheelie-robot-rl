"""Independent tests with signed speed criteria, continuous histories and failure denominators."""
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..phase12_3.environment import BalanceEnv
from ..phase12_4.plant import feedback_from, frame
from ..phase12_4_1.capture import encode
from ..phase12_4_4.evaluation import conditions, first_run, force_setting, rms
from ..phase12_4_4.plant import body_speed, swing_prefix
from .common import (DOMAINS, DT, OUT, PREVIOUS, Z_STAR, actor_path, atomic_csv, backend, cases,
                     digest, evaluator, get_guard, mode_for, protocol)
from .control import FULL_PROGRAM, VelocityEnv, fixed, full, swap, velocity_reward
from .reference import RollingFeedback, rolling_reference, rolling_start

COLUMNS = ("time","speed","estimated","goal","normalized_goal","raw_action","action","delayed","effective",
    "reference","wheel_speed","torque","pitch_deg","pitch_rate","strict","front_load","rear_load","rear_gap",
    "x","roll_deg","yaw_deg","lateral","front_left","front_right","fx","skill","power",
    "r_velocity","r_support","r_pitch","r_rate","r_action","r_slew","r_invalid","reward")
I={name:i for i,name in enumerate(COLUMNS)}


@dataclass(frozen=True)
class Trial:
    start: object
    program: object
    seconds: float
    kind: str
    windows: tuple
    natural: bool = False
    mode: str = "A"
    target: float = 0.


def fixed_trials(split,goals,count,subset="balanced",seconds=60.):
    result=[]
    for goal in goals:
        v=goal if subset=="rolling" else 0.
        start=cases(split,count,v,kind=subset)
        if subset=="balanced":
            moving=cases(split,count,goal,kind="fixed-rolling")
            start=[moving[i] if i%2==0 else s for i,s in enumerate(start)]
        result.extend(Trial(case,fixed(goal),seconds,subset,((0.,seconds,goal),),target=goal) for case in start)
    return result


def task_trials(split,task,count):
    if task=="A":
        return fixed_trials(split,(-.2,-.1,.1,.2),count)
    if task=="D":
        return fixed_trials(split,(-.15,-.05,.05,.15),count)
    if task in ("B","C"):
        trials=[]
        pairs=((0.,-.2),(0.,-.1),(0.,.1),(0.,.2)) if task=="B" else ((-.2,.2),(.2,-.2),(-.1,.1),(.1,-.1))
        for (a,b),(i,case) in product(pairs,enumerate(cases(split,count,kind="dynamic"))):
            p=swap(a,b,bool(i%2),True)
            trials.append(Trial(case,p,24.,task,((8.,15.,b),(17.,24.,0.)),target=b))
        return trials
    trials=[]
    modes=("B","C") if task=="F" else ("A",)
    for mode in modes:
        natural=mode!="A"
        for i,case in enumerate(cases(split,count,kind="ground" if natural else "continuous")):
            sign=1 if i%2==0 else -1
            windows=tuple((a,b,sign*g) for (a,g),(b,h) in zip(FULL_PROGRAM,FULL_PROGRAM[1:])
                          if a>=6. and h==g)
            trials.append(Trial(case,full(sign),60.,task,windows,natural,mode))
    return trials


class SkillGuard:
    """Sensor-compatible latch. It chooses one network without modifying the plant."""

    def __init__(self,initial="Z-Star"):
        self.skill=initial
        self.eligible=0
        self.residence=0
        self.cfg=protocol()["rule"]

    def choose(self,target,speed,pitch,rate,front,rear):
        self.residence+=1
        legal=front and not rear and abs(pitch)<=self.cfg["pitch_deg"] and abs(rate)<=self.cfg["pitch_rate"]
        if self.skill=="Z-Star":
            crossing=legal and abs(speed)<=self.cfg["enter_v"] and abs(target)>=self.cfg["minimum_nonzero_goal"]
            next_="V"
        else:
            crossing=legal and abs(speed)<=self.cfg["exit_v"] and abs(target)<=self.cfg["maximum_zero_goal"]
            next_="Z-Star"
        self.eligible=self.eligible+1 if crossing else 0
        switched=self.eligible>=self.cfg["hold_ticks"] and self.residence>=self.cfg["minimum_ticks"]
        if switched:
            self.skill,self.eligible,self.residence=next_,0,0
        return self.skill,switched


def get_raw(policy,features):
    with torch.inference_mode():
        obs=torch.as_tensor(np.asarray(features,dtype=np.float32),device=policy.device)
        return policy.policy._predict(obs,deterministic=True).cpu().numpy().reshape(-1)


def traditional_old(plant,controller,target):
    robot=plant.robot
    norm=target/(robot.p["radius"]*robot.drive["omega_max"])
    offset=controller.config["scale"]*(controller.gain[2]*target+sum(controller.gain[3:])*norm)
    u=controller.command(robot,external=norm+offset)
    controller.update(u)
    return u


def log_row(env,base,goal,raw,info,skill,profile):
    r=base.robot
    pitch,rate,_,roll,_,_=base._orientation()
    speed=body_speed(base)
    state=r.data.xmat[r.base].reshape(3,3)
    yaw=np.arctan2(state[1,0],state[0,0])
    from ..phase12_4.plant import base_velocity
    vel=base_velocity(base)
    lateral=-np.sin(yaw)*vel[0]+np.cos(yaw)*vel[1]
    a=r.actuator
    delayed=getattr(a,"delayed",None)
    effective=getattr(a,"effective",None)
    executed=float(r.command[0])
    loads=info["loads_N"]
    parts=velocity_reward(info["pitch_error"],rate,speed,goal,env.previous_velocity,executed,env.previous,
                          info["strict_support"],info["reason"] not in ("","time_limit"),profile)
    return (r.data.time,speed,env.estimator.values[1],goal,goal/.20,raw,executed,
            executed if delayed is None else delayed[0],executed if effective is None else effective[0],
            np.mean(r.reference[:2]),np.mean(r.speeds[:2]),np.max(abs(r.data.ctrl)),np.degrees(info["pitch_error"]),
            rate,int(info["strict_support"]),sum(loads[:2]),sum(loads[2:]),info["rear_gap"],
            r.data.xpos[r.base,0],np.degrees(roll),np.degrees(yaw),lateral,*loads[:2],
            r.data.xfrc_applied[r.base,0],skill,r.data.ctrl@r.speeds,
            parts.get("velocity",parts.get("speed",0.)),parts["support"],parts["pitch"],parts["rate"],
            parts["action"],parts["slew"],parts.get("contact",0.)+parts.get("failure",0.),sum(parts.values()))


def score(raw,trial,status):
    elapsed=len(raw)*DT
    completed=status=="time_limit" and len(raw)==round(trial.seconds/DT)
    strict=bool(completed and raw[:,I["strict"]].all())
    sub=[]
    for a,b,g in trial.windows:
        start,end=round(a/DT),round(b/DT)
        if end>len(raw):
            sub.append(dict(start=a,end=b,target=g,success=False))
            continue
        window=raw[start:end]
        tail=window[-min(250 if trial.program.name=="fixed" else 100,len(window)):]
        v=tail[:,I["speed"]]
        err=v-g
        pitch=tail[:,I["pitch_deg"]]
        tolerance=(.03 if abs(g)<=.100001 else .05) if g else .10
        bias_limit=(.025 if abs(g)<=.100001 else .03) if g else .08
        hit=first_run((abs(window[:,I["speed"]]-g)<=max(.03,.2*abs(g))) & window[:,I["strict"]].astype(bool),50)
        passed=bool(rms(err)<=tolerance and abs(err.mean())<=bias_limit and rms(pitch)<=3.
                    and tail[:,I["strict"]].all() and (not g or (v*g>0).all()))
        sub.append(dict(start=a,end=b,target=g,success=passed,rmse=rms(err),bias=float(err.mean()),
                        speed=float(v.mean()),pitch_rms=rms(pitch),settling_s=None if hit is None else hit*DT,
                        wrong_direction_s=DT*np.count_nonzero(window[:,I["speed"]]*g<0)))
    tail=raw[-250:] if len(raw) else raw
    abs_v=abs(tail[:,I["speed"]])
    five=bool(completed and len(tail) and raw[-1,I["goal"]]==0 and rms(abs_v)<=.05 and
              abs_v.max()<=.10 and abs(tail[:,I["speed"]].mean())<=.03 and
              rms(tail[:,I["pitch_deg"]])<=3.)
    required = completed and all(x["success"] for x in sub)
    if trial.program.name=="fixed":
        required=bool(required and strict)
    independent_brake=False
    if len(raw):
        v_stage=raw[:,I["skill"]]==2
        tolerance=protocol()["rule"]["maximum_zero_goal"]
        valid=(abs(raw[:,I["speed"]])<=.065) & (abs(raw[:,I["goal"]])<=tolerance) & raw[:,I["strict"]].astype(bool) & v_stage
        last_nonzero=np.flatnonzero(abs(raw[:,I["goal"]])>tolerance)
        if len(last_nonzero):
            independent_brake=first_run(valid[last_nonzero[-1]+1:],35) is not None
    if trial.kind in ("E","F"):
        required=bool(required and independent_brake)
        if trial.mode=="C":
            required=bool(required and five and raw[-1,I["skill"]]==1 and (raw[:,I["skill"]]==2).any())
    row=dict(complete=completed,strict=strict,passed=required,grade5=five,independent_brake=independent_brake,
             seconds=elapsed,reason=status,target=trial.target,task=trial.kind,mode=trial.mode,
             profile=trial.program.name,command_interpolation="ramp" if trial.program.ramp else "step",ticks=len(raw),
             last_rmse=sub[-1].get("rmse"),last_bias=sub[-1].get("bias"),last_speed=sub[-1].get("speed"))
    if len(raw):
        row.update(pitch_rms=rms(tail[:,I["pitch_deg"]]),peak_torque=float(raw[:,I["torque"]].max()),
                   net_distance=float(raw[-1,I["x"]]-raw[0,I["x"]]),travel=float(abs(np.diff(raw[:,I["x"]])).sum()))
        active=np.flatnonzero(abs(raw[:,I["fx"]])>1e-6)
        if len(active):
            end=active[-1]+1
            g=raw[end:,I["goal"]]
            ok=(abs(raw[end:,I["speed"]]-g)<=np.maximum(.03,.2*abs(g))) & raw[end:,I["strict"]].astype(bool)
            match=first_run(ok,50)
            row.update(impulse=float(raw[:,I["fx"]].sum()*DT),recovery_s=None if match is None else match*DT)
    return row,sub


def evaluate(trials, domain, seed, actor=None, obs="VO2", profile="VR1", controller="ppo", layout="planar",
             condition="nominal", source=None, video_case=None, legacy=False, old_rolling=False, zpolicy=None, goal_input=None):
    traces=[]
    prefix_frames=[]
    videos=[]
    options=conditions(condition)
    push=force_setting(condition)
    if condition=="split":
        options["split_friction"]=[.83,.96,.83,.96]
    with backend(DOMAINS[domain]):
        for i,trial in enumerate(trials):
            prefix=[]
            def prefix_log(plant,skill,est):
                r=plant.robot
                x=dict(r.sample(),target_velocity=0.,skill=skill,estimated_velocity=est.values[1])
                prefix.append((r.data.time,body_speed(plant),r.command[0],float(plant._orientation()[0])))
                if i==video_case:
                    videos.append((x,r.data.qpos.copy(),r.data.qvel.copy()))
            if trial.natural:
                from ..phase12_4.environment import SwingEnv
                s=SwingEnv(mode_for(domain),layout,stage=3,permit_switch=False,**options)
                p,h,est,_,flag=swing_prefix(domain,trial.start,seed,evaluator(actor_path("P2",seed)),
                    get_guard(PREVIOUS,"sensor" if condition=="sensor" else "common"),record=prefix_log,env=s)
            else:
                p=BalanceEnv(mode_for(domain),layout,1,mechanical=options.get("mechanics"),
                             act_config=options.get("actuator"),log_details=True,extra_tire_friction=options.get("split_friction"))
                p,h,est=rolling_start(p,trial.start,seed,not old_rolling)
                flag="handover"
            v=dict(index=i,trial=trial,p=p,raw=[],switches=[],reason=flag,previous_u=0.)
            traces.append(v)
            prefix_frames.append(np.asarray(prefix,dtype=np.float32).reshape(-1,4))
            if flag!="handover":
                continue
            if push:
                p.case=replace(p.case,forces=(*p.case.forces,(float(p.robot.data.time)+10.,push[1],push[0],0.)))
            env=VelocityEnv(domain,seed,obs,profile)
            env.evaluating=True
            v.update(env=env,observation=env.attach(p,h,est,trial.program,trial.seconds),
                     handover_t=float(p.robot.data.time),latched=SkillGuard() if trial.mode=="C" else None)
            if controller=="reference":
                v["ref"]=RollingFeedback(p)
            if controller=="historical_feedback":
                v["ref"]=feedback_from()
            if i==video_case and not videos:
                prefix_log(p,"velocity",est)
        active=[v for v in traces if "env" in v]
        while active:
            controls={}
            inputs, vl=[],[]
            z_inputs,zl=[],[]
            for v in active:
                p,env=v["p"],v["env"]
                goal=env.goal
                v["skill"]=2
                if v["latched"]:
                    measured=frame(p)
                    previous=v["latched"].skill
                    chosen,sw= v["latched"].choose(goal,float(env.estimator.values[1]),np.degrees(measured.pitch-p.target),
                                      measured.rate,bool(measured.loaded[:2].all()),bool(measured.loaded[2:].any()))
                    if sw:
                        v["switches"].append((float(p.robot.data.time),previous,chosen,float(env.estimator.values[1])))
                    if chosen=="Z-Star":
                        v["skill"]=1
                        z_inputs.append(encode(env.history,"H-Compact"))
                        zl.append(v["index"])
                        continue
                if controller=="reference":
                    controls[v["index"]]=v["ref"](goal)
                elif controller=="historical_feedback":
                    controls[v["index"]]=traditional_old(p,v["ref"],goal)
                else:
                    x=v["observation"]
                    if legacy:
                        x=encode(env.history,"H-Compact")
                        if legacy!="Z-Star":
                            x=np.r_[x,np.float32(goal/.20)]
                            if legacy in ("OG2","OG3"):
                                speed=body_speed(p) if legacy=="OG3" else float(env.estimator.values[1])
                                x=np.r_[x,np.float32(speed/.35)]
                    if goal_input is not None:
                        x=x.copy()
                        x[-1]=goal_input(goal)/.20
                    inputs.append(x)
                    vl.append(v["index"])
            if inputs:
                controls.update(zip(vl,get_raw(actor,np.asarray(inputs))))
            if z_inputs:
                controls.update(zip(zl,get_raw(zpolicy,np.asarray(z_inputs))))
            next_=[]
            for v in active:
                raw=float(controls[v["index"]])
                env,p=v["env"],v["p"]
                t=env.goal
                prev,prev_u=env.previous_velocity,env.previous
                x,_,done,cut,info=env.step([raw])
                speed,u=env.previous_velocity,env.previous
                env.previous_velocity,env.previous=prev,prev_u
                v["raw"].append(log_row(env,p,t,raw,info,v["skill"],profile))
                env.previous_velocity,env.previous=speed,u
                v["observation"]=x
                if v["index"]==video_case:
                    r=p.robot
                    videos.append((dict(r.sample(),target_velocity=t,actual_velocity=speed,estimated_velocity=env.estimator.values[1],
                                        delayed_command=float(getattr(r.actuator,"delayed",np.array([u]))[0]),
                                        skill="Z-Star" if v["skill"]==1 else "Velocity",failure_reason=info["reason"] or "running"),
                                   r.data.qpos.copy(),r.data.qvel.copy()))
                if done or cut:
                    v["reason"]=info["reason"]
                else:
                    next_.append(v)
            active=next_
    rows,windows,arrays,switches=[],[],[],[]
    for v in traces:
        raw=np.asarray(v["raw"],dtype=np.float64).reshape(-1,len(COLUMNS))
        row,segs=score(raw,v["trial"],v["reason"])
        rows.append(dict(**row,case=v["index"],domain=domain,seed=seed,layout=layout,condition=condition,
                         start_speed=v["trial"].start.speed,capture="env" in v,actor_sha=digest(source) if source else controller,
                         handover_t=v.get("handover_t"),switches=len(v["switches"])))
        windows.extend(dict(case=v["index"],**segment) for segment in segs)
        switches.extend(dict(case=v["index"],time=t,previous=before,current=after,estimated_speed=speed)
                        for t,before,after,speed in v["switches"])
        arrays.append(raw.astype(np.float32))
    return pd.DataFrame(rows),pd.DataFrame(windows),arrays,prefix_frames,pd.DataFrame(switches),videos,(
        traces[video_case]["p"].robot if video_case is not None else None)


def save(base,result):
    rows,windows,arrays,prefixes,switches,*_=result
    base.parent.mkdir(parents=True,exist_ok=True)
    temp=base.with_suffix(".tmp.npz")
    np.savez_compressed(temp,columns=COLUMNS,**{f"case_{i}": a for i,a in enumerate(arrays)},
                        **{f"prefix_{i}": a for i,a in enumerate(prefixes)})
    temp.replace(base.with_suffix(".npz"))
    atomic_csv(windows,base.with_suffix(".windows.csv"))
    if len(switches):
        atomic_csv(switches,base.with_suffix(".switches.csv"))
    atomic_csv(rows,base.with_suffix(".csv"))
