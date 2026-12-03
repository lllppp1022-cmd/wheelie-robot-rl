"""Held-out closed-loop two-skill runs and independent traditional comparators."""
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from itertools import product

import numpy as np
import pandas as pd

from ..experiments import write_json
from ..model import ROOT
from ..phase12_2.dataset import altered_mechanics
from ..phase12_2.simulation import nominal
from ..phase12_3.evaluation import read_actor
from .environment import SwingEnv
from .handover import Skill, SkillManager
from .plant import (DT,GROUPS,SEEDS,Start,actions,base_velocity,baseline_actions,begin_balance,digest,feedback_from,
                    frame,frozen_actor,protocol)
from .training import ground_cases

COLUMNS=("time","phase","pitch_deg","pitch_rate","roll_deg","roll_rate","yaw_rate","speed","x","u",
         "front_N","rear_N","fl_N","fr_N","rear_gap","hull_contact","strict","potential_j","kinetic_j",
         "work_j","fx","fy",*[f"w{i}" for i in range(4)],*[f"ref{i}" for i in range(4)],
         *[f"tau{i}" for i in range(4)],"yaw_deg","vy","rear_left_gap","rear_right_gap","rl_N","rr_N")


def checkpoint(root,group,seed,tag="best"):
    return root/"models/phase12_4"/group/str(seed)/f"{tag}.zip"


def paired_starts(out,kind="nominal",count=None):
    p=protocol()
    seed=(p["holdout_seed"]+100001) if kind=="nominal" else p["robustness_seed"]
    n=count or (p["evaluation"]["trajectories"] if kind=="nominal" else p["evaluation"]["sweep_cases"])
    starts=ground_cases(seed,n,.040 if kind=="nominal" else .07)
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/f"initial_{kind}.json",{"seed":seed,"starts":[asdict(c) for c in starts],
               "four_wheels":True,"adaptive_parameters":False})
    return starts


@dataclass
class Episode:
    env: SwingEnv
    obs: np.ndarray
    summary: dict = field(default_factory=dict)
    logs: list = field(default_factory=list)
    replay: list = field(default_factory=list)
    qpos: list = field(default_factory=list)
    qvel: list = field(default_factory=list)
    commands: list = field(default_factory=list)
    observer: SkillManager|None = None
    feedback: object = None
    switch_x: float = 0.
    oldest_u: float = 0.
    current_power_j: float = 0.
    first_measurements: tuple = ()
    horizon: float = 0.
    pitch: list = field(default_factory=list)
    velocity: list = field(default_factory=list)
    z_phase: str = "swing"
    end_s: float = 0.


def log_sample(ep,mode,details=None,create_replay=False):
    e=ep.env
    r=e.robot
    s=e.s if mode==0 else None
    if s is not None:
        p,w,v,roll=s.pitch,s.rate,s.speed,s.roll
        loads=s.normal
        gap,strict,hit=s.rear_gap,s.lifted,s.collision
    else:
        p,w,v,roll,_,_=e.plant._orientation()
        loads=details["loads_N"]
        gap,strict=details["rear_gap"],details["strict_support"]
        hit=details["reason"]=="body_contact"
    ang=r.data.qvel[3:6] if r.variant=="3d" else (0.,0.,0.)
    if r.variant=="3d":
        orientation=r.data.xmat[r.base].reshape(3,3)
        yaw=np.degrees(np.arctan2(orientation[1,0],orientation[0,0]))
        v,lateral,_=base_velocity(e.plant)
        rear_gaps=r.clearances()[0][2:]
    else:
        yaw,lateral,rear_gaps=0.,0.,(gap,gap)
    ep.logs.append(np.r_[r.data.time,mode,np.degrees(p),w,np.degrees(roll),ang[0],ang[2],v,
                   r.data.xpos[r.base,0],r.command[0],loads[:2].sum(),loads[2:].sum(),
                   loads[0],loads[1],gap,hit,strict,r.data.energy[0],r.data.energy[1],
                   r.work,r.data.xfrc_applied[r.base,:2],r.speeds,r.reference,r.data.ctrl,
                   yaw,lateral,rear_gaps,loads[2:]])
    if create_replay:
        row=r.sample()
        row.update(status=(e.finished_reason if mode==0 else details["reason"]) or "rolling",
                   skill=ep.z_phase,external_x_N=float(r.data.xfrc_applied[r.base,0]),
                   external_y_N=float(r.data.xfrc_applied[r.base,1]))
        ep.replay.append(row)
        ep.qpos.append(r.data.qpos.copy())
        ep.qvel.append(r.data.qvel.copy())


def start_balance(ep,duration,group,force_after=None):
    e=ep.env
    r=e.robot
    s=e.s
    if force_after is not None:
        at,span,x,y=force_after
        e.plant.case=replace(e.plant.case,forces=(*e.plant.case.forces,(r.data.time+at,span,x,y)))
    if group=="B0":
        ep.feedback=feedback_from(ep.commands)
    ep.obs=begin_balance(e.plant,duration,e.measurement)
    e.manager.state=Skill.STABILIZE
    ep.z_phase="stabilize"
    ep.switch_x=float(r.data.xpos[r.base,0])
    ep.oldest_u=float(r.command[0])
    ep.first_measurements=(r.reference.copy(),r.data.ctrl.copy(),s.rate)
    ep.summary.update(switch_s=float(r.data.time),handover_pitch_deg=float(np.degrees(s.pitch)),handover_rate=s.rate,
        handover_speed=s.speed,handover_previous_action=ep.oldest_u,handover_front_N=float(s.normal[:2].sum()),
        handover_rear_gap=s.rear_gap,**{f"handover_wheel_{j}":v for j,v in enumerate(r.speeds)})
    ep.end_s=r.data.time
    ep.horizon=duration
    e.plant.log_details=True


def complete(ep,stats,controller_finished):
    e=ep.env
    if stats["switch_s"] is None:
        stats.update(capture_10=False,balance_30=False,balance_60=False,strict_60=False,
                     balance_seconds=0.,failure_stage="swing")
        return stats
    # At exact boundaries a physical failure counts as failure, even if it occurred on the final tick.
    good=lambda t: stats["balance_seconds"]>t+1e-8 or (controller_finished and stats["balance_seconds"]>=t-1e-8)
    stats.update(capture_10=good(10.),balance_30=good(30.),balance_60=good(60.),
                 strict_60=good(60.) and e.plant.strict_all,
                 failure_stage="" if controller_finished else "stabilize",
                 balance_net_displacement=float(e.robot.data.xpos[e.robot.base,0]-ep.switch_x),
                 balance_tail_velocity_rms=float(np.sqrt(np.square(ep.velocity[-250:]).mean())),
                 balance_pitch_rmse=float(np.sqrt(np.square(ep.pitch).mean())),
                 front_loss_count=int(sum(min(r[12],r[13])<1. for r in ep.logs if r[1]==1)))
    e.manager.finish(controller_finished)
    return stats


def trace_metrics(log):
    col={k:log[:,i] for i,k in enumerate(COLUMNS)}
    time=col["time"]
    force=np.hypot(col["fx"],col["fy"])
    active=np.flatnonzero(force>1e-10)
    impact=float(time[active[0]]) if len(active) else None
    recovered=False
    recovery_s=None
    if len(active):
        stop=active[0]
        while stop+1<len(force) and force[stop+1]>1e-10:
            stop+=1
        aligned=(col["phase"]==1)&(abs(col["pitch_deg"]-np.degrees(.5222124827022369))<=2.)&(
                 abs(col["speed"])<=.20)&(col["strict"]>0)&(time>=time[stop])
        stable=np.flatnonzero(np.convolve(aligned.astype(int),np.ones(50,dtype=int),mode="valid")==50) if len(time)>=50 else []
        if len(stable):
            recovered=True
            recovery_s=float(time[stable[0]]-time[stop])
    wheels=[]
    for side,load in (("left","rl_N"),("right","rr_N")):
        ticks=np.flatnonzero((col[f"rear_{side}_gap"]>=.002)&(col[load]<1.))
        wheels.append(float(time[ticks[0]]) if len(ticks) else None)
    swing=col["phase"]==0
    row=dict(peak_roll_deg=float(abs(col["roll_deg"]).max()),peak_roll_rate=float(abs(col["roll_rate"]).max()),
             yaw_drift_deg=float(np.degrees(np.unwrap(np.radians(col["yaw_deg"]))[-1]-np.radians(col["yaw_deg"][0]))),
             lateral_rms_m_s=float(np.sqrt(np.square(col["vy"]).mean())),
             front_load_asymmetry_N=float(np.sqrt(np.square(col["fl_N"]-col["fr_N"]).mean())),
             rear_left_lift_s=wheels[0],rear_right_lift_s=wheels[1],
             rear_lift_skew_s=abs(wheels[0]-wheels[1]) if None not in wheels else None,
             peak_swing_torque_Nm=float(max(abs(col[f"tau{i}"][swing]).max() for i in range(4))),
             force_applied_s=impact,force_peak_N=float(force.max()),force_impulse_Ns=float(force.sum()*DT),
             recovered=bool(recovered),recovery_s=recovery_s)
    return row


def play(group,testing,cases,*,model=None,layout="planar",history=None,balance_seed=42,duration=60.,
         settings=None,create_replay=False,balance_group="G2",commands=None,force_after=None,
         swing_only=False,episode_base=81735):
    params=dict(settings or {})
    obs_hist=history or (GROUPS[group][1] if group in GROUPS else 1)
    swing_policy=None if model is None else read_actor(model)
    if group not in ("B0","B1","MATCH") and swing_policy is None:
        raise ValueError("Swing-up PPO requires its own checkpoint")
    actor=None if group in ("B0","MATCH") or swing_only else frozen_actor(balance_seed,balance_group)
    trials=[]
    for j,c in enumerate(cases):
        env=SwingEnv(testing,layout,obs_hist,stage=3,permit_switch=group not in ("B0","MATCH"),**params)
        obs,initial=env.reset(seed=episode_base+j,options={"start":c})
        ep=Episode(env,obs)
        if group=="B0":
            ep.observer=SkillManager(env.bound)
            ep.observer.start()
        log_sample(ep,0,create_replay=create_replay)
        trials.append(ep)
    active=trials.copy()
    open_loop=baseline_actions() if commands is None else np.asarray(commands)
    handovers=[]
    for tick in range(max(x.env.limit for x in trials)):
        if not active:
            break
        if group=="MATCH" and tick>=len(open_loop):
            for ep in active:
                ep.summary=ep.env.episode_metrics()
                ep.summary["failure_reason"]="matched_commands_finished"
            break
        if swing_policy:
            us=actions(swing_policy,np.stack([a.obs for a in active]))[:,0]
        else:
            us=np.full(len(active),open_loop[tick] if tick<len(open_loop) else 0.)
        survivors=[]
        for ep,u in zip(active,us):
            e=ep.env
            ep.commands.append(float(u))
            ep.obs,_,end,truncated,info=e.step([u])
            log_sample(ep,0,create_replay=create_replay)
            if ep.observer:
                ep.observer.decide(e.plant,e.s)
            clock=group=="B0" and tick+1==len(open_loop) and not end and not truncated
            if end or truncated or clock:
                stats=e.episode_metrics()
                ep.summary=stats
                if clock:
                    stats["eligible"]=ep.observer.switch_s is not None
                enter=clock or info["eligible"]
                if enter and not swing_only:
                    start_balance(ep,duration,group,force_after)
                    handovers.append(ep)
                elif enter:
                    stats["switch_s"]=None
                    stats["failure_reason"]="swing_only_candidate"
            else:
                survivors.append(ep)
        active=survivors
    for ep in trials:
        if not ep.summary:
            ep.summary=ep.env.episode_metrics()
        if ep not in handovers:
            ep.summary=complete(ep,ep.summary,False)
    active=handovers
    for tick in range(round(duration/DT)):
        if not active:
            break
        if actor is not None:
            us=actions(actor,np.stack([e.obs for e in active]))[:,0]
        else:
            us=[ep.feedback.command(ep.env.robot) for ep in active]
        surviving=[]
        for ep,u in zip(active,us):
            e=ep.env
            ep.obs,_,end,truncated,info=e.plant.step([u])
            if ep.feedback is not None:
                ep.feedback.update(u)
            ep.velocity.append(base_velocity(e.plant)[0] if layout=="3d" else info["speed"])
            ep.pitch.append(float(np.degrees(info["pitch_error"])))
            log_sample(ep,1,info,create_replay)
            if tick==0:
                pre_ref,pre_tau,pre_rate=ep.first_measurements
                ep.summary.update(first_stabilize_action=float(u),action_jump=abs(float(u)-ep.oldest_u),
                                  reference_jump=float(abs(e.robot.reference-pre_ref).max()),
                                  torque_jump=float(abs(e.robot.data.ctrl-pre_tau).max()),
                                  pitch_rate_jump=float(info["pitch"]*0+e.robot.pitch_state()[1]-pre_rate))
            if end or truncated:
                ep.summary.update(balance_seconds=(tick+1)*DT,failure_reason=info["reason"])
                ep.summary=complete(ep,ep.summary,truncated)
            else:
                surviving.append(ep)
        active=surviving
    result=[]
    logs=[np.asarray(ep.logs,dtype=np.float32) for ep in trials]
    for j,ep in enumerate(trials):
        result.append({"case_id":j,**ep.summary,**trace_metrics(logs[j])})
    return result,logs,trials if create_replay else []


METRICS=("rear_unload","two_wheel","eligible","capture_10","balance_30","balance_60","strict_60")


def aggregate(table,keys):
    result=[]
    for labels,x in table.groupby(keys,dropna=False,sort=True):
        row=dict(zip(keys,labels if isinstance(labels,tuple) else (labels,)))
        row.update(episodes=len(x))
        for metric in METRICS:
            row[metric]=int(x[metric].sum())
            row[f"rate_{metric}"]=float(x[metric].mean())
        row["captured_given_region"]=int((x.capture_10 & x.eligible).sum())/max(int(x.eligible.sum()),1)
        row["long_given_capture"]=int((x.balance_60 & x.capture_10).sum())/max(int(x.capture_10.sum()),1)
        for col in ("switch_s","travel_m","positive_work_j","absolute_work_j","max_swing_pitch_deg",
                    "balance_tail_velocity_rms","balance_pitch_rmse","action_jump","balance_net_displacement",
                    "peak_roll_deg","peak_roll_rate","yaw_drift_deg","lateral_rms_m_s","front_load_asymmetry_N",
                    "rear_lift_skew_s","peak_swing_torque_Nm","force_applied_s","recovery_s"):
            v=x[col].dropna() if col in x else pd.Series([],dtype=float)
            row[f"{col}_median"]=v.median() if len(v) else np.nan
            row[f"{col}_p05"]=v.quantile(.05) if len(v) else np.nan
            row[f"{col}_p95"]=v.quantile(.95) if len(v) else np.nan
        row["failure_histogram"]=repr(x.failure_reason.value_counts().to_dict())
        result.append(row)
    return pd.DataFrame(result)


def evaluation_job(root,out,group,seed,testing,layout="planar",seconds=60.,study="transfer",variant="nominal",
                   starts=None,settings=None,force_after=None,balance_seed=None,balance_group="G2",
                   tag="best",model_override=None):
    out.mkdir(parents=True,exist_ok=True)
    if starts is None:
        starts=paired_starts(out)
    cp=None if group in ("B0","B1") else model_override or checkpoint(root,group,seed,tag)
    if cp and (not cp.is_file() or not cp.with_name("run.json").is_file()):
        return
    actual_seed=balance_seed if balance_seed is not None else seed if seed in SEEDS else 42
    info,traces,_=play(group,testing,starts,model=cp,layout=layout,balance_seed=actual_seed,duration=seconds,
                       settings=settings,force_after=force_after,balance_group=balance_group)
    origin="open_loop" if group not in GROUPS else GROUPS[group][0]
    model_sha=digest(cp) if cp is not None else None
    data=[dict(group=group,training_seed=seed,balance_seed=actual_seed,training_actuator=origin,
               swing_checkpoint_tag=cp.stem if cp is not None else "fixed_open_loop",
               swing_checkpoint_sha256=model_sha,
               testing_actuator=testing,layout=layout,study=study,variant=variant,balance_group=balance_group,**row)
          for row in info]
    destination=out/f"{group}_{seed}_{testing}_{variant}_{balance_group}"
    pd.DataFrame(data).to_csv(destination.with_name(destination.name+".csv"),index=False)
    np.savez_compressed(destination.with_name(destination.name+".npz"),columns=np.array(COLUMNS),
                        **{f"trial_{j}":t for j,t in enumerate(traces)})
    return data


def summarize(out,extra=()):
    avoid={"episodes","summary","by_seed"}
    paths=[x for x in sorted(out.glob("*.csv")) if x.stem not in avoid]
    if not paths:
        return
    table=pd.concat([pd.read_csv(x,dtype={"testing_actuator":str}).assign(source=x.name) for x in paths],ignore_index=True)
    table["testing_actuator"]=table.testing_actuator.str.lower()
    keys=["group","training_actuator","testing_actuator","layout","variant","balance_group",*extra]
    table.to_csv(out/"episodes.csv",index=False)
    aggregate(table,keys).to_csv(out/"summary.csv",index=False)
    aggregate(table,[*keys,"training_seed"]).to_csv(out/"by_seed.csv",index=False)
    return table
