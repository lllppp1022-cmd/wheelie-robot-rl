"""Paired deployment for terrain, yaw, velocity, landing and actuator transfer."""
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from ..phase12_5ar.common import atomic_csv,backend,DOMAINS,evaluator
from ..phase12_7.refinement import checkpoint
from ..phase12_7.contact import impact
from .control import Spatial,landing_features,sides
from .core import OUT,selected,digest,read,write_json
from .terrain import development,reserved,turn_cases,model

def trajectory(name,path,seed,domain="true",case=None,speed=.2,goal=.2,heading=0.,yaw_rate=0.,
               ticks=1200,second=None,change=300,stop_on_exit=False,save=None,dt=.002,initial_roll=0.,lateral_force=0.):
    with backend(DOMAINS[domain]):
        env=Spatial(name,domain,seed)
        opts=dict(nominal=True,initial_roll=initial_roll,speed=speed,goal=goal,heading=heading,yaw_rate=yaw_rate,ticks=ticks,case=case,second=goal if second is None else second,change=change)
        obs,_=env.reset(seed=seed,options=opts)
        if lateral_force:
            from dataclasses import replace
            env.p.case=replace(env.p.case,forces=((.10,.18,0.,float(lateral_force)),))
        policy=evaluator(path) if path else None
        r=env.p.robot
        r.dt=r.model.opt.timestep=dt
        r.substeps=round(.02/dt)
        samples=[]; rows=[];poses=[]; measured=[]
        if env.landing_variant:
            original=r.contacts
            def contact(gaps=None):
                out=original(gaps)
                tm=float(r.data.time)
                if not samples or tm>samples[-1][0]+dt/3:
                    g,v,valid,ttc=landing_features(r)
                    samples.append((tm,*out[0][2:],*g,*v,*ttc,*valid))
                return out
            r.contacts=contact
        for k in range(ticks):
            u=policy.predict(obs,deterministic=True)[0] if policy else np.zeros(env.action_space.shape)
            obs,_,done,cut,info=env.step(u)
            actual_y=float(r.data.xpos[r.base,1])
            cross_track=actual_y-.24*np.sin(1.4*info["x"])
            measured.append(dict(info,time=r.data.time,path_error=cross_track,saturation=float(np.mean(np.abs(r.data.ctrl)>=5.999)),
                                 rear_loaded=any(env.last_load[2:]>=2),front_load_delta=abs(env.last_load[0]-env.last_load[1])))
            if save:
                command=sides(r.command)
                delayed=np.asarray(getattr(r.actuator,"delayed",np.full(4,np.nan)))
                rows.append(dict(r.sample(),actual_velocity=info["speed"],estimated_velocity=env.est.values[1],
                                 target_velocity=info["goal"],skill=name,status="landing" if env.landing_variant else "control",
                                 impact=info["peak"],impulse=info["impulse"],rebound=info["rebound"],strict=info["strict"],
                                 u=r.command[0],u_differential=r.command[1],command_left=command[0],command_right=command[1],
                                 delayed_left=delayed[0],delayed_right=delayed[1],target_heading=heading))
                poses.append(r.data.qpos.copy())
            if done or cut or (stop_on_exit and case and info["x"]>=case.finish+.25):break
        d=pd.DataFrame(measured)
        strict=bool(d.strict.all())
        cross=bool(case and d.x.max()>=case.finish+.25)
        reached=abs(info["heading_error"])<np.radians(10.)
        errors=(d.speed-d.goal).tail(150)
        passed=bool(env.stable>=100 and env.contact_at is not None and env.rebound<.025 and .5<=env.contact_at<=5) if env.landing else bool(strict and len(d)==ticks and np.sqrt(np.mean(errors**2))<=.08)
        mask=np.r_[False,d.strict.to_numpy()]
        lost=int((~d.strict).sum())
        settle=np.flatnonzero(abs(d.heading_error)<=np.radians(10))
        result=dict(support_loss_ticks=lost,support_loss_s=.02*lost,
                   support_loss_events=int(np.sum(mask[:-1] & ~mask[1:])),rear_contact_ticks=int(d.rear_loaded.sum()),
                   load_difference_mean=float(d.front_load_delta.mean()),torque_saturation=float(d.saturation.mean()),
                   yaw_rate_rmse=float(np.sqrt(np.mean((d.yaw_rate-yaw_rate)**2))),
                   heading_first_entry_s=float(d.iloc[settle[0]].time) if len(settle) else np.nan,
                   heading_overshoot_rad=max(0.,float(np.max((d.yaw-heading)*np.sign(heading)))),
                   final_speed=float(info["speed"]),stable_s=env.stable*.02,
                   peak_pitch=float(np.max(abs(d.pitch))),recontacts=env.recontacts,policy=name,domain=domain,seed=seed,scenario=case.key if case else "flat",terrain=case.kind if case else "flat",
                   goal=goal,initial=speed,initial_roll=initial_roll,lateral_force=lateral_force,target_heading=heading,target_yaw_rate=yaw_rate,strict=strict,crossed=cross,strict_cross=cross and strict,
                   heading_pass=bool(reached and strict and len(d)==ticks),final_yaw=info["yaw"],yaw_rmse=np.sqrt(np.mean(d.heading_error**2)),
                   roll_max=np.max(abs(d.roll)),lateral_max=np.max(abs(d.y)),final_x=info["x"],max_x=d.x.max(),ticks=len(d),
                   path_rmse=np.sqrt(np.mean(d.path_error**2)),yaw_delta=d.yaw.iloc[-1]-d.yaw.iloc[0],strict_fraction=d.strict.mean(),speed_rmse=np.sqrt(np.mean(errors**2)),
                   speed_bias=errors.mean(),passed=passed,differential_rms=np.sqrt(np.mean(d["diff"]**2)),dt=dt,checkpoint=str(path) if path else "passive")
        if samples:
            contact=pd.DataFrame(samples,columns=["t","left","right","gap_left","gap_right","v_left","v_right","ttc_left","ttc_right","valid_left","valid_right"])
            contact=contact[contact.t>0].reset_index(drop=True)
            f=pd.DataFrame(dict(t=contact.t,rear=contact.left+contact.right,gap=contact[["gap_left","gap_right"]].min(axis=1),
                                vz=-contact[["v_left","v_right"]].max(axis=1)))
            result.update(impact(f,dt))
            for side in ("left","right"):
                events=contact.loc[contact[side]>=2,"t"]
                result["first_"+side]=float(events.iloc[0]) if len(events) else np.nan
            if save:
                dest=OUT/"contact"/(save+".csv.gz")
                dest.parent.mkdir(exist_ok=True,parents=True)
                contact.to_csv(dest,index=False)
        if save:archive(save,rows,poses,result,model(case,env.layout))
        env.close()
        return result

def archive(label,rows,poses,result,path):
    folder=OUT/"replays"/label
    folder.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(folder/"trace.csv.gz",index=False)
    np.savez_compressed(folder/"poses.npz",qpos=poses)
    write_json(folder/"meta.json",dict(result,model=str(path),status="actual rollout"))

def save_csv(folder,records):
    atomic_csv(pd.DataFrame(records),OUT/folder/"episodes.csv")

def terrain_eval(heldout=False):
    names={"SP7":("Single",checkpoint("SP-Terrain",1271,"true")),
           **{n:(n,selected(n)) for n in ("Single","Diff","DR")}}
    terrain=reserved() if heldout else development()
    if heldout:
        lock=OUT/"holdout"/"registration.json"
        manifest={k:digest(p) for k,(n,p) in names.items()}
        if lock.exists() and read(lock)!=manifest:raise ValueError("Heldout evaluation weights already registered")
        write_json(lock,manifest)
    rows=[]
    for i,case in enumerate(terrain):
        for label,(n,p) in names.items():
            keep=(not heldout and label in ("Single","Diff") and (i<18 or i in (18,20,22,26,30,34,38,40))) or (heldout and i==18 and label=="DR")
            res=trajectory(n,p,seed=128331,case=case,stop_on_exit=True,ticks=1700,save=f"terrain_{label}_{i}" if keep else None)
            rows.append(res|dict(label=label,index=i))
    save_csv("holdout" if heldout else "terrain",rows)

def turning():
    rows=[]
    cases=turn_cases()+[dict(seed=128915,heading_deg=a,yaw_rate=float(np.sign(a)*.24)) for a in (-90,-45,45,90)]
    names=("Single","Diff","Turn","Turn-Symmetric","Turn-Mirrored")
    paths={name:selected(name) for name in (*names[:-1],"Path")}
    paths["Turn-Mirrored"]=selected("Turn").parent/"131072.zip"
    lock={name:digest(path) for name,path in paths.items()}
    write_json(OUT/"turn"/"registration.json",lock)
    for name,c in product(names,cases):
        count=20 if abs(c["heading_deg"])==30 else 5 if abs(c["heading_deg"]) in (45,90) else 1
        for i in range(count):
            result=trajectory("Turn-Symmetric" if name=="Turn-Mirrored" else name,paths[name],c["seed"]+i*32,heading=np.radians(c["heading_deg"]),yaw_rate=c["yaw_rate"],
                          ticks=650,save=f"turn_{name}_{c['heading_deg']}" if i==0 and abs(c["heading_deg"]) in (30,45,90) else None)
            rows.append(result|dict(policy=name,heading_deg=c["heading_deg"],rep=i))
    save_csv("turn",rows)
    rows=[]
    for name,i in product(("Single","Diff","Path"),range(20)):
        result=trajectory(name,selected(name),128500+i,heading=0.,ticks=900,save=f"path_{name}" if i==0 else None)
        rows.append(result)
    save_csv("path",rows)

def landing():
    names={"SL-P0":("SL-P1",checkpoint("SP-Landing",1271,"true")),
           "passive":("SL-P1",None),
           **{n:(n,selected(n)) for n in ("SL-P2","SL-P3","SL-P4")}}
    rows=[]
    for label,(n,p) in names.items():
        for v,i,dt in product((-.6,-.2,0.,.2,.6),range(8),(.002,)):
            # The frozen 35D policy receives its original observation vector.
            variant="SL-Frozen" if label=="SL-P0" else n
            rows.append(trajectory(variant,p,128360+i,speed=v,goal=0.,ticks=360,dt=dt,
                               save=f"land_{label}_{v}" if i==0 else None)|dict(label=label))
        for v,dt in product((-.2,0.,.2),(.002,.001,.0005)):
            rows.append(trajectory("SL-Frozen" if label=="SL-P0" else n,p,128370,speed=v,goal=0.,ticks=360,dt=dt,
                               save=f"step_{label}_{v}_{dt}")|dict(label=label))
    save_csv("landing",rows)
