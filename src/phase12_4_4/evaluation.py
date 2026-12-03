"""Paired physical evaluation with fixed denominators and exact five-second tails."""
from dataclasses import replace
from itertools import product
from collections import deque

from ..phase12_2.dataset import altered_mechanics
from ..phase12_3.environment import BalanceEnv
from ..phase12_4.plant import feedback_from, baseline_actions,base_velocity,g2_observation,frame,reset_plant
from ..phase12_4_1.coordination import play
from ..phase12_4_3.slow import low_context,feature,coefficients
from .common import *
from .plant import Velocity,ZeroEnv,body_speed,heading,initialize,swing_prefix,wheel_velocity,predict

LOG=("time","v","pitch_error","rate","x","u","strict","reference","wheel","torque","power",
     "est_o1","est_o2","est_o3","front_load","rear_load","lateral_v","yaw_rate","roll_rate","roll","fx","front_traction","rear_gap")
I={k:i for i,k in enumerate(LOG)}


def cache_traction(plant):
    """Keep the tangential forces from the same contact query used for support."""
    robot=plant.robot
    planar=plant.physics=="planar"
    traction=[0.0]
    def contacts():
        gaps=(robot.data.geom_xpos[robot.tires,2]-robot.p["radius"] if planar
              else robot.clearances()[0])
        force,tangent,_,loaded,collision=robot.contacts(gaps)
        traction[0]=float(tangent[:2].sum())
        return force,loaded,collision,float(min(gaps[2:]))
    plant.sampled_front_traction=traction
    plant._contacts=contacts


def series(plant,est,info=None):
    r=plant.robot
    pitch,rate,_,roll,rr,yr=plant._orientation()
    f=frame(plant) if info is None else None
    xy=base_velocity(plant)[:2] if plant.physics=="3d" else np.zeros(2)
    side=xy@np.array([-heading(r)[1],heading(r)[0]]) if plant.physics=="3d" else 0.
    strict=f.lifted if info is None else info["strict_support"]
    normal=f.normal if info is None else info["loads_N"]
    return (r.data.time,body_speed(plant),np.degrees(pitch-plant.target),rate,r.data.xpos[r.base,0],r.command[0],
            strict,r.reference[:2].mean(),r.speeds[:2].mean(),np.max(abs(r.data.ctrl)),r.data.ctrl@r.speeds,
            *est.values,normal[:2].sum(),normal[2:].sum(),side,yr,rr,roll,r.data.xfrc_applied[r.base,0],
            (r.contacts()[1][:2].sum() if info is None else plant.sampled_front_traction[0]),
            f.rear_gap if info is None else info["rear_gap"])


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def first_run(valid,count):
    streak=np.convolve(np.asarray(valid,dtype=np.int32),np.ones(count,dtype=np.int32),mode="valid") if len(valid)>=count else []
    hits=np.flatnonzero(np.asarray(streak)==count)
    return int(hits[0]) if hits.size else None


def grade(rows,reason,handover=True,initial_speed=0.,initial_x=0.):
    a=np.asarray(rows).reshape(-1,len(LOG))
    n=len(a)
    x=dict(ticks=n,reason=reason,handover=handover,success_10=n>=500 and (n>500 or reason=="time_limit"),
           success_60=n==3000 and reason=="time_limit",strict_60=False,low_60=False,high_60=False,
           brake=False,velocity_rms_pass=False,pitch_rms_pass=False,support_pass=False,joint_low_speed_pass=False)
    if not n:return dict(x,behavior="initial_capture_failed",brake_time=None)
    v,p,w,pos=a[:,1],a[:,2],a[:,3],a[:,4]
    support=a[:,6].astype(bool)
    tail=v[-250:]
    hit=first_run((abs(v)<=.10)&support,100)
    after_start=max(0,round((10./DT)))
    force=np.flatnonzero(abs(a[:,I["fx"]])>1e-6)
    roll=np.sqrt(np.convolve(v*v,np.ones(250)/250,"valid")) if n>=250 else np.array([])
    low=(abs(v)<=.10)&support
    breaks=np.flatnonzero(np.diff(np.r_[False,low,False]))
    excursion=a[:,I["torque"]]
    x.update(v_rms=rms(tail),v_mean=float(tail.mean()),v_peak=float(abs(tail).max()),v_std=float(tail.std()),
        pitch_rms=rms(p[-250:]),rate_rms=rms(w[-250:]),strict_60=bool(x["success_60"] and support.all()),
        net_distance=float(pos[-1]-initial_x),travel=float(abs(np.diff(np.r_[initial_x,pos])).sum()),
        brake_time=None if hit is None else (hit+1)*DT,
        brake_distance=None if hit is None else float(abs(np.diff(np.r_[initial_x,pos[:hit+1]])).sum()),
        brake=hit is not None,max_pitch=float(abs(p).max()),max_rate=float(abs(w).max()),max_torque=float(excursion.max()),
        pos_work=float(np.maximum(a[:,10],0).sum()*DT),neg_work=float(np.minimum(a[:,10],0).sum()*DT),
        slew=rms(np.diff(a[:,5])) if n>1 else 0.,zero_crossings=int((v[1:]*v[:-1]<0).sum()),
        support_loss=int((~support).sum()),sat_fraction=float((excursion>=5.999).mean()),
        deadzone_fraction=float((abs(a[:,5])<=.06).mean()),mean_abs_speed_est_error=float(abs(a[:,13]-v).mean()),
        v_rms_t10=rms(v[250:500]) if n>=500 else None,
        low_fraction_10_60=float(low[after_start:].mean()) if n>after_start else None,
        rolling_max_rms=float(roll[max(0,after_start-249):].max()) if len(roll)>after_start-249 else None,
        longest_low_s=float(np.max(breaks[1::2]-breaks[::2])*DT) if breaks.size else 0.,
        lateral_rms=rms(a[-250:,I["lateral_v"]]),horizontal_rms=rms(np.hypot(tail,a[-250:,I["lateral_v"]])),
        yaw_rate_rms=rms(a[-250:,I["yaw_rate"]]),roll_rate_rms=rms(a[-250:,I["roll_rate"]]))
    if force.size:
        before=force[0];end=force[-1]+1
        recovery=first_run(low[end:],100)
        x.update(impulse_Ns=float(a[:,I["fx"]].sum()*DT),pre_force_v_rms=rms(v[max(0,before-250):before]) if before else None,
            recovery_time=None if recovery is None else (recovery+1)*DT,post_force_v_rms=rms(v[end:end+250]) if n>=end+250 else None,
            post_force_peak_v=float(abs(v[before:]).max()),post_force_peak_pitch=float(abs(p[before:]).max()),
            post_force_travel=float(abs(np.diff(pos[before:])).sum()))
    x["velocity_rms_pass"]=x["v_rms"]<=.10
    x["pitch_rms_pass"]=x["pitch_rms"]<=3.
    x["support_pass"]=x["success_60"]
    x["low_60"]=x["joint_low_speed_pass"]=bool(x["success_60"] and x["velocity_rms_pass"] and x["pitch_rms_pass"])
    x["high_60"]=bool(x["low_60"] and x["v_rms"]<=.05 and x["v_peak"]<=.10 and abs(x["v_mean"])<=.03)
    if x["low_60"]:behavior="qualified_low_speed"
    elif not x["success_10"]:behavior="capture_or_braking_instability"
    elif not x["success_60"]:behavior="long_support_failure"
    elif x["v_mean"]>.075:behavior="forward_drift"
    elif x["v_mean"]<-.075:behavior="reverse_drift"
    elif x["v_std"]>.085:behavior="oscillation"
    elif x["sat_fraction"]>.2:behavior="saturation"
    elif x["deadzone_fraction"]>.95:behavior="low_command_inside_deadband"
    elif x["v_rms"]>.10 and rms(v[:250])>1.2*x["v_rms"]:behavior="incomplete_speed_decay"
    elif x["mean_abs_speed_est_error"]>.12:behavior="estimator_disagreement"
    else:behavior="other"
    return dict(x,behavior=behavior)


def conditions(label):
    p,_,a=nominal()
    if label.startswith("dz"):return dict(actuator={**a,"deadzone":float(label[2:])})
    if label.startswith("delay"):return dict(actuator={**a,"delay":int(label[5:])/1000})
    if label.startswith("mass"):return dict(mechanics=altered_mechanics(p,scale=float(label[4:])/20))
    if label.startswith("mu"):return dict(mechanics=altered_mechanics(p,friction=float(label[2:])))
    if label.startswith("com"):return dict(mechanics=altered_mechanics(p,ballast_x=float(label[3:])))
    return {}


def force_setting(label):
    if label.startswith("push"):
        amp,length=map(float,label[4:].split("_"))
        return amp,length
    return None


def legacy_obs(group,obs,env):
    if group=="Z3":
        return np.r_[obs,np.float32(body_speed(env.plant)/.5)]
    if group=="Z2":
        p=env.plant
        s=p.protocol["observation"]
        rate=obs[1]*s["rate_scale"]
        pitch=obs[0]*s["pitch_scale"]+p.target
        wheel=obs[2:4].mean()*s["wheel_scale"]
        return np.r_[obs,np.float32(feature(wheel,pitch,rate)@coefficients()/.5)]
    return obs


def controller(group,seed):
    if group in ("B0","Traditional"):
        return None,"O0"
    p=actor_path(group,seed)
    actor=evaluator(p)
    if group in ("Z2","Z3"):
        return actor,"O0"
    if len(actor.observation_space.low) in (7,32):
        return actor,"O0"
    if group=="Z6":
        return actor,"O4"
    data=p.parent/"run.json"
    return actor,(load_config(data).get("observation","O3") if data.exists() else "O3")


def initial_state(domain,start,seed,task,rule,options,layout,group,record=None):
    if task=="C" and group!="B0":
        from ..phase12_4.environment import SwingEnv
        swing=SwingEnv(mode_for(domain),layout,stage=3,permit_switch=False,**options)
        return swing_prefix(domain,start,seed,evaluator(actor_path("P2",seed)),rule,record=record,env=swing)
    plant=BalanceEnv(mode_for(domain),layout,1,mechanical=options.get("mechanics"),act_config=options.get("actuator"),
                     extra_tire_friction=options.get("split_friction"),log_details=True)
    initialize(plant,start,seed)
    est=Velocity();est.update(plant)
    hist=deque([g2_observation(plant)],maxlen=6)
    ticks=0
    if task=="C":
        from ..phase12_4.plant import swing_step
        if record:record(plant,"swing",est)
        for u in baseline_actions():
            swing_step(plant,u)
            hist.append(g2_observation(plant))
            est.update(plant)
            if record:record(plant,"swing",est)
            ticks+=1
    return plant,hist,est,ticks,"handover"


def batch(domain,group,seed,task,starts,duration=60.,label="nominal",layout="planar",video_case=None):
    options=conditions(label)
    if label=="split":
        options["split_friction"]=[.83,.96,.83,.96]
    rule=get_guard(PREVIOUS,"sensor" if label=="sensor" else "common")
    actor,obs_mode=controller(group,seed)
    legacy=group in ("Z2","Z3")
    recorder=[]
    prefixes=[]
    def record(plant,skill,est=None):
        r=plant.robot
        recorder.append((dict(r.sample(),skill=skill,status="rolling",external_x_N=float(r.data.xfrc_applied[r.base,0]),
            external_y_N=float(r.data.xfrc_applied[r.base,1])),r.data.qpos.copy(),r.data.qvel.copy()))
    contexts=[]
    captures=[]
    with backend(DOMAINS[domain]):
        for i,s in enumerate(starts):
            prefix_rows=[]
            def record_prefix(p,skill,est):
                prefix_rows.append(series(p,est))
                if i==video_case:record(p,skill,est)
            rec=(record_prefix if task=="C" else record if i==video_case else None)
            p,h,est,prefix,status=initial_state(domain,s,seed,task,rule,options,layout,group,rec)
            prefixes.append(np.asarray(prefix_rows,dtype=np.float32).reshape(-1,len(LOG)))
            if status!="handover":
                contexts.append(dict(i=i,plant=p,trace=[],status=status,prefix=prefix,initial_speed=body_speed(p),initial_x=0.))
                continue
            speed=body_speed(p);x=float(p.robot.data.xpos[p.robot.base,0])
            if i==video_case and not recorder:record(p,"capture",est)
            tc=force_setting(label)
            if tc:
                amp,length=tc
                p.case=replace(p.case,forces=(*p.case.forces,(float(p.robot.data.time)+10.,length,amp,0.)))
            cache_traction(p)
            env=ZeroEnv(domain,seed,obs_mode)
            env.evaluating=True
            context=dict(i=i,plant=p,trace=[],status="",prefix=prefix,initial_speed=speed,initial_x=x,env=env)
            context["obs"]=env.attach(p,h,est,duration)
            if legacy:context["obs"]=legacy_obs(group,context["obs"],env)
            elif actor is not None and actor.observation_space.shape==(7,):context["obs"]=context["obs"][:7]
            if actor is None:
                context["feedback"]=feedback_from(baseline_actions() if group=="B0" and task=="C" else ())
            contexts.append(context);captures.append(context)
        for _ in range(round(duration/DT)):
            if not captures:break
            if actor is not None:
                actions=predict(actor,np.stack([v["obs"] for v in captures]))
            else:
                actions=[[v["feedback"].command(v["plant"].robot)] for v in captures]
            active=[]
            for v,u in zip(captures,actions):
                env=v["env"]
                if actor is None:v["feedback"].update(float(u[0]))
                obs,_,end,cut,info=env.step(u)
                v["trace"].append(series(v["plant"],env.velocity,info))
                if v["i"]==video_case:record(v["plant"],"capture")
                if legacy:obs=legacy_obs(group,obs,env)
                elif actor is not None and actor.observation_space.shape==(7,):obs=obs[:7]
                v["obs"]=obs
                if end or cut:v["status"]=info["reason"]
                else:active.append(v)
            captures=active
    rows=[]
    for v,s in zip(contexts,starts):
        a=grade(v["trace"],v["status"],"env" in v,v["initial_speed"],v["initial_x"])
        rows.append(dict(group=group,domain=domain,seed=seed,task=task,case=v["i"],condition=label,layout=layout,
            start_speed=s.speed,capture_speed=v["initial_speed"],prefix_ticks=v["prefix"],**a))
    traces=[np.asarray(v["trace"],dtype=np.float32).reshape(-1,len(LOG)) for v in contexts]
    return rows,traces,recorder,(contexts[video_case]["plant"].robot if video_case is not None else prefixes)


def _evaluation_job(item):
    dest,group,domain,seed,task,subset,label,layout,n,duration=item
    out=folder(OUT/dest/"runs")
    file=out/f"{group}_{domain}_{seed}_{task}_{subset}_{label}_{layout}.csv"
    starts=cases(subset,task)
    if n is not None:starts=starts[:n]
    archive_file=file.with_suffix(".npz")
    if file.exists() and archive_file.exists():
        from zipfile import BadZipFile
        try:
            recorded=pd.read_csv(file,usecols=["case"])
            with np.load(archive_file,allow_pickle=False) as saved:
                names=set(saved.files)
            if recorded.case.tolist()==list(range(len(starts))) and all(f"case_{i}" in names for i in range(len(starts))):
                return
        except (OSError,ValueError,BadZipFile):
            pass
    if label=="roll":
        starts=[replace(s,roll_deg=.10) for s in starts]
    rows,traces,_,prefixes=batch(domain,group,seed,task,starts,duration,label,layout)
    df=pd.DataFrame(rows)
    df["actor_sha256"]=digest(actor_path(group,seed)) if group not in ("B0","Traditional") else "independent_feedback"
    df["swing_sha256"]=digest(actor_path("P2",seed)) if task=="C" and group!="B0" else "fixed_or_not_required"
    df["actuator_sha256"]=digest(DOMAINS[domain]) if DOMAINS[domain] else domain
    archive={f"case_{i}":r for i,r in enumerate(traces)}
    if task=="C":archive.update({f"swing_{i}":r for i,r in enumerate(prefixes)})
    compressed_tmp=file.with_suffix(".part")
    result_tmp=file.with_name(file.name+".part")
    with compressed_tmp.open("wb") as sink:
        np.savez_compressed(sink,columns=np.array(LOG),**archive)
    df.to_csv(result_tmp,index=False)
    compressed_tmp.replace(archive_file)
    result_tmp.replace(file)
    print(dest,group,domain,seed,task,label,int(df.low_60.sum()),"/",len(df),flush=True)


def evaluation_job(item):
    from filelock import FileLock
    dest,group,domain,seed,task,subset,label,layout,_,_=item
    lock=folder(OUT/"jobs"/"eval_locks")/f"{dest}_{group}_{domain}_{seed}_{task}_{subset}_{label}_{layout}.lock"
    with FileLock(str(lock)):
        return _evaluation_job(item)


def summarize(dest):
    folder_=OUT/dest
    raw=pd.concat([pd.read_csv(p,dtype={"domain":str}) for p in (folder_/"runs").glob("*.csv")],ignore_index=True)
    raw.to_csv(folder_/"episodes.csv",index=False)
    for name,keys in (("summary",["group","domain","task","condition","layout"]),("by_seed",["group","domain","task","condition","layout","seed"])):
        g=raw.groupby(keys)
        fields=["handover","success_10","success_60","strict_60","low_60","high_60","brake"]
        d=g[fields].sum()
        d["trials"]=g.size()
        for k in ("v_rms","pitch_rms","brake_time","brake_distance","net_distance","travel"):
            d[k+"_median"]=g[k].median()
        d.to_csv(folder_/(name+".csv"))
    return raw
