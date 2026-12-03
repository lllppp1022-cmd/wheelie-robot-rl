"""Frozen policy evaluation with paired starts and no post-failure restart."""
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from ..experiments import duration_of_longest, write_json
from ..model import ROOT, WHEELS, load_config, model_xml
from ..phase12_2.closed_loop import FROZEN
from ..phase12_2.simulation import Feedback, nominal
from .environment import BalanceEnv, Case, GROUPS, get_protocol
from .training import case_list

FREQ=50
DATA_COLS=("time","pitch_deg","pitch_error_deg","pitch_rate","roll_deg","roll_rate","yaw_deg","yaw_rate",
           "vx","vy","x","u","u_raw","yaw_action","f_fl","f_fr","f_rl","f_rr","fl_loaded","fr_loaded",
           "rear_loaded","rear_gap","strict_support","fx","fy","reward","nonwheel",
           *[f"w_{w}" for w in WHEELS],*[f"ref_{w}" for w in WHEELS],*[f"tau_{w}" for w in WHEELS])


def policy_path(root,group,seed,name="best"):
    return root/"models/phase12_3"/group/str(seed)/f"{name}.zip"


def read_actor(path):
    torch.set_num_threads(1)
    return PPO.load(path,device="cpu")


def paired_cases(out):
    p=get_protocol()
    cases=case_list(p["test_seed"],p["evaluation"]["episodes_per_seed"],p["curriculum"][2])
    spatial_cases=case_list(p["test_seed"],p["evaluation"]["episodes_per_seed"],p["curriculum"][2],spatial=True,perturbed=True)
    # Validation includes deterministic geometry anchors. Use separately drawn
    # replacements in the formal sample, while preserving the holdout stream.
    anchor_seed=p["test_seed"]+104729
    cases[:3]=case_list(anchor_seed,6,p["curriculum"][2])[3:]
    spatial_cases[:3]=case_list(anchor_seed,6,p["curriculum"][2],spatial=True,perturbed=True)[3:]
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/"paired_initial_conditions.json",{"nominal":list(map(asdict,cases)),
        "spatial_stress":list(map(asdict,spatial_cases)),"test_seed":p["test_seed"],
        "anchor_replacement_seed":anchor_seed,"validation_seed":p["validation_seed"],
        "sensor_episode_seed_offset":310027})
    return cases,spatial_cases


def make_env(test,group,duration,physics,history=None,**settings):
    obs=history if history is not None else GROUPS[group][1] if group in GROUPS else 1
    return BalanceEnv(test,physics,obs,duration=duration,spatial_observations=group=="S3",
                      log_details=True,**settings)


def sample(env,info,cmd,raw,reward):
    r=env.robot
    d=r.data
    rotation=d.xmat[r.base].reshape(3,3)
    yaw=np.arctan2(rotation[1,0],rotation[0,0])
    vy=r.velocity("chassis")[4] if env.physics=="3d" else 0.
    loaded=info["support_vector"]
    return np.r_[env.k*.02,np.degrees(info["pitch"]),np.degrees(info["pitch_error"]),
                 env._orientation()[1],np.degrees(info["roll"]),info["roll_rate"],np.degrees(yaw),
                 info["yaw_rate"],info["speed"],vy,d.xpos[r.base,0],cmd[0],raw[0],cmd[1] if len(cmd)>1 else 0.,
                 info["loads_N"],loaded[:2].astype(int),int(loaded[2:].any()),info["rear_gap"],
                 int(info["strict_support"]),info["force_world"],reward,int(info["reason"]=="body_contact"),
                 r.speeds,r.reference,d.actuator_force]


def finish(arr,outcome,case_id,case):
    frame=pd.DataFrame(arr,columns=DATA_COLS)
    t=frame.time.to_numpy()
    duration=t[-1]
    values={"case_id":case_id,"seconds":float(duration),"reason":outcome["reason"]}
    complete=outcome["reason"]=="time_limit"
    supp=frame.strict_support.to_numpy(dtype=bool)
    for w in (10,30,60):
        achieved=bool(duration>w+1e-6 or (complete and duration>=w-1e-6))
        values[f"success_{w}"]=achieved
        values[f"strict_{w}"]=achieved and bool(supp[t<=w+1e-7].all())
    tail=frame[t>=max(t[-1]-5,0)]
    torque=frame[[f"tau_{w}" for w in WHEELS]].to_numpy()
    speed=frame[[f"w_{w}" for w in WHEELS]].to_numpy()
    rear=frame.f_rl+frame.f_rr
    front=frame[["fl_loaded","fr_loaded"]].all(axis=1).to_numpy()
    rms=lambda x:float(np.sqrt(np.mean(np.asarray(x)**2)))
    values.update(
        pitch_rmse=rms(frame.pitch_error_deg),pitch_std=float(frame.pitch_deg.std(ddof=0)),
        pitch_rate_rms=rms(frame.pitch_rate),velocity_rms=rms(frame.vx),wheel_rms=rms(speed),
        pitch_abs_max=float(abs(frame.pitch_error_deg).max()),roll_abs_max=float(abs(frame.roll_deg).max()),
        roll_rate_rms=rms(frame.roll_rate),yaw_drift_deg=float(np.degrees(np.unwrap(np.radians(frame.yaw_deg))[-1]-
                                                                        np.unwrap(np.radians(frame.yaw_deg))[0])),
        sideways_speed_rms=rms(frame.vy),axle_asymmetry_rms_N=rms(frame.f_fl-frame.f_fr),
        torque_abs_max=float(abs(torque).max()),torque_saturated=float((abs(torque)>=5.999).mean()),
        action_rms=rms(frame.u),action_tv=float(abs(np.diff(frame.u,prepend=0.)).sum()),
        action_clip=float((abs(frame.u_raw)>1.).mean()),longest_support_s=float((duration_of_longest(supp,.02)+.02) if supp.any() else 0.),
        rear_contact_ratio=float(frame.rear_loaded.mean()),rear_max_N=float(rear.max()),
        front_dropout_edges=int((front[:-1]&~front[1:]).sum()),mean_vx=float(frame.vx.mean()),
        displacement=float(frame.x.iloc[-1]-frame.x.iloc[0]),late_vx_rms=rms(tail.vx),late_pitch_rms=rms(tail.pitch_error_deg),
        mean_action=float(frame.u.mean()),mean_ref=float(frame[[f"ref_{w}" for w in WHEELS]].to_numpy().mean()),
        return_sum=float(frame.reward.sum()), max_perturb_force_N=float(np.hypot(frame.fx,frame.fy).max()))
    if case.forces:
        start,length,fx,fy=case.forces[0]
        stop=start+length
        attempted=bool(duration>=start)
        footprint=(t>=start)&(t<=stop+2)
        recovery=(abs(frame.pitch_error_deg)<=2.)&(abs(frame.vx)<=.20)&frame.strict_support.astype(bool)&(t>=stop)
        rolling=pd.Series(recovery).rolling(50).sum().eq(50).to_numpy()
        ids=np.flatnonzero(rolling)
        values.update(force_injected=attempted,force_start_s=start,force_duration_s=length,impulse_Ns=float(np.hypot(fx,fy)*length),
                      peak_after_force_deg=float(abs(frame.pitch_error_deg[footprint]).max()) if footprint.any() else None,
                      recovered=bool(len(ids)),recovery_s=float(max(t[ids[0]]-stop-.98,0)) if len(ids) else None)
    return values


def run_batch(model_dir,group,test,cases,*,duration=60.,physics="planar",serial=None,settings=None,
              details=False,which="best",feedback=False,create_replay=False):
    options=settings or {}
    model=None if feedback or model_dir is None else read_actor(model_dir)
    settings_phi=load_config(FROZEN) if feedback else None
    envs=[make_env(test,group,duration,physics,**options) for _ in cases]
    rng=np.random.default_rng(get_protocol()["test_seed"]+7251)
    obs=np.array([e.reset(seed=310027+i,options={"case":c})[0] for i,(e,c) in enumerate(zip(envs,cases))])
    controllers=[Feedback(settings_phi) for _ in envs] if feedback else None
    logs=[[] for _ in envs]
    finals=[None]*len(envs)
    qpos=[[e.robot.data.qpos.copy()] for e in envs] if create_replay else None
    qvel=[[e.robot.data.qvel.copy()] for e in envs] if create_replay else None
    full_rows=[[] for _ in envs] if create_replay else None
    if create_replay:
        for i,e in enumerate(envs):
            start=e.robot.sample()
            start.update(raw_policy=0.,external_x_N=0.,external_y_N=0.,status="initial")
            full_rows[i].append(start)
    active=np.arange(len(envs))
    for tick in range(round(duration*FREQ)):
        if not len(active):
            break
        if model is not None:
            with torch.inference_mode():
                act=model.policy._predict(torch.from_numpy(obs[active]),deterministic=True).numpy()
        elif controllers is not None:
            act=np.array([[controllers[i].command(envs[i].robot)] for i in active],dtype=np.float32)
        elif which=="zero":
            act=np.zeros((len(active),1),dtype=np.float32)
        else:
            act=rng.uniform(-.2,.2,(len(active),1)).astype(np.float32)
        survivors=[]
        for idx,cmd in zip(active,act):
            e=envs[idx]
            obs[idx],reward,end,cut,info=e.step(cmd)
            if controllers is not None:
                controllers[idx].update(float(info["action_executed"][0]))
            logs[idx].append(sample(e,info,info["action_executed"],cmd,reward))
            if create_replay:
                qpos[idx].append(e.robot.data.qpos.copy())
                qvel[idx].append(e.robot.data.qvel.copy())
                row=e.robot.sample()
                row.update(raw_policy=float(cmd[0]),external_x_N=info["force_world"][0],
                           external_y_N=info["force_world"][1],status=info["reason"] or "rolling")
                full_rows[idx].append(row)
            if end or cut:
                finals[idx]=info
            else:
                survivors.append(idx)
        active=np.asarray(survivors,dtype=int)
    arrays=list(map(np.asarray,logs))
    record=[finish(x,result,i,cases[i]) for i,(x,result) in enumerate(zip(arrays,finals))]
    if create_replay:
        return record,arrays,[(full_rows[i],qpos[i],qvel[i],envs[i]) for i in range(len(envs))]
    return record,arrays,None


def aggregate(frame,keys):
    p=[]
    for labels,f in frame.groupby(keys,dropna=False):
        row={k:v for k,v in zip(keys,labels if isinstance(labels,tuple) else (labels,))}
        row["episodes"]=len(f)
        for name in ("success_10","success_30","success_60","strict_10","strict_30","strict_60"):
            row[name]=float(f[name].mean())
            row[name+"_count"]=int(f[name].sum())
        for field in ("pitch_rmse","velocity_rms","seconds","late_vx_rms","late_pitch_rms","mean_vx",
                      "torque_saturated","action_rms","action_tv","displacement","roll_abs_max","yaw_drift_deg",
                      "axle_asymmetry_rms_N"):
            x=f[field].to_numpy()
            row[field+"_mean"]=float(np.mean(x))
            row[field+"_median"]=float(np.median(x))
            row[field+"_p95"]=float(np.quantile(x,.95))
            if f.success_60.any():
                row[field+"_full60_mean"]=float(f[f.success_60][field].mean())
        row["failures"]=json.dumps(f.reason.value_counts().to_dict())
        seed_scores=f.groupby("training_seed").success_60.mean()
        row["train_seeds"]=int(len(seed_scores)) if not (f.training_seed==-1).all() else 0
        row["seed_success60_sd"]=float(seed_scores.std(ddof=0))
        p.append(row)
    return pd.DataFrame(p)


def transfer_job(root,dest,group,seed):
    cases,_=paired_cases(dest)
    if group=="G0":
        jobs=("true",)
        origin="feedback"
    else:
        origin=GROUPS[group][0]
        jobs=("true","learned_reference") if origin!="ideal" else ("ideal","true")
    rows,raw=[],{}
    for target in jobs:
        cp=policy_path(root,group,seed) if group!="G0" else None
        if cp and not cp.exists():
            continue
        metrics,traces,_=run_batch(cp,group,target,cases,feedback=group=="G0")
        for record in metrics:
            rows.append({"group":group,"training_seed":seed,"training_actuator":origin,"testing_actuator":target,
                         "physics":"planar","initial_protocol":"independent_v1",**record})
        for i,x in enumerate(traces):
            raw[f"{target}_{i}"]=x.astype(np.float32)
    if rows:
        name=dest/f"{group}_{seed}"
        pd.DataFrame(rows).to_csv(name.with_suffix(".csv"),index=False)
        np.savez_compressed(name.with_suffix(".npz"),columns=np.array(DATA_COLS),**raw)
        print(f"transfer {group}/{seed}: {len(rows)} episodes",flush=True)
    return rows


def replace_shared_anchors(root, dest, group, seed, spatial=False):
    """Upgrade preliminary sweeps containing the three validation geometry anchors."""
    from shutil import copy2

    stem=dest/f"{group}_{seed}"
    csv_path,npz_path=stem.with_suffix(".csv"),stem.with_suffix(".npz")
    if not csv_path.is_file() or not npz_path.is_file():
        return
    frame=pd.read_csv(csv_path)
    if "initial_protocol" in frame:
        return
    previous=dest/"preliminary_same_anchor"
    previous.mkdir(exist_ok=True)
    for path in (csv_path,npz_path):
        if not (previous/path.name).exists():
            copy2(path,previous/path.name)
    nominal,stress=paired_cases(dest)
    cp=None if group=="G0" else policy_path(root,group,seed)
    with np.load(npz_path) as old_data:
        traces={field:old_data[field] for field in old_data.files}
    key="scenario" if spatial else "testing_actuator"
    frame[key]=frame[key].astype(str).str.lower()
    blocks=[]
    for label,z in frame.groupby(key,sort=False):
        test="true" if spatial else label
        starts=stress if spatial and label=="spatial_perturbations" else nominal
        rows,logs,_=run_batch(cp,group,test,starts[:3],physics="3d" if spatial else "planar",feedback=group=="G0")
        descriptor=z.iloc[0].to_dict()
        for record in rows:
            record.update({field:descriptor[field] for field in (
                ("group","training_seed","scenario","testing_actuator") if spatial else
                ("group","training_seed","training_actuator","testing_actuator","physics"))})
        blocks.extend((pd.DataFrame(rows),z[z.case_id>=3]))
        for i,log in enumerate(logs):
            traces[f"{label}_{i}"]=log.astype(np.float32)
    final=pd.concat(blocks,ignore_index=True).sort_values([key,"case_id"],kind="stable")
    final["initial_protocol"]="independent_v1"
    np.savez_compressed(npz_path,**traces)
    final.to_csv(csv_path,index=False)
    print(f"{dest.name} {group}/{seed}: 3 independent replacements per scenario",flush=True)


def transfer_summary(dest):
    files=sorted(dest.glob("G*_*.csv"))+sorted(dest.glob("H10_*.csv"))
    if not files:
        raise RuntimeError("No held-out transfer tables")
    frame=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    frame["testing_actuator"] = frame.testing_actuator.astype(str).str.lower()
    frame.to_csv(dest/"episodes.csv",index=False)
    aggregate(frame,["group","training_actuator","testing_actuator","training_seed"]).to_csv(dest/"by_seed.csv",index=False)
    group=aggregate(frame,["group","training_actuator","testing_actuator"])
    group.to_csv(dest/"matrix.csv",index=False)
    return group
