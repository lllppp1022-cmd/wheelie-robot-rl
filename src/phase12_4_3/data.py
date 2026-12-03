"""Causal True Synthetic instrumented replays on new trajectory-level splits."""
from dataclasses import asdict
from functools import lru_cache
from time import perf_counter

import mujoco
import numpy as np
import pandas as pd
import torch

from ..phase12_4_2.model_audit import COLUMNS, matched
from ..phase12_4_1.capture import COLUMNS as TRACK
from ..phase12_4_1.coordination import play
from ..phase12_4.plant import Start, baseline_actions, frame, make_plant
from ..phase12_2.dataset import data_dir, load_episodes
from ..phase12_2.learning import simultaneous
from .common import *

GROUPS=tuple("D"+str(i) for i in range(2,12))


def excitation(category,rng,n):
    amp=np.array([.10,.25,.50,.75,.90,1.])
    lengths=[3,5,10,15,25,50,100]
    if category=="D5":
        t=np.arange(n)*.02
        return np.clip(.72*np.sin(2*np.pi*(rng.uniform(.18,.55)*t+.09*t*t)+rng.uniform(-3,3))
                       +.34*np.sin(2*np.pi*rng.uniform(1.2,3.6)*t),-1,1)
    values=[]
    sign=rng.choice([-1,1])
    while len(values)<n:
        if category=="D3":
            sign=-sign
            u=sign*rng.choice(amp[2:])
        elif category=="D2":
            u=0 if len(values) and values[-1]!=0 else rng.choice([-1,1])*rng.choice(amp)
        else:
            u=rng.uniform(-1,1)
        values.extend([u]*int(rng.choice(lengths)))
    return np.array(values[:n])


def collect_one(job):
    group,index,split=job
    torch.set_num_threads(1)
    gid=int(group[1:])
    seed=124300000+gid*1000+index
    uid=f"{group}_{seed}"
    file=folder(DATA/"raw")/(uid+".npz")
    info=file.with_suffix(".json")
    if file.exists() and info.exists():
        return load_config(info)
    rng=np.random.default_rng(seed)
    start=Start(speed=float(rng.uniform(-.062,.062)))
    rule=get_guard(PREVIOUS)
    source="excitation"
    reason="time_limit"
    actor_seed=SEEDS[index%3]
    native="true" if (index//3)%2 else "learned_reference"
    switch=None
    command_source="true"
    t0=perf_counter()
    if gid<=5:
        commands=excitation(group,rng,int(rng.integers(145,360)))
    else:
        mode="learned_reference" if gid==8 else native
        if gid==8:
            actor_seed=73
        actor=original(mode,actor_seed) if gid==6 else ready(OLD,mode,actor_seed)
        source=actor.relative_to(ROOT).as_posix()
        cap=capture(mode,actor_seed)
        command_source="true" if gid==8 or index%2 else mode
        baseline=gid==9 and index%4==0
        if baseline:
            source="B0"
        results,traces,_=play(command_source,[start],None if baseline else evaluator(actor),
                None if baseline else evaluator(cap),rule,baseline=baseline,duration=3. if gid!=11 else 9.)
        tr=traces[0]
        commands=tr[1:,TRACK.index("u")]
        switch=results[0].get("switch_s")
        reason=results[0]["reason"]
    table=matched("true",start,commands,rule,seed,switch)
    if switch is not None:
        table.loc[(table.time>switch+2)&(table.front>0)&(table.rear==0),"phase"]=7
    # Instrument a second real integration at physical rate for task contact transitions.
    events=[]
    if gid in (9,10):
        plant=make_plant("true","planar",start,seed=seed)
        r=plant.robot
        for u in commands:
            r.control(float(u))
            for _ in range(r.substeps):
                mujoco.mj_step(r.model,r.data)
                events.append((r.data.time,r.data.ncon,r.data.qpos[2],r.data.qvel[2]))
            mujoco.mj_forward(r.model,r.data)
    a=table.to_numpy(dtype=np.float32)
    np.savez_compressed(file,rows=a,columns=np.array(COLUMNS),command=commands,
                        previous_command=np.r_[0,commands[:-1]],events_500hz=np.asarray(events,dtype=np.float32).reshape(-1,4))
    row=dict(trajectory_id=uid,episode_id=uid,source_type=group,source_policy=source,source_seed=actor_seed,
             seed=seed,actuator_backend="true",command_backend=command_source,split=split,
             test_set="C" if split=="test" and index%2 else "B" if split=="test" else "",
             rows=len(a),switch_s=switch,failure_reason=reason,failed=reason not in ("time_limit","swing_timeout") or reason=="swing_timeout",
             elapsed_s=perf_counter()-t0,aux_ticks=len(events),start=asdict(start))
    write_json(info,row)
    return row


def jobs():
    for g in GROUPS:
        perm=np.random.default_rng(124313+int(g[1:])).permutation(60)
        for pos,index in enumerate(perm):
            yield g,int(index),"train" if pos<42 else "validation" if pos<51 else "test"


def collect(execute):
    t=perf_counter()
    rows=execute(collect_one,list(jobs()))
    idx=pd.DataFrame(rows)
    idx.to_csv(DATA/"trajectory_index.csv",index=False)
    for split,df in idx.groupby("split"):
        df.to_csv(DATA/(split+"_trajectories.csv"),index=False)
    write_json(DATA/"dataset_manifest.json",dict(trajectories=len(idx),samples=int(idx.rows.sum()),
        physical_dt=.002,control_dt=.02,seconds=perf_counter()-t,sha256={r["trajectory_id"]:digest(DATA/"raw"/(r["trajectory_id"]+".npz")) for r in rows},
        input=["command","pre_ref"],label="ref",prehistory="zero command and reset reference",
        event_columns=["time","ncon","pitch_rad","pitch_rate"],source_sha256=digest(Path(__file__)),
        true_config=load_config(OUT/"freeze_manifest.json")["true_actuator"],mechanics=load_config(OUT/"freeze_manifest.json")["mechanics"]))
    print("New trajectories / ticks",len(idx),idx.rows.sum(),flush=True)


def sequences(split,expanded=True):
    old=[(m["id"],*simultaneous(a,"B"),"A") for m,a in load_episodes(data_dir(ROOT,"full"),split)]
    if not expanded:
        return old
    idx=pd.read_csv(DATA/(split+"_trajectories.csv"))
    for row in idx.itertuples():
        with np.load(DATA/"raw"/(row.trajectory_id+".npz")) as z:
            arr=z["rows"]
        def channel(name):
            return arr[:,[COLUMNS.index(f"{name}_{j}") for j in range(4)]]
        seq=np.stack([channel("command"),channel("pre_ref")],axis=-1)
        old.append((row.trajectory_id,seq,channel("ref"),row.test_set if split=="test" else "dynamic"))
    return old
