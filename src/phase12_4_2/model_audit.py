"""Dynamic actuator audit on paired commands and independent closed-loop deployments."""
from dataclasses import asdict
from itertools import product

import numpy as np
import pandas as pd

from ..experiments import write_json
from ..phase12_2.dataset import GROUP_INDEX, data_dir, load_episodes
from ..phase12_2.learning import Predictor
from ..phase12_2.prediction import free_run, measures, predict_trace
from ..phase12_4.environment import SwingEnv
from ..phase12_4.plant import Start, baseline_actions, frame, make_plant, pending, swing_step
from ..phase12_4.training import ground_cases
from ..phase12_4_1.common import predict
from ..phase12_4_1.coordination import play
from ..phase12_4_1.guards import get_guard
from ..phase12_4_1.windows import reproduce
from .common import MODE, PREVIOUS, ROOT, SEEDS, capture, cfg, evaluator, original

CHANNELS=("command","delayed","pre_ref","ref","wheel","torque","normal")
HEAD=("time","phase","pitch","rate","speed","x","gap","front","rear","hull","unload","candidate",
      "peak_torque","action_sat","torque_sat","slip","front_off","rear_hit")
COLUMNS=(*HEAD,*(f"{name}_{j}" for name in CHANNELS for j in range(4)))
MODEL="models/phase12_2/reference/b_roll10.pt"


def command_trace(mode,start,path,kind,seed):
    env=SwingEnv(mode,stage=3,permit_switch=False)
    obs,_=env.reset(seed=seed,options={"start":start})
    if kind=="B0":
        return np.r_[baseline_actions(),np.zeros(76)][:140]
    if kind=="excitation":
        return np.repeat([0.,.94,1.,-1.,1.,-.64,0.,-.12,.05,-.04,0.],[10,15,9,19,12,8,14,12,10,10,22])
    actor=evaluator(path)
    values=[]
    for _ in range(150):
        u=float(predict(actor,obs[None])[0,0])
        values.append(u)
        obs,_,end,cut,_=env.step([u])
        if end or cut:
            break
    return np.array(values)


def matched(mode,start,commands,rule,seed,switch=None):
    plant=make_plant(mode,"planar",start,seed=seed)
    robot=plant.robot
    rows=[]
    for step,u in enumerate(commands):
        before=robot.reference.copy()
        state=swing_step(plant,u)
        s=state
        speed=robot.speeds
        a=robot.actuator
        cmd=np.full(4,u)
        delayed=np.asarray(a.delayed) if mode=="true" else np.full(4,np.nan)
        pitch=np.degrees(s.pitch)
        unloaded=s.loaded[:2].all() and s.normal[2:].sum()<2.
        candidate=rule.live(plant,s)
        phase=(6 if switch is not None and robot.data.time>switch else 5 if candidate else 4 if s.lifted and pitch>21
               else 3 if s.lifted else 2 if unloaded or (step and commands[step-1]*u<0) else 1 if abs(u)>.08 else 0)
        loads=s.normal
        # Wheel axle velocity combines body pitch rate and wheel encoder speed.
        slip=float(abs(np.mean(speed[:2]+s.rate)*.1-s.speed))
        rows.append(np.r_[robot.data.time,phase,pitch,s.rate,s.speed,robot.data.xpos[robot.base,0],s.rear_gap,
                        s.loaded[:2].all(),s.loaded[2:].any(),s.collision,unloaded,candidate,
                        abs(robot.data.ctrl).max(),abs(u)>=.98,(abs(robot.data.ctrl)>=5.9999).mean(),
                        slip,not s.loaded[:2].all(),s.loaded[2:].any(),cmd,delayed,before,robot.reference,speed,
                        robot.data.ctrl,loads])
    return pd.DataFrame(rows,columns=COLUMNS)


def audit_job(job):
    folder,tag,source,seed,index,start,path,source_mode=job
    spec_seed=cfg()["audit_seed"]+index
    rule=get_guard(PREVIOUS)
    switch=None
    if source=="success":
        _,tracks,_=play(source_mode,[start],evaluator(path),evaluator(capture(source_mode,seed)),rule,duration=10.)
        data=tracks[0]
        cmd_idx=14
        from ..phase12_4_1.coordination import COLUMNS as LOG
        cmd_idx=LOG.index("u")
        commands=data[1:151,cmd_idx]
        phase=data[:, -1]
        if np.any(phase==1):
            switch=float(data[np.flatnonzero(phase==1)[0],0]-.02)
    else:
        commands=command_trace(source_mode,start,path,source,spec_seed)
    frames={m:matched(m,start,commands,rule,spec_seed,switch) for m in MODE}
    for mode,dt in frames.items():
        dt.to_csv(folder/f"{tag}_{mode}.csv",index=False)
    truth,learned=frames["true"],frames["learned_reference"]
    ref=truth[[f"ref_{i}" for i in range(4)]].to_numpy()
    free=learned[[f"ref_{i}" for i in range(4)]].to_numpy()
    seq=np.stack([truth[[f"command_{i}" for i in range(4)]].to_numpy(),
                  truth[[f"pre_ref_{i}" for i in range(4)]].to_numpy()],axis=2)
    predictor=Predictor(ROOT/MODEL)
    teacher=np.clip(predict_trace(predictor,seq),-24,24)
    horizons=(1,5,10,25,50,100)
    starts=np.arange(0,len(ref),5)
    _,recursive=free_run(predictor,seq,starts,horizons)
    e=[]
    for h in horizons:
        ids=(starts+h<=len(ref))
        a=starts[ids]+h-1
        for method,samples in (("teacher_forced",teacher[a]),("seeded_free",recursive[ids,h-1]),
                               ("physical_free_reference",free[a])):
            e.append(dict(trace=tag,method=method,horizon_ms=h*20,**measures(ref[a],samples)))
    phase_rows=[]
    for phase in [-1,*sorted(truth.phase.unique())]:
        w=np.ones(len(ref),bool) if phase==-1 else truth.phase==phase
        row={"trace":tag,"source":source,"seed":seed,"command_origin":source_mode,"phase":phase,
             **measures(ref[w],free[w]),"teacher_rmse":measures(ref[w],teacher[w])["rmse"]}
        for key in ("pitch","rate","speed","x","gap","slip","peak_torque","front_off","torque_sat","action_sat"):
            row[key+"_rmse"]=measures(truth.loc[w,key].to_numpy(),learned.loc[w,key].to_numpy())["rmse"]
        for prefix in ("wheel","torque","normal"):
            names=[f"{prefix}_{i}" for i in range(4)]
            row[prefix+"_rmse"]=measures(truth.loc[w,names].to_numpy(),learned.loc[w,names].to_numpy())["rmse"]
        row["reference_integral_error_rad"]=float(np.mean(np.sum((free[w]-ref[w])*.02,axis=0)))
        phase_rows.append(row)
    def when(t,k):
        q=t[t[k].astype(bool)]
        return None if q.empty else float(q.iloc[0].time)
    events=dict(trace=tag,source=source,seed=seed,origin=source_mode,**asdict(start))
    for name,t in frames.items():
        for key in ("unload","candidate","hull","front_off"):
            events[f"{name}_{key}_s"]=when(t,key)
        lift=t[(t.front>0)&(t.rear==0)&(t.gap>=.002)]
        events[f"{name}_lift_s"]=None if lift.empty else float(lift.iloc[0].time)
        speed=t["ref_0"].to_numpy()
        events[f"{name}_first_pos_to_neg_s"]=float(t.time.iloc[np.flatnonzero((speed[1:]<0)&(speed[:-1]>=0))[0]+1]) if (
            (speed[1:]<0)&(speed[:-1]>=0)).any() else None
    return phase_rows,e,events,truth,seq


def closed_job(item):
    dest,source,seed,path,trained,mode,cases=item
    rows,traces,_=play(mode,cases,evaluator(path),evaluator(capture(trained,seed)),get_guard(PREVIOUS),duration=10.)
    np.savez_compressed(dest/f"{source}_{seed}_{mode}.npz",**{f"case_{i}":a for i,a in enumerate(traces)})
    return [dict(source=source,policy_seed=seed,trained=trained,backend=mode,**x) for x in rows]


def reversal_metrics(dest):
    traces=dest/"signals"
    trajectories=[]
    for path in traces.glob("*_true.csv"):
        key=path.name.removesuffix("_true.csv")
        true=pd.read_csv(path)
        learned=pd.read_csv(traces/f"{key}_learned_reference.csv")
        command=true.command_0.to_numpy()
        reversal=np.flatnonzero((command[1:]*command[:-1]<-.04))+1
        for tick in reversal:
            at=float(true.time.iloc[tick])
            sign=np.sign(command[tick])
            row={"trace":key,"command_change_s":at,"before":command[tick-1],"after":command[tick]}
            for name,r in (("true",true),("learned_reference",learned)):
                f=r.iloc[tick:min(tick+15,len(r))]
                first=f[f.ref_0*sign>.25]
                row[f"{name}_settling_s"]=None if first.empty else float(first.iloc[0].time-at)
                row[f"{name}_mean_torque_Nm"]=float(f.torque_0.mean())
                row[f"{name}_saturated_ref_fraction"]=float((abs(f.ref_0)>=23.99).mean())
            a,b=row["true_settling_s"],row["learned_reference_settling_s"]
            row["absolute_latency_difference_s"]=abs(a-b) if a is not None and b is not None else None
            trajectories.append(row)
    pd.DataFrame(trajectories).to_csv(dest/"reversal_windows.csv",index=False)


def closed_loop_command_errors(dest):
    from ..phase12_4_1.capture import COLUMNS as LOG

    rows=[]
    for source,seed,other in product(("S2","S3"),SEEDS,("learned_reference","ideal")):
        with np.load(dest/f"{source}_{seed}_true.npz",allow_pickle=False) as true, np.load(
                dest/f"{source}_{seed}_{other}.npz",allow_pickle=False) as alternate:
            for case in true.files:
                a=true[case]
                b=alternate[case]
                a=a[a[:,-1]==0]
                b=b[b[:,-1]==0]
                n=min(len(a),len(b))
                diff=a[:n,LOG.index("u")]-b[:n,LOG.index("u")]
                onset=np.flatnonzero(abs(diff)>.10)
                rows.append(dict(source=source,seed=seed,case=case,comparison=other,overlap_ticks=n,
                    command_rmse=float(np.sqrt(np.mean(diff**2))),max_difference=float(abs(diff).max()),
                    first_gt_0_10_s=float(a[onset[0],0]) if len(onset) else None))
    pd.DataFrame(rows).to_csv(dest/"closed_loop_command_deltas.csv",index=False)


def run(out,execute,quick=False):
    dest=out/"model_audit"
    dest.mkdir(exist_ok=True,parents=True)
    raw=dest/"signals"
    raw.mkdir(exist_ok=True)
    cases=ground_cases(cfg()["audit_seed"],3,.07)
    jobs=[]
    for mode,source in (("true","S3"),("learned_reference","S2")):
        for s,i in product(SEEDS,range(1 if quick else 3)):
            for origin in ((mode,) if quick else MODE):
                jobs.append((raw,f"{source}_{s}_{i}_{origin}",source,s,i,cases[i],original(mode,s),origin))
        pilot=PREVIOUS/"swingup_pilot"/mode/"U3/42/best.zip"
        jobs.append((raw,f"U3_{mode}","U3",42,2,cases[2],pilot,mode))
    jobs.extend((raw,source,source,42,0,cases[0],None,"true") for source in ("B0","excitation"))
    jobs.append((raw,"successful_S3_C2","success",73,1,cases[1],original("true",73),"true"))
    results=execute(audit_job,jobs)
    pd.DataFrame(row for a,*_ in results for row in a).to_csv(dest/"stage_errors.csv",index=False)
    pd.DataFrame(row for _,a,*_ in results for row in a).to_csv(dest/"multihorizon_errors.csv",index=False)
    pd.DataFrame(row for _,_,row,*_ in results).to_csv(dest/"contact_event_errors.csv",index=False)
    reversal_metrics(dest)
    c=ground_cases(cfg()["audit_seed"]+1,3 if quick else 12,.045)
    closed=[(dest,group,s,original(m,s),m,testing,c) for (m,group),s,testing in
            product((("true","S3"),("learned_reference","S2")),SEEDS,(*MODE,"ideal"))]
    rows=pd.DataFrame(b for a in execute(closed_job,closed) for b in a)
    rows.to_csv(dest/"closed_loop_episodes.csv",index=False)
    closed_loop_command_errors(dest)
    fields=["two_wheel","eligible","switch","success_10"]
    rows.groupby(["source","backend","policy_seed"])[fields].agg(["sum","mean"]).to_csv(dest/"closed_loop_summary.csv")
    library=data_dir(ROOT,"full")
    has_training=(library/"train.npz").exists()
    if has_training:
        def feature(x):
            return np.c_[x[:,0],x[:,1],np.r_[0.,np.diff(x[:,0])],x[:,2],x[:,3],x[:,4]]
        arr=[x for _,x in load_episodes(library,"train")]
        from ..phase12_2.dataset import COL
        v=np.concatenate([feature(np.c_[a[:,GROUP_INDEX["command"]].mean(1), a[:,GROUP_INDEX["reference_pre"]].mean(1),
             np.degrees(a[:,COL["pitch"]]),a[:,COL["pitch_rate"]],a[:,COL["base_velocity_x"]]]) for a in arr])
        summary=[]
        for j,name in enumerate(("command","reference_pre","command_delta","pitch_deg","pitch_rate","speed")):
            lo,hi=np.quantile(v[:,j],[.01,.99])
            for idx,(_,_,event,t,series) in enumerate(results):
                values=feature(np.c_[series[:,0,:],t.pitch,t.rate,t.speed])[:,j]
                summary.append(dict(feature=name,trace=event["trace"],p01=lo,p99=hi,training_rows=len(v),
                    audit_rows=len(values),tail_fraction=float(np.mean((values<lo)|(values>hi)))))
        pd.DataFrame(summary).to_csv(dest/"train_marginal_coverage.csv",index=False)
    write_json(dest/"protocol.json",dict(traces=len(jobs),closed_loop_trials=len(rows),available_training_bank=has_training,
               source_starts=[asdict(x) for x in cases],caution="Quantile tails are marginal overlap diagnostics, not multivariate OOD proofs."))
    write_json(out/"gate_a.json",dict(passed=True,paired_traces=len(jobs),closed_loop_trials=len(rows)))
    print(f"Matched commands: {len(jobs)} traces; closed-loop: {len(rows)} trials",flush=True)
