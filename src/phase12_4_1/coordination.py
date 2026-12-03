"""A single causal switch between two independent actors, with paired benchmarks."""
from collections import deque
from dataclasses import asdict, dataclass, field
from itertools import product

import numpy as np
import pandas as pd

from ..experiments import write_json
from ..model import ROOT
from ..phase12_3.evaluation import policy_path
from ..phase12_4.environment import SwingEnv
from ..phase12_4.evaluation import checkpoint
from ..phase12_4.plant import DT, baseline_actions, feedback_from, g2_observation
from ..phase12_4.training import ground_cases
from .capture import CaptureEnv, COLUMNS, pack, result, style_for
from .capture_study import chosen_checkpoint
from .common import MODE, SEEDS, digest, evaluator, new_path, predict, protocol
from .guards import Latch, get_guard


@dataclass(eq=False)
class Episode:
    swing: SwingEnv
    obs: np.ndarray
    latch: Latch
    history: deque
    stat: dict = field(default_factory=dict)
    actions: list = field(default_factory=list)
    trace: list = field(default_factory=list)
    post: list = field(default_factory=list)
    replay: list = field(default_factory=list)
    capture: CaptureEnv|None = None
    feedback: object = None
    before: tuple = ()
    switch_x: float = 0.


def save_frame(ep,skill,reason="rolling",full=False,info=None):
    r=ep.swing.robot
    if info is None:
        s=ep.swing.s
        trace=np.r_[r.data.time,np.degrees(s.pitch-ep.swing.plant.target),s.rate,s.speed,r.data.xpos[r.base,0],
                    r.command[0],s.lifted,s.normal,r.reference,r.speeds,r.data.ctrl]
    else:
        trace=pack(ep.capture.plant,info)
    ep.trace.append(np.r_[trace,1 if skill=="capture" else 0])
    if full:
        data=r.sample()
        data.update(skill=skill,status=reason,external_x_N=float(r.data.xfrc_applied[r.base,0]),
                    external_y_N=float(r.data.xfrc_applied[r.base,1]))
        ep.replay.append((data,r.data.qpos.copy(),r.data.qvel.copy()))


def play(mode,cases,actor,capture_actor,rule,*,layout="planar",duration=60.,baseline=False,record=False,
         plant_options=None,force_after=None):
    style="Current" if baseline else style_for(capture_actor)
    buffer=protocol()["short_history"]+1
    trials=[]
    for j,s in enumerate(cases):
        swing=SwingEnv(mode,layout,stage=3,permit_switch=False,**(plant_options or {}))
        obs,_=swing.reset(seed=41411+j,options={"start":s})
        ep=Episode(swing,obs,Latch(rule),deque(maxlen=buffer))
        ep.history.append(g2_observation(swing.plant,swing.measurement))
        save_frame(ep,"swing",full=record)
        trials.append(ep)
    waiting=trials.copy()
    capture_trials=[]
    commands=baseline_actions()
    for k in range(max(ep.swing.limit for ep in trials)):
        if not waiting:
            break
        if baseline:
            raw=np.full(len(waiting),commands[k] if k<len(commands) else 0.)
        else:
            raw=predict(actor,np.stack([x.obs for x in waiting]))[:,0]
        following=[]
        for ep,u in zip(waiting,raw):
            e=ep.swing
            ep.actions.append(float(u))
            ep.obs,_,end,cut,info=e.step([u])
            save_frame(ep,"swing",info["reason"] or "rolling",record)
            ep.history.append(g2_observation(e.plant,e.measurement))
            switch=not end and not cut and ep.latch.step(e.plant,e.s)
            if baseline:
                switch=not end and not cut and k+1==len(commands)
            if not (switch or end or cut):
                following.append(ep)
                continue
            ep.stat=e.episode_metrics()
            ep.stat.update(eligible=ep.latch.first_candidate_s is not None,switch=False,wait_s=None,
                           reason=info["reason"] or "swing_timeout",failed_stage="swing",seconds=0.,
                           **{key:False for key in ("success_2","success_10","success_30","success_60",
                                                   "strict_10","strict_60","low_speed_10")})
            if switch:
                r=e.robot
                if force_after is not None:
                    from dataclasses import replace
                    at,span,x,y=force_after
                    e.plant.case=replace(e.plant.case,forces=(*e.plant.case.forces,(r.data.time+at,span,x,y)))
                ep.capture=CaptureEnv(mode,style=style,physics=layout)
                ep.obs=ep.capture.attach(e.plant,duration,ep.history,e.measurement)
                ep.before=(float(r.command[0]),r.reference.copy(),r.data.ctrl.copy())
                ep.switch_x=float(r.data.xpos[r.base,0])
                if baseline:
                    ep.feedback=feedback_from(ep.actions)
                ep.stat.update(switch=True,switch_s=float(r.data.time),handover_pitch=np.degrees(e.s.pitch),
                               handover_rate=e.s.rate,handover_speed=e.s.speed,
                               wait_s=(r.data.time-ep.latch.first_candidate_s) if ep.latch.first_candidate_s is not None else None)
                if record:
                    ep.replay[-1][0]["status"]="HANDOVER"
                capture_trials.append(ep)
        waiting=following
    active=capture_trials
    for k in range(round(duration/DT)):
        if not active:
            break
        if baseline:
            raw=[e.feedback.command(e.swing.robot) for e in active]
        else:
            raw=predict(capture_actor,np.stack([e.obs for e in active]))[:,0]
        following=[]
        for ep,u in zip(active,raw):
            ep.obs,_,end,cut,info=ep.capture.step([u])
            if ep.feedback is not None:
                ep.feedback.update(float(u))
            save_frame(ep,"capture",info["reason"] or "rolling",record,info)
            ep.post.append(ep.trace[-1][:-1])
            if k==0:
                old,reference,torque=ep.before
                r=ep.swing.robot
                ep.stat.update(action_jump=abs(u-old),reference_jump=float(abs(r.reference-reference).max()),
                               torque_jump=float(abs(r.data.ctrl-torque).max()))
            if end or cut:
                ep.stat.update(**result(np.asarray(ep.post),info["reason"],(k+1)*DT),
                               failed_stage="" if cut else "capture")
            else:
                following.append(ep)
        active=following
    return [dict(case_id=i,**ep.stat) for i,ep in enumerate(trials)],[
                np.asarray(ep.trace,dtype=np.float32) for ep in trials],trials if record else []


def setup_job(item):
    out,name,trained,testing,seed,cp_seed,swing_path,capture_path,rule,starts,layout,duration,tag,*conditions=item
    if swing_path is None and name!="B0":
        return
    swing_model=None if swing_path is None else evaluator(swing_path)
    capture_model=None if capture_path is None else evaluator(capture_path)
    options,force=conditions if conditions else (None,None)
    reports,traces,_=play(testing,starts,swing_model,capture_model,rule,layout=layout,duration=duration,
                        baseline=name=="B0",plant_options=options,force_after=force)
    data=[dict(combo=name,train_actuator=trained,test_actuator=testing,seed=seed,capture_seed=cp_seed,
              guard=rule.name,variant=tag,layout=layout,swing_checkpoint=digest(swing_path) if swing_path else "fixed",
              capture_checkpoint=digest(capture_path) if capture_path else "feedback",**row) for row in reports]
    key=f"{name}_{trained}_{testing}_{seed}_{cp_seed}_{tag}_{layout}"
    pd.DataFrame(data).to_csv(out/f"{key}.csv",index=False)
    np.savez_compressed(out/f"{key}.npz",columns=np.array([*COLUMNS,"phase"]),
                        **{f"case_{j}":x for j,x in enumerate(traces)})
    print(f"{name}/{trained}->{testing}/{seed}/{tag}: {sum(r['success_60'] for r in reports)} complete 60 s",flush=True)
    return data


def confirmed_replacement(root,out,execute):
    from ..model import load_config
    info=load_config(out/"capture_confirmation/gate_b_replication.json")["tests"]["learned_reference"]
    if not info["passed"]:
        return
    rankings=load_config(out/"capture_evaluation/frozen_selection.json")["validation_group_ranking_winner"]
    folder=out/"coordination_confirmed_capture"
    folder.mkdir(exist_ok=True)
    starts=ground_cases(protocol()["test_seed"]+1907,protocol()["task_eval_cases"],.045)
    write_json(folder/"formal_initial_conditions.json",{"seed":protocol()["test_seed"]+1907,
               "starts":[asdict(s) for s in starts],"shared_initial_conditions_across_cells":True})
    plans=[]
    for row in rankings["learned_reference"]["seeds"]:
        seed=row["seed"]
        for test in ("learned_reference","true"):
            for name,path in (("A",policy_path(ROOT,"G2",seed)),("B",root/row["checkpoint"])):
                plans.append((folder,name,"learned_reference",test,seed,seed,checkpoint(ROOT,"S2",seed),
                              path,get_guard(out),starts,"planar",60.,"common"))
    execute(setup_job,plans)
    summarize_matrix(folder)


def cross_seed_diagnostic(root,out,execute):
    from ..model import load_config
    rankings=load_config(out/"capture_evaluation/frozen_selection.json")["validation_group_ranking_winner"]
    folder=out/"coordination_cross_seed"
    folder.mkdir(exist_ok=True)
    starts=ground_cases(protocol()["test_seed"]+1907,protocol()["task_eval_cases"],.045)
    write_json(folder/"paired_starts.json",{"seed":protocol()["test_seed"]+1907,"starts":[asdict(s) for s in starts],
               "reuse":"Correlated combinations of existing policies; same terrain and initial cases"})
    plans=[]
    for mode,source in (("learned_reference","S2"),("true","S3")):
        selected=rankings[mode]
        for seed,row in product(SEEDS,selected["seeds"]):
            name=source+"+"+selected["group"]
            plans.append((folder,name,mode,"true",seed,row["seed"],checkpoint(ROOT,source,seed),
                          root/row["checkpoint"],get_guard(out),starts,"planar",60.,"common"))
    execute(setup_job,plans)
    summarize_matrix(folder)


def summ(rows,keys):
    table=[]
    for names,x in rows.groupby(keys,as_index=False):
        names=names if isinstance(names,tuple) else [names]
        result=dict(zip(keys,names))
        result["episodes"]=len(x)
        for k in ("rear_unload","two_wheel","eligible","switch","success_2","success_10","success_30","success_60",
                  "strict_60","low_speed_10"):
            result[k]=int(x[k].sum())
            result["rate_"+k]=float(x[k].mean())
        for metric in ("tail_velocity_rms","abs_displacement_m","travel_m","positive_work_j",
                       "absolute_work_j","pitch_rms_deg","action_jump","reference_jump","torque_jump","handover_rate",
                       "handover_pitch","handover_speed","wait_s","rear_lift_s","switch_s"):
            if metric in x.columns:
                values=x[metric]
                result[metric+"_median"]=values.median()
                result[metric+"_success_median"]=x[x.success_10][metric].median()
                result[metric+"_failure_median"]=x[~x.success_10][metric].median()
        result["conditional_capture"]=x.success_10.sum()/max(1,x.switch.sum())
        result["conditional_60"]=x.success_60.sum()/max(1,x.success_10.sum())
        result["failures"]=repr(x.reason.value_counts().to_dict())
        table.append(result)
    return pd.DataFrame(table)


def full_matrix(root,out,execute,*,skip=False,quick=False,layout="planar",guard_set=("common","validated","sensor"),
                selected_seed=None,capture_seed=None,override=None,pilot=False):
    folder=out/("coordination_pilot" if pilot else "coordination" if layout=="planar" else "spatial")
    folder.mkdir(parents=True,exist_ok=True)
    n=5 if quick else protocol()["task_eval_cases"]
    starts=ground_cases(protocol()["test_seed"]+1907,n,.045)
    write_json(folder/"formal_initial_conditions.json",{"seed":protocol()["test_seed"]+1907,"starts":[asdict(s) for s in starts],
             "shared_initial_conditions_across_cells":True})
    jobs=[]
    from ..model import load_config
    available=load_config(out/"capture_evaluation/frozen_selection.json")["selected"]
    seeds=(selected_seed,) if selected_seed is not None else SEEDS
    for mode,seed,v in product(MODE,seeds,guard_set):
        if mode not in available:
            continue
        cap_seed=capture_seed or seed
        prefix="" if mode=="learned_reference" else "T-"
        group="S2" if mode=="learned_reference" else "S3"
        frozen=checkpoint(ROOT,group,seed)
        origin=policy_path(ROOT,"G2",cap_seed)
        capture=chosen_checkpoint(root,out,mode,cap_seed)
        learned=(out/"swingup_pilot"/mode/"U3"/str(seed)/"best.zip" if pilot else
                 override or new_path(root,"swingup","U3",mode,seed))
        all_cells=(("A",frozen,origin,False),("B",frozen,capture,True),
                   ("C",learned,origin,False),("D",learned,capture,True))
        for cell,swing,cap,is_new in all_cells:
            if cell in ("C","D") and not swing.with_name("run.json").exists():
                continue
            rule=get_guard(out,v,is_new)
            for testing in (("true","learned_reference") if mode=="learned_reference" and cell in ("A","B","D") and v=="common"
                            else ("true",)):
                name=prefix+cell
                key=f"{name}_{mode}_{testing}_{seed}_{cap_seed}_{v}_{layout}"
                if skip and (folder/f"{key}.csv").exists() and (folder/f"{key}.npz").exists():
                    continue
                jobs.append((folder,name,mode,testing,seed,cap_seed,swing,cap,rule,starts,layout,10. if quick else 60.,v))
    if not skip or not (folder/f"B0_fixed_true_-1_-1_common_{layout}.csv").exists():
        jobs.append((folder,"B0","fixed","true",-1,-1,None,None,get_guard(out),starts,layout,10. if quick else 60.,"common"))
    execute(setup_job,jobs)
    return summarize_matrix(folder)


def summarize_matrix(folder):
    names=("episodes.csv","summary.csv","by_seed.csv","contributions.csv","capture_replacement_effect.csv")
    csvs=[f for f in folder.glob("*.csv") if f.name not in names]
    rows=pd.concat([pd.read_csv(f,dtype={"train_actuator":str,"test_actuator":str}) for f in csvs],ignore_index=True)
    rows["train_actuator"]=rows.train_actuator.str.lower()
    rows["test_actuator"]=rows.test_actuator.str.lower()
    rows.to_csv(folder/"episodes.csv",index=False)
    fields=["combo","train_actuator","test_actuator","layout","variant","guard"]
    stats=summ(rows,fields)
    stats.to_csv(folder/"summary.csv",index=False)
    seeds=summ(rows,[*fields,"seed","capture_seed"])
    seeds.to_csv(folder/"by_seed.csv",index=False)
    contrast=[]
    replacement=[]
    for mode,prefix in (("learned_reference",""),("true","T-")):
        eligible=rows[(rows.variant=="common")&(rows.train_actuator==mode)&(rows.test_actuator=="true")]
        for horizon in (10,30,60):
            m=eligible.groupby("combo")[f"success_{horizon}"].mean()
            if all(prefix+c in m for c in ("A","B")):
                replacement.append(dict(backend=mode,horizon_s=horizon,delta_pp=100*(m[prefix+"B"]-m[prefix+"A"])))
            if all(prefix+c in m for c in ("A","B","C","D")):
                a,b,c,d=[float(m[prefix+label]) for label in "ABCD"]
                contrast.append({"backend":mode,"horizon_s":horizon,"capture_pp":100*(b-a),
                      "swing_up_pp":100*(c-a),"both_pp":100*(d-a),"interaction_pp":100*(d-c-b+a)})
    pd.DataFrame(replacement).to_csv(folder/"capture_replacement_effect.csv",index=False)
    pd.DataFrame(contrast,columns=["backend","horizon_s","capture_pp","swing_up_pp","both_pp","interaction_pp"]).to_csv(
              folder/"contributions.csv",index=False)
    return stats
