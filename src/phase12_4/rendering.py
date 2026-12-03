"""MuJoCo film selection. Each clip references the exact unpadded physical log."""
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
import json

import numpy as np
import pandas as pd

from ..experiments import write_json
from ..phase12_2.dataset import altered_mechanics
from ..phase12_2.simulation import nominal
from ..phase12_3.media import video
from .evaluation import checkpoint, paired_starts
from .handover import early_region, first_candidate, read_traces, region
from .media import keyframes, replay_job, trajectory, transition_clip
from .plant import GROUPS, SEEDS, Start


def best_seeds(root):
    selected={}
    for group in GROUPS:
        scores=[]
        for seed in SEEDS:
            p=checkpoint(root,group,seed)
            if not p.with_name("run.json").exists():
                continue
            val=json.loads(p.with_name("best_validation.json").read_text(encoding="utf-8"))
            scores.append((val["capture_10"],val["eligible"],val["two_wheel"],-val["mean_seconds"],seed))
        if scores:
            selected[group]=max(scores)[-1]
    return selected


def render_study(out,root,only=None):
    clips=root/"media/videos/phase12_4"
    clips.mkdir(parents=True,exist_ok=True)
    manifest_file=clips/"manifest.json"
    manifest=json.loads(manifest_file.read_text(encoding="utf-8")) if only and manifest_file.exists() else []
    starts=paired_starts(out/"transfer")
    seeds=best_seeds(root)
    (out/"figures").mkdir(exist_ok=True)
    def wanted(tag):
        return only is None or tag in only
    def register(file,title,keys,labels,gif=False):
        manifest[:]=[m for m in manifest if m["file"]!=f"{file}.mp4"]
        m=video(out,clips,file,title,keys,labels,gif=gif)
        metas=[json.loads((out/"replays"/f"{k}.json").read_text(encoding="utf-8")) for k in keys]
        m["outcomes"]=[{k:row[k] for k in ("controller","testing_actuator","balance_seed","switch_s",
                        "success_10","success_60","stop_reason","model_sha256")} for row in metas]
        m["source"]="Phase 12.4 actual MuJoCo 50 Hz states"
        m["protocol"]="No state interpolation across skill switches or past termination"
        manifest.append(m)
        return m
    def ordinary(tag,title,cases,panels,*,seconds=10.,layout="planar",settings=None,gif=False):
        if not wanted(tag):
            return []
        keys,labels=[],[]
        for i,(group,target,label,path,seed) in enumerate(panels):
            if path is None and group not in ("B0","B1"):
                continue
            if path is not None and not path.is_file():
                continue
            key=f"{tag}_{i}"
            keys.append(replay_job(out,key,group,target,cases,path,layout=layout,seconds=seconds,
                                   seed=seed,settings=settings))
            labels.append(label)
        if keys:
            register(tag,title,keys,labels,gif)
        return keys
    def panel(group,testing="true",label=None,tag="best",seed=None):
        s=seed if seed is not None else seeds.get(group,42)
        p=checkpoint(root,group,s,tag) if group in GROUPS else None
        return (group,testing,label or f"{group} / {testing}",p,s)
    pure=("S2","S3","S6","S7","S4","S5","S1")
    test_file=out/"transfer/episodes.csv"
    rows=pd.read_csv(test_file,dtype={"testing_actuator":str}) if test_file.exists() else pd.DataFrame()
    if len(rows):
        rows=rows[(rows.testing_actuator.str.lower()=="true")&(rows.variant=="nominal")]
    extension_file=out/"exploratory_window/episodes.csv"
    ext=pd.read_csv(extension_file,dtype={"testing_actuator":str}) if extension_file.exists() else pd.DataFrame()
    best_trial=None
    for candidate in pure:
        if candidate not in seeds or rows.empty:
            continue
        selected=rows[(rows.group==candidate)&(rows.training_seed==seeds[candidate])&rows.balance_60]
        if len(selected):
            best_trial=(candidate,checkpoint(root,candidate,seeds[candidate]),seeds[candidate],int(selected.iloc[len(selected)//2].case_id),
                        "formal")
            break
    if best_trial is None and len(ext):
        win=ext[ext.balance_60 & (ext.testing_actuator.str.lower()=="true")]
        if len(win):
            data=win.iloc[len(win)//2]
            best_trial=(data.group,checkpoint(root,data.group,int(data.training_seed),"last"),
                        int(data.training_seed),int(data.case_id),"supplemental early window")
    if best_trial is not None:
        g,path,s,c,note=best_trial
        pair=(g,"true",f"{g} / Learned balance · {note}",path,s)
        options=None
        case=starts[c]
        if note=="supplemental early window":
            native=json.loads((out/"exploratory_window/initial_early.json").read_text(encoding="utf-8"))
            case=Start(**native["starts"][c])
            options={"bound":early_region()}
        data=ordinary("pure_ppo_swingup_balance","Pure PPO swing-up and continuous frozen G2 capture",
                      case,[pair],settings=options,gif=True)
        if data:
            trajectory(out,data[0],"Pure PPO approach and continuous balance")
            keyframes(out,data[0])
            copyfile(clips/"pure_ppo_swingup_balance.gif",clips/"swingup_preview.gif")
        longest=ordinary("full_task_60s_balance","From four wheels to 60 s of continuous two-wheel balance",
                         case,[pair],seconds=60.,settings=options)
        if longest:
            trajectory(out,longest[0],"Full 60 s two-skill trajectory")
    else:
        failed=ordinary("pure_ppo_swingup_target_failed","Pure PPO run · full 60 s target not reached",
                        starts[2],[panel(g) for g in ("S2","S3") if g in seeds],seconds=10.,gif=True)
        if failed:
            trajectory(out,failed[0],"Learned B trained PPO · actual failure trajectory")
            copyfile(clips/"pure_ppo_swingup_target_failed.gif",clips/"swingup_preview.gif")
        if len(rows):
            success=rows[(rows.group=="B0")&rows.balance_60]
            if len(success):
                ordinary("baseline_full_task_60s","Fixed open-loop and Feedback · 60 s baseline",
                         starts[int(success.iloc[len(success)//2].case_id)],[panel("B0")],seconds=60.)
    ordinary("swingup_learning_progress","Random initialization, early training and frozen validation choice",
             starts[2],[panel("S1","ideal",label,key,42) for key,label in (
                 ("initial","Random initialization"),("early","Early"),("middle","Middle"),("best","Validation choice"))],
             seconds=10.)
    k=ordinary("open_loop_vs_ppo_nominal","Fixed open-loop baseline and PPO · True held-out case",
               starts[2],[panel("B0",label="B0 / Feedback"),panel("B1",label="B1 / frozen G2"),panel("S2")])
    if k:
        trajectory(out,k[0],"Frozen fixed open-loop + Feedback baseline")
    ordinary("actuator_transfer_comparison","Actuator training conditions evaluated in True Synthetic",
             starts[2],[panel(g) for g in ("S1","S2","S3")])
    ordinary("open_loop_vs_ppo_unknown_load","24 kg · same initial state and wheel limits",
             starts[2],[panel("B0"),panel("S2"),panel("S6")],
             settings={"mechanics":altered_mechanics(nominal()[0],1.2)})
    ordinary("domain_randomization_comparison","Nominal vs DR · 24 kg in True Synthetic",
             starts[3],[panel(g) for g in ("S2","S6","S7")],
             settings={"mechanics":altered_mechanics(nominal()[0],1.2)})
    if len(rows) and wanted("learned_B_DR_full_task_60s"):
        learned=rows[(rows.group=="S6")&rows.balance_60]
        if len(learned):
            record=learned.iloc[0]
            trial=panel("S6",label="Learned B + DR swing-up  /  frozen G2",
                        seed=int(record.training_seed))
            clip=ordinary("learned_B_DR_full_task_60s",
                      "A complete Learned B + DR trial · see all-seed success rate",
                      starts[int(record.case_id)],[trial],seconds=60.)
            if clip:
                trajectory(out,clip[0],"Learned B + DR · nominated complete held-out trial")
    if len(rows) and wanted("main_protocol_full_task_60s"):
        wins=rows[(rows.group=="S3")&rows.balance_60]
        if len(wins):
            trained=seeds.get("S3")
            wins=wins[wins.training_seed==trained]
            if len(wins):
                trial=wins.iloc[len(wins)//2]
                ordinary("main_protocol_full_task_60s",
                         "Frozen main protocol · True-trained PPO and frozen G2",
                         starts[int(trial.case_id)],
                         [panel("S3",label=f"S3 seed {trained}  /  frozen G2",seed=trained)],seconds=60.)
    sidx=2
    dataset=out/"spatial/episodes.csv"
    if wanted("spatial_swingup") and dataset.exists() and "S3" in seeds:
        space=pd.read_csv(dataset)
        spatial_success=space[(space.group=="S3")&(space.training_seed==seeds["S3"])&
                              (space.variant=="spatial_stress")&space.capture_10]
        if len(spatial_success):
            sidx=int(spatial_success.iloc[len(spatial_success)//2].case_id)
    sign=(-1)**sidx
    spatial=ordinary("spatial_swingup","Free-joint 3D · independent lateral pulse",
             replace(starts[sidx],roll_deg=sign*.018,yaw_rate=sign*.04,forces=((.43,.12,0.,sign*3.),)),
             [panel(g) for g in ("B0","S2","S3")],layout="3d")
    if spatial:
        trajectory(out,spatial[-1],"Free-joint 3D · actual longitudinal and lateral response")
    ordinary("failure_cases","Examples of actual failed transfers · timers stop at failure",
             starts[5],[panel(g) for g in ("S1","S2","S5")],seconds=10.)
    if wanted("continuous_history_handover"):
        h=pd.read_csv(out/"handover/heldout.csv")
        u=h[(h.split=="heldout")&(h.seed==42)].pivot(index="trajectory_id",columns="kind",values="success_10")
        candidate=u[u.continuous.ne(u.history_reset)]
        hold=read_traces(out,"heldout")
        trial=next((hold[int(i)] for i in candidate.index if first_candidate(hold[int(i)],region()) is not None),hold[0])
        index=first_candidate(trial,region())
        if index is not None:
            keys=[transition_clip(out,f"history_{i}",trial,index,g,42) for i,g in enumerate(("continuous","history_reset"))]
            register("continuous_history_handover","Same saved physical state · diagnostic reset on the right",
                      keys,["Continuous actuator + WheelPD","Artificial reset / diagnostic only"])
            trajectory(out,keys[0],"Continuous frozen G2 handover · real open-loop endpoint")
    write_json(manifest_file,manifest)
    if wanted("full_task_60s_balance") or not (out/"video_selection.json").exists():
        write_json(out/"video_selection.json",{"validation_seed_choices":seeds,"representative_full_case":None if best_trial is None else {
                     "group":best_trial[0],"seed":best_trial[2],"case_id":best_trial[3],"study":best_trial[4]},
                     "illustration_only":True})


def quick_media(out,group,seed):
    p=out/"pilot"/group/str(seed)/"best.zip"
    spec=json.loads(p.with_name("configuration.json").read_text(encoding="utf-8"))
    (out/"figures").mkdir(exist_ok=True)
    key=replay_job(out,"quick_swing",group,spec["actuator"],Start(),p,seconds=2.,history=spec["history"],
                   layout=spec["physics"])
    m=video(out,out/"videos","quick_swing","Quick smoke · pure PPO in MuJoCo",[key],[group],gif=True)
    write_json(out/"videos/manifest.json",[m])
