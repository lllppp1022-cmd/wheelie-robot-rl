"""Synchronize Phase 12.5A-R MuJoCo images, pose archives and logged telemetry."""
from dataclasses import asdict, fields
import shutil
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pandas as pd

from ..phase12_5a import replay as video
from ..phase12_5a.replay import Panel, encode
from .audit import history_models
from .common import MEDIA, OUT, TERRAIN, Z_STAR, cases, digest, evaluator, write_json
from .control import fixed
from .evaluation import Trial, evaluate, fixed_trials, task_trials
from .study import jobs_path, read

FIGURES=OUT/"figures"
TELEMETRY=video.text_lines


def replay_text(row):
    lines=TELEMETRY(row)
    if "contact_force_peak_N" not in row:
        return lines
    slip=np.asarray([row.get(f"slip_m_s_{wheel}",np.nan) for wheel in ("fl","fr","rl","rr")])
    peak=f"{np.nanmax(abs(slip)):.3f}" if np.isfinite(slip).any() else "airborne"
    return (*lines,f"Ground L/R {1000*row.ground_fl:+.1f}/{1000*row.ground_fr:+.1f} mm",
            f"Peak normal {row.contact_force_peak_N:.0f} N   slip {peak} m/s")


def write_panel(name,trace,poses,model,label,meta,limit=None):
    trace=trace.copy()
    if "actual_velocity" not in trace:
        trace["actual_velocity"]=trace.base_velocity_x*np.cos(np.radians(trace.yaw_deg))+trace.base_velocity_y*np.sin(np.radians(trace.yaw_deg))
    trace["error"]=trace.actual_velocity-trace.target_velocity
    trace["rolling_rmse"]=trace.error.pow(2).rolling(250,min_periods=1).mean().pow(.5)
    trace["net_distance"]=trace.base_position_x-trace.base_position_x.iloc[0]
    trace["travel_distance"]=trace.base_position_x.diff().abs().fillna(0.).cumsum()
    trace["pitch_error"]=trace.pitch_deg-29.92057126788668
    trace["handover_s"]=trace.time-meta.get("phase_handover",0.)
    if len(trace)<2:
        return None
    aligned=Panel(model,poses,trace,label,end=limit)
    trace,poses=aligned.log,aligned.poses
    dest=OUT/"replays"
    dest.mkdir(parents=True,exist_ok=True)
    csv=dest/(name+".csv.gz")
    coordinates=dest/(name+".npz")
    trace.to_csv(csv,index=False,compression={"method":"gzip","mtime":0})
    np.savez_compressed(coordinates,qpos=poses,time=trace.time.to_numpy())
    return aligned,dict(meta,trace=str(csv),poses=str(coordinates))


def panel(name,trial,checkpoint=None,legacy=False,domain="true",controller="ppo",obs="VO2",label=None,
          condition="nominal",layout="planar",seed=2026,limit=None):
    model=evaluator(checkpoint) if checkpoint is not None else None
    rows,windows,arrays,prefixes,switches,video,robot=evaluate([trial],domain,seed,actor=model,
        obs=obs,legacy=legacy,controller=controller,source=checkpoint,condition=condition,layout=layout,
        video_case=0,zpolicy=evaluator(Z_STAR),old_rolling=bool(legacy))
    if len(video)<2:
        return None
    history=pd.DataFrame([r[0] for r in video])
    if "actual_velocity" in history:
        raw=history.base_velocity_x*np.cos(np.radians(history.yaw_deg))+history.base_velocity_y*np.sin(np.radians(history.yaw_deg))
        history["actual_velocity"]=history.actual_velocity.fillna(raw)
    at=rows.iloc[0]
    meta=dict(domain=domain,seed=seed,outcome=str(at.reason),passed=bool(at.passed),
              actor_sha=digest(checkpoint) if checkpoint else controller,phase_handover=float(at.handover_t) if pd.notna(at.handover_t) else 0.)
    meta.update(initial_state=asdict(trial.start),program=trial.program.name,checkpoint=str(checkpoint) if checkpoint else None,
                condition=condition,layout=layout,observation=obs)
    return write_panel(name,history,np.asarray([r[1] for r in video]),robot.model,label or f"{domain} / {controller}",meta,limit)


def archive_panel(name,record,trial,checkpoint="validation_best.zip",**options):
    r=read(record)
    checkpoint_label="initial" if checkpoint=="initial.zip" else "validation"
    rendered=panel(name,trial,record.parent/checkpoint,domain=options.pop("domain",r["domain"]),obs=r["observation"],
                   seed=options.pop("seed",r["seed"] if r["seed"] in (42,73,2026) else 2026),
                   label=f"{r['group']} / {r['domain']} / seed {r['seed']} / {checkpoint_label}",**options)
    if rendered:
        rendered[1].update(training_backend=r["domain"],training_seed=r["seed"],initialization=r["initialization"])
    return rendered


def select_fixed(mode,goal):
    records=[x for x in jobs_path(mode) if read(x)["target"]==goal]
    return max(records,key=lambda r:(read(r)["development"]["success"],read(r)["development"]["support"],
                                    -read(r)["development"]["rmse"])) if records else None


def terrain_panel(name,case,layout,variant):
    from ..phase12_5a_terrain import evaluation as org
    from .terrain import scene,audit_row
    with patch.object(org,"build",lambda c,l:scene(c,l,variant)),patch.object(org,"terrain_row",audit_row):
        log,poses,path=org.simulate(case,layout,"zero_local",duration=12.,keep_video=True)
    model=mujoco.MjModel.from_xml_path(str(path))
    log["delayed_command"]=np.nan
    result=write_panel(name,log,poses,model,f"{layout} {variant} rough ground",dict(seed=case.seed,variant=variant,
                        measured_failure=str(log.failure_reason.iloc[-1]),source_mjcf=str(path),layout=layout,
                        initial_qpos=list(map(float,poses[0])),terrain=asdict(case)),12.)
    if result:
        result[0].theatre=float(log.base_position_x.iloc[0])
    return result


def render(preliminary=False):
    source=MEDIA/"manifest.json"
    manifest={entry["file"]:entry for entry in read(source,[])}

    def clip(name,title,builders,gif=False,at=2.0):
        filename=name+".mp4"
        if filename in manifest and (MEDIA/filename).is_file():
            return
        built=[x for x in (build() for build in builders) if x is not None]
        if not built:
            return
        with patch.object(video,"text_lines",replay_text):
            meta=encode(name,title,[x[0] for x in built],MEDIA,FIGURES,gif=gif,snapshot_s=at)
        meta["sources"]=[s for _,s in built]
        manifest[filename]=meta
        write_json(source,list(manifest.values()))

    legacy=fixed_trials("diagnostic",(.2,),1,"rest",16.)[0]
    profile=task_trials("diagnostic","B",1)[2]
    best=history_models()["GT1-best"]
    final=history_models()["GT1-final"]
    clip("historical_tracking_failure","Historical velocity policy under +0.20 m/s",[
        lambda:panel("history_best",legacy,best[0],legacy=best[1],label="GT1 validation winner"),
        lambda:panel("history_final",legacy,final[0],legacy=final[1],label="GT1 final checkpoint")])
    clip("traditional_controller_audit","Same initial state with both independent references",[
        lambda:panel("reference_old",legacy,controller="historical_feedback",label="Historical feedback"),
        lambda:panel("reference_new",legacy,controller="reference",label="Translated equilibrium feedback")],gif=True)
    clip("reference_signed_change","Independent physical reference responding to signed velocity",[
        lambda:panel("physical_positive",profile,controller="reference",label="True reference / signed goal"),
        lambda:panel("physical_ideal",profile,domain="ideal",controller="reference",label="Ideal reference / same goal")],at=9.)
    if preliminary:
        return
    tests={
        .20:fixed_trials("test",(.2,),2,"balanced",18.)[1],
        -.20:fixed_trials("test",(-.2,),2,"balanced",18.)[1]}
    for stage,name in (("ideal_diagnostic","ideal_fixed_velocity"),("fixed_velocity","true_fixed_velocity")):
        paths={g:select_fixed(stage,g) for g in (.20,-.20)}
        if name=="true_fixed_velocity":
            paths={g:(p or select_fixed("fixed_diagnostic",g) or select_fixed("fixed_extended",g) or select_fixed("fixed_development",g)) for g,p in paths.items()}
        clip(name,"Independent fixed-direction PPO evaluation",[
            lambda goal=g,r=record:archive_panel(n+"_"+("pos" if goal>0 else "neg"),r,tests[goal])
            for g,record in paths.items() if record for n in (name,)])
    fixed_records=jobs_path("fixed_velocity") or jobs_path("fixed_diagnostic") or jobs_path("fixed_development")
    init_paths={}
    for path in fixed_records:
        r=read(path)
        if r["target"]==.2 and r["initialization"] not in init_paths:
            init_paths[r["initialization"]]=path
    clip("initialization_comparison","Same True fixed target and three independent initializations",[
        lambda key=k,p=r:archive_panel("init_"+key,p,tests[.20]) for k,r in init_paths.items()])
    chosen=select_fixed("fixed_velocity",.2) or select_fixed("fixed_diagnostic",.2) or select_fixed("fixed_development",.2)
    if chosen:
        clip("learning_progress","Initial and validation-selected fixed-goal checkpoints",[
            lambda:archive_panel("learning_before",chosen,tests[.2],checkpoint="initial.zip"),
            lambda:archive_panel("learning_after",chosen,tests[.2])])
    ready=read(OUT/"v_star_manifest.json")
    if ready:
        r=Path(ready["run"])
        selected=task_trials("test","F",1)[-1]
        clip("five_goal_tracking","One goal-conditioned Actor under matched signed commands",[
            lambda goal=g:archive_panel(f"five_{goal:+.2f}",r,fixed_trials("test",(goal,),1,"rest",12.)[0])
            for g in (-.2,-.1,0,.1,.2)])
        clip("independent_velocity_reversal","One independent Actor through signed reversal and braking",[
            lambda:archive_panel("reversal",r,task_trials("test","C",1)[0])],at=9.)
        clip("skill_handover","Continuous Z-Star and velocity Actor transitions",[
            lambda:archive_panel("handover",r,selected)],at=20.)
        clip("full_natural_multiskill_60s","Natural swing-up and complete 60 s velocity task",[
            lambda:archive_panel("full_natural",r,selected)],gif=True,at=34.)
        clip("disturbance_recovery","Measured MuJoCo force pulse during commanded motion",[
            lambda:archive_panel("disturbance",r,tests[.20],condition="push20_0.2")],at=10.3)
        clip("spatial_velocity_tracking","Unconstrained spatial dynamics under the same Actor",[
            lambda:archive_panel("spatial",r,selected,layout="3d")],at=18.)
        backends={read(x)["domain"]:x for x in jobs_path("transfer_training") if read(x)["seed"]==2026}
        if len(backends)==3:
            clip("v1_v2_true_transfer","Matched-backend training and direct transfer to True",[
                lambda d=domain,m=path:archive_panel("move_"+d,m,tests[.20],domain="true")
                for domain,path in backends.items()])
    else:
        diagnostic=read(OUT/"goal_response/candidate.json")
        if diagnostic:
            candidate=Path(diagnostic["path"])
            clip("conditioned_pilot","Goal-conditioned development checkpoint",[
                lambda:archive_panel("goal_pilot_plus",candidate,fixed_trials("diagnostic",(.2,),1,"rest",20.)[0]),
                lambda:archive_panel("goal_pilot_reverse",candidate,task_trials("diagnostic","C",1)[0])],at=10.)
        clip("reference_spatial","Independent physical reference in the spatial model",[
            lambda:panel("spatial_reference",profile,controller="reference",layout="3d")],at=11.)
    if (OUT/"terrain_diagnostics/summary.csv").exists():
        from ..phase12_5a_terrain.geometry import Terrain
        previous=pd.read_csv(TERRAIN/"frozen_rollout/summary.csv")
        record=previous[previous.kind.eq("T5")&previous.layout.eq("planar")].iloc[0]
        fields_={item.name:record[item.name] for item in fields(Terrain)}
        fields_.update(seed=int(record.seed),direction=int(record.direction))
        case=Terrain(**fields_)
        clip("terrain_contact_diagnostics","Matched rough terrain and extruded longitudinal section",[
            lambda:terrain_panel("terrain_orig",case,"planar","original"),
            lambda:terrain_panel("terrain_extruded",case,"planar","extruded")],at=.04)
    failures=[lambda:panel("actual_failure",legacy,final[0],legacy=final[1],label="Historical GT1 failure")]
    frozen_trials=OUT/"initialization_ablation"/"episodes.csv"
    if frozen_trials.exists():
        df=pd.read_csv(frozen_trials)
        df=df[~df.passed & df.complete].sort_values("last_rmse",ascending=False)
        if len(df):
            failure=df.iloc[0]
            record=next(p for p in fixed_records
                        if (read(p)["group"],read(p)["seed"],read(p)["target"])==
                           (failure.group,failure.training_seed,failure.target))
            match=fixed_trials("test",(failure.target,),20)[int(failure.case)]
            failures.append(lambda:archive_panel("formal_failure",record,match,limit=16.))
    clip("failure_cases","Recorded fixed-speed tracking failures",failures)
    if (MEDIA/"traditional_controller_audit.gif").exists():
        shutil.copyfile(MEDIA/"traditional_controller_audit.gif",MEDIA/"preview.gif")
    write_json(source,list(manifest.values()))
