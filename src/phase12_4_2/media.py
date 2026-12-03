"""Plot and record experiments using actual physics frames and raw logs."""
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..experiments import write_json
from ..model import load_config
from ..phase12_2.media import bars, panel
from ..phase12_3.media import video
from ..phase12_4.media import keyframes, record_replay
from ..phase12_4.plant import Start, make_plant, swing_step
from ..phase12_4_1.guards import get_guard
from ..phase12_4_1.media import replay_task as make_replay
from .common import MODE, OUT, PREVIOUS, ROOT, SEEDS, capture, cfg, digest, evaluator, original
from .study import models, paired, ready


def read(p):
    return pd.read_csv(p,dtype={"train_actuator":str,"test_actuator":str}) if p.is_file() and p.stat().st_size>4 else pd.DataFrame()


def figures(out):
    fd=out/"figures"
    fd.mkdir(exist_ok=True)
    md=out/"model_audit"
    raw=read(md/"stage_errors.csv")
    if len(raw):
        x=raw[raw.phase>=0].groupby("phase")[["rmse","teacher_rmse"]].median()
        bars(fd/"model_phase_rmse.png","Paired reference speed error by phase · 41 matched commands",
             [f"E{int(i)}" for i in x.index],{"Physical free":x.rmse,"Teacher forced":x.teacher_rmse},"Median RMSE [rad/s]")
        x=read(md/"multihorizon_errors.csv")
        piv=x.pivot_table(index="horizon_ms",columns="method",values="rmse",aggfunc="median")
        panel(fd/"model_horizons.png","Held-out dynamic actuator trajectories",[
            ("Reference speed RMSE [rad/s]","Forecast horizon [ms]",[(piv.index,piv[z],z) for z in piv])],
            source="Same commands, true history only before each recursive start · Phase 12.4.2")
        x=read(md/"train_marginal_coverage.csv")
        if len(x):
            v=x.groupby("feature").tail_fraction.median()
            bars(fd/"model_coverage.png","Audit values outside training 1–99% marginal interval",
                 v.index,{"Median trajectory tail fraction":v},"Fraction")
        b0={m:read(md/"signals"/f"B0_{m}.csv") for m in MODE}
        audit_start=read(md/"contact_event_errors.csv")
        b=audit_start[audit_start.trace=="B0"].iloc[0]
        from .model_audit import matched
        b0["ideal"]=matched("ideal",Start(float(b.pitch_deg),float(b.rate),float(b.speed)),
                             b0["true"].command_0.to_numpy(),get_guard(PREVIOUS),cfg()["audit_seed"])
        b0["ideal"].to_csv(md/"signals/B0_ideal.csv",index=False)
        spec=[]
        for k,label in (("command_0","Command"),("ref_0","Internal reference [rad/s]"),("torque_0","WheelPD torque [N m]"),
                       ("pitch","Pitch [deg]"),("gap","Rear gap [m]"),("slip","Slip proxy [m/s]")):
            spec.append((label,"Time [s]",[(v.time,v[k],m) for m,v in b0.items()]))
        panel(fd/"model_matched_b0.png","Identical fixed command · independent backends",spec,
              source="Nominal starts and frozen models · contact trajectories freely diverge")
        x={m:read(md/"signals"/f"excitation_{m}.csv") for m in MODE}
        for mode,frame in x.items():
            x[mode]=frame[(frame.time>=.56)&(frame.time<=1.26)]
        panel(fd/"model_reversal_detail.png","Rapid reversal and drive braking · 0.56 to 1.26 s",[
            (label,"Time [s]",[(r.time,r[key],m) for m,r in x.items()]) for key,label in
            (("command_0","Applied command"),("ref_0","Reference [rad/s]"),("wheel_0","Wheel speed [rad/s]"),
             ("torque_0","WheelPD torque [N m]"))],source="Frozen actuator audit · same discrete command and initial condition")
        fig,ax=plt.subplots(figsize=(7.9,4.6))
        points=audit_start[["true_unload_s","learned_reference_unload_s","true_lift_s","learned_reference_lift_s",
                           "true_candidate_s","learned_reference_candidate_s"]]
        for name,color in (("unload","#285e90"),("lift","#31a58c"),("candidate","#af5a38")):
            a=points[f"true_{name}_s"]
            b=points[f"learned_reference_{name}_s"]
            valid=(a.notna()&b.notna())
            ax.scatter(a[valid],b[valid],s=21,alpha=.70,c=color,label=f"{name} ({valid.sum()})")
        ax.plot([0,2.5],[0,2.5],"--",color="#87949d",linewidth=1)
        ax.set(xlabel="True event time [s]",ylabel="Learned B event time [s]",title="Contact events on the common command history")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(fd/"model_contact_events.png",dpi=170)
        plt.close(fig)
    trained=[]
    for group in ("T1","T2","T3","T4","L1","L2","L3","L4","E1","E2","E3","E4"):
        subset=[]
        for seed in SEEDS:
            base=models(out)/group/str(seed)
            if not (base/"run.json").exists():
                continue
            z=load_config(base/"run.json")
            v=read(base/"validation.csv")
            trained.append(dict(group=group,seed=seed,backend=z["mode"],budget=z["steps"],historical_steps=z["historical_steps"],
                wall_s=z["wall_s"],ground_episodes=z["natural_ground_episodes"],ground_candidates=z["natural_ground_candidates"],
                ground_feedback=z["natural_ground_capture_rollouts"],ground_success=z["natural_ground_capture_success"],
                extra_steps=z["capture_extra_control_steps"],extra_physics=z["capture_extra_physics_steps"],
                ground_support=v.iloc[-1].two_wheel,best_10=v.loc[v.steps>0,"success_10"].max(),
                final_10=v.iloc[-1].success_10,max_kl=v.gaussian_kl_to_initial.max()))
            subset.append((v,seed))
        if subset:
            spec=[]
            for k,label in (("two_wheel","Ground support"),("success_10","Ground 10 s"),("natural_ground_capture_rollouts","Actual ground feedback"),
                            ("gaussian_kl_to_initial","KL from initialization")):
                spec.append((label,"New PPO steps [thousands]",[(v.steps/1000,v[k],str(seed)) for v,seed in subset]))
            panel(fd/f"training_{group}.png",f"{group} · independent ground development cohort",spec,
                  source="Same development starts at each checkpoint · stage and seed retained in CSV")
    if trained:
        data=pd.DataFrame(trained)
        data.to_csv(out/"training_index.csv",index=False)
        v=data[(data.seed==42)&data.group.isin(("T1","T2","T3","T4"))]
        if len(v):
            bars(fd/"true_feedback_ablation.png","True seed 42 · continuation / scratch / feedback density",
                 v.group,{"Candidate generation":v.ground_candidates/v.ground_episodes,
                 "Measured feedback per ground episode":v.ground_feedback/v.ground_episodes},"Fraction")
        for mode,groups in (("true",("T1","T2","T3","T4")),("learned_reference",("L1","L2","L3","L4"))):
            series=[]
            episodes=[]
            for group in groups:
                d=models(out)/group/"42"
                v=read(d/"validation.csv")
                w=read(d/"episodes.csv")
                if len(v) and len(w):
                    series.append((group,v))
                    w["group"]=group
                    episodes.append(w)
            if not series:
                continue
            curves=[(f,"New PPO steps [thousands]",[(v.steps/1000,v[key],g) for g,v in series])
                    for key,f in (("success_10","Ground validation 10 s"),("natural_ground_capture_rollouts","Ground actual rollouts"),
                                  ("curriculum_capture_rollouts","Auxiliary actual rollouts"),
                                  ("capture_extra_physics_steps","Extra simulation substeps"))]
            ground=[]
            for ep in episodes:
                roll=ep.assign(ground=ep.start_kind.eq("G"),bin=ep.steps//16384).groupby("bin").ground.mean()
                ground.append((roll.index*16.384,roll,ep.group.iloc[0]))
            curves.append(("Ground episode fraction","New PPO steps [thousands]",ground))
            panel(fd/f"feedback_course_{mode}.png",f"Ground curriculum and feedback density · {mode} seed 42",curves,
                  source="Each condition retains the same 262,144 new PPO steps")
            ep=pd.concat(episodes,ignore_index=True)
            ep=ep[ep.feedback_evaluated]
            if len(ep):
                q=ep.groupby(["group","start_kind","capture_horizon"],as_index=False).agg(
                    verified=("feedback_evaluated","sum"),successful=("measured_capture",lambda v:v.eq(True).sum()))
                q.to_csv(out/f"capture_horizons_{mode}.csv",index=False)
                gt=q[q.start_kind=="G"]
                if len(gt):
                    labels=[f"{g}/{h:.0f}s" for g,h in zip(gt.group,gt.capture_horizon)]
                    bars(fd/f"feedback_levels_{mode}.png","Actual natural-source terminal rollout duration",labels,
                         {"Verified":gt.verified,"Successful":gt.successful},"Count")
        ablation=read(out/"training_comparison/summary.csv")
        if len(ablation):
            q=ablation[ablation.test_actuator=="true"]
            bars(fd/"ablation_ground.png","Independent ground performance by training method · seed 42",q.combo,
                 {"Support":q.rate_two_wheel,"10 s":q.rate_success_10,"60 s":q.rate_success_60},"Fraction")
    z=read(out/"coordination/summary.csv")
    if len(z):
        a=z[(z.test_actuator=="true")&(z.variant=="common")&z.combo.isin(("A","B","C","D","T-A","T-B","T-C","T-D","B0"))]
        bars(fd/"coordination.png","Same natural ground starts · True Synthetic · common causal guard",a.combo,
             {"Valid support":a.rate_two_wheel,"Eligible":a.rate_eligible,"10 s":a.rate_success_10,
              "60 s":a.rate_success_60,"Low speed":a.rate_low_speed_10},"Fraction of all trials")
        bars(fd/"motion_quality.png","Completed captures · paired starts",a.combo,
             {"Tail speed RMS [m/s]":a.tail_velocity_rms_success_median,"Abs. displacement / 10 [m]":
              a.abs_displacement_m_success_median/10},"Median across 10 s successes")
        if len(a):
            bars(fd/"mechanical_work.png","Successful control cost in paired ground trials",a.combo,
                 {"Positive wheel work":a.positive_work_j_success_median,
                  "Absolute wheel work":a.absolute_work_j_success_median},"Median work [J]")
        independent=read(out/"coordination/episodes.csv")
        q=independent[(independent.variant=="common")&(independent.test_actuator.str.lower()=="true")&
                      independent.combo.isin(("B","D","T-B","T-D"))&independent.switch.astype(bool)]
        region=read(PREVIOUS/"capture_evaluation/episodes.csv")
        region=region[(region.group=="C3")&(region.subset=="dynamic")&
                      (region.test_actuator.str.lower()=="true")&region.success_10]
        if len(q):
            fig,axes=plt.subplots(1,2,figsize=(10.,4.4))
            axes[0].scatter(region.pitch,region.rate,s=19,facecolors="none",edgecolors="#8a919d",label="Earlier C3 recoveries")
            for label,r in q.groupby("combo"):
                axes[0].scatter(r.handover_pitch,r.handover_rate,s=18,alpha=.58,label=label)
                axes[1].hist(r.handover_speed,bins=np.linspace(-.55,.55,17),histtype="step",linewidth=1.5,label=label)
            axes[0].set(xlabel="Handover pitch [deg]",ylabel="Pitch rate [rad/s]")
            axes[1].set(xlabel="Handover body velocity [m/s]",ylabel="Count")
            axes[0].legend(frameon=False,fontsize=8)
            axes[1].legend(frameon=False,fontsize=8)
            fig.suptitle("Actual handovers in True and previous independent C3 branch outcomes")
            fig.tight_layout()
            fig.savefig(fd/"handover_state_overlap.png",dpi=170)
            plt.close(fig)
        rows=independent[(independent.variant=="common")&(independent.test_actuator.str.lower()=="true")&
                         independent.combo.isin(("A","B","C","D","T-A","T-B","T-C","T-D"))]
        adverse=rows[~rows.success_60].groupby(["combo","reason"]).size().unstack(fill_value=0)
        if len(adverse):
            fig,ax=plt.subplots(figsize=(8.6,4.7))
            adverse.plot.bar(stacked=True,ax=ax,colormap="tab20c")
            ax.set(title="Actual termination of unsuccessful natural-ground trials",ylabel="Failed episodes",xlabel="")
            ax.tick_params(axis="x",rotation=0)
            ax.legend(frameon=False,fontsize=8)
            fig.tight_layout()
            fig.savefig(fd/"failed_trial_reasons.png",dpi=170)
            plt.close(fig)
    ee=read(out/"end_to_end/summary.csv")
    if len(ee):
        bars(fd/"end_to_end.png","Single actor diagnostic · independent natural starts",ee.combo,
             {"Support":ee.rate_two_wheel,"Eligible":ee.rate_eligible,"10 s":ee.rate_success_10,
              "60 s":ee.rate_success_60},"Fraction")
    cross=read(out/"transfer/by_seed.csv")
    if len(cross):
        cross=cross[cross.variant=="cross_seed"]
        if len(cross):
            fig,axes=plt.subplots(1,2,figsize=(8.6,4.0),squeeze=False)
            for ax,(label,q) in zip(axes[0],cross.groupby("combo")):
                table=q.pivot(index="seed",columns="capture_seed",values="success_60")
                ax.imshow(table,cmap="Blues",vmin=0,vmax=30)
                ax.set_xticks(range(len(table.columns)),table.columns)
                ax.set_yticks(range(len(table.index)),table.index)
                ax.set(title=label,xlabel="Capture seed",ylabel="Continued swing seed")
                for i in range(len(table.index)):
                    for j in range(len(table.columns)):
                        value=table.iloc[i,j]
                        ax.text(j,i,f"{value:.0f}/30",ha="center",va="center",
                                color="white" if value>18 else "#172b44")
            fig.tight_layout()
            fig.savefig(fd/"cross_seed.png",dpi=170)
            plt.close(fig)
    for stage in ("robustness","spatial"):
        raw=read(out/stage/"episodes.csv")
        if len(raw):
            ag=raw.groupby(["variant","combo"]).success_60.mean().unstack()
            if stage=="robustness":
                variants=ag[ag.index.str.startswith("delay_")]
                bars(fd/"robust_delay.png","Absolute True actuator latency · paired stress tests",variants.index,
                     {k:variants[k] for k in variants},"60 s fraction")
            else:
                bars(fd/"spatial_variants.png","Planar-trained policies on free-joint 3D",ag.index,
                     {k:ag[k] for k in ag},"60 s fraction")


def matched_replay(out,mode,start,commands,key,reference):
    plant=make_plant(mode,"planar",start,seed=cfg()["audit_seed"])
    robot=plant.robot
    rows=[]
    q=[]
    v=[]
    def add():
        rows.append(dict(robot.sample(),status="rolling",skill="matched",external_x_N=0.,external_y_N=0.))
        q.append(robot.data.qpos.copy())
        v.append(robot.data.qvel.copy())
    add()
    for command in commands:
        swing_step(plant,command)
        add()
    np.testing.assert_allclose(robot.reference,reference,rtol=0,atol=1.e-9)
    metrics=dict(failure_reason="command_sequence_complete")
    return record_replay(out,key,rows,q,v,robot,start,metrics,None,"Matched replay",mode,42)


def replay_task(out,key,combo,mode,case,swing,cap,rule,**kwargs):
    name=make_replay(out,key,combo,mode,case,swing,cap,rule,**kwargs)
    p=out/"replays"/f"{key}.json"
    z=load_config(p)
    z["capture_checkpoint"]=str(cap) if cap else None
    z["capture_sha256"]=digest(cap) if cap else None
    write_json(p,z)
    return name


def render(out,skip=False):
    figures(out)
    dest=ROOT/"media/videos/phase12_4_2" if out==OUT else out/"videos"
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/"manifest.json"
    old={x["file"]:x for x in load_config(path)} if skip and path.exists() else {}
    entries=[]
    rule=get_guard(PREVIOUS)
    cases=paired(out)
    raw=read(out/"coordination/episodes.csv")
    common=raw[raw.variant=="common"] if len(raw) else raw

    def register(key,title,keys,labels,scope="causal",gif=False):
        filename=f"{key}.mp4"
        m=old.get(filename) if (dest/filename).exists() and (not gif or (dest/f"{key}.gif").exists()) else None
        if m is None or len(m["panels"])!=len(keys):
            m=video(out,dest,key,title,keys,labels,gif=gif)
        data=[load_config(out/"replays"/f"{k}.json") for k in keys]
        m["scope"]=scope
        m["outcomes"]=[{k:v[k] for k in ("controller","testing_actuator","switch_s","success_10","success_60",
                           "stop_reason","balance_seed")} for v in data]
        m["evidence"]=[{"replay":f"replays/{k}.csv","model_sha256":v["model_sha256"],"swing_checkpoint":v["checkpoint"],
                        "capture_checkpoint":v.get("capture_checkpoint"),"capture_sha256":v.get("capture_sha256")}
                       for k,v in zip(keys,data)]
        entries.append(m)
        write_json(path,entries)

    b0=read(out/"model_audit/contact_event_errors.csv")
    b=b0[b0.trace=="B0"].iloc[0]
    start=Start(float(b.pitch_deg),float(b.rate),float(b.speed))
    paths=[]
    for mode in MODE:
        m=read(out/"model_audit/signals"/f"B0_{mode}.csv")
        paths.append(matched_replay(out,mode,start,m.command_0,f"matched_B0_{mode}",
                     m.iloc[-1][[f"ref_{i}" for i in range(4)]].to_numpy(dtype=float)))
    ideal=read(out/"model_audit/signals/B0_ideal.csv")
    paths.append(matched_replay(out,"ideal",start,ideal.command_0,"matched_B0_ideal",
                  ideal.iloc[-1][[f"ref_{i}" for i in range(4)]].to_numpy(dtype=float)))
    register("actuator_matched_command_audit","Identical commands and start · independent model response",
             paths,["True Synthetic","Learned B","Ideal"],"matched command physical replay")
    if not len(common):
        return
    def chosen(label,testing="true",positive=True):
        x=common[(common.combo==label)&(common.test_actuator==testing)]
        if x.empty:
            return None
        y=x[x.success_60] if positive else x[~x.success_10]
        return (y if len(y) else x).iloc[0]
    for mode,pre in (("true","T-"),("learned_reference","")):
        q=chosen(pre+"D")
        if q is None:
            continue
        seed=int(q.seed)
        index=int(q.case_id)
        old_s=original(mode,seed)
        new_s=ready(out,mode,seed)
        original_capture=capture(mode,seed,False)
        cap=capture(mode,seed)
        keys=[replay_task(out,f"{mode}_matrix_{letter}",pre+letter,"true",cases[index],s,c,rule,seed=seed)
              for letter,s,c in (("A",old_s,original_capture),("B",old_s,cap),("C",new_s,original_capture),("D",new_s,cap))]
        title="S3" if mode=="true" else "S2"
        register(f"original_vs_finetuned_{title.lower()}",f"Original and continued {title} · same True start and capture",
                 [keys[1],keys[3]],["Original","Continued PPO"],gif=mode=="true")
        traces=[(read(out/"replays"/f"{k}.csv"),lab) for k,lab in zip((keys[1],keys[3]),("Original","Continued PPO"))]
        panel(out/"figures"/f"old_new_{title.lower()}_physical.png",f"Same controller start · {title} seed {seed}",[
            (label,"Time [s]",[(d.time,d[key],lab) for d,lab in traces]) for key,label in
            (("pitch_deg","Pitch [deg]"),("pitch_rate","Pitch rate [rad/s]"),("base_velocity_x","Longitudinal velocity [m/s]"),
             ("command_linear","PPO action"),("rear_gap","Rear clearance [m]"),("wheel_ref_fl","Left reference [rad/s]"))],
            source="Frozen capture and causal guard · two actual MuJoCo trajectories on the same independent start")
        register("coordination_2x2"+("_true" if pre else ""),"Four paired skill combinations in True",keys,
                 [f"{pre}{c}" for c in "ABCD"])
        trail=[]
        for s in SEEDS:
            p=ready(out,mode,s)
            if p:
                trail.append(replay_task(out,f"seed_{mode}_{s}",pre+"D","true",cases[index],p,
                                         capture(mode,s),rule,seed=s))
        if len(trail)==3:
            register("learning_progress"+("_true" if pre else ""),"Three training seeds on one common ground start",trail,
                     [f"PPO seed {s}" for s in SEEDS])
        if q.success_60:
            key=replay_task(out,f"{mode}_causal_full_60",pre+"D","true",cases[index],new_s,cap,rule,
                            duration=60.,seed=seed)
            register("true_matched_60s" if pre else "learned_b_to_true_60s","Ground swing and continuous 60 s PPO capture",
                     [key],["Learned B to True" if not pre else "True matched"],gif=not pre)
            if not pre:
                copyfile(dest/"learned_b_to_true_60s.gif",dest/"full_task_preview.gif")
            keyframes(out,key)
    b=common[(common.combo=="B0")&common.success_60]
    d=common[(common.combo=="D")&(~common.success_10)]
    x=d[d.case_id.isin(b.case_id)]
    if x.empty:
        x=common[(common.combo=="T-D")&(~common.success_10)&common.case_id.isin(b.case_id)]
    if x.empty and len(b):
        joined=common[common.combo.isin(("D","T-D"))].merge(
            b[["case_id","tail_velocity_rms"]],on="case_id",suffixes=("","_b0"))
        x=joined[joined.tail_velocity_rms>joined.tail_velocity_rms_b0].sort_values("tail_velocity_rms",ascending=False)
    if len(x):
        q=x.iloc[0]
        mode=q.train_actuator
        seed=int(q.seed)
        case=cases[int(q.case_id)]
        keys=[replay_task(out,"same_b0","B0","true",case,None,None,rule),
              replay_task(out,"same_new",q.combo,"true",case,ready(out,mode,seed),capture(mode,seed),rule,seed=seed)]
        register("traditional_vs_ppo","Traditional B0 and continued PPO · paired ground start",keys,
                 ["Open loop + feedback","Continued swing + frozen PPO capture"])
    q=chosen("D",positive=False)
    if q is None or q.success_10:
        q=chosen("C",positive=False)
    if q is None or q.success_10:
        q=chosen("T-C",positive=False)
    if q is not None and not q.success_10:
        case=cases[int(q.case_id)]
        seed=int(q.seed)
        mode=q.train_actuator
        key=replay_task(out,"recorded_failure",q.combo,"true",case,ready(out,mode,seed),
                        capture(mode,seed,q.combo=="D"),rule,seed=seed)
        register("failure_cases","Real failure in an independent ground trial",[key],
                 [f"{q.combo}, continued PPO, seed {seed}"])
    p=models(out)/"E3/42/best.zip"
    st=chosen("T-D")
    if p.exists() and st is not None:
        from .e2e import single_trials
        case=cases[int(st.case_id)]
        stats,eps=single_trials("true",evaluator(p),[case],duration=10.,record=True)
        rows,q,v=map(list,zip(*eps[0].replay))
        s=stats[0]
        k=record_replay(out,"single_E3",rows,q,v,eps[0].swing.robot,case,
                 dict(failure_reason=s["reason"],capture_10=s["success_10"],balance_60=s["success_60"]),
                 p,"E3 single actor","true",42)
        seed=int(st.seed)
        f=replay_task(out,"single_compare_TD","T-D","true",case,ready(out,"true",seed),capture("true",seed),rule,seed=seed)
        register("end_to_end_vs_two_skill","Same natural start · single PPO and two-skill PPO",[k,f],
                 ["E3 single actor","T-D coordinated pair"])
        series=[(read(out/"replays"/f"{r}.csv"),lab) for r,lab in ((k,"Single E3"),(f,"Two skills T-D"))]
        panel(out/"figures/end_to_end_physical.png","Same natural start and model · actor routing differs",[
            (label,"Time [s]",[(r.time,r[key],lab) for r,lab in series]) for key,label in
            (("pitch_deg","Pitch [deg]"),("pitch_rate","Pitch rate [rad/s]"),
             ("base_velocity_x","Longitudinal velocity [m/s]"),("command_linear","PPO command"))],
            source="Direct MuJoCo integration at the same natural start; early failures end the plotted time series")
    spatial=read(out/"spatial/episodes.csv")
    if len(spatial):
        from ..phase12_4_1.coordination import play
        from .study import spatial_detail
        native=spatial[(spatial.variant=="3d_nominal")&spatial.combo.isin(("D","T-D"))]
        successful=native[native.success_60]
        r=(successful if len(successful) else native).iloc[0]
        geo=load_config(out/"spatial/protocol.json")
        s=Start(**geo["starts"][int(r.case_id)])
        mode=r.train_actuator
        seed=int(r.seed)
        actor=ready(out,mode,seed)
        catcher=capture(mode,seed)
        stats,_,ret=play("true",[s],evaluator(actor),evaluator(catcher),rule,layout="3d",duration=60.,record=True)
        ep=ret[0]
        q=stats[0]
        rows,pos,vel=map(list,zip(*ep.replay))
        state=dict(switch_s=q.get("switch_s"),failure_reason=q["reason"],capture_10=q["success_10"],
                   balance_60=q["success_60"])
        k=record_replay(out,"active_spatial_case",rows,pos,vel,ep.swing.robot,s,state,actor,r.combo,"true",seed)
        rp=out/"replays"/f"{k}.json"
        write_json(rp,{**load_config(rp),"capture_checkpoint":str(catcher),"capture_sha256":digest(catcher),
                       "spatial_quality":spatial_detail(ep)})
        register("spatial_full_task","Planar-trained PPO in free-joint 3D · continuous actual trial", [k],
                 ["3D nominal / successful" if q["success_60"] else "3D nominal / recorded failure"])
