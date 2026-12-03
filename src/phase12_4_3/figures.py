"""Research figures assembled only from saved trajectory and optimizer logs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import *
from .data import COLUMNS
from .ident import GROUPS

FIG=OUT/"figures"


def draw(name,title,panels,source):
    folder(FIG)
    n=len(panels);cols=1 if n==1 else 2
    fig,axes=plt.subplots((n+cols-1)//cols,cols,figsize=(6.7*cols,3.4*((n+cols-1)//cols)),squeeze=False)
    for ax,(ylabel,xlabel,series,kind) in zip(axes.flat,panels):
        for i,(x,y,label) in enumerate(series):
            if kind=="bars":
                pos=np.arange(len(x));w=.8/len(series)
                ax.bar(pos-.4+w*(.5+i),y,w,label=label)
                ax.set_xticks(pos,x,rotation=22 if len(x)>5 else 0)
            elif kind=="scatter":
                ax.scatter(x,y,s=10,alpha=.6,label=label)
            else:
                ax.plot(x,y,label=label,linewidth=1.5)
        ax.set(xlabel=xlabel,ylabel=ylabel)
        ax.grid(axis="y",alpha=.18)
        if len(series)>1 or series and series[0][2]:ax.legend(fontsize=8)
    for ax in list(axes.flat)[n:]:ax.set_visible(False)
    fig.suptitle(title,fontsize=14,fontweight="bold")
    fig.text(.02,.008,source,fontsize=8,color="#465e71")
    fig.tight_layout(rect=(0,.04,1,.95));fig.savefig(FIG/(name+".png"),dpi=155);plt.close(fig)


def make():
    chosen=load_config(MODELS/"actuator/freeze_manifest.json")["name"]
    dist=pd.read_csv(DATA/"coverage_summary.csv")
    tails=dist.pivot(index="feature",columns="training",values="tail_fraction")
    coverage=pd.read_csv(DATA/"coverage_by_trajectory.csv")
    d=coverage.groupby("source").median(numeric_only=True)
    draw("coverage","Task excitation coverage on independent trajectories",[
        ("Marginal tail fraction","Feature",[(tails.index,tails[c],c) for c in tails],"bars"),
        ("Median distance (standardized)","Training set",[(dist.training.unique(),dist.groupby("training",sort=False).median_nn.first(),"")],"bars"),
        ("Front only (fraction)","Acquisition family",[(d.index,d.front_only,"")],"bars"),
        ("Saturation duration (s)","Acquisition family",[(d.index,d.max_saturation_s,"")],"bars")],
        "Phase 12.4.3 | 600 True trajectories, 50 Hz | independent splits | coverage_summary.csv, coverage_by_trajectory.csv")
    from .data import sequences
    from .ident import model_paths
    train=sequences("train")
    original=np.concatenate([s[:,0,0] for _,s,_,tag in train if tag=="A"])
    new=np.concatenate([s[:,0,0] for _,s,_,tag in train if tag!="A"])
    bins=np.linspace(-1.01,1.01,33)
    draw("command_distribution","Identification command coverage across both training sources",[
        ("Probability density","Normalized command",[(bins[:-1],np.histogram(u,bins,density=True)[0],name) for name,u in
             (("Original",original),("Task addition",new))],"line"),
        ("Per-tick command change","Normalized command",[(s[:-1:15],np.diff(s)[::15],name) for name,s in
             (("Original",original),("Task addition",new))],"scatter")],
        "Original and task training trajectory samples | boundaries between gathered traces are included only in the downsampled illustration")
    fac=pd.read_csv(OUT/"actuator_ablation/factorial.csv")
    data=fac[(fac.subset=="dynamic")&(fac.h>0)]
    orig=fac[fac.subset=="original"]
    draw("factorial","Identification ablation under 420 matched optimizer updates",[
        ("Free RMSE (rad/s)","Dynamic horizon (ms)",[(data.h*20,data[k],k) for k in [*GROUPS,"V1"]],"line"),
        ("Free RMSE (rad/s)","Original horizon (ms)",[(orig.h*20,orig[k],k) for k in [*GROUPS,"V1"]],"line"),
        ("Improvement (rad/s)","Dynamic horizon (ms)",[(data.h*20,data[k],k) for k in ["data","rollout","combined","interaction"]],"line"),
        ("Validation free loss (rad/s)","Epoch",[(f.epoch,f.validation_free_100_rmse,g) for g in GROUPS
            for f in [pd.read_csv(OUT/"actuator_training"/f"{g}_73.csv")]],"line")],
        "Three identification seeds; median per trajectory, then mean across seeds | Test-A / Test-B+C | factorial.csv")
    subset=pd.read_csv(OUT/"actuator_ablation/by_subset.csv");v=subset[subset.model.isin(["V1",chosen])]
    panels=[]
    for subs in ("A","B","C"):
        panels.append(("Trajectory RMSE (rad/s)",f"Test-{subs} horizon (ms)",[(r.h*20,r.rmse,k+" "+m) for (k,m),r in v[v.subset==subs].groupby(["model","method"])],"line"))
    draw("horizons","Held-out accuracy under seeded recursion and teacher forcing",panels,"20 ms sample; histories reset by trajectory | by_subset.csv | selected actuator identified with seed 73")
    p=pd.read_csv(OUT/"closed_loop/test.csv")
    v=p[p.model.isin(["V1",chosen])&p.phase.isin([f"E{k}" for k in range(8)])]
    events=p[p.model.isin(["V1",chosen])&p.phase.eq("all")]
    draw("contact_events","Contact transitions in identical physical commands",[
        ("Model first lift (s)","True first lift (s)",[(g.lift_target,g.lift_model,m) for m,g in events.groupby("model")],"scatter"),
        ("First contact divergence (s)","Trajectory",[(np.arange(len(g)),g.first_divergence_s,m) for m,g in events.groupby("model")],"scatter"),
        ("Enters candidate (observed)","Model",[(list(events.model.unique()),events.groupby("model",sort=False).candidate_model.count(),"")],"bars")],
        "30 matched commands per model | missing events are blank in the scatter and excluded from observed-event counts")
    draw("physical","Matched command replay by True contact phase",[(label,"True phase",[(t.index,t[col],k) for k,r in v.groupby("model") for t in [r.groupby("phase").median(numeric_only=True)]],"bars")
        for col,label in (("ref_0","Reference RMSE (rad/s)"),("pitch","Pitch RMSE (deg)"),("torque_0","Torque RMSE (N m)"),("contact_mismatch","Contact disagreement"))],
        "30 paired independent test commands for each model | phase-specific availability | closed_loop/test.csv")
    id=pd.read_csv(DATA/"test_trajectories.csv").query("source_type=='D3'").iloc[0].trajectory_id
    signals={}
    for key in ("V1",chosen,"True"):
        with np.load(OUT/"closed_loop/test"/(key+"_"+id+".npz")) as z:
            signals[key]=pd.DataFrame(z["rows"],columns=COLUMNS)
    draw("reversal","Identical reversal command and independent physical responses",[(label,"Time (s)",[(r.time,r[col],k) for k,r in signals.items()],"line")
        for col,label in (("command_0","Command"),("ref_0","Internal reference (rad/s)"),("wheel_0","Encoder velocity (rad/s)"),
        ("torque_0","WheelPD torque (N m)"),("pitch","Body pitch (deg)"),("normal_2","Rear wheel load (N)"))],id+" | same physical start, 50 Hz | closed_loop/test/")
    f=pd.read_csv(OUT/"frozen_policy/summary.csv",dtype={"domain":str})
    f=f[f.domain.isin(["true","V1","V2"])]
    draw("frozen","Frozen policy evaluation with independently initialized actuator histories",[
        ("Complete 60 s (fraction)","Frozen actor",[(x.group,x.success_60/x.episodes,k) for k,x in f.groupby("domain")],"bars"),
        ("Handover (fraction)","Frozen actor",[(x.group,x.switch/x.episodes,k) for k,x in f.groupby("domain")],"bars")],
        "90 starts per cell | 3 policy seeds | same causal guard | frozen_policy/summary.csv")
    fb=pd.read_csv(OUT/"feedback_ablation/cost.csv")
    draw("feedback","Capture feedback cost at the same PPO interaction budget",[
        ("Extra control steps","Training rule",[(x.group,x.extra,str(s)) for s,x in fb.groupby("seed")],"bars"),
        ("Total physical substeps","Training rule",[(x.group,x.physics,str(s)) for s,x in fb.groupby("seed")],"bars")],
        "F0 shaped, F1 dense, F2 every sixth candidate | 262144 PPO steps per seed | cost.csv")
    vel=pd.read_csv(OUT/"low_speed/velocity_test.csv").iloc[::8]
    draw("velocity","Causal front-encoder and gyro speed estimate",[
        ("Estimated body speed (m/s)","MuJoCo body speed (m/s)",[(vel.target,vel.estimate,"front + gyro"),(vel.target,vel.all_four,"all wheels")],"scatter")],
        "Held-out task trajectories, paired front support; every eighth tick drawn | velocity_test.csv")
    if (OUT/"model_control_association/models.csv").exists():
        a=pd.read_csv(OUT/"model_control_association/models.csv")
        draw("association","Predictive accuracy and behavior of an unchanged PPO actor",
          [("Frozen actor success (fraction)",k,[(np.array([r[k]]),[r.frozen_fraction],r.model) for _,r in a.iterrows()],"scatter")
           for k in ("free100","e5_ref")],"Five actuator instances; 90 paired assessments per model | association/models.csv | no causal fit")
    if (OUT/"seed73_diagnostics/policy_73_true.csv").exists():
        pp={k:pd.read_csv(OUT/f"seed73_diagnostics/policy_73_{k}.csv") for k in ("V1","V2","true")}
        draw("seed73","Seed 73 closed-loop sensitivity on a separate development start",[(label,"Time (s)",[(v.time,v[col],k) for k,v in pp.items()],"line")
            for col,label in (("u","Actor command"),("ref_fl","Front reference (rad/s)"),("pitch_error_deg","Pitch error (deg)"),("rate","Pitch rate (rad/s)"))],
            "Frozen S2-FT / C3 | self-generated commands | seed73_diagnostics/")
    if not (OUT/"transfer/summary.csv").exists():return
    tr=pd.read_csv(OUT/"transfer/by_seed.csv",dtype={"domain":str})
    nominal=tr[(tr.domain=="true")&(tr.condition=="nominal")&tr.group.isin(["P1","P2","P3"])]
    draw("transfer","Paired ground-to-balance transfer on True Synthetic",[(label,"Training group",[(r.group,r[col]/r.episodes,str(k)) for k,r in nominal.groupby("seed")],"bars")
        for col,label in (("success_60","Complete 60 s"),("strict_60","Strict 60 s"),("eligible","Entered guard"),("low_speed_10","Low-speed fraction"))],
        "30 starts per training seed; denominator includes failures | nominal sim_rise | transfer/by_seed.csv")
    episodes=pd.read_csv(OUT/"transfer/episodes.csv",dtype={"domain":str})
    episodes=episodes[(episodes.domain=="true")&(episodes.condition=="nominal")&episodes.group.isin(["P1","P2","P3"])]
    draw("endpoints","Observed States at Live Handover",[
        ("Pitch rate (rad/s)","Pitch (deg)",[(g.handover_pitch,g.handover_rate,m) for m,g in episodes.groupby("group")],"scatter"),
        ("Body speed (m/s)","Pitch rate (rad/s)",[(g.handover_rate,g.handover_speed,m) for m,g in episodes.groupby("group")],"scatter")],
        "Equal PPO budget; paired True nominal trials; missing handovers remain in the formal denominator | transfer/episodes.csv")
    learning=[]
    for g in ("P1","P2","P3"):
        vals=[pd.read_csv(MODELS/g/str(s)/"validation.csv") for s in SEEDS]
        learning.append(("Development success (fraction)",g+" PPO steps",[(r.steps,r.success_10,str(s)) for s,r in zip(SEEDS,vals)],"line"))
    draw("ppo_learning","Independent ground validation during equal-budget PPO",learning,
         "10 s after handover; validation only | 12 paired starts per checkpoint | 3 training seeds | validation.csv")
    if (OUT/"robustness/summary.csv").exists():
        r=pd.read_csv(OUT/"robustness/summary.csv")
        for label,mask in (("delay",r.condition.str.startswith("delay")|r.condition.eq("nominal")),
            ("mechanical",r.condition.str.startswith(("mass","dead","mu","com"))|r.condition.eq("nominal")),
            ("combined",r.condition.isin(["nominal","mass_delay","offset_dead","slip_motion","motion"]))):
            local=r[mask].copy()
            if label=="delay":
                local["ms"]=local.condition.map(lambda s:60 if s=="nominal" else int(s[5:]));local=local.sort_values("ms")
            draw("robust_"+label,"True condition sensitivity of nominal and randomized policies",[
                ("Complete 60 s (fraction)","Condition",[(v.ms if label=="delay" else v.condition,v.success_60/v.episodes,g) for g,v in local.groupby("group")],"line" if label=="delay" else "bars")],
                "P1/P2 nominal, R01/R11 randomized | 3 seeds; 9 trials per perturbation, nominal 90 | robustness/summary.csv")
    if (OUT/"low_speed/episodes.csv").exists():
        s=pd.read_csv(OUT/"low_speed/episodes.csv")
        arr=[]
        for k,label in (("success_60","60 s support fraction"),("low_quality_60","60 s low-speed quality"),("tail_velocity_rms","Tail velocity RMS (m/s)"),("abs_displacement_m","Absolute displacement (m)")):
            if k not in s:continue
            arr.append((label,"Capture actor",[(z.index,z[k],g) for g,v in s.groupby("cohort")
                       for z in [v.groupby("group").agg({k:"mean" if k in ("success_60","low_quality_60") else "median"})]],"bars"))
        draw("low_speed","Zero target velocity and dynamic recovery on True Synthetic",arr,
             "Z0 frozen C3; Z1 original sensors; Z2 causal estimate; Z3 oracle | n by cohort in episodes.csv; last 5 s for speed")
        learning=[]
        for group in ("Z1","Z2","Z3"):
            log=pd.read_csv(MODELS/"low_speed"/group/"progress.csv")
            learning.append((log["time/total_timesteps"],log["rollout/ep_rew_mean"],group))
        draw("low_learning","Training the three independent zero-speed capture actors",
             [("Mean episode return","New PPO steps",learning,"line")],"Single policy seed 42; common 65,536-step budget | progress.csv")
