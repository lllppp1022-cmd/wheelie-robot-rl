"""Plot only measured samples, formal outcomes and recorded optimizer progress."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..phase12_2.media import panel,bars
from .common import *
from .evaluation import LOG

FIG=OUT/"figures"


def line(name,title,labels,source):
    panel(FIG/(name+".png"),title,labels,source=source)


def bar(name,title,keys,columns,y):
    bars(FIG/(name+".png"),title,list(keys),columns,y)


def append_training():
    rows=[]
    curves={}
    for f in MODELS.glob("*/*/run.json"):
        r=load_config(f)
        rows.append({k:r[k] for k in ("group","seed","domain","steps","observation","reward","wall_s","physics_substeps","initial_actor")}|
                    r["curriculum_tally"])
        curves.setdefault(r["group"],[]).append((r["seed"],pd.read_csv(f.parent/"validation.csv")))
    pd.DataFrame(rows).to_csv(OUT/"training_index.csv",index=False)
    for group,cur in curves.items():
        if group.startswith("pilot") or group=="quick":continue
        line("training_"+group,group+" zero-velocity PPO and independent validation",
             [(desc,"New PPO interactions [thousands]",[(z.step/1000,z[k],str(seed)) for seed,z in sorted(cur,key=lambda p:p[0])])
              for k,desc in (("median_rms","Median speed RMS [m/s]"),("mean_low","10 s joint low-speed"),("C_support","Natural-start 10 s support"),
                             ("prefix_ticks","Frozen swing-up integration ticks"),("course","Course phase"),("terminal","Snapshot initializations"))],
             "Independent short validation cohort; actor selected before long formal evaluation | validation.csv")


def make():
    folder(FIG)
    h=pd.read_csv(OUT/"historical_reproduction/criterion_counts.csv")
    bar("history_criteria","Historical low-speed failure decomposed per trajectory",h.group,
        {"Velocity RMS criterion":h.velocity_rms_pass,"Pitch criterion":h.pitch_rms_pass,
         "Support":h.support_pass,"Joint success":h.joint_low_speed_pass},"Successful trials / 30")
    hraw=pd.read_csv(OUT/"historical_reproduction/episodes.csv",dtype={"domain":str})
    hcase=hraw[hraw.group.isin(["Z0","Z1","Z2","Z3"])&hraw.domain.eq("true")]
    x=pd.crosstab(hcase.group,hcase.behavior)
    bar("historical_failure_types","Historical low-speed failure behavior in True",x.index,{k:x[k] for k in x},"Observed trials")
    fig,ax=plt.subplots(figsize=(7.4,4.1))
    for g,z in hcase.groupby("group"):
        ax.scatter(z.v_rms,z.pitch_rms,s=14,label=g,alpha=.6)
    ax.axvline(.10,color="#444",ls="--");ax.axhline(3,color="#444",ls="--")
    ax.set(xlabel="Last 5 s speed RMS [m/s]",ylabel="Last 5 s pitch RMS [deg]",title="Joint historical criteria on all 30 paired nominal trials")
    ax.legend();fig.tight_layout();fig.savefig(FIG/"history_joint.png",dpi=155);plt.close(fig)
    old={}
    for g in ("Z0","Z1","Z2","Z3"):
        with np.load(OUT/"historical_reproduction/runs"/f"{g}_true_42_C_history_nominal_planar.npz") as z:
            old[g]=pd.DataFrame(z["case_0"],columns=LOG)
    line("historical_drift","Real sustained drift of the four historical policies",
         [(label,"Time [s]",[(z.time,z[k],g) for g,z in old.items()]) for k,label in (("v","Body velocity [m/s]"),
           ("pitch_error","Pitch offset [deg]"),("x","Longitudinal displacement [m]"))],
         "Held-out historical case 0, seed 42, nominal True | historical_reproduction/runs")
    f=pd.read_csv(OUT/"physics/braking_episodes.csv")
    f=f[(f.task=="B")&f.condition.eq("nominal")]
    m=f.groupby("start_speed").median(numeric_only=True)
    line("braking_feasibility_metrics","Physical braking reference from positive and negative wheel speeds",
         [(label,"Initial body velocity [m/s]",[(m.index,m[k],"Independent feedback")])
          for k,label in (("brake_time","First sustained low-speed [s]"),("brake_distance","Braking distance [m]"),
                           ("max_pitch","Peak pitch offset [deg]"),("v_rms","Last 5 s speed RMS [m/s]"))],
         "True nominal | 5 paired starts per speed | braking_episodes.csv")
    a=pd.read_csv(OUT/"actuator_audit/steady_signal.csv")
    traces=a[a.id.lt(24)].sort_values("command")
    line("deadzone","Small-signal slope, hysteresis and residual reference",[
        (name,"Applied normalized command",[(z.command,z[k],g) for g,z in traces.groupby("domain")])
        for k,name in (("ref_hold","Held reference [rad/s]"),("ref_reversal","Reference after reversal [rad/s]"),
                       ("residual","Residual after release [rad/s]"),("torque_peak","Peak torque [Nm]"))],
         "Matched 20 ms commands | two signs and 12 amplitudes | True, Ideal, frozen V1 and V2")
    scan_schema=load_config(OUT/"actuator_audit/signal_schema.json")["columns"]
    with np.load(OUT/"actuator_audit/signals/007.npz") as archive:
        traces_={m:pd.DataFrame(archive[m],columns=scan_schema) for m in DOMAINS}
    line("small_signal_time","Real matched low-amplitude step, reversal and release",
         [(label,"Time [s]",[(q.time,q[key],m) for m,q in traces_.items()]) for key,label in (("action","Normalized input"),
           ("ref_0","Front reference [rad/s]"),("wheel_0","Front encoder [rad/s]"),("torque_max","Peak torque [Nm]"))],
         "One fixed 0.07-amplitude command sequence | ideal, nominal True and frozen V1/V2")
    s=pd.read_csv(OUT/"actuator_audit/prediction.csv")
    p=s.groupby(["domain","method","ms"]).rmse.median().reset_index()
    line("prediction","Small-signal prediction without future reference leakage",
         [("Reference RMSE [rad/s]", "Forecast time [ms]",[(v.ms,v.rmse,name) for name,v in p[p.method.eq(mode)].groupby("domain")])
          for mode in ("teacher","free")],
         "48 independent physical command traces | median per-trajectory RMSE | prediction.csv")
    p=OUT/"actuator_interventions/summary.csv"
    if p.exists():
        q=pd.read_csv(p).query("task=='A'").copy()
        spec=[]
        for k in ("dz","delay"):
            x=q[q.condition.str.startswith(k)].copy()
            x["at"]=x.condition.str[len(k):].astype(float)
            spec.append(("Last 5 s speed RMS [m/s]","Deadzone" if k=="dz" else "Absolute delay [ms]",
                         [(z["at"],z.v_rms_median,g) for g,z in x.sort_values("at").groupby("group")]))
        line("actuator_intervention","Independent True actuator interventions with frozen actors",spec,
             "Two matched initial states per condition and group | no nominal configuration changed")
    obs=pd.read_csv(OUT/"velocity_estimation/summary.csv")
    tab=obs.pivot(index="phase",columns="model",values="rmse").fillna(np.nan)
    bar("velocity_estimate","Encoder and IMU estimation under measured motion phases",tab.index,
        {column:tab[column] for column in tab},"Median trace RMSE [m/s]")
    p=pd.read_csv(OUT/"reward_pilot/diagnostics.csv")
    line("reward_pilot","True Synthetic observation and reward pilot",
         [("Speed RMS [m/s]","New PPO steps [thousands]",[(d.step/1000,d.median_rms,g) for g,d in p.groupby("group")])],
         "One independent development training seed; short validation | 65,536 PPO steps")
    append_training()
    train_index=pd.read_csv(OUT/"training_index.csv")
    core=train_index[train_index.group.isin(["TZ","LZ1","LZ2"])].sort_values(["group","seed"])
    if len(core):
        total=core[["static","moving","terminal","live"]].sum(axis=1)
        bar("course_fraction","Actual curriculum starts by fitted actor",[f"{r.group}/{r.seed}" for r in core.itertuples()],
            {k:core[k]/total for k in ("static","moving","terminal","live")},"Share of PPO episode starts")
        reward_frames=[]
        for m in core.itertuples():
            setting=load_config(MODELS/m.group/str(m.seed)/"run.json")
            reward_frames.append({k:setting["reward_totals"][k]/m.steps for k in setting["reward_totals"]}|
                                {"group":m.group,"seed":m.seed})
        tab=pd.DataFrame(reward_frames).groupby("group").median(numeric_only=True)
        terms=[k for k in tab if k!="seed"]
        bar("reward_components","Observed reward components averaged per added PPO tick",terms,
            {g:tab.loc[g,terms] for g in tab.index},"Mean per-tick reward")
    estimator_path=OUT/"velocity_estimation/formal_phase_summary.csv"
    if estimator_path.exists():
        stats=pd.read_csv(estimator_path)
        z=stats.pivot(index="phase",columns="estimate",values="delay_ms")
        bar("estimator_delay","Apparent delay from paired physical velocity traces",z.index,
            {k:z[k] for k in z},"Median alignment shift [ms]")
    tf=OUT/"transfer/summary.csv"
    if not tf.exists():return
    d=pd.read_csv(tf,dtype={"domain":str})
    main=d[d.group.isin(("TZ","LZ1","LZ2"))&d.condition.eq("nominal")].copy()
    for task in "ABC":
        z=main[main.task.eq(task)].set_index(["group","domain"])
        for field in ("success_60","strict_60","low_60","high_60"):
            z[field]=z[field]/z.trials
        labels=[f"{a} → {b}" for a,b in z.index]
        bar("transfer_"+task,"Equal-budget transfer · Task "+task,labels,
            {k:z[k] for k in ("success_60","strict_60","low_60","high_60")},"Fraction of paired starts")
    b=pd.read_csv(OUT/"transfer/by_seed.csv",dtype={"domain":str})
    b=b[b.group.isin(("TZ","LZ1","LZ2","Z6"))&b.condition.eq("nominal")&b.domain.eq("true")&b.task.eq("C")]
    z=b.pivot(index="group",columns="seed",values="low_60")
    bar("seeds","Low-speed complete-task outcomes in True by independent seed",z.index,
        {str(s):z[s] for s in z},"Successful starts / 30")
    e=pd.read_csv(OUT/"transfer/episodes.csv",dtype={"domain":str}).query("task=='B' and domain=='true' and condition=='nominal'")
    cols=[("brake_time","Braking time [s]"),("max_pitch","Peak pitch error [deg]"),
          ("brake_distance","Braking distance [m]"),("v_rms","Tail speed RMS [m/s]")]
    line("braking_mechanism","Signed initial velocity and actual braking behavior",[
        (label,"Initial longitudinal speed [m/s]",[(z.index,z[k],g) for g,y in e[e.group.isin(["TZ","LZ1","LZ2","Traditional"])].groupby("group")
              for z in [y.groupby("start_speed").median(numeric_only=True)]]) for k,label in cols],
         "True held-out trials | no deletion of unfinished trials from the denominator | median among measured values")
    curves={}
    for g in ("TZ","LZ1","LZ2","Z0"):
        f_=OUT/"transfer/runs"/f"{g}_true_42_B_test_nominal_planar.npz"
        with np.load(f_) as a:
            curves[g]=pd.DataFrame(a["case_38"],columns=LOG)
    line("simultaneous_braking","Matched braking from +0.60 m/s",
         [(l,"Time [s]",[(z.time,z[k],g) for g,z in curves.items()]) for k,l in
          (("v","Body velocity [m/s]"),("pitch_error","Pitch error [deg]"),("u","Command"),("reference","Internal wheel reference [rad/s]"),
           ("front_traction","Front traction [N]"),("x","Base position [m]"))],
         "Physically integrated logs | seed 42 and same held-out Task B start")
    line("phase_portrait","Pitch–velocity trajectories at a common braking start",
         [("Pitch error [deg]","Base speed [m/s]",[(z.v,z.pitch_error,g) for g,z in curves.items()])],
         "True nominal | Task B case 38 | curve orientation starts at the positive-velocity end")
    line("velocity_torque_portrait","Control effort while crossing the low-speed region",
         [("Peak wheel torque [Nm]","Base velocity [m/s]",[(q.v,q.torque,g) for g,q in curves.items()])],
         "True nominal | Task B init +0.60 m/s, seed 42, identical case | absolute torque")
    cc=pd.read_csv(OUT/"transfer/episodes.csv",dtype={"domain":str})
    cc=cc[cc.task.eq("C")&cc.domain.eq("true")&cc.condition.eq("nominal")]
    names=["Z0","Z1","TZ","LZ1","LZ2","Z6","B0"]
    fig,ax=plt.subplots(figsize=(7.6,4.4))
    ax.boxplot([cc[cc.group.eq(g)&cc.success_60].v_rms for g in names],tick_labels=names)
    ax.axhline(.10,ls="--",c="#994233",label="Tier 4 velocity");ax.axhline(.05,ls=":",c="#267080",label="Tier 5 velocity")
    ax.set(title="Last five-second velocity of surviving nominal Task C trials",ylabel="Speed RMS [m/s]")
    ax.legend();fig.tight_layout();fig.savefig(FIG/"tail_velocity_box.png",dpi=155);plt.close(fig)
    fc=OUT/"full_task/summary.csv"
    if fc.exists():
        z=pd.read_csv(fc).query("task=='C'")
        bar("reward_ablation","Observation × reward factorial · independent natural starts",z.group,
              {"60 s support":z.success_60/z.trials,"Low-speed":z.low_60/z.trials,"High-quality":z.high_60/z.trials},"Fraction over three seeds")
    rob=OUT/"robustness/summary.csv"
    if rob.exists():
        r=pd.read_csv(rob)
        for key,subset in (("push",r.condition.str.startswith("push")),("other",~r.condition.str.startswith("push"))):
            q=r[subset&r.task.eq("A")].copy()
            bar("robust_"+key,"True zero-speed robustness · independent two-wheel starts",q.condition.unique(),
                {g:x.set_index("condition").reindex(q.condition.unique()).low_60/x.set_index("condition").reindex(q.condition.unique()).trials
                 for g,x in q.groupby("group")},"Joint low-speed fraction")
        force_views={}
        for g in ("TZ","LZ2","Traditional"):
            source=OUT/"robustness/runs"/f"{g}_true_42_A_disturbance_push20_0.2_planar.npz"
            with np.load(source) as z:
                force_views[g]=pd.DataFrame(z["case_0"],columns=LOG)
        line("force_recovery","Physical response to a 20 N longitudinal impulse",
             [(label,"Time [s]",[(q.time,q[key],g) for g,q in force_views.items()]) for key,label in
              (("fx","Force [N]"),("v","Base velocity [m/s]"),("pitch_error","Pitch offset [deg]"),("x","World distance [m]"))],
             "True, 0.20 s pulse after 10 s, paired disturbance case 0; independent baseline and PPO")
    p=OUT/"spatial/summary.csv"
    if p.exists():
        q=pd.read_csv(p)
        a=q[q.task.eq("C")&q.condition.eq("nominal")]
        bar("spatial","Full 3D deployable planar-trained actor test",a.group,
            {"60 s support":a.success_60/a.trials,"Low-speed":a.low_60/a.trials,"High quality":a.high_60/a.trials},"Fraction / 30 starts")
        samples={}
        for g in ("TZ","LZ2","Z0"):
            with np.load(OUT/"spatial/runs"/f"{g}_true_42_C_test_nominal_3d.npz") as z:
                samples[g]=pd.DataFrame(z["case_0"],columns=LOG)
        line("spatial_motion","Longitudinal and lateral motion under the complete spatial model",
             [(label,"Time [s]",[(r.time,r[k],g) for g,r in samples.items()]) for k,label in
              (("v","Heading velocity [m/s]"),("lateral_v","Lateral velocity [m/s]"),("roll","Roll [rad]"),
               ("pitch_error","Pitch error [deg]"),("yaw_rate","Yaw rate [rad/s]"),("roll_rate","Roll rate [rad/s]"))],
             "Nominal complete spatial MuJoCo | P2 and three capture actors | seed 42 case 0")
