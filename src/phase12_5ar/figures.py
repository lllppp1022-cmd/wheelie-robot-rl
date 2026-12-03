"""Publication figures driven by recorded physics and registered checkpoints."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import MODELS, OUT
from .evaluation import I
from .study import read

FIGURES=OUT/"figures"


def data(relative):
    p=OUT/relative
    return pd.read_csv(p,dtype={"domain":str,"training_domain":str}) if p.is_file() else pd.DataFrame()


def write(fig,name):
    FIGURES.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIGURES/(name+".png"),dpi=180,facecolor="white",bbox_inches="tight")
    plt.close(fig)


def trace(file,index):
    if file.is_file():
        with np.load(file) as raw:
            return raw[f"case_{index}"]
    return np.empty((0,0))


def plot_architecture():
    from matplotlib.patches import FancyBboxPatch
    fig,ax=plt.subplots(figsize=(11,3.5),layout="constrained")
    ax.set_xlim(0,12)
    ax.set_ylim(0,4)
    ax.axis("off")
    shapes=((.1,1.6,2.5,"P2 Swing-up"),(3.2,1.6,2.5,"Z-Star balance"),(6.3,1.6,2.5,"Velocity Actor"),(9.5,1.6,2.35,"Z-Star final hold"))
    for x,y,w,label in shapes:
        ax.add_patch(FancyBboxPatch((x,y),w,1.,boxstyle="round,pad=.04,rounding_size=.08",
                                    edgecolor="#244b68",facecolor="#e8f1f7"))
        ax.text(x+w/2,y+.5,label,ha="center",va="center",fontsize=10,color="#17364c")
    for i,text in enumerate(("Rise latch","Entry hold","Brake and exit hold")):
        x=shapes[i][0]+shapes[i][2]
        nx=shapes[i+1][0]
        ax.annotate("",(nx,2.1),(x,2.1),arrowprops={"arrowstyle":"->","color":"#244b68"})
        ax.text((x+nx)/2,2.83,text,ha="center",fontsize=8)
    ax.text(.3,.70,"One causal action per control tick. A single MuJoCo state, actuator history and estimator across all switches.",fontsize=9,color="#355774")
    write(fig,"skill_architecture")


def audit_figures():
    old=data("reproduction/summary.csv")
    if len(old):
        fig,ax=plt.subplots(figsize=(8.5,4.7),layout="constrained")
        for group,frame in old.groupby("group"):
            if group in ("Z-Star","GT1-best","GT1-final","GT2","Traditional-old"):
                ax.plot(frame.target,frame.speed,"o-",label=group)
        ax.plot([-.2,.2],[-.2,.2],"--",color="grey",label="matching target")
        ax.set(xlabel="Target [m/s]",ylabel="Terminal signed velocity [m/s]",title="Historical signed velocity reproduction")
        ax.grid(alpha=.22)
        ax.legend(fontsize=8,ncol=2)
        write(fig,"historical_speed_response")
    signals=data("interface_audit/sign_and_velocity.csv")
    if len(signals):
        fig,axes=plt.subplots(2,2,figsize=(10,6.2),layout="constrained")
        for j,domain in enumerate(("ideal","true")):
            d=signals[signals.domain.eq(domain)]
            for sign,g in d.groupby("direction"):
                axes[0,j].plot(g.time,g.command,label=f"raw sign {sign}")
                axes[0,j].plot(g.time,g.delayed,"--",label=f"delayed sign {sign}")
                axes[1,j].plot(g.time,g.base_x,label=f"base sign {sign}")
                axes[1,j].plot(g.time,g.com_x,"--",label=f"CoM sign {sign}")
            axes[0,j].set(title=domain,ylabel="Normalized command")
            axes[1,j].set(xlabel="Time [s]",ylabel="Velocity [m/s]")
            for ax in axes[:,j]:
                ax.legend(fontsize=7)
                ax.grid(alpha=.2)
        write(fig,"actuation_sign_chain")
    rewards=data("reward_audit/frozen_state_grid.csv")
    if len(rewards):
        fig,axes=plt.subplots(1,3,figsize=(11.8,4.1),layout="constrained")
        for ax,profile in zip(axes,("VR0","VR1","VR2")):
            d=rewards[rewards.profile.eq(profile)&rewards.action.eq(.1)]
            for g,curve in d.groupby("goal"):
                ax.plot(curve.speed,curve.total,label=f"{g:+.2f}")
            ax.set(title=profile,xlabel="Instantaneous body speed [m/s]",ylabel="Reward" if profile=="VR0" else "")
            ax.grid(alpha=.2)
        axes[-1].legend(title="Goal",fontsize=7)
        write(fig,"reward_landscape")
    figures_reference()


def figures_reference():
    files=OUT/"feasibility/runs"
    old=trace(files/"historical_feedback_true_rest.npz",20)
    true=trace(files/"reference_true_rest.npz",20)
    ideal=trace(files/"reference_ideal_rest.npz",20)
    if len(true):
        fig,axes=plt.subplots(3,1,figsize=(9.6,8),sharex=True,layout="constrained")
        for label,curve in (("Original feedback",old),("Corrected True",true),("Corrected Ideal",ideal)):
            if not len(curve):continue
            for ax,key in zip(axes,("speed","pitch_deg","reference")):
                ax.plot(curve[:,I["time"]],curve[:,I[key]],label=label)
        axes[0].plot(true[:,I["time"]],true[:,I["goal"]],"--",color="grey",label="target")
        for ax,y in zip(axes,("Speed [m/s]","Pitch error [deg]","Wheel reference [rad/s]")):
            ax.set_ylabel(y);ax.grid(alpha=.2)
        axes[0].legend(fontsize=8,ncol=2)
        axes[-1].set_xlabel("Simulation time [s]")
        write(fig,"reference_comparison")
    dynamic=trace(files/"reference_true_reversal.npz",0)
    if len(dynamic):
        fig,axes=plt.subplots(2,1,figsize=(9,5.6),sharex=True,layout="constrained")
        t=dynamic[:,I["time"]]
        axes[0].plot(t,dynamic[:,I["speed"]],label="True measured")
        axes[0].plot(t,dynamic[:,I["goal"]],"--",label="Target")
        axes[0].legend()
        axes[1].plot(t,dynamic[:,I["front_load"]],label="Front axle")
        axes[1].plot(t,dynamic[:,I["rear_load"]],label="Rear axle")
        axes[1].legend()
        axes[0].set_ylabel("Speed [m/s]")
        axes[1].set(xlabel="Time [s]",ylabel="Contact load [N]")
        write(fig,"reference_reversal")


def training_figures():
    for mode in ("ideal_diagnostic","fixed_development","fixed_extended","fixed_diagnostic","fixed_velocity","goal_development","goal_reduced_noise","goal_conditioned","transfer_training"):
        records=sorted((MODELS/mode).glob("*/*/*/run.json"))
        if not records:
            continue
        fig,axes=plt.subplots(1,2,figsize=(10.6,4.5),layout="constrained")
        for run in records:
            r=read(run)
            curves=[]
            for s in run.parent.glob("validation_*.csv"):
                df=pd.read_csv(s)
                curves.append((int(s.stem.rsplit("_",1)[1]),df.passed.mean(),df.last_rmse.fillna(2.).median()))
            if not curves:continue
            a=np.asarray(sorted(curves))
            sign="±" if r["target"] is None else f"{r['target']:+.2f}"
            title=f"{r['group']}/{r['seed']} {sign}"
            line=axes[0].plot(a[:,0]/1000,a[:,1],marker=".",label=title)[0]
            axes[1].plot(a[:,0]/1000,a[:,2],marker=".",color=line.get_color())
        axes[0].set(ylim=(-.03,1.03),xlabel="PPO steps [thousand]",ylabel="Validation success")
        axes[1].set(xlabel="PPO steps [thousand]",ylabel="Median terminal error [m/s]")
        for ax in axes:ax.grid(alpha=.22)
        axes[0].legend(fontsize=6,ncol=2)
        write(fig,mode+"_learning")


def fixed_formal_figure():
    result=data("initialization_ablation/summary.csv")
    if result.empty:
        return
    inits=("TP-Scratch","TP-C3","TP-ZStar")
    conditions=[(seed,goal) for seed in (42,73,2026) for goal in (-.2,.2)]
    joint=np.full((len(inits),len(conditions)),np.nan)
    notes={}
    for row in result.itertuples():
        i=inits.index(row.group)
        j=conditions.index((row.training_seed,row.target))
        joint[i,j]=row.successes/row.trials
        notes[i,j]=f"{row.successes}/{row.trials}"
    fig,ax=plt.subplots(figsize=(9.5,3.6),layout="constrained")
    fill=ax.imshow(joint,vmin=0,vmax=1,cmap="YlGnBu",aspect="auto")
    ax.set_yticks(range(len(inits)),[s[3:] for s in inits])
    ax.set_xticks(range(len(conditions)),[f"{seed}\n{velocity:+.2f} m/s" for seed,velocity in conditions])
    for position,note in notes.items():
        i,j=position
        ax.text(j,i,note,color="white" if joint[i,j]>.55 else "#17364c",ha="center",va="center",fontweight="bold")
    fig.colorbar(fill,ax=ax,label="Joint success")
    ax.set(title="True fixed speed: independent 60 s evaluation",xlabel="Training seed and commanded speed")
    write(fig,"fixed_seed_matrix")


def terrain_figures():
    df=data("terrain_diagnostics/episodes.csv")
    if df.empty:return
    rough=df[df.kind.eq("T5")]
    grouped=rough.groupby(["layout","variant"])[["strict_old","strict_new"]].mean()
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.3),layout="constrained")
    grouped.plot.bar(ax=axes[0],rot=20,color=["#547d99","#ca8757"],ylim=(0,1.04))
    axes[0].set(xlabel="",ylabel="20 s strict support fraction")
    for name,values in rough.groupby(["layout","variant"]):
        axes[1].scatter(values.peak_left_right_height_m*1000,values.peak_normal_N,s=19,alpha=.65,label=" / ".join(name))
    axes[1].set(xlabel="Peak left/right terrain height difference [mm]",ylabel="Peak contact force [N]")
    axes[1].legend(fontsize=7)
    write(fig,"terrain_contact_pairs")
    fig,axes=plt.subplots(1,2,figsize=(10.7,4.2),layout="constrained")
    for label,values in rough.groupby(["layout","variant"]):
        axes[0].scatter(values.old_peak_slip,values.peak_new_ratio,label=" / ".join(label),alpha=.65)
        axes[1].scatter(values.peak_new_ratio,values.peak_slip_m_s,alpha=.65)
    axes[0].set(xlabel="Peak historical ratio",ylabel="Peak contact-point ratio")
    axes[1].set(xlabel="Peak contact-point ratio",ylabel="Peak slip speed [m/s]")
    axes[0].legend(fontsize=7)
    write(fig,"slip_ratio_audit")


def impact_figure():
    evidence=data("terrain_diagnostics/contact_impulse_summary.csv")
    if evidence.empty:
        return
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),layout="constrained")
    for row in evidence.itertuples():
        dt=round(row.step_s*1000)
        trace=data(f"terrain_diagnostics/T4_{row.layout}_{dt}ms.csv.gz")
        trace=trace[trace.time.between(row.peak_t-.060,row.peak_t+.060)]
        ax=axes[0 if row.layout=="planar" else 1]
        ax.plot((trace.time-row.peak_t)*1000,trace.normal_peak_N/1000,label=f"{dt} ms integration")
        ax.set(title=row.layout,xlabel="Time from each measured peak [ms]",ylabel="Single-contact force [kN]")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    write(fig,"step_contact_impulse")


def goal_input_figure():
    df=data("goal_response/summary.csv")
    if df.empty:
        return
    fig,axes=plt.subplots(1,2,figsize=(10.1,4.2),layout="constrained")
    for name,curve in df.groupby("condition_port"):
        axes[0].plot(curve.target,curve.speed,"o-",label=name)
        axes[1].plot(curve.target,curve.initial_action,"o-",label=name)
    alternative=data("goal_response/goal_reduced_noise/summary.csv")
    if len(alternative):
        nominal=alternative[alternative.condition_port.eq("command")]
        axes[0].plot(nominal.target,nominal.speed,"s--",label="reduced-noise candidate")
        axes[1].plot(nominal.target,nominal.initial_action,"s--",label="reduced-noise candidate")
    axes[0].plot([-.2,.2],[-.2,.2],"--",color="#808080",label="matching target")
    axes[0].set(xlabel="Physical test target [m/s]",ylabel="Tail mean measured velocity [m/s]")
    axes[1].set(xlabel="Physical test target [m/s]",ylabel="Initial raw Actor action")
    for ax in axes:
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    write(fig,"goal_response")


def render_figures():
    audit_figures()
    training_figures()
    fixed_formal_figure()
    terrain_figures()
    impact_figure()
    goal_input_figure()
    plot_architecture()
