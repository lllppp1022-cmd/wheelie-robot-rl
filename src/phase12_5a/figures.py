"""Generate research plots from recorded trials and PPO logs."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import MODELS, OUTPUT

FIGURES = OUTPUT / "figures"


def read(relative):
    path = OUTPUT / relative
    return pd.read_csv(path, dtype={"domain": str, "training_domain": str}) if path.is_file() else pd.DataFrame()


def save(fig, basename):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{basename}.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make():
    architecture()
    eq = read("equilibrium-scan/episodes.csv")
    if len(eq):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
        grid = eq[eq["mode"].eq("grid")]
        chosen = grid[grid.window_s.eq(120) & grid.group.isin(["Z0","A01","LZ1","LZ2","TZ","Z6"])]
        for (group, seed), frame in chosen.groupby(["group","seed"]):
            if (group, seed) not in (("A01",2026),("A01",42),("Z0",73),("LZ1",73),("LZ2",73),("TZ",73),("Z6",73)):
                continue
            frame = frame.assign(initial_nominal=np.round(frame.start_speed, 2))
            steady = frame.groupby("initial_nominal").tail_speed.median()
            axes[0].plot(steady.index, steady.values, "o-", ms=3, label=f"{group}/{seed}")
        tail = grid[grid.group.eq("A01")].groupby(["seed","window_s"]).tail_speed_rms.median().unstack(0)
        for seed, values in tail.items():
            axes[1].plot(values.index, values.values, "o-", label=f"seed {seed}")
        axes[0].set(xlabel="Initial longitudinal speed [m/s]", ylabel="Last 5 s signed speed [m/s]", title="120 s finite-horizon scan")
        axes[1].set(xlabel="Simulated elapsed time [s]", ylabel="Last 5 s speed RMS [m/s]", title="Identical architecture across three seeds")
        for ax in axes:
            ax.grid(alpha=.2)
            ax.legend(fontsize=7)
        save(fig, "equilibrium_scan")
    dz = read("deadzone-diagnostics/episodes.csv")
    if len(dz):
        dz = dz[dz.window_s.eq(60)]
        fig, axes = plt.subplots(1,2,figsize=(10.7,4.5),layout="constrained")
        for ax, pattern, dimension, xlabel in ((axes[0],"dz",2,"True dead zone"),(axes[1],"delay",5,"True delay [ms]")):
            active = dz[dz.condition.str.startswith(pattern) & dz.task.eq("A")].copy()
            active["param"] = active.condition.str[dimension:].astype(float)
            for (group, seed), frame in active.groupby(["group","seed"]):
                if group == "A01" or seed in (42,73):
                    med = frame.groupby("param").v_rms.median()
                    ax.plot(med.index, med.values, "o-", ms=3, label=f"{group}/{seed}")
            ax.set(xlabel=xlabel, ylabel="Last 5 s RMS [m/s]")
            ax.grid(alpha=.2)
            ax.legend(fontsize=7)
        save(fig, "deadzone_delay")
    history = read("history-sensitivity/summary.csv")
    if len(history):
        fig, ax = plt.subplots(figsize=(8,4.2), layout="constrained")
        for (name, seed), frame in history.groupby(["group","seed"]):
            v = frame.groupby("history").v_rms.median()
            ax.plot(v.index, v.values, "o-", label=f"{name}/{seed}")
        ax.set(ylabel="Last 5 s speed RMS [m/s]", xlabel="Causally integrated command prefix")
        ax.legend()
        save(fig,"history_sensitivity")
    act = read("actor-response/local_gradients.csv")
    if len(act):
        fig, axes = plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
        for (group, seed), frame in act.groupby(["group","seed"]):
            if (group,seed) not in (("A01",2026),("A01",42),("A01",73),("LZ1",73),("LZ2",73)):
                continue
            q = frame.assign(speed=np.round(frame.speed,1)).groupby("speed")
            axes[0].plot(q.actor_mean.median().index,q.actor_mean.median().values,label=f"{group}/{seed}")
            axes[1].plot(q.d_mean_d_obs_1.median().index,q.d_mean_d_obs_1.median().values,label=f"{group}/{seed}")
        axes[0].set(xlabel="Physical velocity [m/s]",ylabel="Deterministic command mean")
        axes[1].set(xlabel="Physical velocity [m/s]",ylabel="Local derivative wrt normalized pitch rate")
        for ax in axes:
            ax.legend(fontsize=8)
            ax.grid(alpha=.2)
        save(fig,"actor_response")
    models = list(MODELS.glob("*/*/run.json"))
    if models:
        fig, axes = plt.subplots(1, 2, figsize=(11,4.4), layout="constrained")
        for run in models:
            spec=json.loads(run.read_text(encoding="utf8"))
            if spec["observation"] == "O0":
                continue
            frames=[pd.read_csv(path) for path in sorted(run.parent.glob("validation_*.csv"))]
            if not frames:
                continue
            d=pd.concat(frames,ignore_index=True)
            narrow=d[d.label.isin(("+0.10","-0.10"))].groupby("step").tracked.mean()
            zero=d[d.label.eq("zero")].groupby("step").terminal_tracking_rmse.median()
            s=f"{spec['group']}/{spec['seed']}"
            axes[0].plot(narrow.index/1000,narrow.values,"o-",label=s)
            axes[1].plot(zero.index/1000,zero.values,"o-",label=s)
        axes[0].set(ylabel="±0.10 m/s paired validation success",xlabel="PPO interactions [thousand]",ylim=(-.03,1.03))
        axes[1].set(ylabel="Zero-target validation RMSE [m/s]",xlabel="PPO interactions [thousand]")
        for ax in axes:
            ax.legend(fontsize=7)
            ax.grid(alpha=.22)
        save(fig,"training_progress")
    local=read("goal-response/local_actions.csv")
    if len(local):
        fig, ax=plt.subplots(figsize=(8,4.4),layout="constrained")
        for (group, seed), d in local.groupby(["group","seed"]):
            v=d.groupby("goal").action.mean()
            ax.plot(v.index,v.values,"o-",label=f"{group}/{seed}")
        ax.set(ylabel="Mean deterministic command",xlabel="Goal input [m/s]")
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
        save(fig,"goal_response")
    final = read("full-task/episodes.csv")
    if len(final):
        fig, ax = plt.subplots(figsize=(9,4.6), layout="constrained")
        block = final[final.condition.eq("nominal")].groupby("group")[["finished","tracked","high_60"]].mean()
        block.plot.bar(ax=ax,ylim=(0,1),rot=0,color=["#327399","#ce7a4b","#6e977e"])
        ax.set(ylabel="Independent trial fraction")
        save(fig,"full_task")
    z = read("zero-regression/episodes.csv")
    if len(z):
        fig, ax = plt.subplots(figsize=(10,4.5),layout="constrained")
        rates=z.query("task == 'A' and domain == 'true'").groupby(["group","seed"]).high_60.mean().unstack()
        rates.plot.bar(ax=ax,rot=0,color=["#34789f","#e18a44","#6578a0"],ylim=(0,1.05))
        ax.set(ylabel="Grade 5 zero-speed success",xlabel="Condition and continuation seed")
        save(fig,"zero_regression")
    examples = sorted((OUTPUT/"full-task/runs").glob("*_nominal_planar.npz"))
    if examples:
        with np.load(examples[0]) as src:
            trace=src["case_0"]
            columns=list(src["columns"])
        if len(trace):
            t=trace[:,0]-trace[0,0]+.02
            fig, axes=plt.subplots(3,1,figsize=(10,7),sharex=True,layout="constrained")
            axes[0].plot(t,trace[:,-1],label="goal",color="#d6783f")
            axes[0].plot(t,trace[:,1],label="measured",color="#28658e")
            axes[0].legend()
            axes[1].plot(t,trace[:,columns.index("pitch_error")],color="#28658e")
            axes[2].plot(t,trace[:,columns.index("front_traction")],color="#6e977e")
            for ax,y in zip(axes,("Velocity [m/s]","Pitch error [deg]","Front axle traction [N]")):
                ax.set_ylabel(y)
                ax.grid(alpha=.22)
            axes[-1].set_xlabel("Seconds since handover")
            save(fig,"full_task_mechanism")

def architecture():
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11.4,3.9), layout="constrained")
    ax.set(xlim=(0,12), ylim=(0,4))
    ax.axis("off")
    boxes = [
        (.15,2.4,2.2,.98,"Frozen H-Compact\n32 inputs"),
        (.15,.66,2.2,.98,"Current goal + optional\nvelocity estimate"),
        (3.0,1.48,2.15,1.1,"Goal-conditioned\nPPO actor"),
        (5.69,1.48,1.7,1.1,"Joystick\ncommand"),
        (8.0,1.48,1.7,1.1,"Frozen\nactuator"),
        (10.2,1.48,1.66,1.1,"WheelPD\nMuJoCo"),
    ]
    for x,y,w,h,label in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.03,rounding_size=.08",
                                    facecolor="#eef4f8",edgecolor="#325a76"))
        ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=10,color="#15374d")
    for x,y,xx,yy in ((2.35,2.9,3.,2.15),(2.35,1.15,3.,1.85),(5.15,2.03,5.69,2.03),
                       (7.39,2.03,8.,2.03),(9.7,2.03,10.2,2.03)):
        ax.annotate("",(xx,yy),(x,y),arrowprops=dict(arrowstyle="->",color="#325a76",lw=1.3))
    ax.text(.17,.14,"Actor inference at 50 Hz. True speed can enter the PPO cost during training only.",
            fontsize=9.5,color="#355970")
    save(fig,"goal_architecture")
