"""Generate figures from paired MuJoCo trajectories and the archived PPO rollouts."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import GROUPS, MODELS, OUT, ROOT, SEEDS, config, read, record_paths, write_json

FIG = OUT / "figures"
COLORS = ("#163e61", "#40a1ad", "#bd5e38", "#d3a94f", "#70547d", "#7e923c")


def data(relative):
    path = OUT / relative
    return pd.read_csv(path, dtype={"domain": str, "training_domain": str}) if path.is_file() else pd.DataFrame()


def raw(path, index=0):
    with np.load(path, allow_pickle=False) as archive:
        return pd.DataFrame(archive[f"case_{index}"], columns=archive["columns"])


def save(fig, name, title, origin):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.suptitle(title, x=.05, ha="left", fontweight="bold", color="#173750", fontsize=14)
    path = FIG / f"{name}.png"
    fig.savefig(path, dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    write_json(path.with_suffix(".json"), {"title": title, "source": str(origin)})
    return path


def heat(ax, values, col_names, row_names, *, fmt=".0%", limits=(0, 1), cmap="Blues"):
    v = np.array(values, dtype=float)
    image = ax.imshow(v, aspect="auto", cmap=cmap, vmin=limits[0], vmax=limits[1])
    ax.set_xticks(range(len(col_names)), col_names, rotation=0)
    ax.set_yticks(range(len(row_names)), row_names)
    for (i, j), x in np.ndenumerate(v):
        if np.isfinite(x):
            color = "white" if image.norm(x) > .62 else "#1b3549"
            ax.text(j, i, format(x, fmt), ha="center", va="center", fontsize=8, color=color)
    return image


def parent_figures():
    parents = data("parent_reproduction/summary.csv")
    if parents.empty:
        return
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.2, 3.8), layout="constrained", width_ratios=(1, 1.22))
    p = parents.copy()
    p["checkpoint"] = p.parent + " / " + p.parent_seed.astype(str)
    mark = p.pivot(index="checkpoint", columns="split", values=["passed", "episodes"])
    matrix = mark["passed"] / mark["episodes"]
    heat(ax, matrix.values, ["Original starts", "New starts"], matrix.index)
    for i, r in p[p.selected & p.split.eq("new")].reset_index(drop=True).iterrows():
        trace = raw(OUT / f"parent_reproduction/runs/{r.parent}_{r.parent_seed}_new.npz")
        bx.plot(trace.time, trace.speed, color=COLORS[i], label=f"{r.parent} {r.parent_seed}")
        bx.axhline(r.goal, color=COLORS[i], alpha=.6, ls=":")
    bx.set(xlabel="Simulation time (s)", ylabel="Forward speed (m/s)")
    bx.legend(fontsize=8)
    save(fig, "parent_reproduction", "Frozen parents  |  support and speed task", "parent_reproduction/{summary.csv,runs/*_new.npz}, paired case 0; True")
    eq = data("goal_expansion/summary.csv")
    if not eq.empty:
        fig, ax = plt.subplots(figsize=(8.5, 3.0), layout="constrained")
        labels = eq.parent + " / " + eq.parent_seed.astype(str)
        ax.bar(range(len(eq)), eq.max_abs, color=COLORS[0])
        ax.axhline(1e-6, ls="--", color=COLORS[2], label="Acceptance threshold")
        ax.set_xticks(range(len(eq)), labels, rotation=14, fontsize=8)
        ax.set_ylabel("Maximum action difference")
        ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
        ax.legend()
        save(fig, "equivalence", "Expansion preserves the parent action mean", "goal_expansion/summary.csv; deterministic parent trajectories, before PPO")


def curriculum():
    cfg = config()
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.05), layout="constrained", sharey=True)
    steps = np.array([*cfg["boundaries"], cfg["training"]["formal"]]) / 1000
    for i, (ax, (parent, schedule)) in enumerate(zip(axes, cfg["progressive"].items())):
        bounds = np.array([*schedule, schedule[-1]])
        ax.fill_between(steps, bounds[:, 0], bounds[:, 1], step="post", alpha=.28, color=COLORS[i])
        ax.step(steps, bounds[:, 0], where="post", color=COLORS[i])
        ax.step(steps, bounds[:, 1], where="post", color=COLORS[i])
        for lev in [-.2, .2]:
            ax.axhline(lev, ls=":", color="#3f4652")
        ax.axvline(262.144, ls="--", color="#5e6d7a", lw=1)
        ax.set(title=parent, xlabel="PPO steps (thousands)", xlim=(0, 525), ylim=(-.225, .225))
    axes[0].set_ylabel("Command envelope (m/s)")
    save(fig, "curriculum", "Registered curriculum envelopes  |  common final 262,144 steps", "configs/phase12_5ar2/protocol.yaml; boundary design, not empirical data")
    rows = []
    for path in record_paths("formal"):
        r = read(path)
        for tag, count in read(path.parent / "training_distribution.json", {}).get("steps", {}).items():
            stage, velocity = tag.split("/")
            rows.append((r["group"], int(stage), float(velocity), count))
    if not rows:
        return
    frame = pd.DataFrame(rows, columns=["group", "stage", "velocity", "samples"])
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 5), layout="constrained", sharex=True, sharey=True)
    for (name, block), ax in zip(frame.groupby("group"), axes.flat):
        for stage, sub in block.groupby("stage"):
            weights, edges = np.histogram(sub.velocity, np.linspace(-.205, .205, 22), weights=sub.samples)
            ax.stairs(weights / weights.sum(), edges, color=COLORS[stage], label=f"S{stage}", lw=1.2)
        ax.set(title=name, ylim=(0, 1.03))
    axes[0, 0].set_ylabel("Sample share")
    axes[1, 0].set_ylabel("Sample share")
    axes[1, 1].set_xlabel("Actual commanded speed (m/s)")
    axes[0, 2].legend(fontsize=7, ncol=2)
    save(fig, "actual_curriculum", "Empirical velocity distribution in each training stage", "models/phase12_5ar2/formal/*/*/training_distribution.json; pooled continuation seeds 42,73,2026, True")


def training():
    events = []
    logs = []
    fixed = []
    for path in record_paths("formal"):
        r = read(path)
        for item in r["validation"]:
            keys = dict(group=r["group"], seed=r["seed"], step=item["step"])
            events.append(dict(item, **{"group":r["group"], "seed":r["seed"]}))
            v = pd.read_csv(path.parent/f"validation_{item['step']}.csv")
            rates = v[v.evaluation_suite.eq("fixed")].groupby("target").passed.mean()
            fixed.extend(dict(keys, goal=g, rate=val) for g,val in rates.items())
        for file in sorted(path.parent.glob("log_*/progress.csv")):
            log = pd.read_csv(file)
            log["group"], log["seed"] = r["group"], r["seed"]
            logs.append(log)
    if not events:
        return
    ev = pd.DataFrame(events)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), layout="constrained", sharex=True)
    spec = [("support", "Strict support", 1.), ("parent", "Parent task", 1.),
            ("rmse", "Median speed RMSE (m/s)", None), ("log_std", "Policy log standard deviation", None)]
    for ax, (col, label, limit) in zip(axes.flat, spec):
        for i, (name, block) in enumerate(ev.groupby("group")):
            stats = block.groupby("step")[col].agg(["median", "min", "max"])
            x = stats.index.to_numpy()/1000
            ax.plot(x, stats["median"], color=COLORS[i], label=name, marker=".", ms=3)
            ax.fill_between(x, stats["min"], stats["max"], alpha=.09, color=COLORS[i])
        if limit:
            ax.set_ylim(-.03, 1.03)
        ax.axvline(262.144, ls=":", color="gray")
        ax.set_ylabel(label)
    axes[0,0].legend(fontsize=7, ncol=3)
    axes[1,0].set_xlabel("PPO steps (thousands)")
    axes[1,1].set_xlabel("PPO steps (thousands)")
    save(fig, "validation", "Checkpoint learning curves  |  seed median and full range", "formal/*/*/validation_log.json; True; two fixed evaluation starts per goal, four parent starts; 42,73,2026")
    fp = pd.DataFrame(fixed)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.9), layout="constrained", sharex=True, sharey=True)
    for (name, block), ax in zip(fp.groupby("group"), axes.flat):
        m = block.pivot_table(index="goal", columns="step", values="rate")
        ax.imshow(m.values, aspect="auto", vmin=0, vmax=1, cmap="Blues")
        ax.set(xticks=np.arange(len(m.columns)), xticklabels=[f"{s//1000}" for s in m.columns],
               yticks=np.arange(len(m.index)), yticklabels=[f"{v:+.1f}" for v in m.index], title=name)
        ax.tick_params(labelsize=7)
    axes[1,0].set_xlabel("PPO steps (thousands)")
    axes[0,0].set_ylabel("Goal (m/s)")
    fig.colorbar(axes[0,0].images[0], ax=axes, label="Fixed-task pass fraction", shrink=.72)
    save(fig, "checkpoint_matrix", "Acquired and retained commands throughout training", "formal/*/*/validation_*.csv; validation only; all six groups, three seeds")
    if logs:
        full = pd.concat(logs, ignore_index=True)
        metrics = [("rollout/ep_rew_mean","Episode return"),("train/approx_kl","Approximate KL"),
                   ("train/clip_fraction","PPO clipping fraction"),("train/entropy_loss","Entropy loss")]
        fig, axes = plt.subplots(2, 2, figsize=(10.2, 5.6), layout="constrained", sharex=True)
        for ax, (col, label) in zip(axes.flat, metrics):
            for i,(name,group) in enumerate(full.groupby("group")):
                if col in group:
                    y=group.groupby("time/total_timesteps")[col].median().rolling(5,min_periods=1).mean()
                    ax.plot(y.index/1000, y, color=COLORS[i], lw=1.2, label=name)
            ax.set_ylabel(label)
        axes[0,0].legend(fontsize=7,ncol=2)
        axes[1,0].set_xlabel("PPO steps (thousands)")
        axes[1,1].set_xlabel("PPO steps (thousands)")
        save(fig, "ppo_updates", "On-policy PPO updates  |  medians over three continuation seeds", "formal/*/*/log_*/progress.csv; trailing five logged iterations, True")
    gr = [(row["group"],row["seed"],row["step"],k,v) for row in events for k,v in row["gradient_cosine"].items()]
    if gr:
        grad=pd.DataFrame(gr,columns=["group","seed","step","pair","cosine"])
        fig,ax=plt.subplots(figsize=(8.8,3.7),layout="constrained")
        for i,(pair,sub) in enumerate(grad.groupby("pair")):
            for j,(g,part) in enumerate(sub.groupby("group")):
                ax.scatter(j+(i-1)*.17+np.linspace(-.04,.04,len(part)),part.cosine,color=COLORS[i],s=13,alpha=.72,
                           label=pair if j==0 else None)
        ax.set(xticks=range(6),xticklabels=list(GROUPS),ylim=(-1.1,1.1),ylabel="Gradient cosine")
        ax.axhline(0,color="gray",ls=":")
        ax.legend(fontsize=8,ncol=3)
        save(fig,"gradients","Policy gradient alignment across speed signs","formal/*/*/validation_log.json; actual rollout batches at 131072 and 262144; omitted pairs lack samples")


def formal():
    seeds = data("ablation/seed_results.csv")
    if seeds.empty:
        return
    cols = ["strict", "v_-0.20", "v_-0.10", "zero4", "v_+0.10", "v_+0.20", "switch", "reversal", "full"]
    averages = seeds.groupby("group")[cols].mean()
    fig, ax = plt.subplots(figsize=(10.4, 4.4), layout="constrained")
    heat(ax, averages.values, ["Support", "-0.20", "-0.10", "Zero L4", "+0.10", "+0.20", "Accel/stop", "Reverse", "60 s"], averages.index)
    save(fig, "ablation", "Formal single-Actor performance  |  three continuation seeds", "ablation/seed_results.csv; True to True, validation-selected snapshots; 20 A, 10 C, 5 D and 30 E paired starts per program/seed")
    fig,axes=plt.subplots(1,3,figsize=(10.8,3.6),layout="constrained")
    for ax,(key,title) in zip(axes,[("full","60 s program"),("fixed_rmse","Fixed speed RMSE (m/s)"),("forgetting_pp","Parent loss (points)")]):
        for i,(seed,sub) in enumerate(seeds.groupby("seed")):
            sub=sub.set_index("group").reindex(list(GROUPS))
            ax.plot(range(6),sub[key],marker="o",lw=.9,ms=4,color=COLORS[i],label=str(seed))
        ax.set(title=title,xticks=range(6),xticklabels=list(GROUPS))
        ax.tick_params(axis="x",labelsize=8)
    axes[0].legend(fontsize=8)
    save(fig,"seed_results","Reliability and forgetting under matched budgets","ablation/seed_results.csv; all formal seeds, True/True, paired test cases")
    fixed=data("constant_velocity/episodes.csv")
    if not fixed.empty:
        fig,axes=plt.subplots(1,2,figsize=(10.3,3.8),layout="constrained")
        for i,(g,sub) in enumerate(fixed.groupby("group")):
            for ax,metric,label in zip(axes,["passed","last_bias"],["Task pass fraction","Signed speed bias (m/s)"]):
                series=sub.groupby("target")[metric].median() if metric=="last_bias" else sub.groupby("target")[metric].mean()
                ax.plot(series.index,series,marker=".",color=COLORS[i],lw=1.2,label=g)
                ax.set(xlabel="Commanded velocity (m/s)",ylabel=label)
        axes[0].legend(ncol=3,fontsize=7)
        save(fig,"intermediate","Fixed and intermediate commands evaluated on paired physical starts","constant_velocity/episodes.csv; A=20 and B=10 starts/goal/seed, 60 s, all six formal groups")
    if not (e:=data("transfer/episodes.csv")).empty:
        matrix=e.pivot_table(index="training_domain",columns="domain",values="passed",aggfunc="mean")
        fig,ax=plt.subplots(figsize=(5.7,3.7),layout="constrained")
        heat(ax,matrix.values,matrix.columns,matrix.index)
        ax.set(xlabel="Evaluation actuator",ylabel="Training actuator")
        save(fig,"transfer","Cross-actuator joint success", "transfer/episodes.csv; conditional release, all executed tasks and seeds")


def measured_traces():
    paths = {"acceleration": ("reversal","C"), "reversal": ("reversal","D"),
             "independent": ("independent_full_task","E"), "natural": ("full_task","F"),
             "spatial": ("spatial","D"), "disturbance": ("robustness","D")}
    preferred = read(OUT/"goal_response"/"candidate.json",{}) or {}
    wanted=preferred.get("group")
    for name,(area,suite) in paths.items():
        available=sorted((OUT/area/"runs").glob(f"*_{suite}_*.npz"))
        if not available:
            continue
        candidates=[p for p in available if wanted and wanted in p.name] or available
        path=candidates[0]
        test=pd.read_csv(path.with_suffix(".csv"))
        index=0
        trace=raw(path,index)
        fig,axes=plt.subplots(3,1,figsize=(9.4,5.5),layout="constrained",sharex=True)
        for ax, cols, unit in zip(axes,[("goal","speed","estimated"),("action","delayed"),("reference","wheel_speed")],
                                    ["Body speed (m/s)","Command (normalized)","Wheel speed (rad/s)"]):
            for i,c in enumerate(cols):
                ax.plot(trace.time,trace[c],label=c,ls="--" if c in ("goal","reference") else "-",color=COLORS[i],lw=1.2)
            ax.set_ylabel(unit)
            ax.legend(fontsize=8,ncol=3,loc="best")
        axes[-1].set_xlabel("Physics time (s)")
        save(fig,name,f"{suite}  |  case {index}, {path.stem}  |  {'PASS' if test.iloc[index].passed else 'FAIL'}",str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path))


def render_figures():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":"#293f51","axes.titlecolor":"#173750","savefig.facecolor":"white"})
    parent_figures()
    curriculum()
    training()
    formal()
    measured_traces()

    goal_probe_figures()


def goal_probe_figures():
    scans = data("goal_response/summary.csv")
    if scans.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), layout="constrained")
    for i, (label, grp) in enumerate(scans.groupby("intervention", sort=False)):
        group=grp.sort_values("target")
        for ax, key in zip(axes, ("steady_speed", "first_second_action")):
            ax.plot(group.target, group[key], marker="o", ms=3, color=COLORS[i], label=label)
            ax.set_xlabel("Environmental command (m/s)")
    axes[0].plot([-.2,.2],[-.2,.2],ls=":",color="gray")
    axes[0].set_ylabel("Measured steady speed (m/s)")
    axes[1].set_ylabel("Mean first-second action")
    axes[0].legend(fontsize=8)
    save(fig,"response","Command-input interventions with paired rest starts","goal_response/{summary.csv,candidate.json}; nine commands with frozen candidate checkpoint; test=True, 3 starts/command")
    contact=data("goal_response/mechanism/contact_forces.csv.gz")
    if not contact.empty:
        frame=contact[contact.case.eq(contact.case.iloc[0])]
        fig, axes=plt.subplots(4,1,figsize=(9.3,6.2),layout="constrained",sharex=True)
        groups=[("target_velocity","actual_velocity"),("pitch_deg",),("wheel_torque_front_mean",),
                ("contact_tangential_force_N",)]
        for ax,keys,label in zip(axes,groups,["Body speed (m/s)","Pitch (deg)","Wheel torque (N m)","Contact force (N)"]):
            for i,key in enumerate(keys):
                ax.plot(frame.time_s,frame[key],color=COLORS[i],lw=1,label=key)
            ax.set_ylabel(label)
            ax.legend(fontsize=7)
        axes[-1].set_xlabel("Physics time (s)")
        save(fig,"mechanism","Actuation and tangential contact during a measured maneuver","goal_response/mechanism/contact_forces.csv.gz; first archived paired case")