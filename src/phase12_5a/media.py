"""Render the registered Phase 12.5A comparisons using live MuJoCo replays."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..phase12_4_4.common import actor_path, cases, evaluator
from .common import MODELS, OUTPUT, VIDEOS, Z_STAR, digest, split_cases, write_json
from .control import fixed
from .evaluation import Trial, run_trials, trial_cases
from .figures import FIGURES
from .replay import Panel, encode


def panel_from_legacy(name, group, seed, domain, task, start, duration, condition="nominal", layout="planar", custom_label=None):
    checkpoint = actor_path(group, seed)
    trial = Trial(start, fixed(0.), ((0., duration, 0.),), task, condition, duration, task == "C")
    result, _, _, _, frames, robot = run_trials(evaluator(checkpoint), "O0", domain, seed, [trial],
                                                 condition, layout, video_case=0)
    return panel(name, frames, robot, custom_label or f"{group}/{seed} | {domain} | {condition}", result.iloc[0], checkpoint)


def panel(name, frames, robot, text, result, checkpoint=None):
    log = pd.DataFrame([r[0] for r in frames])
    if "target_velocity" not in log:
        log["target_velocity"] = 0.
    log["actual_velocity"] = log.base_velocity_x * np.cos(np.radians(log.yaw_deg)) + log.base_velocity_y * np.sin(np.radians(log.yaw_deg))
    log["error"] = log.actual_velocity - log.target_velocity
    log["rolling_rmse"] = log.error.pow(2).rolling(250, min_periods=1).mean().pow(.5)
    log["net_distance"] = log.base_position_x - log.base_position_x.iloc[0]
    log["travel_distance"] = log.base_position_x.diff().abs().fillna(0.).cumsum()
    log["pitch_error"] = log.pitch_deg - 29.9205712679
    log["handover_s"] = log.time - float(result.get("prefix_ticks", 0)) * .02
    flag = result.get("reason", result.get("failure_reason", "recorded end"))
    log["failure_reason"] = "rolling"
    log.loc[log.index[-1], "failure_reason"] = flag
    trajectory = np.asarray([r[1] for r in frames])
    root = OUTPUT / "replays"
    root.mkdir(exist_ok=True, parents=True)
    csv = root / (name + ".csv.gz")
    log.to_csv(csv, index=False, compression={"method":"gzip","mtime":0})
    poses = root / (name + ".npz")
    np.savez_compressed(poses,qpos=trajectory,time=log.time.to_numpy())
    p = Panel(robot.model, trajectory, log, text, "oblique" if robot.variant=="3d" else "side")
    return p, dict(trace=str(csv), pose_archive=str(poses), result=flag, checkpoint_sha256=digest(checkpoint) if checkpoint else None)


def goal_panel(name, actor_spec, trial, condition="nominal", layout="planar"):
    source, obs, training, seed = actor_spec
    actor = evaluator(source) if source else None
    tag = "Independent reference" if actor is None else Path(source).stem
    df, _, _, _, video, robot = run_trials(actor, obs, "true", seed, [trial], condition, layout, video_case=0)
    return panel(name, video, robot, f"{training} to True | {tag} | seed {seed}", df.iloc[0], source)


def chosen_actor():
    path = OUTPUT / "pilot_gate.json"
    if not path.is_file():
        return Z_STAR, "O0", "Z-Star", 2026
    info=json.loads(path.read_text(encoding="utf8"))
    route = MODELS / "GT-True/2026/validation_best.zip"
    if route.is_file():
        return route, info["observation"], "True PPO", 2026
    route = MODELS / info["group"] / "2026/validation_best.zip"
    return (route, info["observation"], info["group"], 2026) if route.is_file() else (Z_STAR, "O0", "Z-Star", 2026)


def render(preflight=False):
    path = VIDEOS / "manifest.json"
    old = json.loads(path.read_text(encoding="utf8")) if path.is_file() else []
    items = {item["file"]: item for item in old if item.get("telemetry") == 2}

    def clip(name, title, builders, gif=False, snapshot_s=2.):
        if name + ".mp4" in items and (VIDEOS / (name + ".mp4")).is_file():
            return
        p = [f() for f in builders]
        entry = encode(name, title, [a for a,b in p], VIDEOS, FIGURES, gif, snapshot_s)
        entry["sources"] = [b for a,b in p]
        entry["telemetry"] = 2
        items[entry["file"]] = entry
        write_json(path, list(items.values()))

    hist=cases("test","C")[0]
    clip("successful_and_failed_actors","Frozen actors on the same natural initial state",[
        lambda:panel_from_legacy("zstar_comparison","A01",2026,"true","C",hist,14.),
        lambda:panel_from_legacy("failed_seed_comparison","A01",42,"true","C",hist,14.)])
    starts = [split_cases("diagnostics","scan",1,v)[0] for v in (-.30,.30)]
    clip("equilibrium_scan","Independent signed initial speeds, frozen Z-Star",[
        lambda:panel_from_legacy("zstar_scan_negative","A01",2026,"true","B",starts[0],14.,custom_label="Z-Star: negative initial speed"),
        lambda:panel_from_legacy("zstar_scan_positive","A01",2026,"true","B",starts[1],14.,custom_label="Z-Star: positive initial speed")])
    initial = split_cases("diagnostics","static",1)[0]
    clip("deadzone_sensitivity","Frozen Z-Star under an actuator dead-zone intervention",[
        lambda:panel_from_legacy("zstar_dz_03","A01",2026,"true","A",initial,12.,"dz0.03"),
        lambda:panel_from_legacy("zstar_dz_09","A01",2026,"true","A",initial,12.,"dz0.09")])
    if preflight:
        return
    choice=chosen_actor()
    positive=Trial(initial,fixed(.1),((0,14.,.1),),"B","positive",14.)
    negative=Trial(initial,fixed(-.1),((0,14.,-.1),),"B","negative",14.)
    if choice[0] != Z_STAR:
        checkpoint_dir = Path(choice[0]).parent
        start_choice = (checkpoint_dir / "initial.zip", choice[1], f"{choice[2]} initial", choice[3])
        final_choice = (checkpoint_dir / "final.zip", choice[1], f"{choice[2]} final", choice[3])
        clip("goal_conditioned_learning","Initial and final trained actors under a positive target",[
            lambda:goal_panel("goal_actor_initial",start_choice,positive),
            lambda:goal_panel("goal_actor_final",final_choice,positive)])
    zero=Trial(hist,fixed(0.),((0,16.,0.),),"A","zero",16.,True)
    clip("zero_speed_regression","Frozen baseline and goal-conditioned zero target",[
        lambda:goal_panel("zero_baseline",(Z_STAR,"O0","Z-Star",2026),zero),
        lambda:goal_panel("zero_candidate",choice,zero)])
    clip("constant_speed","One frozen actor under signed constant targets",[
        lambda:goal_panel("fixed_plus",choice,positive),lambda:goal_panel("fixed_minus",choice,negative)])
    case_c=next(t for t in trial_cases("test","C") if t.label.startswith("+0.20_-0.20"))
    clip("low_speed_reversal","Actual response to a positive-to-negative command",[
        lambda:goal_panel("reversal_true",choice,case_c)],snapshot_s=9.)
    candidates = []
    for group in ("GT-True","GL-V1","GL-V2"):
        file=MODELS/group/"2026/run.json"
        if file.is_file():
            config=json.loads(file.read_text(encoding="utf8"))
            candidates.append((file.parent/"validation_best.zip",config["observation"],config["domain"],2026))
    if len(candidates)==3:
        clip("equal_budget_transfer","Common-init equal-budget checkpoints deployed to True",
             [lambda a=a,i=i:goal_panel(f"transfer_{i}",a,positive) for i,a in enumerate(candidates)])
    full=trial_cases("test","D")[0]
    clip("full_natural_60s","Uninterrupted natural four-wheel start and recorded 60 s goal program",[
        lambda:goal_panel("full_natural_actual",choice,full)], gif=True, snapshot_s=36.)
    clip("external_disturbance","Signed external impulse during closed-loop tracking",[
        lambda:goal_panel("disturbance_actual",choice,positive,"push20_0.2")],snapshot_s=10.4)
    clip("traditional_vs_ppo","Independent feedback and PPO under the same target",[
        lambda:goal_panel("feedback_constant",(None,"O0","feedback",2026),positive),
        lambda:goal_panel("ppo_constant",choice,positive)])
    clip("spatial_continuous","Unconstrained spatial model with frozen goal policy",[
        lambda:goal_panel("spatial_natural_actual",choice,full,layout="3d")],snapshot_s=17.)
    clip("recorded_failure","Historical drifting policy on a zero-speed task",[
        lambda:panel_from_legacy("legacy_drift_true","A01",42,"true","A",initial,14.)])
    write_json(path, list(items.values()))


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--preflight",action="store_true")
    args=p.parse_args()
    render(args.preflight)
