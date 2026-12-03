"""Holdout scoring for fixed, switching and complete goal-conditioned tasks."""
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
import pandas as pd

from ..phase12_4.plant import feedback_from
from ..phase12_4_4.common import DOMAINS, PREVIOUS, backend, evaluator, get_guard
from ..phase12_4_4.evaluation import (I, LOG, cache_traction, conditions, first_run,
                                    force_setting, grade, initial_state, rms, series)
from ..phase12_4_4.plant import body_speed, predict
from .common import DT, OUTPUT, protocol, split_cases
from .control import FULL_WINDOWS, GoalEnv, fixed, full, switching

COLUMNS = (*LOG, "target")


@dataclass(frozen=True)
class Trial:
    start: object
    command: object
    windows: tuple
    task: str
    label: str
    duration: float
    ground: bool = False


def trial_cases(split, task, quick=False):
    final = split == "test" and not quick
    if task == "A":
        return [Trial(case, fixed(0), ((0, 60, 0),), task, "zero", 60., True)
                for case in split_cases(split, "ground", 30 if final else 3)]
    if task in ("Zs", "Zm", "Zt"):
        source = "ground" if task == "Zt" else task
        speeds = (-.16, .16) if task == "Zm" else (0.,)
        n = 4 if final else 2
        return [Trial(case, fixed(0), ((0, 60, 0),), task, f"{speed:+.2f}", 60., task == "Zt")
                for speed in speeds for case in split_cases(split, source, n, speed)]
    if task == "D":
        cases = split_cases(split, "ground", 30 if final else 4)
        return [Trial(case, full(mirror), tuple((a, b, g * mirror) for a, b, g in FULL_WINDOWS),
                      task, "program" if mirror == 1 else "mirror", 60., True)
                for i, case in enumerate(cases) for mirror in (1 if i % 2 == 0 else -1,)]
    if task in "BE":
        goals = protocol()["benchmark_goals" if task == "B" else "interpolation_goals"]
        return [Trial(case, fixed(goal), ((0, 60, goal),), task, f"{goal:+.2f}", 60.)
                for goal in goals for case in split_cases(split, task, (10 if task == "B" else 5) if final else 2)]
    cases = split_cases(split, task, 5 if final else 2)
    profiles = [(0., goal, True) for goal in protocol()["benchmark_goals"]] + [(-.20,.20,False),(.20,-.20,False)]
    trials = []
    for (before, goal, out), (i, start) in product(profiles, enumerate(cases)):
        ramp = i % 2 == 1
        command = switching(before, goal, out, ramp)
        windows = ((9 if ramp else 7, 14 if out else 22, goal),)
        if out:
            windows += ((16 if ramp else 14, 22, before),)
        trials.append(Trial(start, command, windows, task, f"{before:+.2f}_{goal:+.2f}_{'ramp' if ramp else 'step'}", 22.))
    return trials


def window_metrics(a, begin, end, target, length):
    i, j = round(begin / DT), round(end / DT)
    if len(a) < j:
        return dict(passed=False)
    region = a[i:j]
    tail = region[-round(length / DT):]
    error = tail[:, I["v"]] - target
    rmse, bias = rms(error), float(error.mean())
    pitch = rms(tail[:, I["pitch_error"]])
    strict = bool(tail[:, I["strict"]].all())
    tolerance = max(.03, .20 * abs(target))
    settle = first_run((abs(region[:, I["v"]] - target) <= tolerance) & region[:, I["strict"]].astype(bool), 50)
    if target:
        at_small_goal = abs(target) <= .100001
        passed = rmse <= (.03 if at_small_goal else .05) and abs(bias) <= (.025 if at_small_goal else .03)
        passed = passed and bool((tail[:, I["v"]] * target > 0).all())
    else:
        passed = rmse <= .10
    return dict(passed=bool(passed and pitch <= 3. and strict), rms=rmse, bias=bias,
                pitch_rms=pitch, settle_s=None if settle is None else float(settle * DT),
                wrong_direction_s=float(np.count_nonzero(region[:, I["v"]] * target < 0) * DT),
                overrun=float(np.max(abs(region[:, I["v"]] - target))), signed_mean=float(tail[:, I["v"]].mean()))


def score(trajectory, case, reason, captured, starting_x, starting_speed):
    a = np.asarray(trajectory, dtype=np.float64).reshape(-1, len(COLUMNS))
    legacy = grade(a[:, :-1], reason, captured, starting_speed, starting_x)
    finished = captured and reason == "time_limit" and len(a) == round(case.duration / DT)
    windows = [window_metrics(a, start, stop, target, 5 if case.task in "ABE" else 2)
               for start, stop, target in case.windows]
    signs = [np.sign(w["signed_mean"]) for (_, _, goal), w in zip(case.windows, windows) if goal and "signed_mean" in w]
    reversal = 1 in signs and -1 in signs
    final_zero = bool(legacy["low_60"]) if case.task in "AD" else None
    passed = finished and all(w["passed"] for w in windows)
    if case.task == "A":
        passed = bool(legacy["low_60"])
    elif case.task == "D":
        passed = passed and reversal and final_zero
    result = {**legacy, "finished": finished, "tracked": bool(passed), "reversal": reversal,
              "final_zero": final_zero, "window_passes": sum(int(w["passed"]) for w in windows),
              "window_count": len(windows), "task": case.task, "label": case.label}
    if len(a):
        result.update(total_rmse=rms(a[:, I["v"]] - a[:, -1]),
                      terminal_tracking_rmse=windows[-1].get("rms"), signed_terminal=windows[-1].get("signed_mean"))
        force = np.flatnonzero(np.abs(a[:, I["fx"]]) > 1e-6)
        if len(force):
            end_force = force[-1] + 1
            err = abs(a[end_force:, I["v"]] - a[end_force:, -1])
            hit = first_run((err <= np.maximum(.03, .2 * abs(a[end_force:, -1]))) & a[end_force:, I["strict"]].astype(bool), 50)
            result["goal_recovery_s"] = None if hit is None else hit * DT
    return result, windows, a


def run_trials(model, observation, domain, seed, trials, condition="nominal", layout="planar",
               swing_seed=None, video_case=None, controller_name="PPO"):
    options = conditions(condition)
    if condition == "split":
        options["split_friction"] = [.83, .96, .83, .96]
    rule = get_guard(PREVIOUS, "sensor" if condition == "sensor" else "common")
    video = []
    contexts = []
    prefix_rows = []
    with backend(DOMAINS[domain]):
        for i, trial in enumerate(trials):
            prefix = []

            def capture_frame(plant, t, skill, status="rolling", estimator=None):
                robot = plant.robot
                delayed = getattr(robot.actuator, "delayed", None)
                video.append((dict(robot.sample(), target_velocity=t, skill=skill, status=status,
                                   delayed_command=float(delayed[0]) if delayed is not None else np.nan,
                                   estimated_velocity=float(estimator.values[1]) if estimator is not None else np.nan,
                                   external_x_N=float(robot.data.xfrc_applied[robot.base, 0])),
                              robot.data.qpos.copy(), robot.data.qvel.copy()))

            def record(plant, name, estimate):
                prefix.append(series(plant, estimate))
                if i == video_case:
                    capture_frame(plant, 0., name, estimator=estimate)

            p, history, estimate, ticks, reason = initial_state(
                domain, trial.start, swing_seed or seed, "C" if trial.ground else "B",
                rule, options, layout, controller_name, record if trial.ground else None)
            prefix_rows.append(np.asarray(prefix, dtype=np.float32).reshape(-1, len(LOG)))
            context = dict(case=i, trial=trial, prefix_ticks=ticks, plant=p, reason=reason, trace=[],
                           initial_x=float(p.robot.data.xpos[p.robot.base, 0]), initial_speed=body_speed(p))
            contexts.append(context)
            if reason != "handover":
                continue
            if i == video_case and not video:
                capture_frame(p, trial.command.knots[0][1], "capture", estimator=estimate)
            push = force_setting(condition)
            if push:
                p.case = replace(p.case, forces=(*p.case.forces,
                    (float(p.robot.data.time) + 10., push[1], push[0], 0.)))
            cache_traction(p)
            env = GoalEnv(domain, seed, observation)
            env.command = trial.command
            env.train_rewards = False
            context["obs"] = env.attach(p, history, estimate, trial.duration)
            context["env"] = env
            if model is None:
                context["controller"] = feedback_from()
        active = [ctx for ctx in contexts if "env" in ctx]
        while active:
            if model is not None:
                actions = predict(model, np.stack([ctx["obs"] for ctx in active]))
            else:
                actions = []
                for ctx in active:
                    env = ctx["env"]
                    controller = ctx["controller"]
                    target = float(env.targets[env.ticks])
                    normalized_reference = target / (ctx["plant"].robot.p["radius"] * ctx["plant"].robot.drive["omega_max"])
                    feedback_offset = controller.config["scale"] * (
                        controller.gain[2] * target + sum(controller.gain[3:]) * normalized_reference)
                    u = controller.command(ctx["plant"].robot, external=normalized_reference + feedback_offset)
                    controller.update(float(u))
                    actions.append([u])
            pending = []
            for ctx, u in zip(active, actions):
                env = ctx["env"]
                obs, _, done, cut, info = env.step(u)
                ctx["obs"] = obs
                ctx["trace"].append((*series(ctx["plant"], env.velocity, info), info["target_velocity"]))
                if ctx["case"] == video_case:
                    capture_frame(ctx["plant"], info["target_velocity"], "goal", info["reason"] or "rolling", env.velocity)
                if done or cut:
                    ctx["reason"] = info["reason"]
                else:
                    pending.append(ctx)
            active = pending
    records, windows, trajectories = [], [], []
    for ctx in contexts:
        result, windows_, a = score(ctx["trace"], ctx["trial"], ctx["reason"], "env" in ctx,
                                    ctx["initial_x"], ctx["initial_speed"])
        records.append(dict(**result, seed=seed, domain=domain, layout=layout, condition=condition, case=ctx["case"],
                            prefix_ticks=ctx["prefix_ticks"], start_speed=ctx["trial"].start.speed))
        windows.extend(dict(case=ctx["case"], index=i, start=begin, end=end, target=goal, **row)
                       for i, ((begin, end, goal), row) in enumerate(zip(ctx["trial"].windows, windows_)))
        trajectories.append(a.astype(np.float32))
    video_robot = contexts[video_case]["plant"].robot if video_case is not None else None
    return pd.DataFrame(records), pd.DataFrame(windows), trajectories, prefix_rows, video, video_robot


def save_trials(base, records, windows, arrays, prefixes):
    base.parent.mkdir(parents=True, exist_ok=True)
    npz = base.with_suffix(".tmp.npz")
    np.savez_compressed(npz, columns=COLUMNS, prefix_columns=LOG, **{f"case_{i}": a for i, a in enumerate(arrays)},
                        **{f"prefix_{i}": a for i, a in enumerate(prefixes)})
    npz.replace(base.with_suffix(".npz"))
    windows.to_csv(base.with_suffix(".windows.csv"), index=False)
    tmp = base.with_suffix(".tmp.csv")
    records.to_csv(tmp, index=False)
    tmp.replace(base.with_suffix(".csv"))
