"""Paired counterfactual commands and actuator/contact traces on a frozen policy."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ..phase12_5ar import evaluation as frozen
from ..phase12_5ar.common import DT, EQ, evaluator
from .common import OUT, atomic_csv, config, digest, read, record_paths, state, write_json
from .evaluation import fixed_cases, rank, save_evaluation, task

SCAN = (-.20, -.15, -.10, -.05, 0., .05, .10, .15, .20)
PROBE = OUT / "goal_response"


def candidate():
    """Use registered validation ranks with stable path order for ties."""
    from .assessment import register_candidate
    eligible = read(OUT / "qualified_velocity.json", {})
    nomination = register_candidate()
    if nomination:
        path = next(p for p in record_paths("formal")
                    if (read(p)["group"], read(p)["seed"]) == (nomination["group"], nomination["seed"]))
    else:
        records = record_paths("pilot")
        if len(records) != 6:
            return None

        def selected_validation(path):
            run = read(path)
            return rank(next(row for row in run["validation"] if row["step"] == run["best_at"]))

        path = max(records, key=selected_validation)
    run = read(path)
    chk = path.parent / "validation_best.zip"
    if digest(chk) != run["weights_sha256"]:
        raise ValueError(f"Checkpoint digest changed: {chk}")
    return dict(path=str(path), checkpoint=str(chk), sha256=digest(chk), parent=run["parent"],
                group=run["group"], seed=run["seed"], mode=run["mode"], steps=run["best_at"],
                role="V-Star" if eligible.get("group") == run["group"] else "candidate",
                selection=(nomination["selection"] if nomination else "Development pilot validation ranking"))


def interventions():
    rng = np.random.default_rng(config()["seed"]["diagnostic"])
    shuffled = rng.permutation(SCAN)
    # A derangement gives all nine commands a genuinely changed input.
    while np.any(shuffled == np.asarray(SCAN)):
        shuffled = rng.permutation(SCAN)
    return {name: dict(zip(SCAN, values)) for name, values in
            (("correct", SCAN), ("zero", np.zeros(len(SCAN))),
             ("opposite", -np.asarray(SCAN)), ("permuted", shuffled))}


def trace_signature(plant, features):
    robot = plant.robot
    actuator = robot.actuator
    data = [robot.data.qpos, robot.data.qvel, robot.command, robot.reference, features[:-1]]
    data.extend(getattr(actuator, name) for name in
                ("fifo", "target", "reference", "z", "command", "delayed", "effective"))
    combined = np.concatenate([np.asarray(value, dtype="<f8").ravel() for value in data])
    return sha256(combined.tobytes()).hexdigest()


def measure_scan(model, selected, trials, label, mapping):
    signatures = []
    attach = frozen.VelocityEnv.attach

    def attach_record(env, plant, history, estimator, program, seconds):
        features = attach(env, plant, history, estimator, program, seconds)
        signatures.append(trace_signature(plant, features))
        return features

    with patch.object(frozen.VelocityEnv, "attach", attach_record):
        result = frozen.evaluate(trials, "true", selected["seed"], actor=model,
                                 source=Path(selected["checkpoint"]), goal_input=mapping.__getitem__)
    rows, _, traces, *_ = save_evaluation(PROBE / "runs" / label, result, trials)
    rows["intervention"] = label
    rows["replicate"] = rows.case % 3
    rows["physical_start_sha256"] = signatures
    rows["actor_goal"] = rows.target.map(mapping)
    for i, raw in enumerate(traces):
        if len(raw) == 0:
            continue
        first = raw[:round(1 / DT)]
        for key, name in (("raw_action","action"), ("reference","reference_wheel_speed"),
                          ("wheel_speed","measured_wheel_speed"), ("speed","speed"),
                          ("pitch_deg","pitch_error_deg")):
            rows.loc[i, "initial_" + name] = raw[0, frozen.I[key]]
            rows.loc[i, "first_second_mean_" + name] = np.mean(first[:, frozen.I[key]])
        rows.loc[i, "first_second_pitch_change_deg"] = first[-1, frozen.I["pitch_deg"]] - first[0, frozen.I["pitch_deg"]]
        if rows.loc[i, "complete"]:
            rows.loc[i, "steady_speed"] = raw[-round(5 / DT):, frozen.I["speed"]].mean()
    return rows


def fit_responses(frame):
    result = []
    for label, block in frame.groupby("intervention", sort=False):
        means = block.groupby("target").steady_speed.mean().dropna()
        for side, series in (("all", means), ("positive", means[means.index > 0]),
                             ("negative", means[means.index < 0])):
            fit = dict(intervention=label, direction=side, goal_count=len(series))
            if len(series) >= 3:
                x, y = series.index.to_numpy(dtype=float), series.to_numpy()
                k, b = np.polyfit(x, y, 1)
                error = y - (k*x+b)
                variance = np.sum((y-y.mean())**2)
                fit.update(gain=k, intercept=b, r2=(1 - (error@error) / variance if variance > 1e-16 else None),
                           max_abs_residual=abs(error).max(), nonlinear_rms=np.sqrt(np.mean(error**2)),
                           monotonic=bool((np.diff(y) >= -1e-7).all()), worst_slope=np.min(np.diff(y)/np.diff(x)))
            result.append(fit)
    return pd.DataFrame(result)


def mechanism(selected, model):
    cases = task("diagnostic", "C", 1) + task("diagnostic", "D", 1)
    by_env, extra = {}, []
    log = frozen.log_row

    def instrument(env, base, goal, raw_action, info, skill, profile):
        row = log(env, base, goal, raw_action, info, skill, profile)
        robot = base.robot
        normal, tangential, *_ = robot.contacts()
        if id(env) not in by_env:
            by_env[id(env)] = len(by_env)
        rec = dict(case=by_env[id(env)], time_s=row[frozen.I["time"]], target_velocity=goal,
                   actual_velocity=row[frozen.I["speed"]], estimated_velocity=row[frozen.I["estimated"]],
                   velocity_error=row[frozen.I["speed"]]-goal, pitch_deg=row[frozen.I["pitch_deg"]]+np.degrees(EQ),
                   pitch_rate=row[frozen.I["pitch_rate"]], policy_action=raw_action,
                   delayed_command=row[frozen.I["delayed"]], reference_wheel_speed=row[frozen.I["reference"]],
                   measured_wheel_speed=row[frozen.I["wheel_speed"]], wheel_torque_peak_abs=row[frozen.I["torque"]],
                   wheel_torque_front_mean=float(np.mean(robot.data.ctrl[:2])),
                   contact_tangential_force_N=tangential.sum(), contact_normal_force_N=normal.sum())
        for j, wheel in enumerate(("fl","fr","rl","rr")):
            rec["contact_tangential_" + wheel + "_N"] = tangential[j]
            rec["contact_normal_" + wheel + "_N"] = normal[j]
        extra.append(rec)
        return row

    with patch.object(frozen, "log_row", instrument):
        result = frozen.evaluate(cases, "true", selected["seed"], actor=model, source=Path(selected["checkpoint"]))
    save_evaluation(PROBE / "mechanism" / "dynamic", result, cases)
    traces = pd.DataFrame(extra)
    traces.to_csv(PROBE / "mechanism" / "contact_forces.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    if len(traces) != sum(map(len, result[2])):
        raise ValueError("Per-wheel recording must cover every evaluated physics-control tick")
    summaries = []
    for i, (trial, raw) in enumerate(zip(cases, result[2])):
        for start, end, target in trial.windows:
            # Step transitions occur at 6 and 15 s, ramp transitions finish at 8 and 17 s.
            begin = (6. if start == 8. else 15.)
            seg = traces[traces.case.eq(i)].iloc[round(begin/DT):round(end/DT)]
            if seg.empty:
                continue
            last = seg.iloc[-min(100,len(seg)):]
            prev_v = float(seg.actual_velocity.iloc[0])
            crossing = seg[(seg.actual_velocity*np.sign(prev_v) <= 0) & (abs(prev_v) >= .02)]
            summaries.append(dict(case=i, task=trial.kind, interpolation="ramp" if trial.program.ramp else "step",
                 start_s=begin, goal=target, ticks=len(seg), peak_pitch_change_deg=float(abs(seg.pitch_deg-seg.pitch_deg.iloc[0]).max()),
                 peak_command_delay_delta=float(abs(seg.policy_action-seg.delayed_command).max()),
                 peak_traction_N=float(seg.contact_tangential_force_N.abs().max()),
                 first_zero_crossing_s=(np.nan if crossing.empty else float(crossing.time_s.iloc[0]-seg.time_s.iloc[0])),
                 wrong_direction_s=float((seg.actual_velocity*target<0).sum()*DT),
                 final_mean_speed=float(last.actual_velocity.mean())))
    atomic_csv(pd.DataFrame(summaries), PROBE / "mechanism" / "transitions.csv")


def reference_comparison(selected, model):
    records = []
    for name in ("A","C","D","E"):
        cases = task("diagnostic", name, 1)
        for ctrl in ("reference","ppo"):
            res = frozen.evaluate(cases,"true",selected["seed"],actor=model if ctrl=="ppo" else None,
                                  source=Path(selected["checkpoint"]) if ctrl=="ppo" else None,controller=ctrl)
            rows = save_evaluation(PROBE / "classic_reference" / (name+"_"+ctrl), res, cases)[0]
            records.append(rows.assign(suite=name,controller=ctrl))
    frame = pd.concat(records,ignore_index=True)
    atomic_csv(frame, PROBE / "classic_reference" / "episodes.csv")
    summary = frame.groupby(["suite","controller"]).agg(episodes=("passed","size"),passed=("passed","sum"),
                 strict=("strict","sum"),rmse=("last_rmse","median")).reset_index()
    atomic_csv(summary, PROBE / "classic_reference" / "summary.csv")


def goal_response(skip=False):
    selected = candidate()
    if not selected:
        state("goal-response","NOT RUN","Requires a completed, validation-selected conditional policy.")
        return
    ready = PROBE / "complete.json"
    if skip and read(ready, {}) == selected and (PROBE/"summary.csv").is_file():
        return pd.read_csv(PROBE/"summary.csv")
    torch.set_num_threads(1)
    model = evaluator(Path(selected["checkpoint"]))
    maps = interventions()
    cases = fixed_cases("diagnostic", SCAN, 3, 20., initial="rest")
    write_json(PROBE / "candidate.json", selected)
    write_json(PROBE / "protocol.json",dict(steady_window_s=5, duration_s=20, starts=[asdict(c.start) for c in cases[:3]],
               selection=selected, mappings={k:list(v.values()) for k,v in maps.items()}, commands=SCAN,
               scoring_target="Environment command remains fixed in every intervention."))
    frame = pd.concat([measure_scan(model, selected, cases, name, mapping)
                       for name, mapping in maps.items()],ignore_index=True)
    if not frame.groupby("replicate").physical_start_sha256.nunique().eq(1).all():
        raise RuntimeError("Paired counterfactuals received different initial physics, drive, or observation histories")
    if "steady_speed" not in frame:
        frame["steady_speed"] = np.nan
    atomic_csv(frame, PROBE / "episodes.csv")
    summary = frame.groupby(["intervention","target"],sort=False).agg(
        episodes=("passed","size"), completed=("complete","sum"), passed=("passed","sum"),
        strict=("strict","sum"), steady_speed=("steady_speed","mean"), first_action=("initial_action","mean"),
        first_second_action=("first_second_mean_action","mean"), rmse=("last_rmse","median")).reset_index()
    atomic_csv(summary, PROBE / "summary.csv")
    atomic_csv(fit_responses(frame), PROBE / "fits.csv")
    mechanism(selected, model)
    reference_comparison(selected, model)
    write_json(ready, selected)
    state("goal-response","PASS",f"{len(frame)} paired trajectories, measured contact forces and independent classical comparisons.")
    return summary
