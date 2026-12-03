"""All Phase 12.1 rollouts use gravity and the bounded four-motor route."""
import hashlib
from itertools import product
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pandas as pd

from .controllers import design_feedback, feedback
from .design import equilibrium
from .model import WHEELS, model_xml
from .physics import Robot


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def duration_of_longest(mask, dt):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return float(max(0, (edges[1::2]-edges[::2]).max(initial=0)-1) * dt)


def interpolate_command(t):
    if t < .5:
        return 0.
    if t < 1.6:
        return .27
    if t < 2.1:
        return 0.
    if t < 3.2:
        return -.25
    if t < 3.6:
        return .28
    if t < 5.7:
        return .32 * np.sin(2*np.pi*0.9*(t-3.6))
    return 0.


def step_time(frame, command_time, command_end, direction, target_fraction):
    section = frame[(frame.time >= command_time) & (frame.time < command_end)]
    reached = direction * section.wheel_mean >= target_fraction
    return float(section.time[reached].iloc[0]-command_time) if reached.any() else None


def drive_comparison(folder):
    air, ground = [pd.read_csv(folder / f"{name}.csv") for name in ("air", "ground")]
    rows = []
    omega_max = json.loads((folder / "air.json").read_text(encoding="utf-8"))["drive"]["omega_max"]
    for f, label in ((air, "fixture"), (ground, "ground")):
        f["wheel_mean"] = f[[f"wheel_speed_{n}" for n in WHEELS]].mean(axis=1)
        torques = f[[f"wheel_torque_{n}" for n in WHEELS]].abs()
        rows.append({"condition": label,
                     "positive_t90_s": step_time(f, .5, 1.6, 1, .9*.27*omega_max),
                     "negative_t90_s": step_time(f, 2.1, 3.2, -1, .9*.25*omega_max),
                     "positive_steady_rad_s": float(f.loc[f.time.between(1.4, 1.58), "wheel_mean"].mean()),
                     "negative_steady_rad_s": float(f.loc[f.time.between(3., 3.18), "wheel_mean"].mean()),
                     "peak_abs_speed_rad_s": float(f.wheel_mean.abs().max()),
                     "reversal_zero_cross_s": step_time(f, 3.2, 3.6, 1, 0.0),
                     "rms_torque_Nm": float(np.sqrt((torques**2).to_numpy().mean())),
                     "saturation_fraction": float((torques >= .999 * float(json.loads((folder / ("air.json" if label == "fixture" else "ground.json")).read_text())["drive"]["torque_max"])).to_numpy().mean())})
    rmse = float(np.sqrt(np.mean((air.wheel_mean-ground.wheel_mean)**2)))
    pd.DataFrame(rows).to_csv(folder / "air_ground_metrics.csv", index=False)
    return {"air_vs_ground_wheel_mean_rmse_rad_s": rmse, "conditions": rows}


def landing_metrics(f, dt):
    rear = f.rear_contact.to_numpy(dtype=bool)
    appeared = f.contact_presence_rl.astype(bool) | f.contact_presence_rr.astype(bool)
    indices = np.flatnonzero(appeared)
    if not len(indices):
        return {"rear_touch_s": None}
    j = int(indices[0])
    window = (f.time >= f.time.iloc[j]-1e-10) & (f.time < f.time.iloc[j]+.04-1e-10)
    later = f.iloc[j:]
    four = (f.contact_mode == "four_wheels").to_numpy()
    stable = None
    count = round(.25/dt)
    for i in range(j, len(f)-count+1):
        if four[i:i+count].all() and (abs(f.pitch_rate.iloc[i:i+count]) < .05).all():
            stable = float(f.time.iloc[i])
            break
    # Count fully unweighted spans of 10 ms or longer after first load.
    first_load = np.flatnonzero(rear)
    start = first_load[0] if len(first_load) else j
    edges = np.flatnonzero(np.diff(np.r_[False, ~rear[start:], False]))
    rebound_count = int(np.sum((edges[1::2]-edges[::2])*dt >= .01-1e-10))
    return dict(rear_touch_s=float(f.time.iloc[j]), rear_preimpact_vz_m_s=float(
        f[["wheel_vertical_speed_rl", "wheel_vertical_speed_rr"]].iloc[max(0, j-1)].mean()),
        first_rear_load_s=float(f.time.iloc[start]), rear_peak_N=float(f.loc[window, "rear_normal_force"].max()),
        rear_impulse_40ms_Ns=float(f.loc[window, "rear_normal_force"].sum()*dt),
        com_peak_acceleration_m_s2=float(f.loc[window, "com_accel_z"].abs().max()),
        front_rebound=bool((later.front_contact == 0).any()),
        rear_rebound_count=rebound_count, stable_four_s=stable,
        postimpact_max_abs_pitch_deg=float(later.pitch_deg.abs().max()))


def run_case(folder, name, p, drive, seed, seconds, controller, action, *,
             variant="planar", fixture=False, init=None, extra=None, lift_gap=.002, min_front=.1, eq=None):
    folder.mkdir(parents=True, exist_ok=True)
    init = {} if init is None else init
    r = Robot(p, drive, variant, fixture)
    r.reset(**init)
    prior = r.sample()
    rows, poses, speeds = [prior], [r.data.qpos.copy()], [r.data.qvel.copy()]
    steps = round(seconds / r.dt)
    for i in range(steps):
        if i % r.substeps == 0:
            r.control(*action(r, i // r.substeps))
        r.integrate()
        row = r.sample()
        rows.append(row)
        poses.append(r.data.qpos.copy())
        speeds.append(r.data.qvel.copy())
    frame = pd.DataFrame(rows)
    numerical = frame.select_dtypes(include="number")
    if not np.isfinite(numerical.to_numpy()).all() or not np.allclose(np.diff(frame.time), r.dt, rtol=0, atol=1e-10):
        raise RuntimeError(f"Integration failed in {name}")
    for axis in "xyz":
        frame[f"com_accel_{axis}"] = np.gradient(frame[f"com_velocity_{axis}"].to_numpy(), r.dt)
    for angle in ("roll", "pitch", "yaw"):
        frame[f"{angle}_unwrapped"] = np.unwrap(frame[angle])
    frame.to_csv(folder / f"{name}.csv", index=False, float_format="%.10g")
    np.savez_compressed(folder / f"{name}.npz", time=frame.time, qpos=poses, qvel=speeds)
    front_only = (frame.contact_mode == "front_only") & (frame.rear_gap >= lift_gap)
    longest = duration_of_longest(front_only.to_numpy(), r.dt)
    torques = frame[[f"wheel_torque_{n}" for n in WHEELS]].abs()
    mode = frame.contact_mode.value_counts().to_dict()
    report = dict(controller=controller, simulation_seconds=float(frame.time.iloc[-1]), model=variant,
                  robot=p["version"], fixture=fixture, seed=seed, robot_parameters=p, drive=drive, initial=init,
                  model_sha256=hashlib.sha256(model_xml(p, drive, variant, fixture).encode()).hexdigest(),
                  input_parameters=extra or {}, pitch_min_deg=float(frame.pitch_deg.min()),
                  pitch_max_deg=float(frame.pitch_deg.max()), max_rear_gap_m=float(frame.rear_gap.max()),
                  min_rear_force_N=float(frame.rear_normal_force.min()), min_front_force_N=float(frame.front_normal_force.min()),
                  max_torque_Nm=float(torques.max().max()), saturation_fraction=float(
                      (torques >= .999*drive["torque_max"]).to_numpy().mean()),
                  front_support_longest_s=longest, front_support_total_s=float(front_only.sum()*r.dt),
                  contact_sample_counts=mode, nonwheel_contact=bool(frame.nonwheel_contact.any()),
                  minimum_hull_clearance_m=float(frame.hull_gap.min()), motor_work_J=float(frame.motor_work.iloc[-1]),
                  velocity_min_m_s=float(frame.base_velocity_x.min()), velocity_max_m_s=float(frame.base_velocity_x.max()),
                  yaw_change_deg=float(np.degrees(frame.yaw_unwrapped.iloc[-1]-frame.yaw_unwrapped.iloc[0])),
                  max_abs_roll_deg=float(frame.roll_deg.abs().max()), front_only_threshold_s=min_front,
                  min_rear_gap_threshold_m=lift_gap)
    if eq is not None:
        error = frame.pitch.to_numpy()-eq
        report["balance_tail_abs_pitch_error_deg"] = float(np.degrees(abs(error[-round(.5/r.dt):]).max()))
        report["balance_tail_abs_pitch_rate_deg_s"] = float(np.degrees(frame.pitch_rate.iloc[-round(.5/r.dt):].abs().max()))
    if name.startswith("landing"):
        report.update(landing_metrics(frame, r.dt))
    if name.startswith("static"):
        last = frame[frame.time >= frame.time.iloc[-1] - .5]
        front, rear = last.front_normal_force.mean(), last.rear_normal_force.mean()
        report.update(front_load_mean_N=float(front), rear_load_mean_N=float(rear),
                      weight_relative_error=float(abs((front+rear)/(r.model.body_mass.sum()*p["gravity"])-1)))
    write_json(folder / f"{name}.json", report)
    print(f"{name}: pitch {report['pitch_max_deg']:.2f} deg, continuous front support {longest:.3f} s", flush=True)
    return report


def valid_front(r, gap):
    gaps, _ = r.clearances()
    _, _, _, load, nonwheel = r.contacts(gaps)
    return bool(load[:2].all() and not load[2:].any() and min(gaps[2:]) >= gap and not nonwheel)


def capture_search(p, drive, config, eq, gain, output, seed):
    r = Robot(p, drive)
    params = config["capture_search"]
    gap = config["lift_gap_m"]
    candidates = []
    combinations = list(product(params["first_commands"], params["second_commands"], params["first_ticks"]))
    rng = np.random.default_rng(seed)
    rng.shuffle(combinations)
    for first, second, ticks in combinations:
        r.reset()
        for i in range(params["candidate_command_ticks"]):
            r.control_step(first if i < ticks else second)
            pitch, rate, speed = r.pitch_state()
            if r.clearances()[1] < 0:
                break
            if (i >= ticks and abs(pitch-eq) <= np.radians(config["capture_pitch_deg"])
                    and abs(rate) < config["capture_rate_rad_s"] and valid_front(r, gap)):
                cost = abs(pitch-eq) + .08*abs(rate) + .07*abs(speed)
                candidates.append((cost, first, second, ticks, i+1, pitch, rate, speed, r.get_state()))
    evaluations = []
    for _, first, second, ticks, switch, theta, rate, speed, state in sorted(
        candidates, key=lambda row: row[0]
    )[:params["candidate_budget"]]:
        r.set_state(state)
        held = 0.
        for _ in range(round(10/p["control_dt"])):
            r.control_step(feedback(r, eq, gain))
            if not valid_front(r, gap):
                break
            held += p["control_dt"]
        evaluations.append(dict(first=first, second=second, first_ticks=ticks, switch_tick=switch,
                                handoff_pitch_deg=float(np.degrees(theta)), handoff_rate_rad_s=float(rate),
                                handoff_speed_m_s=float(speed), feedback_front_s=held))
        if held > 9.99:
            break
    result = {"sequences": len(combinations), "candidate_states": len(candidates), "evaluated": evaluations,
              "selected": max(evaluations, key=lambda e: e["feedback_front_s"], default=None)}
    write_json(output / "capture_search.json", result)
    return result["selected"]


def run_suite(stage, p, drive, config, output, seed, case=None):
    folder = output / "experiments"
    eq = equilibrium(Robot(p, drive))
    base_gain, local_model = design_feedback(p, drive, eq)
    gain = base_gain * config["feedback_gain_scale"]
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "local_feedback.json", {**local_model, "used_gain": gain.tolist(),
               "equilibrium_pitch_deg": float(np.degrees(eq)), "feedback_gain_scale": config["feedback_gain_scale"],
               "states": ["pitch_error_rad", "pitch_rate_rad_s", "base_x_velocity_m_s"]})
    cases = {}

    def run(name, duration, kind, action, **kwargs):
        if case is None or name == case:
            cases[name] = run_case(folder, name, p_case, drive_case, seed, duration, kind, action,
                                   lift_gap=config["lift_gap_m"], min_front=config["front_only_min_s"], eq=eq, **kwargs)

    zero = lambda r, i: (0., 0., False)
    passive = lambda r, i: (0., 0., True)
    pd_command = lambda r, i: (interpolate_command(round(r.data.time, 8)), 0., False)
    lqr = lambda r, i: (feedback(r, eq, gain), 0., False)
    p_case, drive_case = p, drive
    if stage == "static":
        for model in ("planar", "3d"):
            run(f"static_{model}", config["static_seconds"], "zero command Wheel PD", zero, variant=model)
    if stage == "driving":
        run("air", config["driving_seconds"], "identical command Wheel PD, fixed fixture", pd_command, fixture=True)
        run("ground", config["driving_seconds"], "identical command Wheel PD", pd_command)
        drive_case = {**drive, "kp": .9, "kd": .002}
        run("air_high_gain", config["driving_seconds"], "initial high-gain PD diagnostic", pd_command, fixture=True)
        drive_case = drive
        run("forward", 3., "forward step Wheel PD",
            lambda r,i: (.32 if .2 <= r.data.time < 2.3 else 0., 0., False))
        for label, linear, yaw in (("3d_forward", .23, 0.), ("3d_reverse", -.18, 0.),
                                   ("3d_turn_mild", .20, .08), ("3d_turn", .25, .50), ("3d_spin", 0., .60)):
            run(label, 3., "differential Wheel PD", lambda r, i: (linear, yaw, False), variant="3d",
                extra={"linear_command": linear, "yaw_command": yaw})
        if (folder / "air.csv").exists() and (folder / "ground.csv").exists():
            write_json(folder / "drive_comparison.json", drive_comparison(folder))
    if stage == "equilibrium":
        run("equilibrium", 2.4, "passive exact equilibrium", passive, init={"pitch": eq})
        for offset in config["feedback_offsets_deg"]:
            init = {"pitch": eq+np.radians(offset)}
            run(f"free_{offset:+d}", 2.5, "passive free response", passive, init=init)
            run(f"feedback_{offset:+d}", config["feedback_seconds"], "local state feedback and Wheel PD", lqr, init=init)
        for rate in config["free_rates_deg_s"]:
            run(f"free_rate_{rate:+d}", 2.5, "passive free response", passive,
                init={"pitch": eq, "pitch_rate": np.radians(rate)})
        run("feedback_3d", config["feedback_seconds"], "planar gain replay on full 3D and Wheel PD",
            lqr, variant="3d", init={"pitch": eq+np.radians(1)})
    if stage == "wheelie":
        schedules = {"reverse": [(0, -.7)], "forward": [(0, .8)],
                     "brake": [(0, .35), (35, 0.)], "switch": [(0, .4), (22, -.55), (45, 0.)],
                     "rock": [(0, -.3), (10, .35), (22, -.4), (35, .2), (55, 0.)]}
        for label, segments in schedules.items():
            run(f"wheelie_{label}", config["wheelie_seconds"], "open-loop Wheel PD",
                lambda r, i: ([v for start, v in segments if i >= start][-1], 0., False),
                extra={"tick_command": segments})
        for limit in config["wheelie_torque_limits_Nm"]:
            drive_case = {**drive, "torque_max": limit}
            run(f"wheelie_limit_{limit:g}", config["wheelie_seconds"], "limited open-loop Wheel PD",
                lambda r,i: (-.92, 0., False), extra={"linear_command": -.92})
        drive_case = drive
        if case is None or case in ("wheelie_capture", "wheelie_capture_3d"):
            selected = capture_search(p, drive, config, eq, gain, folder, seed)
            if selected is not None:
                def capture(r, tick):
                    if tick < selected["first_ticks"]:
                        return selected["first"], 0., False
                    if tick < selected["switch_tick"]:
                        return selected["second"], 0., False
                    return lqr(r, tick)
                run("wheelie_capture", config["capture_seconds"], "two-segment open loop then local feedback", capture,
                    extra=selected)
                run("wheelie_capture_3d", config["capture_seconds"], "planar capture schedule and feedback in 3D",
                    capture, variant="3d", extra=selected)
    if stage == "landing":
        pitch, rate = config["landing_nominal"]
        init = {"pitch": np.radians(pitch), "pitch_rate": np.radians(rate)}
        for dt in config["landing_steps_s"]:
            p_case = {**p, "dt": dt}
            run(f"landing_{dt*1000:g}ms", config["landing_seconds"], "passive zero motor torque", passive, init=init)
        p_case = p
        run("landing_zero_pd", config["landing_seconds"], "zero command with Wheel PD", zero, init=init)
        for beta, omega in config["landing_variants"]:
            run(f"landing_pitch{beta}_rate{omega}", config["landing_seconds"], "passive zero motor torque", passive,
                init={"pitch": np.radians(beta), "pitch_rate": np.radians(omega)})
    if case is not None and not cases:
        raise ValueError(f"No run matched {case} in {stage}")
    return cases
