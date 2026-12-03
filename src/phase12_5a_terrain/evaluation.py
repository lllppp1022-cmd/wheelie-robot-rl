"""Terrain geometry and independent traditional or frozen-policy feasibility runs."""
from collections import deque
from dataclasses import asdict
from itertools import product

import mujoco as mj
import numpy as np
import pandas as pd

from ..model import WHEELS
from ..physics import Robot
from ..phase12_2.actuator import TrueSyntheticActuator
from ..phase12_2.simulation import fast_integrate, nominal
from ..phase12_3.environment import BalanceEnv, EQ
from ..phase12_4.environment import SwingEnv
from ..phase12_4.plant import Start, DT, g2_observation, reset_plant
from ..phase12_4_4.common import DOMAINS, backend, evaluator, get_guard, mode_for, PREVIOUS
from ..phase12_4_4.plant import Velocity, body_speed, predict, swing_prefix
from ..phase12_5a.common import Z_STAR, actor_path, digest
from ..phase12_5a.control import GoalEnv, fixed
from .geometry import OUT, Terrain, actual_height, build, profile


class TerrainRobot(Robot):
    def __init__(self, case, layout, path, actuator=None):
        parameters, drive, true = nominal()
        self.terrain = case
        super().__init__(parameters, drive, variant=layout, model_path=path,
                         actuator=actuator if actuator is not None else TrueSyntheticActuator(true, parameters["control_dt"]))
        self.surfaces = {i for i in range(self.model.ngeom) if self.model.geom(i).name.startswith("ground")}
        self.touch_mu = np.zeros(4)
        self.normal_world = np.zeros((4, 3))
        self.slip = np.zeros(4)

    def clearances(self):
        d = self.data
        gaps, hull = super().clearances()
        for i, g in enumerate(self.tires):
            gaps[i] -= actual_height(self.model, d, *d.geom_xpos[g, :2])
        origin = d.xpos[self.base, :2]
        return gaps, hull - actual_height(self.model, d, *origin)

    def contacts(self, gaps=None):
        d, m = self.data, self.model
        normal, tangent = np.zeros(4), np.zeros(4)
        present = np.zeros(4, dtype=bool)
        nonwheel = False
        sensed = np.zeros(6)
        self.touch_mu.fill(0.)
        self.normal_world.fill(0.)
        self.slip.fill(0.)
        for j in range(d.ncon):
            col = d.contact[j]
            first, second = col.geom
            if first in self.surfaces:
                wheel, sign = second, 1
            elif second in self.surfaces:
                wheel, sign = first, -1
            else:
                continue
            if wheel not in self.tire_index:
                nonwheel |= col.dist <= 0. or col.efc_address >= 0
                continue
            i = self.tire_index[wheel]
            present[i] |= col.dist <= .001
            if col.efc_address < 0:
                continue
            mj.mj_contactForce(m, d, j, sensed)
            axes = col.frame.reshape(3, 3)
            self.touch_mu[i] = col.friction[0]
            normal[i] += max(0., sensed[0])
            world_normal = axes[0] * sign
            self.normal_world[i] += sensed[0] * world_normal
            tangent[i] += float((axes[1:].T @ sensed[1:3])[0] * sign)
        for i, name in enumerate(WHEELS):
            if normal[i] < 1.:
                continue
            n = self.normal_world[i]
            n /= max(np.linalg.norm(n), 1e-12)
            forward = np.array([1., 0., 0.]) - n[0] * n
            forward /= max(np.linalg.norm(forward), 1e-12)
            v = self.velocity(f"wheel_{name}")
            rolling = np.cross(v[:3], -self.p["radius"] * n) @ forward
            v_center = v[3:] @ forward
            self.slip[i] = (v_center + rolling) / max(abs(rolling), abs(v_center), .025)
        return normal, tangent, present, present & (normal >= 1.), bool(nonwheel)

    def start_pose(self, scenario):
        # Geometry-aware placement occurs only at the reset boundary. The
        # vertical correction uses collision distance, not subsequent state writes.
        if scenario == "quasi" or scenario == "zero_local":
            x = self.terrain.direction * (self.terrain.start + .5 * (self.terrain.finish - self.terrain.start))
            pitch = EQ if scenario == "zero_local" else 0.
            if self.terrain.kind == "T1" and scenario == "quasi":
                pitch = -np.radians(self.terrain.angle * self.terrain.direction)
            self.reset(x=x, pitch=pitch)
            target = 0 if self.variant == "planar" else 2
            target = 1 if self.variant == "planar" else target
            h = actual_height(self.model, self.data, x)
            if not np.isfinite(h):
                raise ValueError("Initial terrain ray missed")
            self.data.qpos[target] += h + .008
            mj.mj_forward(self.model, self.data)
            for _ in range(10):
                ground_hits = [self.data.contact[i].dist for i in range(self.data.ncon)
                               if any(g in self.surfaces for g in self.data.contact[i].geom)]
                if ground_hits:
                    self.data.qpos[target] += -min(ground_hits) + .0002
                    break
                self.data.qpos[target] -= .003
                mj.mj_forward(self.model, self.data)
            mj.mj_forward(self.model, self.data)
        else:
            self.reset(x=0.0 if self.terrain.kind == "T0" else self.terrain.direction * .4)


class TerrainBalance(BalanceEnv):
    def __init__(self, terrain, path, mode, layout):
        self.terrain, self.terrain_path = terrain, path
        super().__init__(mode, layout, 1, log_details=True)

    def _match_geometry(self):
        super()._match_geometry()
        if not isinstance(self.robot, TerrainRobot):
            self.robot = TerrainRobot(self.terrain, self.physics, self.terrain_path, actuator=self.robot.actuator)

    def _contacts(self):
        robot = self.robot
        forces, _, _, loaded, hit = robot.contacts()
        gaps, _ = robot.clearances()
        return forces, loaded, hit, float(min(gaps[2:]))


def terrain_row(robot, goal, name, status, phase):
    row = robot.sample()
    assert np.isfinite(robot.data.qpos).all()
    row.update(target_velocity=float(goal), controller=name, failure_reason=status, skill=phase,
               terrain_mu_mean=float(robot.touch_mu[robot.touch_mu > 0].mean()) if robot.touch_mu.any() else 0.,
               roll_rad=row["roll"], pitch_rate_rad_s=row["pitch_rate"])
    forward = robot.data.xmat[robot.base].reshape(3, 3)[:2, 0]
    vx, vy = row["base_velocity_x"], row["base_velocity_y"]
    row["actual_velocity"] = float(np.array([vx, vy]) @ forward / max(np.linalg.norm(forward), 1e-12))
    row["max_slip"] = float(max(abs(robot.slip)))
    row["wheel_torque"] = float(max(abs(robot.data.ctrl)))
    row["strict_two_wheel"] = bool(row["front_contact"] and not row["rear_contact"] and
                                    row["rear_gap"] >= .006 and not row["nonwheel_contact"])
    for i, wheel in enumerate(WHEELS):
        row[f"contact_mu_{wheel}"] = robot.touch_mu[i]
        row[f"slip_ratio_{wheel}"] = robot.slip[i]
    return row


def simulate(case, layout, scenario, speed=.20, checkpoint=None, observation="O0", domain="true",
             duration=42., swing_seed=2026, keep_video=False):
    path = build(case, layout)
    data, positions = [], []
    name = {"traverse": "Traditional four-wheel PI", "quasi": "Passive four-wheel",
            "park": "Zero-command four-wheel", "zero_local": "Z-Star", "conditioned": "P2 + Goal PPO"}[scenario]
    mode = mode_for(domain)
    with backend(DOMAINS[domain]):
        if scenario in ("zero_local", "conditioned"):
            p = TerrainBalance(case, path, mode, layout)
            if scenario == "conditioned":
                swing = SwingEnv(mode, layout, stage=3, permit_switch=False)
                swing.plant = p

                def record(plant, skill, est):
                    data.append(terrain_row(plant.robot, 0., name, "rolling", skill))
                    if keep_video:
                        positions.append(plant.robot.data.qpos.copy())

                p, history, estimate, _, flag = swing_prefix(domain, Start(), swing_seed, evaluator(actor_path("P2", swing_seed)),
                                                               get_guard(PREVIOUS), record=record, env=swing)
                robot = p.robot
                if flag != "handover":
                    data[-1]["failure_reason"] = flag
                    return pd.DataFrame(data), np.asarray(positions), path
            else:
                reset_plant(p, Start(float(np.degrees(EQ))), swing_seed)
                robot = p.robot
                robot.start_pose(scenario)
                estimate = Velocity()
                estimate.update(p)
                history = deque([g2_observation(p)], maxlen=6)
            env = GoalEnv(domain, swing_seed, observation)
            env.command = fixed(speed if scenario == "conditioned" else 0.)
            env.train_rewards = False
            obs = env.attach(p, history, estimate, duration)
            policy = evaluator(checkpoint or Z_STAR)
        else:
            robot = TerrainRobot(case, layout, path)
            robot.start_pose(scenario)
        integral = 0.
        target = case.direction * speed if scenario == "traverse" else speed if scenario == "conditioned" else 0.
        for tick in range(round(duration / DT) + 1):
            end = False
            status = "time_limit" if tick == round(duration / DT) else "rolling"
            if tick:
                if scenario in ("zero_local", "conditioned"):
                    u = predict(policy, obs[None])[0]
                    obs, _, done, cut, info = env.step(u)
                    end = done or cut
                    status = info["reason"] or status
                else:
                    if scenario == "traverse":
                        v = data[-1]["base_velocity_x"]
                        error = target - v
                        integral = float(np.clip(integral + error * DT, -.8, .8))
                        u = np.clip(target / (robot.p["radius"] * robot.drive["omega_max"]) + .78 * error + .38 * integral, -.55, .55)
                    else:
                        u = 0.
                    robot.control(float(u), passive=(scenario == "quasi"))
                    fast_integrate(robot)
            row = terrain_row(robot, target, name, status, "four-wheel" if scenario in ("traverse", "quasi", "park") else "goal")
            data.append(row)
            if keep_video:
                positions.append(robot.data.qpos.copy())
            if row["nonwheel_contact"] and tick > 2:
                row["failure_reason"] = "chassis_contact"
                break
            if abs(row["pitch_deg"]) > 62. or abs(row["roll_deg"]) > 40.:
                row["failure_reason"] = "tip"
                break
            if abs(row["base_position_y"]) > 1.6:
                row["failure_reason"] = "corridor_exit"
                break
            if end:
                break
    return pd.DataFrame(data), np.asarray(positions), path


def score(case, layout, scenario, traces, domain):
    x = traces.base_position_x * case.direction
    body_region = x.between(case.start, case.finish)
    # Count exit only when the trailing axle has also reached the far side.
    reached = np.flatnonzero(x >= case.finish + .5 * protocol_wheelbase())
    start = np.flatnonzero(x >= case.start - .5 * protocol_wheelbase())
    conditioned_segment = traces.skill.ne("swing")
    evaluated = traces.index.to_numpy() > 0
    in_zone = traces[body_region & conditioned_segment & evaluated]
    window = traces.tail(250)
    stop_reason = traces.failure_reason.iloc[-1]
    status = stop_reason
    monitored = traces[conditioned_segment & evaluated] if scenario == "zero_local" else in_zone
    strict = bool(len(monitored) and monitored.strict_two_wheel.all())
    if not len(reached) and status == "time_limit" and scenario in ("traverse", "conditioned"):
        status = "stuck" if len(window) >= 100 and abs(window.actual_velocity).mean() < .025 else "did_not_exit"
    traversed = bool(len(reached))
    if traversed and scenario == "conditioned":
        status = ("completed_strict_double" if strict else "completed_rear_assisted" if in_zone.rear_contact.any()
                  else "completed_with_support_loss")
    elif traversed and scenario == "traverse":
        status = "completed_four_wheel"
    elif traversed and scenario == "quasi" and stop_reason == "time_limit":
        status = "passive_exit"
    lowest = traces[traces.terrain_mu_mean > 0].terrain_mu_mean
    return {**asdict(case), "layout": layout, "scenario": scenario, "domain": domain, "ticks": len(traces) - 1,
            "passed": traversed and scenario in ("traverse","conditioned"), "traversed": traversed,
            "strict_two_wheel": strict, "status": status, "stop_reason":stop_reason,
            "time_through": float(traces.time.iloc[reached[0]] - traces.time.iloc[start[0]]) if len(reached) and len(start) else None,
            "velocity_rmse": float(np.sqrt(np.square(traces.actual_velocity - traces.target_velocity).mean())),
            "max_pitch": float(max(abs(traces.pitch_deg))), "max_roll": float(max(abs(traces.roll_deg))),
            "max_slip": float(traces.max_slip.max()), "min_hull_gap": float(traces.hull_gap.min()),
            "min_rear_gap": float(traces.rear_gap.min()), "observed_min_mu": float(lowest.min()) if len(lowest) else None,
            "rear_contact_in_zone": bool(len(in_zone) and in_zone.rear_contact.any()),
            "final_position": float(x.iloc[-1]), "contact_interruption_ticks": int((traces.front_normal_force < 1.).sum())}


def protocol_wheelbase():
    return nominal()[0]["wheelbase"]


def geometry_scan(cases, quick=False):
    rows = []
    for case, layout in product(cases, ("planar", "3d")):
        path = build(case, layout)
        robot = TerrainRobot(case, layout, path)
        robot.start_pose("park")
        x, y, z = profile(case)
        points = np.linspace(case.direction * case.start, case.direction * case.finish, 81)
        measured = np.asarray([actual_height(robot.model, robot.data, pos) for pos in points])
        if not np.isfinite(measured).all():
            raise ValueError(f"Terrain collision gap: {case.key}")
        init_depth = min((robot.data.contact[j].dist for j in range(robot.data.ncon)), default=0.)
        rows.append({**asdict(case), "layout": layout, "mjcf": str(path), "sha256": digest(path),
                     "measured_relief_m": float(np.ptp(measured)), "height_radius_ratio": case.height / .1,
                     "feature_wheelbase_ratio": case.length / .4, "init_penetration_m": min(0., float(init_depth)),
                     "init_hull_clearance_m": float(robot.clearances()[1]),
                     "max_contact_slope_deg": float(np.degrees(np.arctan(np.max(abs(np.diff(measured) / np.diff(points))))))})
    output = OUT / "geometry"
    output.mkdir(parents=True, exist_ok=True)
    return pd.DataFrame(rows).to_csv(output / "scenes.csv", index=False)


def terrain_job(job):
    case, layout, scenario, speed, duration, skip = job
    output = OUT / ("frozen_rollout" if scenario in ("zero_local", "conditioned") else "feasibility") / "runs"
    output.mkdir(parents=True, exist_ok=True)
    base = output / f"{case.key}_{layout}_{scenario}_{speed:+.2f}"
    ledger = base.with_suffix(".summary.csv") if not base.suffix else output / f"{base.name}.summary.csv"
    archive = output / f"{base.name}.csv.gz"
    if not (skip and ledger.is_file() and archive.is_file()):
        traces, _, _ = simulate(case, layout, scenario, speed, duration=duration)
        row = score(case, layout, scenario, traces, "true")
        temp = output / f"{base.name}.tmp.csv.gz"
        traces.to_csv(temp, index=False, compression={"method": "gzip", "compresslevel": 2, "mtime": 0})
        temp.replace(archive)
        row["log"] = str(archive)
        pd.DataFrame([row]).to_csv(ledger, index=False)
        print(case.key, layout, scenario, row["status"], flush=True)
    return ledger
