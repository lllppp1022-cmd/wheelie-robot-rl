"""Mass properties and rigid geometry of the generated MuJoCo model."""
from pathlib import Path

import mujoco as mj
import numpy as np
import pandas as pd

from .physics import Robot


def mass_properties(robot):
    m, d = robot.model, robot.data
    origin = d.xpos[robot.base].copy()
    com = d.subtree_com[robot.base].copy()
    rows, inertia = [], np.zeros((3, 3))
    for i in range(1, m.nbody):
        mass = m.body_mass[i]
        position = d.xipos[i]
        axis = d.ximat[i].reshape(3, 3)
        local = axis @ np.diag(m.body_inertia[i]) @ axis.T
        delta = position - com
        inertia += local + mass * ((delta @ delta) * np.eye(3) - np.outer(delta, delta))
        rows.append(dict(component=mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, i), mass_kg=mass,
                         x_m=position[0]-origin[0], y_m=position[1]-origin[1], z_m=position[2]-origin[2],
                         Ixx_kg_m2=local[0, 0], Iyy_kg_m2=local[1, 1], Izz_kg_m2=local[2, 2]))
    return pd.DataFrame(rows), com - origin, inertia


def equilibrium(robot):
    robot.reset()
    _, com, _ = mass_properties(robot)
    front = robot.data.geom_xpos[robot.tires[0]] - robot.data.xpos[robot.base]
    return float(np.arctan2(front[0] - com[0], com[2] - front[2]))


def measure_angle(robot, angle):
    robot.reset(pitch=angle)
    d = robot.data
    arm = d.subtree_com[robot.base, 0] - d.geom_xpos[robot.tires[0], 0]
    gaps, hull_gap = robot.clearances()
    forces, _, _, loaded, collision = robot.contacts(gaps)
    return dict(pitch_deg=np.degrees(angle), com_arm_m=arm, gravity_moment_Nm=robot.p["gravity"] *
                robot.model.body_mass.sum() * arm, rear_gap_m=gaps[2:].min(), hull_gap_m=hull_gap,
                front_gap_m=gaps[:2].min(), front_load_N=forces[:2].sum(), rear_load_N=forces[2:].sum(),
                front_loaded=bool(loaded[:2].all()), body_contact=collision,
                potential_J=d.energy[0])


def design(p, a, output):
    dest = Path(output) / "design"
    dest.mkdir(parents=True, exist_ok=True)
    robot = Robot(p, a)
    body, com, inertia = mass_properties(robot)
    body.to_csv(dest / "mass_properties.csv", index=False)
    weight = body.mass_kg.sum() * p["gravity"]
    theoretical_front = weight * (com[0] / p["wheelbase"] + .5)
    zero = measure_angle(robot, 0.)
    pd.DataFrame([dict(source="rigid statics", front_N=theoretical_front, rear_N=weight-theoretical_front),
                  dict(source="MuJoCo initialization", front_N=zero["front_load_N"],
                       rear_N=zero["rear_load_N"])]).to_csv(dest / "static_axle_loads.csv", index=False)
    sets = {"central": [0.0, 0., .16], "front": [.16, 0., .16], "raised": [.07, 0., .245],
            "nominal": p["ballast"]}
    sweep = []
    for name, ballast in sets.items():
        r = Robot({**p, "ballast": ballast}, a)
        _, rc, _ = mass_properties(r)
        angle = equilibrium(r)
        sample = measure_angle(r, angle)
        horizontal = measure_angle(r, 0.)
        scan = [measure_angle(r, q) for q in np.radians(np.linspace(0, 90, 181))]
        collision = next((row["pitch_deg"] for row in scan if row["hull_gap_m"] <= 0), 90.)
        first_index = next((i for i, row in enumerate(scan) if row["hull_gap_m"] <= 0), len(scan))
        route_clearance = min(row["hull_gap_m"] for row in scan if row["pitch_deg"] <= sample["pitch_deg"])
        front_load = weight * (rc[0] / p["wheelbase"] + .5)
        sweep.append(dict(variant=name, ballast_x_m=ballast[0], ballast_z_m=ballast[2],
                          com_x_m=rc[0], com_z_m=rc[2], front_N=front_load, rear_N=weight-front_load,
                          rise_J=sample["potential_J"]-horizontal["potential_J"], collision_deg=collision,
                          collision_within_scan=first_index < len(scan), min_route_hull_gap_m=route_clearance,
                          margin_deg=collision-sample["pitch_deg"], **sample))
    pd.DataFrame(sweep).to_csv(dest / "com_parameter_sweep.csv", index=False)
    angle = equilibrium(robot)
    candidates = sorted(set(np.radians(np.arange(0., 91., .5))) | {angle})
    pd.DataFrame([measure_angle(robot, q) for q in candidates]).to_csv(dest / "tilt_scan.csv", index=False)
    return {**p, "mass_kg": weight / p["gravity"], "com_axle_frame_m": com.tolist(),
            "com_ground_m": (com + [0, 0, p["radius"]]).tolist(), "I_at_com_kg_m2": inertia.tolist(),
            "theoretical_front_N": theoretical_front, "theoretical_rear_N": weight-theoretical_front,
            "design": sweep[-1], "traction_limit_N": p["friction"][0]*weight,
            "quasistatic_unload_acceleration_m_s2": -p["gravity"]*(p["wheelbase"]/2-com[0])/(p["radius"]+com[2])}
