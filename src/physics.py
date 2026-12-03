"""MuJoCo state, motor path and contact measurement. SI unless suffixed deg."""
from copy import deepcopy

import mujoco as mj
import numpy as np

from .actuators import IdealActuator, WheelPD, mix
from .model import WHEELS, model_xml


class Robot:
    def __init__(self, parameters, drive, variant="planar", fixture=False, model_path=None, actuator=None):
        self.p, self.drive, self.variant, self.fixture = parameters, drive, variant, fixture
        self.model = (mj.MjModel.from_xml_path(str(model_path)) if model_path
                      else mj.MjModel.from_xml_string(model_xml(parameters, drive, variant, fixture)))
        self.data = mj.MjData(self.model)
        self.dt = self.model.opt.timestep
        ratio = parameters["control_dt"] / self.dt
        self.substeps = round(ratio)
        if self.substeps < 1 or not np.isclose(ratio, self.substeps, atol=1e-10, rtol=0):
            raise ValueError("Control period must be a positive multiple of physics step")
        self.base = self.model.body("chassis").id
        self.wheel_dofs = np.array([self.model.joint(n).dofadr[0] for n in WHEELS])
        self.tires = [self.model.geom(f"tire_{n}").id for n in WHEELS]
        self.tire_index = {geom: i for i, geom in enumerate(self.tires)}
        self.ground = self.model.geom("ground").id
        self.actuator = actuator if actuator is not None else IdealActuator(drive["omega_max"])
        self.pd = WheelPD(drive)
        self.spec = mj.mjtState.mjSTATE_INTEGRATION
        self.reset()

    @property
    def speeds(self):
        return self.data.qvel[self.wheel_dofs]

    def reset(self, pitch=0., pitch_rate=0., speed=0., front_speed=None, x=0.):
        mj.mj_resetData(self.model, self.data)
        d = self.data
        if not self.fixture:
            height_delta = self.p["wheelbase"] / 2 * abs(np.sin(pitch))
            if self.variant == "planar":
                d.qpos[:3] = [x, height_delta, pitch]
                d.qvel[:3] = [speed, self.p["wheelbase"] / 2 * np.cos(pitch) * pitch_rate * np.sign(pitch), pitch_rate]
            else:
                d.qpos[:7] = [x, 0., self.p["radius"] + height_delta, np.cos(pitch / 2), 0., np.sin(pitch / 2), 0.]
                d.qvel[:6] = [speed, 0., self.p["wheelbase"] / 2 * np.cos(pitch) * pitch_rate * np.sign(pitch), 0., pitch_rate, 0.]
            if front_speed is None:
                front_speed = speed / self.p["radius"] - pitch_rate
            d.qvel[self.wheel_dofs] = front_speed
        self.actuator.reset(self.speeds)
        self.pd.reset(self.speeds)
        self.reference = np.zeros(4)
        self.command = (0., 0.)
        self.work = 0.
        mj.mj_forward(self.model, d)

    def control(self, linear, yaw=0., passive=False):
        self.command = tuple(np.clip((linear, yaw), -1, 1))
        self.reference = self.actuator.step(mix(*self.command), self.speeds, self.p["control_dt"])
        self.data.ctrl[:] = 0. if passive else self.pd.step(self.reference, self.speeds, self.p["control_dt"])
        mj.mj_forward(self.model, self.data)

    def integrate(self):
        previous_speed = self.speeds
        mj.mj_step(self.model, self.data)
        self.work += self.dt * float(self.data.ctrl @ (previous_speed + self.speeds)) / 2
        mj.mj_forward(self.model, self.data)

    def control_step(self, linear, yaw=0., passive=False):
        self.control(linear, yaw, passive)
        for _ in range(self.substeps):
            self.integrate()

    def get_state(self):
        physics = np.empty(mj.mj_stateSize(self.model, self.spec))
        mj.mj_getState(self.model, self.data, physics, self.spec)
        return {"physics": physics, "actuator": deepcopy(self.actuator.get_state()),
                "pd": self.pd.get_state(), "reference": self.reference.copy(), "command": self.command,
                "work": self.work}

    def set_state(self, state):
        mj.mj_setState(self.model, self.data, state["physics"], self.spec)
        self.actuator.set_state(deepcopy(state["actuator"]))
        self.pd.set_state(state["pd"])
        self.reference = state["reference"].copy()
        self.command, self.work = state["command"], state["work"]
        mj.mj_forward(self.model, self.data)

    def velocity(self, name):
        velocity = np.zeros(6)
        mj.mj_objectVelocity(self.model, self.data, mj.mjtObj.mjOBJ_BODY,
                             self.model.body(name).id, velocity, 0)
        return velocity

    def pitch_state(self):
        d = self.data
        if self.variant == "planar" and not self.fixture:
            return np.array([d.qpos[2], d.qvel[2], d.qvel[0]])
        rotation = d.xmat[self.base].reshape(3, 3)
        vel = self.velocity("chassis")
        return np.array([np.arctan2(-rotation[2, 0], np.hypot(rotation[0, 0], rotation[1, 0])), vel[1], vel[3]])

    def clearances(self):
        d, m = self.data, self.model
        wheel = []
        for geom in self.tires:
            axis_z = d.geom_xmat[geom].reshape(3, 3)[2, 2]
            r, half_width = m.geom_size[geom, :2]
            wheel.append(d.geom_xpos[geom, 2] - half_width*abs(axis_z) - r*np.sqrt(max(0., 1-axis_z**2)))
        hull = []
        for name in ("body_hull", "ballast_hull"):
            geom = m.geom(name).id
            hull.append(d.geom_xpos[geom, 2] - np.abs(d.geom_xmat[geom, 6:9]) @ m.geom_size[geom])
        return np.asarray(wheel), min(hull)

    def contacts(self, gaps=None):
        m, d = self.model, self.data
        normal = np.zeros(4)
        tangential = np.zeros(4)
        present = np.zeros(4, dtype=bool)
        nonwheel = False
        force = np.zeros(6)
        for j in range(d.ncon):
            c = d.contact[j]
            first, second = c.geom
            if self.ground not in (first, second):
                continue
            other = second if first == self.ground else first
            if other not in self.tire_index:
                nonwheel |= c.dist <= 0. or c.efc_address >= 0
                continue
            i = self.tire_index[other]
            present[i] = True
            if c.efc_address >= 0:
                mj.mj_contactForce(m, d, j, force)
                world = c.frame.reshape(3, 3).T @ force[:3]
                world *= 1 if first == self.ground else -1
                normal[i] += world[2]
                tangential[i] += world[0]
        if gaps is None:
            gaps, _ = self.clearances()
        loaded = present & (normal >= 1.) & (gaps <= 0.001)
        return normal, tangential, present, loaded, bool(nonwheel)

    def sample(self):
        d, m = self.data, self.model
        gaps, hull_gap = self.clearances()
        normal, traction, present, loaded, nonwheel = self.contacts(gaps)
        rotation = d.xmat[self.base].reshape(3, 3)
        pitch, pitch_rate, _ = self.pitch_state()
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        velocity = self.velocity("chassis")
        # mj_objectVelocity BODY uses the inertia-frame origin. Shift to the base-frame origin.
        vbase = velocity[3:] + np.cross(velocity[:3], d.xpos[self.base] - d.xipos[self.base])
        com_velocity = np.zeros(3)
        jac = np.zeros((3, m.nv))
        mj.mj_jacSubtreeCom(m, d, jac, self.base)
        com_velocity[:] = jac @ d.qvel
        chassis_energy = 0.
        for name in ("chassis", "ballast"):
            body = m.body(name).id
            vel = self.velocity(name)
            ang = d.ximat[body].reshape(3, 3).T @ vel[:3]
            chassis_energy += (m.body_mass[body] * (vel[3:] @ vel[3:]) + m.body_inertia[body] @ ang**2) / 2
        wheel_rotation = 0.
        modes = ("unloaded", "mixed", "front_only", "four_wheels")
        mode = modes[2 * int(loaded[:2].all()) + int(loaded[2:].any())]
        if mode == "four_wheels" and not loaded[2:].all():
            mode = "mixed"
        if mode == "unloaded" and loaded.any():
            mode = "mixed"
        if nonwheel:
            mode = "body_contact"
        result = {"time": d.time, "roll": roll, "pitch": pitch, "yaw": yaw,
                  "pitch_deg": np.degrees(pitch), "roll_deg": np.degrees(roll), "yaw_deg": np.degrees(yaw),
                  "roll_rate": velocity[0], "pitch_rate": pitch_rate, "yaw_rate": velocity[2],
                  "front_contact": int(loaded[:2].all()), "rear_contact": int(loaded[2:].any()),
                  "nonwheel_contact": int(nonwheel), "contact_mode": mode,
                  "front_normal_force": normal[:2].sum(), "rear_normal_force": normal[2:].sum(),
                  "rear_gap": gaps[2:].min(), "hull_gap": hull_gap, "kinetic_energy": d.energy[1],
                  "potential_energy": d.energy[0], "chassis_kinetic_energy": chassis_energy,
                  "motor_work": self.work, "command_linear": self.command[0], "command_yaw": self.command[1]}
        for label, values in (("base_position", d.xpos[self.base]), ("base_velocity", vbase),
                              ("com", d.subtree_com[self.base]), ("com_velocity", com_velocity)):
            for axis, value in zip("xyz", values):
                result[f"{label}_{axis}"] = value
        for i, name in enumerate(WHEELS):
            body = m.body(f"wheel_{name}").id
            vel = self.velocity(f"wheel_{name}")
            q = d.xmat[body].reshape(3, 3)
            wheel_rotation += m.body_inertia[body] @ (q.T @ vel[:3])**2 / 2
            circumference_velocity = np.cross(vel[:3], [0., 0., -self.p["radius"]])[0]
            properties = {"wheel_speed": self.speeds[i], "wheel_ref": self.reference[i],
                          "wheel_torque": d.actuator_force[i], "contact_force": normal[i],
                          "contact_presence": int(present[i]), "contact_state": int(loaded[i]),
                          "traction": traction[i], "gap": gaps[i], "wheel_vertical_speed": vel[5],
                          "slip_velocity": vel[3] + circumference_velocity}
            result.update({f"{key}_{name}": value for key, value in properties.items()})
        result["wheel_rotation_energy"] = wheel_rotation
        return result
