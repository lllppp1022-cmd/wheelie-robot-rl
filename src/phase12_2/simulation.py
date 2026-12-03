"""Common physical rollouts and deterministic excitation profiles."""
from dataclasses import dataclass
from functools import lru_cache

import mujoco as mj
import numpy as np

from ..actuators import mix
from ..design import equilibrium
from ..model import ROOT, WHEELS, load_config
from ..physics import Robot
from .actuator import CONFIG, DEFAULT, TrueSyntheticActuator, deadband

ROBOT = ROOT/"configs/robot_nominal.yaml"
DRIVE = ROOT/"configs/actuator_nominal.yaml"
PROTOCOL = CONFIG/"evaluation_protocol.yaml"
SCENARIOS = ("air", "ground", "balance", "wheelie", "landing", "low_speed")
EXCITATIONS = ("step", "sine", "ramp", "chirp", "prbs", "hold", "zero", "reversal")
DT = .02
MODES = ("unloaded", "mixed", "front_only", "four_wheels", "body_contact")


@lru_cache(maxsize=1)
def nominal():
    return load_config(ROBOT), load_config(DRIVE), load_config(DEFAULT)


def observable(r, previous_velocity=None):
    """Idealized encoder and IMU. Backward difference uses only prior and present samples."""
    rotation = r.data.xmat[r.base].reshape(3, 3)
    vel = r.velocity("chassis")
    acceleration = np.zeros(3) if previous_velocity is None else (vel[3:] - previous_velocity) / r.p["control_dt"]
    local_acceleration = rotation.T @ (acceleration + np.array([0., 0., r.p["gravity"]]))
    pitch = r.pitch_state()[0]
    roll = np.arctan2(rotation[2, 1], rotation[2, 2])
    rates = rotation.T @ vel[:3]
    return {"pitch": pitch, "pitch_rate": rates[1], "roll": roll, "roll_rate": rates[0],
            "imu_ax": local_acceleration[0], "imu_ay": local_acceleration[1], "imu_az": local_acceleration[2],
            "wheel_speed": r.speeds, "previous_action": np.asarray(r.command),
            "inertial_linear_velocity": vel[3:].copy()}


def excitation(kind, steps, rng, scenario, ood=False):
    t = np.arange(steps) * DT
    amplitude = rng.uniform(.08, .64)
    if scenario == "low_speed":
        amplitude = rng.uniform(.02,.15)
    if ood:
        amplitude = rng.uniform(.68,.97)
    f = rng.uniform(.2, 1.1)
    if kind == "step":
        pattern = np.array([0., 1., 0., -1., .5, 0.])
        v = pattern[np.minimum(np.arange(steps)*len(pattern)//steps, len(pattern)-1)]
    elif kind == "sine":
        v = np.sin(2*np.pi*f*t)
    elif kind == "ramp":
        v = np.interp(t, [0., .2*t[-1], .55*t[-1], .9*t[-1], t[-1]], [0,1,-1,1,0])
    elif kind == "chirp":
        high = 4.5 if ood else rng.uniform(1.,2.3)
        v = np.sin(2*np.pi*(.15*t+(high-.15)*t*t/(2*max(t[-1], DT))))
    elif kind == "prbs":
        hold = rng.integers(4, 17)
        v = rng.choice([-1.,1.],steps//hold+1)[np.arange(steps)//hold]
    elif kind == "hold":
        hold = rng.integers(5,25)
        v = rng.uniform(-1,1,steps//hold+1)[np.arange(steps)//hold]
    elif kind == "zero":
        v = np.zeros(steps)
    elif kind == "reversal":
        v = np.where(np.sin(2*np.pi*f*t) >= 0,1.,-1.)
    else:
        raise ValueError(kind)
    v = amplitude*v
    v[t < .18] = 0.
    return v


def lqr(a, b, q, weight):
    cost = q.copy()
    for _ in range(3500):
        gain = (b.T @ cost @ a) / (weight+(b.T @ cost @ b).item())
        new = q + a.T @ cost @ (a-b@gain)
        if abs(new-cost).max() < 1e-8:
            return gain.ravel()
        cost = new
    return gain.ravel()


def tune_feedback():
    """Linearized two-wheel plant with reconstructed nominal valve, reference and FIFO."""
    import json

    p, drive, cfg = nominal()
    data = json.loads((ROOT/"results/phase12_1/experiments/local_feedback.json").read_text())
    a, b = np.asarray(data["A"]), np.asarray(data["B"]).ravel()
    valve = -np.expm1(-DT/cfg["valve_tau"])
    reference = -np.expm1(-DT/.10)
    scale = cfg["shape"]/np.tanh(cfg["shape"])
    matrix = np.zeros((8,8))
    matrix[:3,:3] = a
    matrix[3,3],matrix[3,5] = 1-valve,valve
    matrix[4] = reference*scale*matrix[3]
    matrix[4,4] = 1-reference
    matrix[:3] += b[:,None] * matrix[4]
    matrix[5,6] = matrix[6,7] = 1.
    inp = np.zeros((8,1))
    inp[7,0] = 1.
    q = np.diag([35., .6, 2., .05,.05,.02,.02,.02])
    gain = lqr(matrix,inp,q,12.)
    return {"gain":gain.tolist(), "legacy": data["used_gain"], "scale":1.0,
            "equilibrium_rad":float(np.radians(data["equilibrium_pitch_deg"])),
            "linear_radius":float(abs(np.linalg.eigvals(matrix-inp @ gain[None])).max()),
            "wheelie": {"first":-1., "second": .15, "first_ticks":17,"switch_tick":29}}


class Feedback:
    """Uses plant pitch/rate/speed and reconstructs actuator states from issued commands."""
    def __init__(self, config, dt=DT):
        self.config, self.dt = config, dt
        self.gain = np.array(config["gain"])
        self.shadow = TrueSyntheticActuator(nominal()[2],dt)
        self.shadow.reset(np.zeros(4))

    def command(self, r, external=0.):
        angle, rate, speed = r.pitch_state()
        if self.config.get("legacy_only"):
            return float(np.clip(-np.asarray(self.config["legacy"]) @
                         [angle-self.config["equilibrium_rad"],rate,speed],-1,1))
        shadow = self.shadow
        p = shadow.params
        queue = deadband(shadow.fifo[:3,0][::-1], p["deadzone"][0])
        state = np.r_[angle-self.config["equilibrium_rad"],rate,speed,
                      shadow.z[0],shadow.reference[0]/p["omega_max"][0],queue]
        v = np.clip(-self.config["scale"]*(self.gain @ state)+external,-1.,1.)
        # Smooth inverse deadband near zero, avoiding a discontinuous sign flip.
        return float(np.clip(v*(1-p["deadzone"][0])+p["deadzone"][0]*np.tanh(v/.025),-1,1))

    def update(self, linear):
        self.shadow.step(np.full(4,linear),np.zeros(4),self.dt)


def action_for(scenario, index, feedback, signal, r, yaw_signal=None):
    plant = feedback.config
    if scenario == "balance":
        return feedback.command(r,signal[index]), 0.
    if scenario == "wheelie":
        end = 0
        for value, ticks in plant["wheelie_segments"]:
            end += ticks
            if index < end:
                return value, 0.
        return feedback.command(r), 0.
    return float(signal[index]), float(yaw_signal[index]) if yaw_signal is not None else 0.


def initial_for(scenario, angle, rng):
    if scenario == "balance":
        return {"pitch": angle+np.radians(rng.uniform(-.8,.8)), "pitch_rate": rng.uniform(-.08,.08),
                "speed": rng.uniform(-.06,.06)}
    if scenario == "landing":
        return {"pitch":np.radians(rng.uniform(12,26)), "pitch_rate":np.radians(rng.uniform(-45,-12))}
    return {}


def fast_integrate(r):
    """Advance all unchanged MuJoCo substeps, refreshing contact state at the boundary."""
    w0 = r.speeds
    mj.mj_step(r.model,r.data,nstep=r.substeps)
    r.work += r.p["control_dt"] * float(r.data.ctrl @ (w0+r.speeds)) / 2
    mj.mj_forward(r.model,r.data)


def support(r):
    gaps, _ = r.clearances()
    force, _, _, loaded, collision = r.contacts(gaps)
    return force, loaded, collision, gaps


def make_robot(scenario, actuator, mechanical=None, variant=None):
    p, drive, _ = nominal()
    return Robot(mechanical or p, drive, variant=variant or ("3d" if scenario == "ground" else "planar"),
                 fixture=scenario=="air", actuator=actuator)
