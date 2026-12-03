"""Separable four-wheel actuator dynamics. WheelPD and MuJoCo remain downstream."""
from copy import deepcopy

import numpy as np

from ..actuators import IdealActuator
from ..model import ROOT, load_config

CONFIG = ROOT / "configs/phase12_2"
DEFAULT = CONFIG / "actuator_true_nominal.yaml"
N_WHEELS = 4


def wheel_values(value):
    return np.broadcast_to(np.asarray(value, dtype=float), (N_WHEELS,)).copy()


def deadband(value, threshold):
    return np.sign(value) * np.maximum(abs(value) - threshold, 0) / (1 - threshold)


class TrueSyntheticActuator:
    def __init__(self, config=None, dt=.02, seed=0):
        self.config = load_config(DEFAULT) if config is None else deepcopy(config)
        self.dt = dt
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Actuator control interval must be positive")
        self.rng = np.random.default_rng(seed)
        self.reset(np.zeros(4))

    def reset(self, initial_measured_wheel_speed):
        self.params = {}
        ranges = self.config.get("random_ranges", {})
        for key in ("delay", "deadzone", "valve_tau", "rise_tau", "fall_tau", "reverse_tau", "shape", "omega_max"):
            nominal = wheel_values(self.config[key])
            self.params[key] = self.rng.uniform(*map(wheel_values, ranges[key])) if key in ranges else nominal
        p = self.params
        if not all(np.isfinite(v).all() for v in p.values()):
            raise ValueError("Execution parameters must be finite")
        if np.any(p["delay"] < 0) or np.any((p["deadzone"] < 0) | (p["deadzone"] >= 1)):
            raise ValueError("Invalid delay or deadzone")
        if any(np.any(p[key] <= 0) for key in ("valve_tau", "rise_tau", "fall_tau", "reverse_tau", "shape", "omega_max")):
            raise ValueError("Time constants and reference scales must be positive")
        samples = p["delay"] / self.dt
        samples = np.where(np.isclose(samples, np.rint(samples), atol=1e-12, rtol=0), np.rint(samples), samples)
        self.delay_index = np.floor(samples).astype(int)
        self.delay_fraction = samples - self.delay_index
        self.fifo = np.zeros((self.delay_index.max() + 2, 4))
        self.command = self.delayed = self.effective = np.zeros(4)
        self.reference = np.clip(wheel_values(initial_measured_wheel_speed), -p["omega_max"], p["omega_max"])
        self.z = np.arctanh(self.reference / p["omega_max"] * np.tanh(p["shape"])) / p["shape"]
        self.target = self.reference.copy()
        self.tau = p["fall_tau"].copy()
        self.valve_gain = -np.expm1(-self.dt / p["valve_tau"])

    def step(self, command, measured_wheel_speed, dt):
        if not np.isclose(dt, self.dt, rtol=0, atol=1e-12):
            raise ValueError("Actuator sample time differs from configured sample time")
        p = self.params
        self.command = np.clip(wheel_values(command), -1., 1.)
        self.fifo[1:] = self.fifo[:-1]
        self.fifo[0] = self.command
        wheels = np.arange(4)
        self.delayed = ((1-self.delay_fraction)*self.fifo[self.delay_index, wheels]
                        + self.delay_fraction*self.fifo[self.delay_index+1, wheels])
        self.effective = deadband(self.delayed, p["deadzone"])
        self.z += self.valve_gain * (self.effective-self.z)
        self.target = p["omega_max"] * np.tanh(p["shape"]*self.z) / np.tanh(p["shape"])
        reversing = self.target * self.reference < 0
        rising = abs(self.target) > abs(self.reference)
        self.tau = np.where(reversing, p["reverse_tau"], np.where(rising,p["rise_tau"],p["fall_tau"]))
        self.reference += -np.expm1(-dt/self.tau) * (self.target-self.reference)
        return self.reference.copy()

    def get_state(self):
        return deepcopy({**{k:v for k,v in vars(self).items() if k not in ("config","dt","rng")},
                         "rng_state": self.rng.bit_generator.state})

    def set_state(self, state):
        restored = deepcopy(state)
        self.rng.bit_generator.state = restored.pop("rng_state")
        self.__dict__.update(restored)
