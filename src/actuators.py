"""Controller-side interface for causal wheel reference models."""
from typing import Protocol

import numpy as np


class ActuatorModel(Protocol):
    def reset(self, initial_state: np.ndarray) -> None: ...
    def step(self, command: np.ndarray, measured_wheel_speed: np.ndarray, dt: float) -> np.ndarray: ...
    def get_state(self) -> dict: ...
    def set_state(self, state: dict) -> None: ...


def mix(linear: float, yaw: float) -> np.ndarray:
    return np.clip([linear - yaw, linear + yaw, linear - yaw, linear + yaw], -1, 1)


class IdealActuator:
    def __init__(self, omega_max):
        self.omega_max = omega_max

    def reset(self, initial_state):
        pass

    def step(self, command, measured_wheel_speed, dt):
        return self.omega_max * np.clip(command, -1, 1)

    def get_state(self):
        return {}

    def set_state(self, state):
        if state:
            raise ValueError("The ideal actuator has no internal state")


class WheelPD:
    """Filtered derivative on measurement avoids a kick at reference changes."""
    def __init__(self, config):
        self.config = config

    def reset(self, speed):
        self.previous = speed.copy()
        self.derivative = np.zeros_like(speed)

    def step(self, reference, speed, dt):
        p = self.config
        gain = -np.expm1(-dt / p["derivative_tau"])
        self.derivative += gain * ((speed - self.previous) / dt - self.derivative)
        self.previous = speed.copy()
        torque = p["kp"] * (reference - speed) - p["kd"] * self.derivative
        return np.clip(torque, -p["torque_max"], p["torque_max"])

    def get_state(self):
        return {"previous": self.previous.copy(), "derivative": self.derivative.copy()}

    def set_state(self, state):
        self.previous = state["previous"].copy()
        self.derivative = state["derivative"].copy()
