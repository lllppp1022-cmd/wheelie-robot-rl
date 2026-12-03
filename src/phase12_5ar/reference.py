"""Standalone reference control and physically consistent rolling starts.

This module is never called to choose a PPO action. The equilibrium command is
used at episode initialization and inside the independent reference controller.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..phase12_2.actuator import deadband
from ..phase12_2.closed_loop import FROZEN
from ..phase12_4.plant import g2_observation, frame
from ..phase12_4_4.plant import Velocity, initialize
from .common import ROOT, DT, EQ, load_config


@dataclass(frozen=True)
class RollingReference:
    wheel: float
    reference: float
    effective: float
    command: float


def rolling_reference(plant, speed):
    robot = plant.robot
    actuator = robot.actuator
    wheel = speed / robot.p["radius"]
    damping = float(robot.model.dof_damping[robot.wheel_dofs[0]])
    vmax = robot.drive["omega_max"]
    desired = float(np.clip(wheel * (1. + damping / robot.drive["kp"]), -vmax, vmax))
    if plant.mode == "true":
        shape = actuator.params["shape"][0]
        threshold = actuator.params["deadzone"][0]
        effective = float(np.arctanh(desired/vmax*np.tanh(shape)) / shape)
        raw = inverse_deadzone(effective, threshold)
    else:
        effective = desired/vmax
        raw = effective
    return RollingReference(wheel, desired, effective, raw)


def inverse_deadzone(value, threshold):
    return 0. if abs(value) < 1e-10 else float(np.clip(
        np.sign(value)*threshold + (1.-threshold)*value,-1.,1.))


def rolling_start(plant, start, seed, equilibrium_history=True):
    initialize(plant, start, seed)
    robot = plant.robot
    # These assignments establish a legal drive state at the reset boundary.
    # They occur before the first physics step and are disabled for a legacy
    # comparison. State is never assigned on a running trajectory.
    if equilibrium_history and plant.mode in ("true", "ideal"):
        ref = rolling_reference(plant, start.speed)
        actuator = robot.actuator
        robot.reference[:] = ref.reference
        robot.command = (ref.command, 0.)
        if plant.mode == "true":
            actuator.reference[:] = ref.reference
            actuator.target[:] = ref.reference
            actuator.z[:] = ref.effective
            actuator.fifo[:] = ref.command
            actuator.command = np.full(4, ref.command)
            actuator.delayed = np.full(4, ref.command)
            actuator.effective = np.full(4, ref.effective)
    estimate = Velocity()
    estimate.update(plant)
    return plant, deque([g2_observation(plant)], maxlen=6), estimate


class RollingFeedback:
    """Independent classical controller with an explicitly translated equilibrium."""

    def __init__(self, plant, gain_scale=1., integral=.06):
        self.plant = plant
        self.nominal = load_config(FROZEN)
        self.gain = np.asarray(self.nominal["gain" if plant.mode=="true" else "legacy"])
        self.scale = gain_scale
        self.integral = integral
        self.accumulated = 0.

    def __call__(self, target):
        robot = self.plant.robot
        pitch, rate, speed = self.plant._orientation()[:3]
        ref = rolling_reference(self.plant, target)
        state = [pitch-EQ, rate, speed-target]
        if self.plant.mode=="true":
            actuator = robot.actuator
            threshold = actuator.params["deadzone"][0]
            q = deadband(actuator.fifo[:3,0][::-1], threshold)
            state.extend([actuator.z[0]-ref.effective,
                          (actuator.reference[0]-ref.reference)/robot.drive["omega_max"],
                          *(q-ref.effective)])
        else:
            threshold=0.
        command = ref.effective - self.scale * (self.gain @ np.asarray(state)) + self.integral * self.accumulated
        if abs(command)<.97 and abs(pitch-EQ)<.09:
            candidate = self.accumulated + (speed-target)*DT
            self.accumulated = float(np.clip(candidate,-.18,.18))
        return inverse_deadzone(command, threshold)
