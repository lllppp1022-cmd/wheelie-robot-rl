"""Sensor-facing integration point for a future Gymnasium environment."""
from copy import deepcopy
import json

import numpy as np

from ..model import ROOT
from .closed_loop import backend
from .learning import LearnedActuator
from .simulation import fast_integrate, make_robot, observable


class SensorInterface:
    """Owns causal IMU differencing and the selected actuator's continuous history."""
    def __init__(self, mode="true", plant="balance", root=ROOT):
        from pathlib import Path
        root=Path(root)
        checkpoints={}
        if mode.startswith("learned"):
            manifest=root/"results/phase12_2/selection/freeze_manifest.json"
            values=json.loads(manifest.read_text(encoding="utf-8"))["checkpoints"]
            checkpoints={k:root/v for k,v in values.items()}
        self.robot=make_robot(plant,backend(mode,checkpoints))
        self.reset()

    def reset(self, initial=None):
        self.robot.reset(**(initial or {}))
        self.previous_velocity=None
        self.action_history=np.zeros((88,2),dtype=np.float32)
        self.target=np.zeros(2,dtype=np.float32)
        return self.observation()

    def observation(self):
        s=observable(self.robot,self.previous_velocity)
        return {"attitude":np.asarray([s["roll"],s["pitch"]],dtype=np.float32),
                "angular_rates":np.asarray([s["roll_rate"],s["pitch_rate"]],dtype=np.float32),
                "wheel_speed":np.asarray(s["wheel_speed"],dtype=np.float32),
                "imu_acceleration":np.asarray([s["imu_ax"],s["imu_ay"],s["imu_az"]],dtype=np.float32),
                "previous_action":self.action_history[-1].copy(),"command_history":self.action_history.copy(),
                "target_command":self.target.copy()}

    def step(self, action, target=None):
        if target is not None:
            self.target=np.asarray(target,dtype=np.float32).reshape(2).copy()
        s=observable(self.robot,self.previous_velocity)
        if isinstance(self.robot.actuator,LearnedActuator):
            self.robot.actuator.observe(s)
        self.previous_velocity=s["inertial_linear_velocity"]
        linear,yaw=np.clip(np.asarray(action,dtype=float).reshape(2),-1,1)
        self.robot.control(linear,yaw)
        fast_integrate(self.robot)
        self.action_history[:-1]=self.action_history[1:]
        self.action_history[-1]=[linear,yaw]
        return self.observation()

    def get_state(self):
        return deepcopy({"robot":self.robot.get_state(),"previous_velocity":self.previous_velocity,
                         "command_history":self.action_history,"target":self.target})

    def set_state(self, snapshot):
        s=deepcopy(snapshot)
        self.robot.set_state(s["robot"])
        self.previous_velocity=s["previous_velocity"]
        self.action_history=s["command_history"]
        self.target=s["target"]
