"""Gymnasium balance task with the frozen Phase 12.2 actuator interfaces."""
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json

import gymnasium as gym
from gymnasium import spaces
import mujoco as mj
import numpy as np

from ..model import ROOT, WHEELS, load_config
from ..physics import Robot
from ..phase12_2.actuator import DEFAULT, TrueSyntheticActuator
from ..phase12_2.closed_loop import FROZEN
from ..phase12_2.learning import LearnedActuator, Predictor
from ..phase12_2.simulation import nominal

CONFIG=ROOT/"configs/phase12_3/experiment.yaml"
PHASE22=ROOT/"results/phase12_2"
GROUPS={"G1":("ideal",1,False), "G2":("learned_reference",1,False), "G3":("true",1,False),
        "G4":("ideal",30,False), "G5":("learned_reference",30,False), "G6":("true",30,False),
        "G7":("learned_reference",30,True), "G8":("true",30,True),
        "H10":("learned_reference",10,False), "S3":("learned_reference",30,False)}
EQ=load_config(FROZEN)["equilibrium_rad"]


@lru_cache(maxsize=1)
def get_protocol():
    return load_config(CONFIG)


@lru_cache(maxsize=1)
def frozen_network():
    manifest=load_config(PHASE22/"selection/freeze_manifest.json")
    path=ROOT/manifest["checkpoints"]["B"]
    if sha256(path.read_bytes()).hexdigest()!=manifest["sha256"]["B"] or path.stem!="b_roll10":
        raise ValueError("Learned B does not match the Phase 12.2 freeze")
    net=Predictor(path)
    if (net.points,net.stride,net.features)!=(30,3,()):
        raise ValueError("Learned B history does not match the Phase 12.2 study")
    return net


def equilibrium_angle(p):
    total=p["chassis_mass"]+p["ballast_mass"]+4*p["wheel_mass"]
    co=(p["chassis_mass"]*np.asarray(p["chassis_com"])+p["ballast_mass"]*np.asarray(p["ballast"]))/total
    return float(np.arctan2(p["wheelbase"]/2-co[0],co[2]))


class History:
    def __init__(self, points, stride, width, actions):
        self.points, self.stride, self.actions=points,stride,actions
        self.buffer=np.empty(((points-1)*stride+1,width),dtype=np.float32)
        self.indices=np.arange(0,len(self.buffer),stride)

    def reset(self, state):
        self.buffer[:,:-self.actions]=state
        self.buffer[:,-self.actions:]=0

    def append(self, state, performed):
        self.buffer[:-1]=self.buffer[1:]
        self.buffer[-1,:-self.actions]=state
        self.buffer[-1,-self.actions:]=performed

    def observation(self):
        return self.buffer[self.indices].reshape(-1)


@dataclass(frozen=True)
class Case:
    pitch_error_deg: float = 0.
    pitch_rate: float = 0.
    speed: float = 0.
    roll_deg: float = 0.
    yaw_rate: float = 0.
    forces: tuple = ()


def reward_terms(state_error, rate, speed, action, previous, supported, failed, version="velocity"):
    p=get_protocol()
    r=p["reward"]
    scale=p["observation"]
    return {
        "alive": r["alive"] if supported and not failed else 0.,
        "pitch": -r["pitch"]*(state_error/scale["pitch_scale"])**2 if version!="paper" else 0.,
        "rate": -r["rate"]*(rate/scale["rate_scale"])**2 if version!="paper" else 0.,
        "velocity": -r["velocity"]*(speed/r["speed_scale"])**2 if version=="velocity" else 0.,
        "action": -r["action"]*float(np.dot(action,action)),
        "smooth": -r["smooth"]*float(np.sum((action-previous)**2)),
        "unsupported": -r["unsupported"] if not supported else 0.,
        "failure": -r["failure"] if failed else 0.}


class BalanceEnv(gym.Env):
    """One stochastic-policy command per 20 ms, zero-order held through WheelPD."""
    metadata={"render_modes":[]}
    def __init__(self, actuator_mode="ideal", physics_mode="planar", history=1, *,
                 spatial_observations=False, action_dim=1, randomized=False, reward="velocity",
                 duration=10., stage=0, env_seed=None, mechanical=None, act_config=None,
                 force_noise=False, goal_mode="nominal", extra_tire_friction=None, log_details=False):
        super().__init__()
        self.protocol=get_protocol()
        self.mode=actuator_mode
        self.physics=physics_mode
        self.randomized=randomized
        self.reward_version=reward
        self.goal_mode=goal_mode
        self.stage=stage
        self.limit=round(duration/.02)
        self.spatial=spatial_observations
        self.action_dim=action_dim
        self.dim=6+(3 if self.spatial else 0)+action_dim
        self.history=History(history,self.protocol["observation"]["stride"],self.dim,action_dim)
        self.action_space=spaces.Box(-1.,1.,(action_dim,),dtype=np.float32)
        self.observation_space=spaces.Box(-10.,10.,(history*self.dim,),dtype=np.float32)
        self.initial_seed=env_seed
        self.log_details=log_details
        self.mechanical=mechanical
        self.act_config=act_config
        self.force_noise=force_noise
        self.extra_tire_friction=extra_tire_friction
        self.robot=None
        self._effective_mechanics=None
        self.finished=True

    def set_stage(self,value):
        self.stage=int(value)

    def _match_geometry(self):
        p, drive, true = nominal()
        p=deepcopy(self.mechanical if self.mechanical is not None else p)
        cfg=deepcopy(self.act_config if self.act_config is not None else true)
        enabled=self.randomized
        scale=.45 if self.stage==0 else 1.
        limits=self.protocol["domain"]
        if enabled:
            factor=1+scale*(self.np_random.uniform(*limits["mass_multiplier"])-1)
            for key in ("chassis_mass","ballast_mass","wheel_mass"):
                p[key]*=factor
            p["chassis_inertia"]=(np.asarray(p["chassis_inertia"])*factor).tolist()
            p["ballast"][0]+=scale*self.np_random.uniform(*limits["ballast_x"])
            p["ballast"][2]+=scale*self.np_random.uniform(*limits["ballast_z"])
            p["friction"][0]=float(p["friction"][0]+scale*(self.np_random.uniform(*limits["friction"])-p["friction"][0]))
            if self.mode=="true":
                cfg["delay"]=float(cfg["delay"]+scale*(self.np_random.uniform(*limits["true_delay"])-cfg["delay"]))
                cfg["deadzone"]=float(cfg["deadzone"]+scale*(self.np_random.uniform(*limits["true_deadzone"])-cfg["deadzone"]))
                for key in ("valve_tau","rise_tau","fall_tau","reverse_tau"):
                    cfg[key]*=1+scale*(self.np_random.uniform(*limits["true_tau_factor"])-1)
        changed=self.robot is None or p!=self._effective_mechanics
        if changed:
            act=(TrueSyntheticActuator(cfg) if self.mode=="true" else
                 LearnedActuator(frozen_network()) if self.mode=="learned_reference" else None)
            self.robot=Robot(p,drive,self.physics,actuator=act)
            self._effective_mechanics=p
        elif self.mode=="true" and self.robot.actuator.config!=cfg:
            self.robot.actuator=TrueSyntheticActuator(cfg)
        self._effective_actuator=cfg if self.mode=="true" else None
        if self.extra_tire_friction is not None:
            # Ground/wheel defaults match at nominal. Explicit pair friction requires
            # the wheel to win the geom-priority rule for the affected contacts.
            self.robot.model.geom_priority[self.robot.tires]=1
            self.robot.model.geom_friction[self.robot.tires,0]=self.extra_tire_friction
        self.noisy=enabled or self.force_noise
        self.sensor_bias=(self.np_random.normal(0,[np.radians(.11),.008,.025,.025,.025,.025])
                          if self.noisy else np.zeros(6))

    def _sample_case(self):
        a,b,c=self.protocol["curriculum"][self.stage]
        force=()
        if self.randomized and self.stage>=1:
            d=self.protocol["domain"]
            force=((float(self.np_random.uniform(1.2,6.8)),
                    float(self.np_random.uniform(*d["force_seconds"])),
                    float(self.np_random.uniform(-d["max_force"],d["max_force"])),
                    float(self.np_random.uniform(-3.,3.)) if self.physics=="3d" else 0.),)
        return Case(float(self.np_random.uniform(-a,a)),float(self.np_random.uniform(-b,b)),
                    float(self.np_random.uniform(-c,c)),forces=force)

    def _spatial_pose(self, case):
        if not case.roll_deg and not case.yaw_rate:
            return
        r=self.robot
        angle=np.radians(case.roll_deg)
        q_roll=np.array([np.cos(angle/2),np.sin(angle/2),0.,0.])
        quat=np.empty(4)
        mj.mju_mulQuat(quat,r.data.qpos[3:7],q_roll)
        r.data.qpos[3:7]=quat
        r.data.qvel[5]=case.yaw_rate
        mj.mj_forward(r.model,r.data)
        gaps,_=r.clearances()
        r.data.qpos[2]-=float(gaps[:2].mean())
        mj.mj_forward(r.model,r.data)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=self.initial_seed if self.robot is None and seed is None else seed)
        self._match_geometry()
        case=options.get("case") if options is not None else None
        if case is None:
            case=self._sample_case()
        if isinstance(case,dict):
            case=Case(**case)
        if self.physics!="3d" and (case.roll_deg or case.yaw_rate):
            raise ValueError("Roll and yaw perturbations require full spatial physics")
        self.case=case
        eq=equilibrium_angle(self.robot.p)
        self.target=eq if self.goal_mode=="oracle" else EQ
        center=eq if self.goal_mode in ("free","oracle") else EQ
        self.robot.reset(pitch=center+np.radians(case.pitch_error_deg),pitch_rate=case.pitch_rate,speed=case.speed)
        if self.physics=="3d":
            self._spatial_pose(case)
        self.k=0
        self.action_previous=np.zeros(self.action_dim,dtype=np.float32)
        self.front_missing=self.rear_grounded=self.strict_run=self.longest=0
        self.strict_all=True
        self.finished=False
        frames=self._orientation()
        self.history.reset(self._sense(frames))
        gap,hull=self.robot.clearances()
        return self.history.observation(),{"initial_rear_gap":float(min(gap[2:])), "initial_hull_gap":float(hull),
                 "initial_pitch_deg":float(np.degrees(frames[0])),"effective_mass":self.robot.model.body_mass.sum()}

    def _orientation(self):
        r=self.robot
        if self.physics=="planar":
            return r.data.qpos[2],r.data.qvel[2],r.data.qvel[0],0.,0.,0.
        rotation=r.data.xmat[r.base].reshape(3,3)
        pitch=np.arctan2(-rotation[2,0],np.hypot(rotation[0,0],rotation[1,0]))
        roll=np.arctan2(rotation[2,1],rotation[2,2])
        vel=r.velocity("chassis")
        return pitch,vel[1],vel[3],roll,vel[0],vel[2]

    def _sense(self,frame):
        p,w,v,roll,roll_rate,yaw_rate=frame
        z=self.protocol["observation"]
        state=np.r_[p-self.target,w,self.robot.speeds]
        if self.noisy:
            noise=self.protocol["domain"]
            state+=self.sensor_bias+self.np_random.normal(0,[np.radians(noise["pitch_noise_deg"]),noise["rate_noise"],
                                                           *[noise["wheel_noise"]]*4])
        state/=np.array([z["pitch_scale"],z["rate_scale"],*[z["wheel_scale"]]*4])
        if self.spatial:
            state=np.r_[state,roll/z["pitch_scale"],roll_rate/z["rate_scale"],yaw_rate/z["rate_scale"]]
        return np.clip(state,-z["clip"],z["clip"])

    def _contacts(self):
        r=self.robot
        gaps=(r.data.geom_xpos[r.tires,2]-r.p["radius"] if self.physics=="planar" else r.clearances()[0])
        force,_,_,loaded,hit=r.contacts(gaps)
        return force,loaded,hit,float(min(gaps[2:]))

    def _external_force(self,t):
        fx=fy=0.
        for start,length,x,y in self.case.forces:
            if start<=t+1e-9<start+length:
                fx+=x
                fy+=y
        return np.array([fx,fy])

    def step(self, action):
        if self.finished:
            raise RuntimeError("reset must precede step and follow a completed episode")
        r=self.robot
        raw=np.asarray(action,dtype=np.float32).reshape(self.action_dim)
        if not np.isfinite(raw).all():
            raise ValueError("Non-finite action")
        u=np.clip(raw,-1.,1.)
        fx,fy=self._external_force(self.k*.02)
        r.data.xfrc_applied[r.base,:]=[fx,fy,0.,0.,0.,0.]
        r.control(float(u[0]),float(u[1]) if self.action_dim==2 else 0.)
        mj.mj_step(r.model,r.data,nstep=r.substeps)
        mj.mj_forward(r.model,r.data)
        self.k+=1
        self.history.append(self._sense(frame:=self._orientation()),u)
        pitch,rate,speed,roll,rollrate,yawrate=frame
        force,loaded,hit,gap=self._contacts()
        front=bool(loaded[:2].all())
        rear=bool(loaded[2:].any())
        strict=front and not rear and gap>=self.protocol["contacts"]["min_lift_m"] and not hit
        self.strict_all &= strict
        self.strict_run=self.strict_run+1 if strict else 0
        self.longest=max(self.longest,self.strict_run)
        self.front_missing=0 if front else self.front_missing+1
        self.rear_grounded=self.rear_grounded+1 if rear or gap<self.protocol["contacts"]["min_lift_m"] else 0
        a,b=self.protocol["safety"]["pitch_deg"]
        reason=""
        if not np.isfinite(r.data.qpos).all() or not np.isfinite(r.data.qvel).all() or abs(r.data.time-self.k*.02)>1e-5:
            reason="numerical"
        elif hit:
            reason="body_contact"
        elif self.front_missing>=self.protocol["contacts"]["front_loss_ticks"]:
            reason="front_loss"
        elif self.rear_grounded>=self.protocol["contacts"]["rear_loss_ticks"]:
            reason="rear_contact"
        elif not a<=np.degrees(pitch)<=b:
            reason="pitch_limit"
        elif abs(np.degrees(roll))>self.protocol["safety"]["roll_abs_max_deg"]:
            reason="roll_limit"
        elif abs(speed)>self.protocol["safety"]["speed_abs_max_m_s"] or abs(r.data.xpos[r.base,0])>self.protocol["safety"]["travel_abs_max_m"]:
            reason="motion_limit"
        terminated=bool(reason)
        truncated=not terminated and self.k>=self.limit
        self.finished=terminated or truncated
        version=self.reward_version if self.goal_mode!="free" else "paper"
        terms=reward_terms(pitch-self.target,rate,speed,u,self.action_previous,strict,terminated,version)
        if self.goal_mode=="free":
            terms["rate"]=-.10*(rate/.85)**2
            terms["velocity"]=-.045*(speed/.65)**2
        reward=float(sum(terms.values()))
        self.action_previous=u.copy()
        info={"strict_support":strict,"strict_all":bool(self.strict_all), "is_success":bool(truncated),
              "reason":reason or ("time_limit" if truncated else ""),"action_executed":u,
              "pitch":float(pitch),"pitch_error":float(pitch-self.target),"speed":float(speed)}
        if self.finished:
            info.update(episode_mass=float(r.model.body_mass.sum()),episode_mu=r.p["friction"][0],
                        episode_ballast_x=r.p["ballast"][0],episode_ballast_z=r.p["ballast"][2],
                        episode_delay_s=None if self._effective_actuator is None else self._effective_actuator["delay"],
                        episode_deadzone=None if self._effective_actuator is None else self._effective_actuator["deadzone"],
                        episode_forces=repr(self.case.forces))
        if self.log_details:
            info.update(reward_terms=terms,force_world=[float(fx),float(fy)],support_vector=loaded.copy(),
                        loads_N=force.copy(),rear_gap=gap,roll=float(roll),roll_rate=float(rollrate),
                        yaw_rate=float(yawrate),strict_longest_s=self.longest*.02)
        return self.history.observation(),reward,terminated,truncated,info

    def get_state(self):
        names=("k","action_previous","front_missing","rear_grounded","strict_run","longest","strict_all",
               "finished","case","target","sensor_bias","noisy")
        return dict(values=deepcopy({k:getattr(self,k) for k in names}), physics=self.robot.get_state(),
                    mechanics=deepcopy(self._effective_mechanics), actuator=deepcopy(self._effective_actuator),
                    history=self.history.buffer.copy(), rng=deepcopy(self.np_random.bit_generator.state))

    def set_state(self,s):
        cfg=s["actuator"]
        if self.robot is None or self._effective_mechanics!=s["mechanics"]:
            mechanics=deepcopy(s["mechanics"])
            _,drive,_=nominal()
            actuator=(TrueSyntheticActuator(cfg) if cfg is not None else
                      LearnedActuator(frozen_network()) if self.mode=="learned_reference" else None)
            self.robot=Robot(mechanics,drive,self.physics,actuator=actuator)
            self._effective_mechanics=mechanics
            if self.extra_tire_friction is not None:
                self.robot.model.geom_priority[self.robot.tires]=1
                self.robot.model.geom_friction[self.robot.tires,0]=self.extra_tire_friction
        elif cfg is not None and self._effective_actuator!=cfg:
            self.robot.actuator=TrueSyntheticActuator(cfg)
        self._effective_actuator=deepcopy(cfg)
        self.robot.set_state(s["physics"])
        self.history.buffer[:]=s["history"]
        self.np_random.bit_generator.state=deepcopy(s["rng"])
        self.__dict__.update(deepcopy(s["values"]))
