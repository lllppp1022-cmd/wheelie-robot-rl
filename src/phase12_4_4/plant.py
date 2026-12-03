"""Causal sensor estimates and unchanged dynamics through a skill handover."""
from collections import deque
from dataclasses import replace
from functools import lru_cache

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from ..phase12_3.environment import BalanceEnv, EQ
from ..phase12_4.environment import SwingEnv
from ..phase12_4.plant import base_velocity, begin_balance, frame, g2_observation, reset_plant, snapshot
from ..phase12_4_1.capture import encode,reward_terms
from ..phase12_4_1.common import predict
from ..phase12_4_1.guards import Latch
from .common import *


def heading(robot):
    axis=robot.data.xmat[robot.base].reshape(3,3)[:2,0]
    return axis/max(np.linalg.norm(axis),1e-12)


def body_speed(plant):
    if plant.physics=="planar":
        return float(plant.robot.data.qvel[0])
    return float(base_velocity(plant)[:2]@heading(plant.robot))


def sensor_signals(plant,reading=None):
    r=plant.robot
    pitch,rate,_,_,_,yawrate=plant._orientation()
    wheels=r.speeds if reading is None else reading[2:6]
    if reading is not None:
        pitch,rate=reading[:2]
    # Idealized accelerometer at the base origin. A simulated accelerometer measures
    # specific force in its local axes, then the attitude estimate removes gravity.
    gravity=np.array([0.,0.,r.p["gravity"]])
    a=r.data.qacc[:3] if plant.physics=="3d" else np.array([r.data.qacc[0],0.,r.data.qacc[1]])
    rotation=r.data.xmat[r.base].reshape(3,3)
    specific_force=rotation.T@(a+gravity)
    if plant.physics=="planar":
        accel=float(np.cos(pitch)*specific_force[0]+np.sin(pitch)*specific_force[2])
    else:
        accel=float((rotation@specific_force-gravity)[:2]@heading(r))
    return float(pitch),float(rate),float((wheels[0]+wheels[1])*.5),accel


def wheel_velocity(front_wheel, pitch, gyro, radius=.1, half_wheelbase=.20):
    # Wheel hinges point along +Y. v_axle = v_base + omega_y * z_offset.
    return radius*(front_wheel+gyro)+half_wheelbase*np.sin(pitch)*gyro


class Velocity:
    def __init__(self):
        self.estimate=None
        self.values=np.zeros(3,dtype=float)

    def update(self,plant,reading=None):
        pitch,gyro,wheels,accel=sensor_signals(plant,reading)
        r=plant.robot
        raw=r.p["radius"]*wheels
        geometric=wheel_velocity(wheels,pitch,gyro,r.p["radius"],r.p["wheelbase"]/2)
        extrapolated=geometric if self.estimate is None else self.estimate+DT*np.clip(accel,-8.,8.)
        discrepancy=abs(geometric-extrapolated)
        # Strong low-speed encoder anchor, weaker correction when wheel/IMU disagree.
        gain=.40 if discrepancy<.065 else .10
        self.estimate=float(np.clip(extrapolated+gain*(geometric-extrapolated),-3.,3.))
        self.values[:]=raw,geometric,self.estimate
        return self.values


def initialize(plant,start,seed):
    reset_plant(plant,start,seed)
    r=plant.robot
    if start.pitch_deg>=20:
        # Initialization only. The rolling condition includes the pitch contribution
        # of the wheel hinge and the horizontal offset of the front axle.
        pitch=np.radians(start.pitch_deg)
        v_front=start.speed-r.p["wheelbase"]*.5*np.sin(pitch)*start.rate
        r.data.qvel[r.wheel_dofs]=v_front/r.p["radius"]-start.rate
        r.actuator.reset(r.speeds)
        r.pd.reset(r.speeds)
        r.reference=r.speeds.copy()
        mujoco.mj_forward(r.model,r.data)
        if not frame(plant).lifted or r.clearances()[1]<-1e-5:
            raise RuntimeError("Double wheel initialization is not physically supported")
    return plant


def reward(error,rate,speed,prev_speed,u,prev_u,strict,failed,profile):
    if profile=="R0":
        return reward_terms(error,rate,speed,u,prev_u,strict,failed)
    param=spec()["reward"]
    x=speed/param["speed_scale"]
    motion=x*x
    recovery=np.exp(-((error/.12)**2+(rate/.82)**2))
    low=np.exp(-(speed/.12)**2)
    coeff=param["fixed_weight"] if profile=="R1" else param["dynamic_min"]+(param["dynamic_max"]-param["dynamic_min"])*recovery
    still=.35*recovery*low if profile!="R1" else 0.
    if profile=="R3":
        # Supplemental diagnostic. A bounded stillness reward and a symmetric,
        # smooth near-zero speed cost change only the learning signal.
        motion=2*(np.sqrt(1+(speed/.12)**2)-1)
        still=1.1*recovery*np.exp(-(speed/.065)**2)+.35*recovery*low
    return dict(support=1.55*strict,pitch=-.34*(error/.14)**2,rate=-.20*(rate/.70)**2,
        speed=-coeff*motion,still=still,
        action=-.025*u*u,slew=-(.025+.03*low)*(u-prev_u)**2,
        acceleration=-param["acceleration_weight"]*recovery*min(((speed-prev_speed)/DT)**2,36.0),
        contact=-1.8*(not strict),failure=-18.*failed)


def swing_prefix(domain,start,seed,actor,rule,options=None,record=None,env=None):
    swing=env or SwingEnv(mode_for(domain),stage=3,permit_switch=False,**(options or {}))
    obs,_=swing.reset(seed=seed,options={"start":start})
    plant=swing.plant
    estimator=Velocity()
    estimator.update(plant,swing.measurement)
    buf=deque([g2_observation(plant,swing.measurement)],maxlen=6)
    latch=Latch(rule)
    if record is not None:record(plant,"swing",estimator)
    for j in range(swing.limit):
        action=predict(actor,obs[None])[0]
        obs,_,done,cut,info=swing.step(action)
        estimator.update(plant,swing.measurement)
        buf.append(g2_observation(plant,swing.measurement))
        if record is not None:record(plant,"swing",estimator)
        if not (done or cut) and latch.step(plant,swing.s):
            return plant,buf,estimator,j+1,"handover"
        if done or cut:break
    return plant,buf,estimator,j+1,info["reason"] or "swing_timeout"


@lru_cache(maxsize=12)
def terminal_bank(domain,seed):
    actor=evaluator(actor_path("P2",seed))
    rng=np.random.default_rng(SPLITS["train"]+seed)
    samples=[]
    for i in range(36):
        start=Start(speed=float(rng.uniform(-.064,.064)))
        p,h,v,n,status=swing_prefix(domain,start,SPLITS["train"]+i,actor,get_guard(PREVIOUS))
        if status=="handover":
            samples.append((snapshot(p),np.array(h),float(v.estimate),v.values.copy(),i,n))
    if not samples:
        raise RuntimeError(f"No legal same-backend terminals for {domain}/{seed}")
    return samples


class ZeroEnv(gym.Env):
    """Episode boundary at capture. Prefix actions are never returned to PPO."""
    def __init__(self,domain,seed,obs_mode="O3",reward_mode="R2",curriculum="mixed",initial_velocity=None,swing_seed=None):
        super().__init__()
        self.domain,self.mode,self.seed=domain,mode_for(domain),seed
        self.obs_mode,self.reward_mode=obs_mode,reward_mode
        self.curriculum,self.initial_velocity=curriculum,initial_velocity
        self.swing_seed=swing_seed if swing_seed is not None else seed
        self.observation_space=spaces.Box(-10,10,(32+int(obs_mode!="O0"),),dtype=np.float32)
        self.action_space=spaces.Box(-1,1,(1,),dtype=np.float32)
        self.base=BalanceEnv(self.mode,"planar",1,log_details=True)
        self.prefix_env=SwingEnv(self.mode,stage=3,permit_switch=False)
        self.stage=0
        self.tally=dict(static=0,moving=0,terminal=0,live=0,prefix_ticks=0,prefix_failures=0,captured=0,episodes=0)
        self.reward_totals={}
        self.first=True
        self.evaluating=False

    def observe(self):
        obs=encode(self.history,"H-Compact")
        if self.obs_mode=="O0":
            return obs
        if self.obs_mode=="O4":
            value=body_speed(self.plant)
        else:
            value=self.velocity.values[int(self.obs_mode[-1])-1]
        return np.append(obs,np.float32(np.clip(value/.35,-10,10)))

    def attach(self,plant,history,velocity,seconds):
        self.plant,self.velocity=plant,velocity
        plant.log_details=True
        last=begin_balance(plant,seconds)
        self.history=deque(history,maxlen=6)
        if self.history:
            self.history[-1]=last
        else:
            self.history.append(last)
        self.previous=float(last[-1])
        self.previous_speed=body_speed(plant)
        self.ticks=0
        return self.observe()

    def set_stage(self,stage):
        self.stage=stage

    def reset(self,*,seed=None,options=None):
        super().reset(seed=(self.seed if self.first and seed is None else seed))
        self.first=False
        rng=self.np_random
        cfg=spec()["curriculum"]
        kind=(rng.choice(("static","moving","terminal","live"),p=cfg["probabilities"][self.stage])
              if self.curriculum=="mixed" else {"braking":"moving"}.get(self.curriculum,self.curriculum))
        n=int(rng.integers(2**31))
        bank=None
        if kind=="live":
            case=Start(speed=float(rng.uniform(-.065,.065)))
            p,h,v,t,flag=swing_prefix(self.domain,case,n,evaluator(actor_path("P2",self.swing_seed)),get_guard(PREVIOUS),env=self.prefix_env)
            self.tally["prefix_ticks"]+=t
            if flag!="handover":
                self.tally["prefix_failures"]+=1
                kind="terminal"
        if kind=="terminal":
            bank=terminal_bank(self.domain,self.swing_seed)
            state,h,est,vec,_,_=bank[int(rng.integers(len(bank)))]
            p=self.base
            reset_plant(p,Start(),n)
            p.robot.set_state(state["robot"])
            v=Velocity();v.estimate=est;v.values[:]=vec
        if kind in ("static","moving"):
            lim=cfg["velocity_max"][self.stage]
            speed=self.initial_velocity if self.initial_velocity is not None else float(rng.uniform(-.035,.035) if kind=="static" else rng.choice([-1,1])*rng.uniform(.06,lim))
            case=Start(float(np.degrees(EQ)+rng.uniform(-1.7,1.7)),float(rng.uniform(-.11,.11)),speed)
            p=initialize(self.base,case,n)
            h=()
            v=Velocity();v.update(p)
        self.tally[kind]+=1
        self.tally["episodes"]+=1
        return self.attach(p,h,v,cfg["durations"][self.stage]),{"source":kind}

    def step(self,action):
        obs,_,done,cut,info=self.plant.step(action)
        v=body_speed(self.plant)
        rate=float(self.plant._orientation()[1])
        u=float(info["action_executed"][0])
        terms={} if self.evaluating else reward(info["pitch_error"],rate,v,self.previous_speed,u,self.previous,info["strict_support"],done,self.reward_mode)
        self.previous,self.previous_speed=u,v
        self.history.append(obs.copy())
        self.velocity.update(self.plant)
        self.ticks+=1
        if self.ticks==500:self.tally["captured"]+=int(not done)
        for name,x in terms.items():
            self.reward_totals[name]=self.reward_totals.get(name,0.)+x
        info.update(body_speed=v,pitch_rate=rate,zero_reward=terms)
        return self.observe(),float(sum(terms.values())),done,cut,info
