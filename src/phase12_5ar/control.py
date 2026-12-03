"""Independent velocity gym using frozen physical and actuator interfaces."""
from collections import deque
from dataclasses import dataclass

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ..phase12_3.environment import BalanceEnv
from ..phase12_4.plant import begin_balance, g2_observation
from ..phase12_4_1.capture import encode
from ..phase12_4_4.plant import body_speed, reward as historical_reward
from .common import DT, EQ, PREVIOUS, Start, actor_path, evaluator, get_guard, mode_for, protocol
from .reference import rolling_start

OBSERVATIONS = {"VO1": 9, "VO2": 34, "VO3": 34}
TARGET_INDEX = {"VO1": 8, "VO2": 33, "VO3": 33}
FULL_PROGRAM = ((0.,0.), (8.,0.), (10.,.1), (16.,.1), (18.,.2), (24.,.2),
                (26.,0.), (30.,0.), (32.,-.10), (38.,-.10), (40.,-.2), (46.,-.2),
                (48.,.2), (52.,.2), (54.,0.), (60.,0.))


@dataclass(frozen=True)
class Program:
    knots: tuple
    ramp: bool = False
    name: str = "fixed"

    def __post_init__(self):
        t, v = np.asarray(self.knots,dtype=float).T
        if not np.isfinite(t).all() or not np.isfinite(v).all() or t[0] != 0 or np.any(np.diff(t)<=0):
            raise ValueError("Invalid causal command sequence")
        if np.any(abs(v)>.20+1e-12):
            raise ValueError("Command is outside ±0.20 m/s")

    def values(self, n):
        t, v = np.asarray(self.knots,dtype=float).T
        seconds = np.arange(n+1)*DT
        if self.ramp:
            return np.interp(seconds,t,v)
        return v[np.searchsorted(t,seconds,side="right")-1]


def fixed(goal):
    return Program(((0.,goal),))


def full(sign=1):
    return Program(tuple((t,sign*v) for t,v in FULL_PROGRAM),True,"full" if sign>0 else "mirror")


def swap(before, after, ramp, return_zero=False):
    knots = ((0.,before),(6.,before),(8.,after)) if ramp else ((0.,before),(6.,after))
    if return_zero:
        knots += ((15.,after),(17.,0.)) if ramp else ((15.,0.),)
    return Program(knots,ramp,"return" if return_zero else "reversal")


def velocity_reward(pitch,rate,speed,target,previous_speed,action,previous,strict,done,profile):
    if profile in ("VR0","VR0G"):
        parts=historical_reward(pitch,rate,speed-target,previous_speed-target,action,previous,strict,done,"R2")
        if profile=="VR0G" and target!=0.:
            parts["speed"]*=2.
        return parts
    error=(speed-target)/.20
    recovery=np.exp(-((pitch/.14)**2+(rate/.85)**2))
    # A matching target remains the unique speed optimum for fixed remaining
    # inputs. Negative penalties at failure do not incentivize truncation.
    pitch_weight=.20 if profile=="VR1" else .12+.08*np.exp(-error*error)
    return dict(support=2.0*int(strict),velocity=-1.35*min(error*error,7.),
                pitch=-pitch_weight*min((pitch/np.radians(5.))**2,9.),
                rate=-.12*min((rate/.50)**2,12.),
                action=-.008*action*action,slew=-.012*(action-previous)**2,
                contact=-2.25*int(not strict),failure=-35.*int(done))


def observation(history,estimate,actual,goal,mode):
    measured=actual if mode=="VO3" else estimate.values[1]
    features=np.array([np.clip(measured/.35,-10,10),goal/.20],dtype=np.float32)
    original=encode(history,"Current" if mode=="VO1" else "H-Compact")
    return np.concatenate((original,features))


class VelocityEnv(gym.Env):
    """No controller outputs beyond the supplied joystick action."""

    def __init__(self,domain,seed,observation_mode="VO2",reward_mode="VR1",target=None,course="mixed"):
        self.domain=domain
        self.seed=seed
        self.initial=True
        self.obs_mode=observation_mode
        self.reward_mode=reward_mode
        self.fixed_goal=target
        self.course=course
        self.stage=0
        self.steps=0
        self.first_state_label=""
        self.tally={}
        self.reward_totals={}
        self.physics_steps=0
        self.evaluating=False
        self.base=BalanceEnv(mode_for(domain),"planar",1,log_details=True)
        self.action_space=spaces.Box(-1,1,(1,),dtype=np.float32)
        self.observation_space=spaces.Box(-10,10,(OBSERVATIONS[observation_mode],),dtype=np.float32)

    @property
    def goal(self):
        return float(self.targets[self.steps])

    def stage_set(self,stage):
        self.stage=int(stage)

    def attach(self,plant,history,estimator,program,seconds):
        self.plant,self.history,self.estimator=plant,deque(history,maxlen=6),estimator
        self.steps=0
        self.program=program
        self.horizon=round(seconds/DT)
        self.targets=program.values(self.horizon)
        latest=begin_balance(plant,seconds)
        if self.history:
            self.history[-1]=latest
        else:
            self.history.append(latest)
        self.previous_velocity=body_speed(plant)
        self.previous=float(plant.robot.command[0])
        return self.observe()

    def observe(self):
        return observation(self.history,self.estimator,body_speed(self.plant),self.goal,self.obs_mode)

    def distribution(self):
        rng=self.np_random
        if self.fixed_goal is not None:
            goal=self.fixed_goal
            stages=(0,1,2,3)
            probs=((.92,.08,0.,0.),(.55,.40,.05,0.),(.37,.28,.35,0.),(.33,.25,.25,.17))
            phase=int(rng.choice(stages,p=probs[min(self.stage,3)])) if self.course=="mixed" else int(self.course)
            return fixed(goal),goal,phase,(14,18,22,24)[min(self.stage,3)]
        stage=self.stage
        g=float(rng.choice((-1,1)))*(.20 if stage<2 else float(rng.choice((.10,.20))))
        if stage==3 and rng.random()<.5:
            g=float(rng.uniform(-.20,.20))
        if stage>0 and rng.random()<(0.20 if stage==1 else .15):
            g=0.
        program=fixed(g)
        if stage>=4 and g and rng.random()<.55:
            before=0. if stage==4 else g
            after=g if stage==4 else -g
            program=swap(before,after,bool(rng.integers(2)),True)
        phase=0 if stage==0 and rng.random()<.8 else int(rng.integers(4))
        return program,g,phase,(18,20,22,22,24,26,28)[stage]

    def reset(self,*,seed=None,options=None):
        super().reset(seed=self.seed if self.initial and seed is None else seed)
        self.initial=False
        rng=self.np_random
        program, goal, phase, seconds=self.distribution()
        if self.fixed_goal is None and self.stage==6 and rng.random()<.18:
            from ..phase12_4.environment import SwingEnv
            from ..phase12_4_4.plant import swing_prefix
            if not hasattr(self,"swing"):
                self.swing=SwingEnv(mode_for(self.domain),stage=3,permit_switch=False)
            plant, history, est, n, flag=swing_prefix(self.domain,Start(speed=float(rng.uniform(-.04,.04))),
                int(rng.integers(2**31)),evaluator(actor_path("P2",2026)),get_guard(PREVIOUS),env=self.swing)
            self.physics_steps+=n
            self.tally["live_attempts"]=self.tally.get("live_attempts",0)+1
            if flag=="handover":
                recipe=swap(0.,goal,True,True) if goal else fixed(0.)
                self.tally["live_handover"]=self.tally.get("live_handover",0)+1
                return self.attach(plant,history,est,recipe,seconds),{"curriculum":"live_handover"}
        if phase==0:
            speed=rng.normal(program.knots[0][1],.027)
        elif phase==1:
            speed=rng.normal(0,.018)
        elif phase==2:
            speed=goal+rng.uniform(-.13,.13)
        else:
            speed=rng.uniform(-.25,.25)
        pitch= rng.uniform(-.62,.62) if phase<3 else rng.uniform(-1.4,1.4)
        rate= rng.uniform(-.067,.067) if phase<3 else rng.uniform(-.18,.18)
        start=Start(float(np.degrees(EQ)+pitch),float(rate),float(speed))
        plant, history, est=rolling_start(self.base,start,int(rng.integers(2**31)))
        if phase==3:
            # Integrate low-amplitude prior commands to perturb the drive history.
            # The prefix is physics-only and never enters PPO's experience buffer.
            from ..phase12_4.plant import swing_step
            direction=float(rng.choice((-1,1)))
            neutral=float(plant.robot.command[0])
            for delta in (.026,.026,.026,-.026,-.026,0.):
                swing_step(plant,neutral+direction*delta)
                self.physics_steps+=1
                history.append(g2_observation(plant))
                est.update(plant)
        key=f"{self.stage}/{phase}/{program.name}/{np.sign(goal):+g}"
        self.tally[key]=self.tally.get(key,0)+1
        return self.attach(plant,history,est,program,seconds),{"curriculum":key}

    def step(self,action):
        target=self.goal
        obs,_,end,cut,info=self.plant.step(action)
        speed=body_speed(self.plant)
        executed=float(info["action_executed"][0])
        rate=float(self.plant._orientation()[1])
        terms={} if self.evaluating else velocity_reward(info["pitch_error"],rate,speed,target,
                    self.previous_velocity,executed,self.previous,info["strict_support"],end,self.reward_mode)
        for name,val in terms.items():
            self.reward_totals[name]=self.reward_totals.get(name,0.)+val
        self.previous_velocity,self.previous=speed,executed
        self.steps+=1
        self.physics_steps+=1
        self.history.append(obs.copy())
        self.estimator.update(self.plant)
        info.update(command_goal=target,observation_goal=self.goal,speed=speed,reward_terms=terms)
        return self.observe(),float(sum(terms.values())),end,cut,info
