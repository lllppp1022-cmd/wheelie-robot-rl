"""PPO from legal measured dynamic endpoints with continuous-state evaluation."""
from collections import deque
from copy import deepcopy
from functools import lru_cache

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ..phase12_3.environment import BalanceEnv, EQ
from ..phase12_4.plant import Start, base_velocity, begin_balance, frame, g2_observation, reset_plant
from .common import DT, evaluator, predict, protocol
from .dataset import tracks


def encode(history,style):
    current=np.asarray(history[-1],dtype=np.float32)
    if style=="Current":
        return current.copy()
    points=protocol()["short_history"]
    recent=list(history)[-(points+1):-1]
    if len(recent)<points:
        recent=[history[0]]*(points-len(recent))+recent
    past=np.asarray(recent,dtype=np.float32)
    if style=="H-Action":
        return np.r_[current,past[:,-1]]
    if style=="H-Compact":
        features=np.c_[past[:,:2],past[:,2:4].mean(axis=1),past[:,4:6].mean(axis=1),past[:,-1]]
        return np.r_[current,features.reshape(-1)]
    raise ValueError(style)


@lru_cache(maxsize=12)
def candidate_pool(bank,mode,stage):
    p=protocol()["capture"]
    candidates=[]
    subset=tracks(bank,mode,"train")
    for t in subset:
        take=[s for s in t["states"] if s["support_ticks"]>=2 and
              abs(s["rate"])<=p["maximum_rate"][stage] and
              abs(s["pitch"]-np.degrees(EQ))<=p["maximum_pitch_error_deg"][stage]]
        if take:
            candidates.append((t,take))
    if not candidates:
        raise ValueError(f"No legal dynamic training state for {mode}, stage {stage}")
    return candidates


def reward_terms(error,rate,speed,action,prev,strict,terminated):
    w=protocol()["capture_reward"]
    steady=float(np.exp(-(error/.105)**2-(rate/.48)**2))
    velocity_weight=w["velocity_recovery"]+steady*(w["velocity_steady"]-w["velocity_recovery"])
    smooth=w["slew_recovery"]+steady*(w["slew_steady"]-w["slew_recovery"])
    return dict(alive=w["alive"] if strict and not terminated else 0.,
        pitch=-w["pitch"]*(error/w["pitch_rad"])**2,rate=-w["rate"]*(rate/w["rate_rad_s"])**2,
        velocity=-velocity_weight*(speed/w["velocity_m_s"])**2,
        action=-w["action"]*action**2,slew=-smooth*(action-prev)**2,
        unsupported=0. if strict else -w["unsupported"],failure=-w["failure"] if terminated else 0.)


class CaptureEnv(gym.Env):
    metadata={"render_modes":[]}

    def __init__(self,mode,*,bank=None,reset_mode="mixed_capture",style="Current",seed=None,seconds=10.,physics="planar"):
        super().__init__()
        self.mode,self.physics,self.bank=mode,physics,bank
        self.reset_mode,self.style,self.seed,self.seconds=reset_mode,style,seed,seconds
        self.stage=0
        self.plant=BalanceEnv(mode,physics,1,duration=seconds,log_details=True)
        self.action_space=spaces.Box(-1.,1.,(1,),dtype=np.float32)
        n=protocol()["short_history"]
        dim={"Current":7,"H-Action":7+n,"H-Compact":7+n*5}[style]
        self.observation_space=spaces.Box(-10.,10.,(dim,),dtype=np.float32)
        self.history=deque(maxlen=n+1)
        self.done=True

    def set_stage(self,k):
        self.stage=int(k)

    def init_artificial(self,start):
        reset_plant(self.plant,start,int(self.np_random.integers(0,2**31-1)))
        self.trajectory_id=None
        self.start_type="D0"
        return self.attach(self.plant,self.seconds)

    def restore(self,instance):
        state=instance["state"]
        if state["backend"]!=self.mode or state["model"]!=self.physics:
            raise ValueError("Snapshot must be restored in its own actuator backend and physical model")
        self.plant.mechanical=state["mechanical"]
        self.plant.act_config=state["actuator_config"]
        reset_plant(self.plant,Start(),int(self.np_random.integers(0,2**31-1)))
        self.plant.robot.set_state(state["robot"])
        if "sensor_rng" in state:
            self.plant.np_random.bit_generator.state=deepcopy(state["sensor_rng"])
            self.plant.sensor_bias=state["sensor_bias"].copy()
        self.trajectory_id=instance["trajectory_id"]
        self.start_type=instance["record"]["stratum"]
        measured=state.get("sensor_measurement")
        return self.attach(self.plant,self.seconds,state["observation_history"],measured)

    def attach(self,plant,duration,history=None,measured=None):
        # Live handover only initializes capture bookkeeping, keeping the same Robot object.
        self.plant=plant
        plant.log_details=True
        start=begin_balance(plant,duration,measured)
        self.history.clear()
        if history is not None:
            self.history.extend(np.asarray(history,dtype=np.float32))
        if self.history:
            self.history[-1]=start
        else:
            self.history.append(start)
        self.done=False
        self.previous=float(start[-1])
        self.switch_time=float(plant.robot.data.time)
        return encode(self.history,self.style)

    def reset(self,*,seed=None,options=None):
        if not hasattr(self,"initialized"):
            seed=self.seed if seed is None else seed
            self.initialized=True
        super().reset(seed=seed)
        opts=options or {}
        instance=opts.get("snapshot")
        if instance is None and "start" not in opts:
            fractions=protocol()["capture"]["dynamic_fractions"]
            if self.reset_mode=="dynamic_snapshot" or (self.reset_mode=="mixed_capture" and
                    self.np_random.random()<fractions[self.stage]):
                choices=candidate_pool(self.bank,self.mode,self.stage)
                t,states=choices[self.np_random.integers(len(choices))]
                state=states[self.np_random.integers(len(states))]
                instance={"state":state["state"],"record":state,"trajectory_id":t["trajectory_id"]}
        if instance is not None:
            obs=self.restore(instance)
        else:
            self.plant.mechanical=None
            self.plant.act_config=None
            start=opts.get("start")
            if start is None:
                rng=self.np_random
                start=Start(float(np.degrees(EQ)+rng.uniform(-3.,3.)),
                            float(rng.uniform(-.22,.22)),float(rng.uniform(-.07,.07)))
            obs=self.init_artificial(start)
        return obs,{"start_type":self.start_type,"trajectory_id":self.trajectory_id}

    def step(self,action):
        if self.done:
            raise RuntimeError("Capture episode is already complete")
        obs,_,end,cut,info=self.plant.step(action)
        r=self.plant.robot
        u=float(info["action_executed"][0])
        speed=float(info["speed"]) if self.physics=="planar" else float(base_velocity(self.plant)[0])
        rate=float(self.plant._orientation()[1])
        terms=reward_terms(info["pitch_error"],rate,speed,u,self.previous,info["strict_support"],end)
        self.previous=u
        self.history.append(obs.copy())
        self.done=end or cut
        info.update(reward_terms=terms,body_speed=speed,pitch_rate=rate,start_type=getattr(self,"start_type","handover"))
        return encode(self.history,self.style),float(sum(terms.values())),end,cut,info


def style_for(model):
    return {7:"Current",12:"H-Action",32:"H-Compact"}[int(model.observation_space.shape[0])]


def pack(plant,info):
    r=plant.robot
    return np.r_[r.data.time, np.degrees(info["pitch_error"]),info["pitch_rate"],info["body_speed"],
                 r.data.xpos[r.base,0],r.command[0],info["strict_support"],info["loads_N"],r.reference,
                 r.speeds,r.data.ctrl]


COLUMNS=("time","pitch_error_deg","rate","speed","x","u","strict","fl_N","fr_N","rl_N","rr_N",
         "ref_fl","ref_fr","ref_rl","ref_rr","speed_fl","speed_fr","speed_rl","speed_rr",
         "torque_fl","torque_fr","torque_rl","torque_rr")


def result(trace,flag,elapsed):
    cols={k:trace[:,j] for j,k in enumerate(COLUMNS)}
    tau=trace[:,-4:]
    final=trace[-250:]
    rms=lambda v:float(np.sqrt(np.mean(np.square(v))))
    match=flag=="time_limit"
    result={"seconds":elapsed,"reason":flag}
    for t in (2,10,30,60):
        good=elapsed>t+1e-8 or match and elapsed>=t-1e-8
        result[f"success_{t}"]=bool(good)
        result[f"strict_{t}"]=bool(good and cols["strict"][:round(t/DT)].all())
    result.update(pitch_rms_deg=rms(final[:,1]),rate_rms=rms(final[:,2]),tail_velocity_rms=rms(final[:,3]),
                  tail_travel_m=float(abs(np.diff(final[:,4])).sum()),
                  abs_displacement_m=float(abs(cols["x"][-1]-cols["x"][0])),
                  torque_saturation=float((abs(tau)>=5.999).mean()),
                  front_loss_ticks=int((np.minimum(cols["fl_N"],cols["fr_N"])<1).sum()))
    p=protocol()["success"]
    result["low_speed_10"]=(result["success_10"] and result["pitch_rms_deg"]<=p["pitch_rmse_deg"] and
         result["rate_rms"]<=p["rate_rms_rad_s"] and result["tail_velocity_rms"]<=p["low_speed_m_s"] and
         result["torque_saturation"]<=p["saturation_fraction"] and result["tail_travel_m"]<=p["tail_travel_m"])
    return result


def evaluate(actor,mode,cases,duration,*,record=False):
    envs=[CaptureEnv(mode,style=style_for(actor),reset_mode="artificial_balance",seconds=duration) for _ in cases]
    obs=np.asarray([e.reset(seed=22437+i,options={"start":c} if isinstance(c,Start) else {"snapshot":c})[0]
                    for i,(e,c) in enumerate(zip(envs,cases))])
    traces=[[] for _ in envs]
    snapshots=[[] for _ in envs]
    reasons=[None]*len(envs)
    active=np.arange(len(envs),dtype=int)
    for _ in range(round(duration/DT)):
        if not len(active):
            break
        u=predict(actor,obs[active])
        keep=[]
        for index,command in zip(active,u):
            e=envs[index]
            obs[index],_,end,cut,info=e.step(command)
            traces[index].append(pack(e.plant,info))
            if record:
                r=e.plant.robot
                snapshots[index].append((r.sample(),r.data.qpos.copy(),r.data.qvel.copy()))
            if end or cut:
                reasons[index]=info["reason"]
            else:
                keep.append(index)
        active=np.asarray(keep,dtype=int)
    data=list(map(np.asarray,traces))
    reports=[result(trace,reason,len(trace)*DT) for trace,reason in zip(data,reasons)]
    return reports,data,snapshots
