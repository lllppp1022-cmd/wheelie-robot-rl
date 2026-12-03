"""Shared rigid plant and time-continuous dispatch to the frozen Phase 12.3 actor."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json

import mujoco as mj
import numpy as np
import torch

from ..experiments import write_json
from ..model import ROOT, load_config, WHEELS
from ..phase12_2.closed_loop import FROZEN
from ..phase12_2.simulation import Feedback, fast_integrate, nominal
from ..phase12_3.environment import BalanceEnv, Case as BalanceCase, EQ, frozen_network
from ..phase12_3.evaluation import read_actor, policy_path

CONFIG=ROOT/"configs/phase12_4/experiment.yaml"
DT=.02
SEEDS=(42,73,2026)
MODES=("ideal","learned_reference","true")
GROUPS={"S1":("ideal",1,False),"S2":("learned_reference",1,False),"S3":("true",1,False),
        "S4":("learned_reference",10,False),"S5":("learned_reference",30,False),
        "S6":("learned_reference",1,True),"S7":("true",1,True)}


@lru_cache(maxsize=1)
def protocol():
    return load_config(CONFIG)


@dataclass(frozen=True)
class Start:
    pitch_deg: float=0.
    rate: float=0.
    speed: float=0.
    roll_deg: float=0.
    yaw_rate: float=0.
    forces: tuple=()


@dataclass(frozen=True)
class Frame:
    pitch: float
    rate: float
    speed: float
    roll: float
    normal: np.ndarray
    loaded: np.ndarray
    rear_gap: float
    collision: bool

    @property
    def lifted(self):
        return (self.loaded[:2].all() and not self.loaded[2:].any()
                and self.rear_gap>=protocol()["contact"]["lift_m"] and not self.collision)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def audit(out):
    """Check against the immutable checkpoints and physical files from the earlier runs."""
    prev=load_config(ROOT/"results/phase12_3/freeze_manifest.json")
    files={k.replace("\\","/"):v for k,v in prev["files"].items()}
    for group in ("G2","G7","H10","G1","G3"):
        for seed in SEEDS:
            cp=policy_path(ROOT,group,seed)
            run=load_config(cp.parent/"run.json")
            files[cp.relative_to(ROOT).as_posix()]=[s["sha256"] for s in run["snapshots"] if s["checkpoint"]=="best.zip"][-1]
    for key,value in files.items():
        actual=digest(ROOT/key)
        if actual!=value:
            raise ValueError(f"Frozen file {key} has changed")
    p,d,a=nominal()
    actors={str(s):policy_path(ROOT,"G2",s).relative_to(ROOT).as_posix() for s in SEEDS}
    info={"files":files,"prior_phase":"6e44e83","B_config":frozen_network().config,"G2":actors,
          "simulator":mj.__version__,"pytorch":torch.__version__,"cuda":torch.cuda.is_available(),
          "mechanics":p,"drive":d,"true_actuator":a,"equilibrium_deg":float(np.degrees(EQ)),
          "nominal_com":prev["com"],"Iyy":prev["Iyy"],
          "phase12_3_metrics":load_config(ROOT/"results/phase12_3/verification.json"),
          "open_loop_segments":load_config(FROZEN)["wheelie_segments"],"protocol_sha256":digest(CONFIG)}
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/"freeze_manifest.json",info)
    return info


def make_plant(mode, layout, start, *, seed, mechanics=None, actuator=None, randomized=False,stage=0,split=None):
    b=BalanceEnv(mode,layout,1,duration=10.,mechanical=mechanics,act_config=actuator,
                 randomized=randomized, extra_tire_friction=split)
    b.set_stage(stage)
    reset_plant(b,start,seed)
    return b


def reset_plant(plant,start,seed=None):
    plant.reset(seed=seed,options={"case":BalanceCase(start.pitch_deg-np.degrees(EQ),start.rate,
           start.speed,start.roll_deg,start.yaw_rate,start.forces)})
    # The nominal contact geometry is constructed during reset only.
    plant.robot.data.xfrc_applied.fill(0.)


def snapshot(plant):
    r=plant.robot
    return {"robot":r.get_state(),"qpos":r.data.qpos.copy(),"qvel":r.data.qvel.copy(),"time":r.data.time,
           "forces":r.data.xfrc_applied.copy(),"control":r.data.ctrl.copy(),
           "activation":r.data.act.copy(),"warmstart":r.data.qacc_warmstart.copy(),
           "previous_action":float(r.command[0]),"g2_observation":g2_observation(plant),
           "mechanical":r.p,"actuator_config":plant._effective_actuator,"model":plant.physics,
           "backend":plant.mode}


def frame(plant):
    pitch,rate,speed,roll,_,_=plant._orientation()
    if plant.physics=="3d":
        speed=float(base_velocity(plant)[0])
    loads,loaded,hit,gap=plant._contacts()
    return Frame(pitch,rate,speed,roll,loads,loaded,gap,hit)


def base_velocity(plant):
    """World velocity at the chassis frame origin used in both MuJoCo variants."""
    r=plant.robot
    if plant.physics=="planar":
        return np.array([r.data.qvel[0],0.,r.data.qvel[1]])
    velocity=r.velocity("chassis")
    return velocity[3:]+np.cross(velocity[:3],r.data.xpos[r.base]-r.data.xipos[r.base])


def swing_step(plant,u):
    r=plant.robot
    t=r.data.time
    fx,fy=plant._external_force(t)
    r.data.xfrc_applied[r.base,:]=[fx,fy,0.,0.,0.,0.]
    r.control(float(u))
    fast_integrate(r)
    return frame(plant)


def g2_observation(plant,measured=None):
    if measured is None:
        sensed=plant._sense(plant._orientation())
    else:
        z=plant.protocol["observation"]
        sensed=(measured-np.array([plant.target,0.,0.,0.,0.,0.]))/np.array(
            [z["pitch_scale"],z["rate_scale"],*[z["wheel_scale"]]*4])
        sensed=np.clip(sensed,-z["clip"],z["clip"])
    return np.r_[sensed,plant.robot.command[0]].astype(np.float32)


@lru_cache(maxsize=12)
def frozen_actor(seed,group="G2"):
    model=read_actor(policy_path(ROOT,group,seed))
    model.policy.requires_grad_(False)
    return model


def actions(actor,obs):
    with torch.inference_mode():
        u=actor.policy._predict(torch.from_numpy(np.asarray(obs,dtype=np.float32)),deterministic=True).numpy()
    return np.clip(u,-1.,1.)


def begin_balance(plant,duration,measured=None):
    """Initialize only the new skill's timers and observation buffer at physical time t."""
    plant.k=round(plant.robot.data.time/DT)
    plant.limit=plant.k+round(duration/DT)
    plant.front_missing=plant.rear_grounded=plant.strict_run=plant.longest=0
    plant.strict_all=True
    plant.finished=False
    plant.action_previous=np.asarray([plant.robot.command[0]],dtype=np.float32)
    observed=g2_observation(plant,measured)
    plant.history.reset(observed[:-1])
    plant.history.buffer[-1,-1]=observed[-1]
    return plant.history.observation().copy()


def balance(plant,seconds,actor=None,feedback=None,record=None,measured=None):
    obs=begin_balance(plant,seconds,measured)
    stats={"first_action":None,"reason":"time_limit","strict":True,"seconds":0.}
    pre=plant.robot.reference.copy()
    torque=plant.robot.data.ctrl.copy()
    rate=plant.robot.pitch_state()[1]
    velocity,pitch=[],[]
    for k in range(round(seconds/DT)):
        u=actions(actor,obs[None])[0] if actor is not None else np.array([feedback.command(plant.robot)])
        obs,_,done,limit,info=plant.step(u)
        if feedback is not None:
            feedback.update(float(u[0]))
        if k==0:
            stats.update(first_action=float(u[0]),reference_jump=float(abs(plant.robot.reference-pre).max()),
                         torque_jump=float(abs(plant.robot.data.ctrl-torque).max()),
                         pitch_rate_jump=float(plant.robot.pitch_state()[1]-rate))
        velocity.append(base_velocity(plant)[0])
        pitch.append(np.degrees(info["pitch_error"]))
        if record is not None:
            record(plant.robot)
        if done or limit:
            stats.update(reason=info["reason"],strict=bool(info["strict_all"]),seconds=(k+1)*DT)
            break
    stats.update(balance_tail_velocity_rms=float(np.sqrt(np.square(velocity[-250:]).mean())),
                 balance_pitch_rmse=float(np.sqrt(np.square(pitch).mean())))
    return stats


def feedback_from(commands=()):
    control=Feedback(load_config(FROZEN))
    for u in commands:
        control.update(u)
    return control


def baseline_actions(config=None):
    cfg=config or load_config(FROZEN)
    return np.repeat([p[0] for p in cfg["wheelie_segments"]],[int(p[1]) for p in cfg["wheelie_segments"]])


def observed_row(plant,**extra):
    row=plant.robot.sample()
    row.update(extra)
    row["pending_max"]=pending(plant)
    return row


def pending(plant):
    a=plant.robot.actuator
    if plant.mode=="true":
        return float(abs(a.fifo[:int(np.max(a.delay_index))]).max(initial=0.))
    if plant.mode=="learned_reference":
        return float(abs(a.ring[-3:,:,0]).max(initial=0.))
    return 0.
