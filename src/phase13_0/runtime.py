"""One incremental MuJoCo controller for scripted, keyboard and graphical sessions."""
from collections import deque
from dataclasses import asdict,dataclass,replace
from functools import lru_cache
from pathlib import Path
from uuid import uuid4
import hashlib

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from ..phase12_2.simulation import fast_integrate
from ..phase12_4.environment import SwingEnv,potential
from ..phase12_4.plant import Start,frame,g2_observation
from ..phase12_4_1.guards import Latch
from ..phase12_4_4.plant import Velocity,body_speed
from ..phase12_5ar.common import DOMAINS,PREVIOUS,backend,get_guard,mode_for
from ..phase12_5a_terrain.evaluation import TerrainBalance
from ..phase12_5a_terrain.geometry import BASE,Terrain,build,catalog,scene_path
from ..phase_ad.experiments import action
from ..phase12_8.control import Spatial,drive,sides,landing_features
from ..phase12_8.mission import ASYM,LONG,COMPARISON
from ..phase12_8.terrain import model as surface_model
from .policy_registry import ROOT,OUT,MODELS,candidates,read,write_json,digest
from .manual import DriveBalance,DriveTerrain,GROUND_CONTROLLER,GROUND_SPEED,GROUND_STATES,MANUAL_YAW_RATE

PERIOD=.02
DEFAULT={"swing":"P2","balance":"Z-Star","forward":"V-Plus","reverse":"V-Minus","terrain":"SP-Terrain",
         "turn":"Turn-Mirrored","landing":"SP-Landing","velocity":"A-Extended"}
RESEARCH={"continuous":("A-Extended","A2"),"terrain":("SP8-Single","SP8-Diff","SP8-DR"),
          "turn":("Turn-Symmetric",),"landing":("SL-P2","SL-P3","SL-P4","SL-P5")}
KEYS={"u":"swing","b":"balance","w":"forward","s":"reverse","a":"left","d":"right","q":"left45",
      "e":"right45","t":"terrain","space":"brake","l":"landing"}

def terrains():
    old=catalog()
    find=lambda kind,**kv:next(c for c in old if c.kind==kind and all(getattr(c,k)==v for k,v in kv.items()))
    return {"Flat":None,"Ramp 3°":Terrain("T1",angle=3.),"Ramp 5°":find("T1",angle=5),
            "Ramp 8°":Terrain("T1",angle=8.),"Ramp 10°":find("T1",angle=10),"Wave":find("T2"),
            "Rounded bump":find("T3"),"Rounded bump 30 mm":Terrain("T3",height=.03,length=.72),
            "Rounded bump 50 mm":Terrain("T3",height=.05,length=.72),"Longitudinal rough":find("T5"),"Asymmetric":ASYM,
            "Asymmetric with approach":replace(ASYM,seed=13081,start=3.95,finish=7.45),
            "Mixed":COMPARISON,"Longitudinal 5° course":LONG,"Friction transition":find("T6")}

def geometry(preset):
    c=terrains()[preset]
    if c is None:return None,BASE["3d"]
    if isinstance(c,Terrain):
        old=scene_path(c,"3d")
        if old.exists():return c,old
        directory=OUT/"scenes"
        new=scene_path(c,"3d",directory)
        return c,new if new.exists() else build(c,"3d",directory)
    if c.seed==13081:
        from unittest.mock import patch
        from ..phase12_8 import terrain as geometry_module
        with patch.object(geometry_module,"OUT",OUT):
            return c,surface_model(c,stopping_zone=True)
    return c,surface_model(c,stopping_zone=True)

def wrap(angle):
    return float(np.arctan2(np.sin(angle),np.cos(angle)))

@lru_cache(maxsize=32)
def load_actor(path):
    return PPO.load(path,device="cpu")

class PolicyAdapter:
    def __init__(self,name,registry=None):
        self.name=name
        row=(registry or {}).get("policies",{}).get(name)
        if row and row.get("release_path"):
            self.flavor=row["adapter"]
            self.source=row["source_phase"]
            self.maturity=row["deployment_status"]
            self.path=ROOT/row["release_path"]
            if not self.path.is_file() or digest(self.path)!=row["checkpoint_sha256"]:
                raise ValueError(f"Missing or invalid release checkpoint {name}. See docs/INSTALLATION.md.")
        else:
            c=candidates()[name]
            self.flavor,self.source,self.maturity,self.path=c.adapter,c.phase,c.maturity,c.source
        self.actor=load_actor(self.path)
        self.actions=self.actor.action_space.shape[0]

    def predict(self,env,swing_observation=None):
        if self.flavor=="swing":
            u=self.actor.predict(swing_observation,deterministic=True)[0]
        elif self.flavor in ("fixed","compact"):
            u=np.array([action(self.name,self.actor,env)])
        else:
            obs=env.observe()
            if obs.shape!=self.actor.observation_space.shape or not np.isfinite(obs).all():
                raise ValueError(f"Invalid observation for {self.name}: {obs.shape}")
            u=self.actor.predict(obs,deterministic=True)[0]
        if u.shape!=(self.actions,) or not np.isfinite(u).all():
            raise ValueError(f"Invalid action for {self.name}")
        return np.clip(u,-1.,1.)

@dataclass
class Command:
    command_id: int
    command_source: str
    request_time: float
    requested_skill: str
    target_velocity: float|None=None
    target_heading_change: float|None=None
    command_status: str="REQUESTED"
    accept_time: float|None=None
    completion_time: float|None=None
    rejection_reason: str=""

class Runtime:
    def __init__(self,terrain="Flat",domain="true",mode="standard",seed=2026,initial_speed=0.,registry=None,overrides=None,record=True,*,live_driving=False):
        self.terrain,self.domain,self.mode,self.seed=terrain,domain,mode,seed
        if domain!="true" and mode!="research":raise ValueError("Select Research for actuator swaps")
        release_registry=MODELS/"policy_registry.json"
        if registry is None and release_registry.is_file():
            registry=read(release_registry)
        self.registry=registry
        self.default=DEFAULT|((registry or {}).get("default",{}))
        if terrain=="Rounded bump 50 mm":self.default["terrain"]=self.default.get("high_obstacle","SP8-Single")
        self.default.update(overrides or {})
        self.case,self.path=geometry(terrain)
        self.session_id=uuid4().hex[:12]
        self.adapters={}
        self.envs={}
        self.rows=[];self.poses=[];self.velocities=[];self.commands=[];self.events=[];self.substeps=[]
        self.record=record
        self.live_driving=live_driving
        self.manual=(0,0)
        self.current=None
        self.pending=None
        self.state="FOUR_WHEEL_REST"
        self.skill="idle"
        self.failure=""
        self.paused=False
        self.support=False
        self.quiet=0
        self.heading=0.
        self.turn_origin=None
        self.enter=self.active_since=0.
        self.target=0.
        self.tilt_duration=0.
        self.motion_status={}
        for n in set(self.default.values()):
            self.get_actor(n)
        self.get_actor("Z-Star")
        local_backend=MODELS/f"actuator_{domain}.pt"
        with backend(local_backend if domain in ("V1","V2") and local_backend.exists() else DOMAINS[domain]):
            self.swing=SwingEnv(mode_for(domain),"3d",stage=3,permit_switch=False)
            if self.case is not None:
                plant_type=DriveTerrain if live_driving else TerrainBalance
                self.swing.plant=plant_type(self.case,self.path,mode_for(domain),"3d")
            elif live_driving:
                self.swing.plant=DriveBalance(mode_for(domain),"3d",1)
            self.swing_obs,_=self.swing.reset(seed=seed,options={"start":Start(speed=initial_speed)})
        self.plant=self.swing.plant
        self.robot=self.plant.robot
        self.est=Velocity()
        self.est.update(self.plant,self.swing.measurement)
        self.history=deque([g2_observation(self.plant,self.swing.measurement)],maxlen=6)
        self.command_history=deque([(0.,0.)]*4,maxlen=4)
        self.sensor_history=deque(maxlen=64)
        self.latch=Latch(get_guard(PREVIOUS))
        self.info={}
        self.latest=None
        self._record()

    @property
    def time(self):return float(self.robot.data.time)

    @property
    def yaw(self):
        rot=self.robot.data.xmat[self.robot.base].reshape(3,3)
        return float(np.arctan2(rot[1,0],rot[0,0]))

    def get_actor(self,name):
        if name not in self.adapters:self.adapters[name]=PolicyAdapter(name,self.registry)
        return self.adapters[name]

    def get_env(self,actor):
        key=actor.flavor if actor.flavor not in ("compact","fixed") else "Single"
        if key not in self.envs:
            env=Spatial(key,self.domain,self.seed)
            env.p,env.history,env.est=self.plant,self.history,self.est
            env.goal=env.g2=0.
            env.change=env.horizon=10**8
            env.case=self.case
            env.begin()
            env.commands=self.command_history
            self.envs[key]=env
        return self.envs[key]

    def snapshot_id(self):
        r=self.robot.get_state()
        h=hashlib.sha256()
        h.update(np.asarray(r["physics"]).tobytes())
        for k in sorted(r["actuator"]):
            v=r["actuator"][k]
            if isinstance(v,np.ndarray):h.update(v.tobytes())
        for k in sorted(r["pd"]):h.update(r["pd"][k].tobytes())
        h.update(np.array(self.history).tobytes())
        h.update(self.est.values.tobytes())
        h.update(np.asarray(self.command_history).tobytes())
        return h.hexdigest()

    def _switch(self,state,actor):
        if (self.state,self.skill)==(state,actor):return
        if actor not in ("idle",GROUND_CONTROLLER):self.get_actor(actor)
        before=self.snapshot_id()
        old_state,old_actor=self.state,self.skill
        self.state,self.skill=state,actor
        self.enter=self.time
        self.events.append(dict(time=self.time,old_state=old_state,state=state,old_policy=old_actor,policy=actor,
                                before=before,after=self.snapshot_id()))

    def _status(self,c,status,reason=""):
        c.command_status=status
        c.rejection_reason=reason
        if status in ("COMPLETED","REJECTED","FAILED","CANCELLED"):c.completion_time=self.time

    def submit(self,kind,source="script",speed=None,angle=None):
        if kind in ("left","right","left45","right45"):
            angle=(45. if "45" in kind else 30.)*(-1 if kind.startswith("right") else 1)
            kind="turn"
        fixed_speed={"forward":.2,"reverse":-.2,"terrain":.2,"brake":0.,"balance":0.,"landing":0.}
        speed=fixed_speed.get(kind) if speed is None else speed
        c=Command(len(self.commands)+1,source,self.time,kind,speed,angle)
        self.commands.append(c)
        reason=""
        if kind not in ("swing","balance","forward","reverse","terrain","turn","brake","landing","velocity"):reason="Unknown command"
        elif self.state=="FAILED":reason="Reset to start a new episode"
        elif self.state in GROUND_STATES and kind not in ("swing","brake"):reason="Use the drive controls or Swing Up on four wheels"
        elif kind=="swing" and self.state not in GROUND_STATES:reason="Swing Up requires four-wheel support"
        elif self.state=="ACTIVE_LANDING":reason="Landing is already in progress"
        elif kind=="turn" and (angle is None or abs(angle) not in (30.,45.)):reason="Choose ±30° or Research ±45°"
        elif kind=="turn" and abs(angle)==45. and self.mode!="research":reason="±45° is experimental and needs Research mode"
        elif kind=="velocity" and (self.mode!="research" or speed is None or not np.isfinite(speed) or abs(speed)>.60):reason="Research speed range is ±0.60 m/s"
        if reason:
            self._status(c,"REJECTED",reason)
            return c
        c.accept_time=self.time
        self._status(c,"ACCEPTED")
        self.manual=(0,0)
        if self.pending:self._status(self.pending,"CANCELLED","Superseded")
        self.pending=c
        if self.state in ("SWING_UP","CAPTURE","BRAKING"):
            self._status(c,"WAITING_FOR_HANDOVER")
        return c

    def _activate_pending(self):
        c=self.pending
        if c is None:return
        if self.time-c.request_time>12.:
            self._status(c,"FAILED","Handover timeout")
            self.pending=None
            return
        waiting=self.state in ("SWING_UP","CAPTURE") or self.state=="BRAKING" and c.requested_skill not in ("balance","brake")
        if waiting:
            self._status(c,"WAITING_FOR_HANDOVER")
            return
        k=c.requested_skill
        if k=="swing" and self.state in GROUND_STATES and self.state!="FOUR_WHEEL_REST" and not self._ground_ready():
            self.target=0.
            self._switch("FOUR_WHEEL_DRIVE",GROUND_CONTROLLER)
            self._status(c,"WAITING_FOR_HANDOVER","Stopping on four wheels before swing-up")
            return
        if self.current:self._status(self.current,"CANCELLED","Superseded")
        self.current,self.pending=c,None
        self._status(c,"EXECUTING")
        self.active_since=self.time
        self.motion_status={}
        self.turn_origin=None
        self.target=c.target_velocity or 0.
        if k=="swing":
            if self.time>0.:
                self._restart_swing()
            self.quiet=0
            self.latch=Latch(get_guard(PREVIOUS))
            self._switch("SWING_UP",self.default["swing"])
        elif k=="brake" and self.state in GROUND_STATES:
            self._switch("FOUR_WHEEL_DRIVE",GROUND_CONTROLLER)
        elif k in ("brake","landing","balance"):
            self.quiet=0
            self._switch("BRAKING",self.default["balance"])
        elif k=="turn":
            self.turn_origin=self.yaw
            self.heading=wrap(self.yaw+np.radians(c.target_heading_change))
            self.target=.2
            self._switch("TURN_PREP",self.default["terrain"])
        else:
            s={"forward":"FORWARD_TRAVEL","reverse":"REVERSE_TRAVEL","terrain":"TERRAIN_TRAVERSAL","velocity":"CONTINUOUS_VELOCITY"}[k]
            self._switch(s,self.default[k])

    def _restart_swing(self):
        swing=self.swing
        # Restart skill bookkeeping against the live clock and measured posture.
        swing.tick=round(self.time/PERIOD)
        swing.limit=swing.tick+round(swing.p["swing_seconds"]/PERIOD)
        swing.done=False
        swing.airborne=swing.support_ticks=0
        swing.s=frame(self.plant)
        swing.momentum_ready=swing.s.speed>=.65
        swing.phi=potential(swing.s,swing.p["reward"])
        swing.prev=float(self.robot.command[0])
        swing.x=float(self.robot.data.xpos[self.robot.base,0])
        swing.travel=swing.max_excursion=swing.positive_work=swing.absolute_work=swing.saturated=0.
        swing.lift_s=swing.support_s=swing.unload_s=None
        swing.max_pitch=float(np.degrees(swing.s.pitch))
        swing.max_pitch_rate=abs(swing.s.rate)
        swing.history.reset(swing.sensed(swing.s))
        self.swing_obs=swing.history.observation().copy()

    def set_manual(self,longitudinal,steering):
        if self.live_driving and not self.paused:
            self.manual=(longitudinal,steering)

    def _ground_ready(self):
        pitch,rate,_,roll,_,yaw_rate=self.plant._orientation()
        _,loaded,collision,_=self.plant._contacts()
        return (loaded.all() and not collision and abs(pitch)<.12 and abs(roll)<.12
                and abs(rate)<.16 and abs(yaw_rate)<.08 and abs(body_speed(self.plant))<.025
                and np.max(np.abs(self.robot.speeds))<.75)

    def _apply_manual(self):
        throttle,steer=self.manual
        if self.pending or self.state in ("SWING_UP","CAPTURE","ACTIVE_LANDING"):
            return
        if self.current and self.current.requested_skill=="landing":
            return
        if self.state in GROUND_STATES:
            if throttle or steer:
                if self.current:self._status(self.current,"CANCELLED","Manual control")
                self.current=None
                self._switch("FOUR_WHEEL_DRIVE",GROUND_CONTROLLER)
            return
        if not (throttle or steer):
            if self.state in ("MANUAL_TRAVEL","MANUAL_STEER"):
                self.target=0.
                self._switch("BALANCE",self.default["balance"])
            return
        if self.current:self._status(self.current,"CANCELLED","Manual control")
        self.current=None
        if throttle<0:
            self.target=-.2
            self._switch("MANUAL_TRAVEL",self.default["reverse"])
            return
        self.target=.2
        speed=body_speed(self.plant)
        steer_ready=(self.support or self.state=="MANUAL_STEER") and speed>(.055 if self.state=="MANUAL_STEER" else .14)
        if steer and steer_ready:
            self._switch("MANUAL_STEER",self.default["terrain"])
        else:
            role="terrain" if steer else "forward"
            self._switch("MANUAL_TRAVEL",self.default[role])

    def _tick_ground(self):
        throttle,steer=self.manual if self.pending is None else (0,0)
        self.target=throttle*GROUND_SPEED
        if throttle:
            error=self.target-body_speed(self.plant)
            speed_command=np.clip(.30*self.target+.22*error,-.30,.30)
        else:
            speed_command=0.
        # Reverse steering follows the same convention as a remotely driven car.
        turn_command=.50*steer*(-1 if throttle<0 else 1)
        self.robot.data.xfrc_applied[self.robot.base,:2]=self.plant._external_force(self.time)
        drive(self.robot,(speed_command,turn_command))
        fast_integrate(self.robot)
        self.est.update(self.plant)
        self.history.append(g2_observation(self.plant))
        self.command_history.append(tuple(sides(self.robot.command)[:2]))
        pitch,_,_,roll,_,_=self.plant._orientation()
        _,_,collision,_=self.plant._contacts()
        self.support=False
        if collision or abs(pitch)>.45 or abs(roll)>.45:
            self._fail("Lost safe four-wheel posture while driving")
        elif not (throttle or steer) and self._ground_ready():
            self.finish_command()
            self._switch("FOUR_WHEEL_STOP","idle")

    def _fail(self,reason):
        self.failure=str(reason)
        if self.current:self._status(self.current,"FAILED",self.failure)
        if self.pending:self._status(self.pending,"FAILED",self.failure)
        self.current=self.pending=None
        self._switch("FAILED","idle")

    def finish_command(self):
        if self.current:
            self._status(self.current,"COMPLETED")
            self.current=None

    def _record(self):
        r=self.robot
        data=r.sample() if self.record else dict(time=self.time,base_position_x=float(r.data.xpos[r.base,0]),yaw_deg=float(np.degrees(self.yaw)))
        delayed=np.asarray(getattr(r.actuator,"delayed",np.full(4,np.nan)))
        raw=sides(r.command)
        row=dict(data,skill=self.skill,status=self.state,actual_velocity=body_speed(self.plant),
                 estimated_velocity=self.est.values[1],target_velocity=self.target,u=r.command[0],u_differential=r.command[1],
                 command_left=raw[0],command_right=raw[1],delayed_left=delayed[0],delayed_right=delayed[1],
                 strict=self.support,impact=self.info.get("peak",0.),impulse=self.info.get("impulse",0.),rebound=self.info.get("rebound",0.),
                 heading_target_deg=np.degrees(self.heading) if self.state in ("TURN_LEFT","TURN_RIGHT","TURN_PREP") else np.nan,
                 target_yaw_rate=self.manual[1]*MANUAL_YAW_RATE if self.state=="MANUAL_STEER" else 0.,
                 manual_throttle=self.manual[0],manual_steering=self.manual[1],
                 policy_source=self.adapters[self.skill].source if self.skill in self.adapters else "",
                 maturity=self.adapters[self.skill].maturity if self.skill in self.adapters else "",
                 command_status=self.commands[-1].command_status if self.commands else "",failure=self.failure)
        self.latest=row
        self.sensor_history.append((self.time,np.array(self.history[-1]),r.speeds.copy(),raw.copy()))
        if self.record:
            if self.rows and self.rows[-1]["time"]==row["time"]:return
            self.rows.append(row);self.poses.append(r.data.qpos.copy());self.velocities.append(r.data.qvel.copy())

    def _landing_record(self,contacts):
        def sample(gaps=None):
            out=contacts(gaps)
            t=self.time
            if not self.substeps or t>self.substeps[-1][0]+1e-7:
                gap,v,valid,ttc=landing_features(self.robot)
                self.substeps.append((t,*out[0][2:],*gap,*v,*ttc))
            return out
        return sample

    def tick(self):
        if self.paused or self.state=="FAILED":return self.latest
        try:
            self._activate_pending()
            if self.live_driving:self._apply_manual()
            if self.state in ("FOUR_WHEEL_REST","FOUR_WHEEL_STOP"):return self.latest
            before=self.time
            if self.state=="FOUR_WHEEL_DRIVE":
                self._tick_ground()
            elif self.state=="SWING_UP":
                actor=self.get_actor(self.skill)
                self.swing_obs,_,done,cut,info=self.swing.step(actor.predict(None,self.swing_obs))
                self.est.update(self.plant,self.swing.measurement)
                self.history.append(g2_observation(self.plant,self.swing.measurement))
                self.command_history.append(tuple(sides(self.robot.command)[:2]))
                if done or cut:self._fail(info["reason"] or "Swing-up failed")
                elif self.latch.step(self.plant,self.swing.s):self._switch("CAPTURE",self.default["balance"])
            else:
                self._tick_balance()
            if not np.isfinite(self.robot.data.qpos).all() or not np.isfinite(self.robot.data.qvel).all():
                self._fail("Nonfinite MuJoCo state")
            if abs(self.time-before-PERIOD)>1.e-7:self._fail("Simulation clock discontinuity")
            if self.case and (abs(self.robot.data.xpos[self.robot.base,1])>1.75 or not -5.7<self.robot.data.xpos[self.robot.base,0]<9.7):
                self._fail("Left registered scene limits")
        except (ValueError,RuntimeError,FloatingPointError) as e:
            self._fail(str(e))
        self._record()
        return self.latest

    def _tick_balance(self):
        actor=self.get_actor(self.skill)
        env=self.get_env(actor)
        env.goal=env.g2=self.target
        manual_turn=self.state=="MANUAL_STEER"
        turning=self.state in ("TURN_LEFT","TURN_RIGHT")
        env.heading=self.heading if turning else 0.
        error=wrap(env.heading-self.yaw)
        env.yaw_target=float(np.clip(2*error,-.30,.30)) if turning else 0.
        original=self.robot.contacts
        if env.landing:self.robot.contacts=self._landing_record(original)
        stage=self.state
        try:
            u=actor.predict(env)
            if manual_turn:
                _,_,_,roll,_,rate=self.plant._orientation()
                error=self.manual[1]-rate/MANUAL_YAW_RATE
                scale=np.clip(1.7-3*abs(roll),0.,1.)
                u=np.array([u[0],.26*np.clip(error,-1.,1.)*scale])
            _,_,done,_,self.info=env.step(u)
        finally:self.robot.contacts=original
        self.support=self.info["strict"]
        speed=self.info["speed"]
        age=self.time-self.enter
        if stage=="ACTIVE_LANDING":
            if done and env.stable>=100 and env.contact_at is not None and env.rebound<.025:
                self.finish_command()
                self._switch("FOUR_WHEEL_STOP","idle")
            elif done or age>7.2:self._fail("Landing did not settle")
        elif done:self._fail("Unexpected contact or loss of posture")
        elif stage=="CAPTURE":
            if self.live_driving:
                ready=self.support and abs(speed)<.07 and abs(self.info["rate"])<.25 and abs(self.info["pitch"]-self.plant.target)<.10
                self.quiet=self.quiet+1 if ready else 0
            if age>=8. or (self.live_driving and self.quiet>=20):
                self.finish_command()
                self._switch("BALANCE",self.default["balance"])
        elif stage=="TURN_PREP":
            if speed>.14 and self.support:
                self._switch("TURN_LEFT" if self.current.target_heading_change>0 else "TURN_RIGHT",self.default["turn"])
            elif age>7.:self._fail("Steering entry speed was not reached")
        elif turning:
            if abs(wrap(self.heading-self.yaw))<=np.radians(8):
                self.motion_status["turn_reached"]=True
                self.target=0.
                self.quiet=0
                self._switch("BRAKING",self.default["balance"])
            elif age>14.:self._fail("Target heading was not reached")
        elif stage=="BRAKING":
            self.quiet=self.quiet+1 if self.support and abs(speed)<.05 else 0
            if self.quiet>=75:
                k=self.current.requested_skill if self.current else None
                if k=="landing":
                    landing=self.get_env(self.get_actor(self.default["landing"]))
                    landing.stable=landing.recontacts=0
                    landing.contact_at=None
                    landing.was_touch=False
                    landing.peak=landing.impulse=landing.preimpact=landing.rebound=0.
                    self._switch("ACTIVE_LANDING",self.default["landing"])
                elif k=="turn" and abs(wrap(self.heading-self.yaw))>np.radians(10):
                    self._status(self.current,"FAILED","Terminal heading error exceeds 10°")
                    self.current=None
                    self._switch("BALANCE",self.default["balance"])
                else:
                    self.finish_command()
                    self._switch("BALANCE",self.default["balance"])
            elif age>14.:self._fail("Brake dwell timeout")
        elif stage in ("FORWARD_TRAVEL","REVERSE_TRAVEL","CONTINUOUS_VELOCITY"):
            wanted=self.target
            good=abs(speed-wanted)<.075 and self.support
            self.quiet=self.quiet+1 if good else 0
            if self.current and self.quiet>=50:self.finish_command()
        elif stage=="TERRAIN_TRAVERSAL" and self.case and self.info["x"]>=self.case.finish+.30:
            self.finish_command()
            self.target=0.
            self.quiet=0
            self._switch("BRAKING",self.default["balance"])

    def export(self,folder):
        p=Path(folder)
        p.mkdir(exist_ok=True,parents=True)
        pd.DataFrame(self.rows).to_csv(p/"trace.csv.gz",index=False)
        np.savez_compressed(p/"poses.npz",qpos=self.poses,qvel=self.velocities)
        pd.DataFrame(self.substeps,columns=["time","rear_left","rear_right","gap_left","gap_right","approach_left","approach_right","ttc_left","ttc_right"]).to_csv(p/"contacts.csv.gz",index=False)
        write_json(p/"commands.json",[asdict(c) for c in self.commands])
        write_json(p/"transitions.json",self.events)
        write_json(p/"meta.json",dict(session=self.session_id,model=self.path.relative_to(ROOT).as_posix(),domain=self.domain,
                    terrain=self.terrain,seed=self.seed,mode=self.mode,end=self.state,failure=self.failure,
                    checkpoints={n:digest(a.path) for n,a in self.adapters.items()}))
        return p
