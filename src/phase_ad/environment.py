"""Physical rollout environments for the accelerated development experiments."""
from collections import deque
import gymnasium as gym
from gymnasium import spaces
import mujoco as mj
import numpy as np
from ..phase12_3.environment import BalanceEnv,EQ
from ..phase12_4.plant import Start,g2_observation
from ..phase12_4_1.capture import encode
from ..phase12_4_4.plant import body_speed
from ..phase12_5ar.common import DT,mode_for
from ..phase12_5ar.reference import rolling_start
from ..phase12_5a_terrain.geometry import catalog,scene_path
from ..phase12_5a_terrain.evaluation import TerrainBalance
from .common import ROOT

from ..phase12_4.plant import reset_plant,frame
from ..phase12_4_4.plant import Velocity
def terrain_start(plant,start,seed):
    reset_plant(plant,start,seed)
    robot=plant.robot
    z=1 if plant.physics=="planar" else 2
    # Setup only. Resolve mesh contact offset before the episode clock starts.
    for _ in range(100):
        if frame(plant).lifted:break
        active=[c.dist for c in robot.data.contact if any(g in robot.tires[:2] for g in c.geom)]
        robot.data.qpos[z]-=max(.00005,min(.001,min(active)+.00005)) if active else .00025
        mj.mj_forward(robot.model,robot.data)
    if not frame(plant).lifted:raise ValueError(f"Unsupported terrain start {plant.terrain.key}")
    est=Velocity()
    est.update(plant)
    return plant,deque([g2_observation(plant)],maxlen=6),est

GOALS=np.array([-.6,-.4,-.2,0.,.2,.4,.6])
def terrain_path(case,layout):
    if case.kind=="compound":
        from .extension import compound_path
        return compound_path(layout)
    if case.kind=="T5" and layout=="planar":
        base=ROOT/"results/phase12_5ar/terrain_diagnostics/scenes/extruded/planar"
        path=scene_path(case,layout,base)
        if not path.exists():raise ValueError("No registered extrusion for this layout")
        return path
    return scene_path(case,layout)
def terrain_pool():
    return [c for c in catalog() if c.kind!="T5" and c.difficulty=="basic" or
            c.kind=="T5" and scene_path(c,"planar",ROOT/"results/phase12_5ar/terrain_diagnostics/scenes/extruded/planar").exists()]
class RandomTerrain(TerrainBalance):
    def _match_geometry(self):
        super()._match_geometry()
        if not self.randomized:
            return
        robot=self.robot
        p=self._effective_mechanics
        factor=p["chassis_mass"]/robot.p["chassis_mass"]
        robot.model.body_mass[1:]*=factor
        robot.model.body_inertia[1:]*=factor
        for g in robot.surfaces:
            robot.model.geom_friction[g,0]*=p["friction"][0]/robot.p["friction"][0]
        ballast=next((i for i in range(robot.model.nbody) if robot.model.body(i).name=="ballast"),None)
        if ballast is not None:
            robot.model.body_pos[ballast]+=np.array(p["ballast"])-np.array(robot.p["ballast"])
        mj.mj_setConst(robot.model,robot.data)


class Motion(gym.Env):
    def __init__(self,name,domain="true",seed=42,layout="planar"):
        self.name,self.domain,self.first,self.layout=name,domain,seed,layout
        self.landing=name.startswith("SL")
        self.dr=name.startswith("DR") or name in ("MT","MT-DR","SL-DR")
        self.size=33 if "Compact" in name else 34 if "Base" in name or name in ("VE1","VE3") else 35
        self.action_space=spaces.Box(-1.,1.,(1,),dtype=np.float32)
        self.observation_space=spaces.Box(-20.,20.,(self.size,),dtype=np.float32)
        self.base=BalanceEnv(mode_for(domain),layout,1,log_details=True)
        self.pool=terrain_pool() if name in ("MT","MT-DR") else []
        self.total=0
    def observe(self):
        h=encode(self.history,"H-Compact")
        v=self.est.values[1]
        extras=[(self.goal-v)/.6] if self.size==33 else [v/.6,self.goal/.6]
        if self.size==35: extras.append((self.goal-v)/.6 if not self.landing else 1.)
        return np.concatenate((h,extras)).astype(np.float32)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=self.first if seed is None and self.first is not None else seed)
        self.first=None
        opts=options or {}
        rng=self.np_random
        g=float(rng.choice(GOALS))
        kind=rng.choice(["hold","change","reverse","brake"],p=[.3,.3,.25,.15])
        self.v0=float(opts.get("speed",g if kind=="hold" else rng.choice(GOALS)))
        self.goal=float(opts.get("goal",0. if self.landing or kind=="brake" or self.name=="DR-Zero" else .2 if self.name=="DR-Fixed" else g))
        if self.name in ("VE1","VE2") and "speed" not in opts:self.v0=float(np.clip(self.goal+rng.normal(0,.025),-.65,.65))
        self.g2=float(opts.get("second",self.goal if kind in ("hold","brake") else -self.goal if kind=="reverse" else rng.choice(GOALS)))
        if self.name in ("DR-Zero","DR-Fixed") or self.landing:self.g2=self.goal
        self.change=int(opts.get("change",rng.integers(175,331)))
        self.horizon=int(opts.get("ticks",360 if self.landing else 700))
        if self.landing and "speed" not in opts:self.v0=float(rng.choice([0.,0.,0.,-.2,.2] if self.total<131072 else GOALS))
        case=opts.get("terrain")
        if case is None and self.pool:case=self.pool[int(rng.integers(len(self.pool)))]
        self.case=case
        if case:
            self.base=(RandomTerrain if self.name=="MT-DR" else TerrainBalance)(case,terrain_path(case,self.layout),mode_for(self.domain),self.layout)
        self.base.randomized=self.dr and (not case or self.name=="MT-DR") and rng.random()>.40
        start=Start(float(opts.get("pitch",np.degrees(EQ)+rng.uniform(-.55,.55))),float(opts.get("rate",rng.uniform(-.045,.045))),self.v0)
        self.p,self.history,self.est= (terrain_start if case else rolling_start)(self.base,start,int(rng.integers(2**30)))
        if self.name=="MT-DR" or self.name=="SL-DR":
            from dataclasses import replace
            self.p.case=replace(self.p.case,forces=((float(rng.uniform(1.,3.)),.14,float(rng.choice((-10.,10.))),0.),))
        self.begin()
        return self.observe(),{}
    def begin(self):
        self.tick=self.stable=self.recontacts=0
        self.peak=self.impulse=self.rebound=self.preimpact=0.
        self.contact_at=None
        self.was_touch=False
        self.previous=float(self.p.robot.command[0])
        self.start_x=float(self.p.robot.data.xpos[self.p.robot.base,0])
        self.ft=0.
    def step(self,action):
        r=self.p.robot
        u=float(np.clip(np.asarray(action).item(),-1,1))
        goal=self.goal
        gap0=min(r.clearances()[0][2:]) if self.landing else 0.
        r.data.xfrc_applied[r.base,:2]=self.p._external_force(r.data.time)
        r.control(u)
        impact_penalty=0.
        if self.landing:
            for _ in range(r.substeps):
                if self.contact_at is None:
                    rear_vz=min(r.velocity("wheel_rl")[5],r.velocity("wheel_rr")[5])
                mj.mj_step(r.model,r.data)
                forces,_,_,loaded,hit=r.contacts()
                rear=float(sum(forces[2:]))
                gap=min(r.clearances()[0][2:])
                if rear>=2 and self.contact_at is None:
                    self.contact_at=float(r.data.time)
                    self.preimpact=max(0.,-float(rear_vz))
                if self.contact_at is not None:
                    if r.data.time-self.contact_at<=.12:
                        self.peak=max(self.peak,rear)
                        self.impulse+=rear*r.model.opt.timestep
                        impact_penalty+=max(0.,rear-100.)*r.model.opt.timestep
                    self.rebound=max(self.rebound,gap)
                    self.recontacts+=int(rear>=2 and not self.was_touch and r.data.time>self.contact_at)
                self.was_touch=rear>=2
                gap0=gap
        else:
            mj.mj_step(r.model,r.data,nstep=r.substeps)
        mj.mj_forward(r.model,r.data)
        self.est.update(self.p)
        self.history.append(g2_observation(self.p))
        pitch,rate,_,roll,_,_=self.p._orientation()
        force,loaded,hit,gap=self.p._contacts()
        self.last_load=force
        v=body_speed(self.p)
        self.tick+=1
        self.total+=1
        strict=bool(all(loaded[:2]) and not any(loaded[2:]) and gap>.005 and not hit)
        if self.landing:
            four=bool(all(loaded) and abs(v)<.10 and abs(rate)<.18 and abs(pitch)<.06)
            self.stable=self.stable+1 if four else 0
            cost=0. if self.name=="SL-NoImpact" else .18*impact_penalty
            rebound_cost=0. if self.name in ("SL-NoImpact","SL-Impact") else 25*max(0.,gap) if self.contact_at else 0.
            reward=1.2*(1-min(2,abs(pitch)/EQ))-.12*rate**2-.6*abs(v)-cost-rebound_cost+2*four-.012*u*u
            bad=hit or abs(pitch)>1.1 or abs(roll)>.45
        else:
            reward=1.5*strict-3.*min(5.,((v-goal)/.35)**2)-.18*((pitch-EQ)/.12)**2-.025*rate**2-.009*u*u-.025*(u-self.previous)**2
            bad=hit or abs(pitch-EQ)>.34 or abs(roll)>.44 or gap<.005
        self.previous=u
        if self.tick>=self.change:self.goal=self.g2
        info=dict(speed=v,goal=goal,pitch=float(pitch),rate=float(rate),strict=strict,front=float(sum(force[:2])),rear=float(sum(force[2:])),x=float(r.data.xpos[r.base,0]),stable=self.stable,collision=bool(hit),peak=self.peak,impulse=self.impulse,rebound=self.rebound,preimpact=self.preimpact)
        success=self.landing and self.stable>=100 and self.contact_at is not None
        return self.observe(),float(reward-30*bad+30*success),bool(bad or success),bool(self.tick>=self.horizon),info
