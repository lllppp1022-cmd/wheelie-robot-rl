"""Two-output PPO interface over the frozen four independent wheel channels."""
from collections import deque
from dataclasses import replace
import gymnasium as gym
import mujoco as mj
import numpy as np
from ..phase_ad.environment import Motion, terrain_start
from ..phase12_5a_terrain.evaluation import TerrainBalance
from ..phase12_5a_terrain.geometry import actual_height
from ..phase12_5ar.common import mode_for
from ..phase12_4.plant import Start
from ..phase12_3.environment import EQ
from .terrain import model,development,Surface

DT=.02
LEFT=np.array([0,2])
RIGHT=np.array([1,3])
def sides(u):
    long,diff=np.clip(u,-1.,1.)
    l,r=long-diff,long+diff
    scale=max(1.,abs(l),abs(r))
    return np.array([l,r,l,r])/scale

def drive(robot,u):
    robot.command=tuple(np.clip(u,-1.,1.))
    robot.reference=robot.actuator.step(sides(robot.command),robot.speeds,DT)
    robot.data.ctrl[:]=robot.pd.step(robot.reference,robot.speeds,DT)
    mj.mj_forward(robot.model,robot.data)

def contact_prediction(gap,approach):
    valid=(gap>0)&(approach>.035)
    return valid,np.where(valid,np.clip(gap/np.maximum(approach,.035),0.,.8),0.)

def landing_features(robot):
    gaps=robot.clearances()[0][2:].copy()
    approach=[]
    for wheel,i in zip(("wheel_rl","wheel_rr"),robot.tires[2:]):
        x,y=robot.data.geom_xpos[i,:2]
        n=np.array([0.,0.,1.])
        if hasattr(robot,"terrain"):
            h=lambda a,b:actual_height(robot.model,robot.data,a,b)
            n[:2]=-np.array([h(x+.01,y)-h(x-.01,y),h(x,y+.01)-h(x,y-.01)])/.02
            n/=np.linalg.norm(n)
        approach.append(max(0.,-float(robot.velocity(wheel)[3:]@n)))
    approach=np.asarray(approach)
    valid,ttc=contact_prediction(gaps,approach)
    return gaps,approach,valid,ttc

class Spatial(Motion):
    def __init__(self,name,domain="true",seed=1281):
        self.variant=name
        self.planar=name=="Velocity"
        self.dual=name in ("Diff","DR","Turn","Turn-Symmetric","Path","SL-P4","SL-P5")
        self.landing_variant=name.startswith("SL")
        super().__init__("SL-True" if self.landing_variant else "A-Main-Error",domain,seed,"planar" if self.planar else "3d")
        self.turn=name in ("Turn","Turn-Symmetric","Path")
        self.extra=12 if self.dual else 0
        self.land_extra=(4 if name=="SL-P1" else 12) if self.landing_variant and name!="SL-Frozen" else 0
        self.action_space=gym.spaces.Box(-1.,1.,(2 if self.dual else 1,),dtype=np.float32)
        self.observation_space=gym.spaces.Box(-20.,20.,(35+self.extra+self.land_extra,),dtype=np.float32)
        self.cases=development()
        self.commands=deque([(0.,0.)]*4,maxlen=4)
        self.heading=0.
        self.yaw_target=0.

    def yaw(self):
        a=self.p.robot.data.xmat[self.p.robot.base].reshape(3,3)
        return float(np.arctan2(a[1,0],a[0,0]))

    def begin(self):
        super().begin()
        self.commands.clear()
        command=sides(self.p.robot.command)
        for _ in range(4):self.commands.append(tuple(command[:2]))
        self.signed=0.
        self.lateral=0.
        self.last_obs=np.zeros(2)
        self.strict_count=0
        self.first_contact=np.full(2,np.nan)

    def mirrored(self):
        return self.variant=="Turn-Symmetric" and (self.heading>0 or self.heading==0 and self.yaw_target>0)

    def observe(self):
        x=super().observe()
        r=self.p.robot
        if self.dual:
            _,_,_,roll,roll_rate,yaw_rate=self.p._orientation()
            e=self.heading-self.yaw()
            x=np.r_[x,roll/.3,roll_rate,yaw_rate,np.sin(e),np.cos(e),self.lateral/.5,
                    self.yaw_target,self.yaw_target-yaw_rate,r.command[0],r.command[1],*self.commands[-1]]
        if self.mirrored():
            x[[2,3,4,5]]=x[[3,2,5,4]]
            x[[35,36,37,38,40,41,42,44]]*=-1
            x[[45,46]]=x[[46,45]]
        if self.land_extra:
            gap,v,valid,ttc=landing_features(r)
            x=np.r_[x,gap/.2,v/1.5]
            if self.land_extra>4:
                delayed=np.asarray(getattr(r.actuator,"delayed",sides(r.command)))
                x=np.r_[x,valid,ttc/.8,delayed[:2],r.reference[:2]/24]
        return np.clip(x,-20,20).astype(np.float32)

    def reset(self,*,seed=None,options=None):
        gym.Env.reset(self,seed=self.first if seed is None and self.first is not None else seed)
        self.first=None
        rng=self.np_random
        o=dict(options or {})
        self.landing=self.landing_variant
        self.goal=self.g2=float(o.get("goal",0. if self.landing else rng.choice([-.6,-.4,-.2,0,.2,.4,.6]) if self.planar else .2))
        v=float(o.get("speed",rng.choice([-.6,-.4,-.2,0.,0.,.2,.4,.6]) if self.landing or self.planar else rng.choice([0.,.2])))
        self.heading=float(o.get("heading",rng.choice([-.65,-.35,.35,.65]) if self.turn else 0.))
        self.yaw_target=float(o.get("yaw_rate",np.sign(self.heading)*.2 if self.turn else 0.))
        self.horizon=int(o.get("ticks",360 if self.landing else 950))
        self.change=int(o.get("change",300 if self.planar else 1000000))
        self.g2=float(o.get("second",rng.choice([-.6,-.4,-.2,0.,.2,.4,.6]) if self.planar else self.goal))
        self.case=o.get("case")
        if "case" not in o and self.variant in ("Single","Diff","DR") and rng.random()<.78:
            pool=self.cases if self.variant!="Single" else [c for c in self.cases if not c.kind.startswith("T-A")]
            self.case=pool[int(rng.integers(len(pool)))]
        if self.case is not None:
            self.base=TerrainBalance(self.case,model(self.case),mode_for(self.domain),"3d")
        elif hasattr(self.base,"terrain"):
            self.base=Motion("A-Main-Error",self.domain,layout=self.layout).base
        self.base.randomized=self.variant=="DR" and self.case is None and not o.get("nominal")
        start=Start(float(np.degrees(EQ)+rng.uniform(-.65,.65)),float(rng.uniform(-.035,.035)),v,roll_deg=float(o.get("initial_roll",0.)))
        s=int(rng.integers(2**30))
        if self.case is None:
            from ..phase12_5ar.reference import rolling_start
            self.p,self.history,self.est=rolling_start(self.base,start,s)
        else:
            self.p,self.history,self.est=terrain_start(self.base,start,s)
        if self.variant=="DR" and self.case and not o.get("nominal"):
            r=self.p.robot
            r.model.body_mass[1:]*=rng.uniform(.94,1.06)
            r.model.geom_friction[list(r.surfaces),0]*=rng.uniform(.84,1.03)
            mj.mj_setConst(r.model,r.data)
            self.p.case=replace(self.p.case,forces=((2.5,.14,float(rng.uniform(-10,10)),float(rng.uniform(-5,5))),))
        self.begin()
        return self.observe(),{}

    def step(self,u):
        r=self.p.robot
        if self.variant=="Path":
            x,y=r.data.xpos[r.base,:2]
            # Ideal causal position is used for the S-path task.
            reference=.24*np.sin(1.4*x)
            self.path_error=float(y-reference)
            self.heading=float(np.arctan(.336*np.cos(1.4*x))-np.clip(self.path_error,-.5,.5))
        x0=r.data.xpos[r.base,0]
        u=np.asarray(u).reshape(-1)
        control=r.control
        if self.landing:
            gap,v,valid,ttc=landing_features(r)
            prior=self.impulse
        if u.size==2:
            r.control=lambda linear:drive(r,[linear,-u[1] if self.mirrored() else u[1]])
        try:
            obs,reward,end,cut,info=super().step(u[:1])
        finally:
            r.control=control
        self.commands.append(tuple(sides(r.command)[:2]))
        yaw=self.yaw()
        _,_,_,roll,roll_rate,yaw_rate=self.p._orientation()
        direction=np.array([-np.sin(yaw),np.cos(yaw)])
        self.lateral=float(r.velocity("chassis")[3:5]@direction)
        self.strict_count+=int(info["strict"])
        err=np.arctan2(np.sin(self.heading-yaw),np.cos(self.heading-yaw))
        if self.landing:
            for i,load in enumerate(self.last_load[2:]):
                if load>=2 and np.isnan(self.first_contact[i]):self.first_contact[i]=r.data.time
            if self.variant in ("SL-P3","SL-P4","SL-P5"):
                weight=np.where(valid,np.exp(-abs(ttc-.12)/.10),0.)
                reward-=6*float(np.mean(weight*v*v))+.45*(self.impulse-prior)
            if self.variant=="SL-P5":
                target_approach=np.clip(.17+1.45*gap,.17,.52)
                reward-=9*float(np.mean(np.exp(-np.maximum(gap,0)/.08)*np.maximum(0.,v-target_approach)**2))
                if prior==0. and self.contact_at is not None:
                    reward-=14*self.preimpact**2+8*float(self.contact_at<.5)
                if cut and self.contact_at is None:reward-=24
        elif not self.planar:
            reward-=roll**2*4+roll_rate**2*.12+self.lateral**2*.35+err**2*(2.5 if self.turn else .8)
            if self.turn:reward-=.65*(yaw_rate-np.clip(2*err,-abs(self.yaw_target),abs(self.yaw_target)))**2
            if self.variant=="Path":reward-=2*self.path_error**2
            if self.case is not None:
                reward+=18*np.clip(info["x"]-x0,-.02,.02)-float(not info["strict"])
        else:
            reward-=min(4.,((info["speed"]-info["goal"])/.20)**2)*(1+np.exp(-(info["goal"]/.08)**2))
        info.update(heading_error=err,yaw=yaw,yaw_rate=yaw_rate,roll=roll,lateral=self.lateral,diff=float(r.command[1]),
                    y=float(r.data.xpos[r.base,1]),path_error=getattr(self,"path_error",0.),contact_left=self.first_contact[0],contact_right=self.first_contact[1])
        return self.observe(),reward,end,cut,info
