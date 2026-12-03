"""Phase-specific pure PPO curricula, training and independent validation."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from ..phase12_5ar.common import write_json, digest, backend, DOMAINS
from ..phase12_5ar.training import atomic_model
from ..phase_ad.environment import Motion, terrain_pool
from ..phase_ad.experiments import weights
from ..phase_ad.training import predict, rollout
from .baseline import MODELS, read

KINDS = {"T-Ramp":["T1"], "T-Wave":["T2"], "T-Bump":["T3"], "T-Mixed":["T1","T2","T3"], "T-Mixed-DR":["T1","T2","T3"]}
KINDS["T-Contact"]=["T1","T2","T3"]
PARENTS = {"T-Contact":"T-Mixed","SL-Extended":"SL-Impulse","A-Extended":"A2","A2":"A1","T-Mixed":"T-Ramp","T-Mixed-DR":"T-Mixed","SL-Impulse":"SL-Decel"}
def checkpoint(name,seed,domain):
    return MODELS/name/domain/str(seed)/"validation_best.zip"


class Refinement(Motion):
    def __init__(self,name,domain,seed,layout="planar"):
        layout="3d" if name.startswith("SP-") else layout
        super().__init__("MT-DR" if name=="T-Mixed-DR" else "SL-True" if name.startswith("SL") or name=="SP-Landing" else "A-Main-Error",domain,seed,layout)
        self.variant=name
        self.sampler=np.random.default_rng(seed)
        self.exposure=Counter()
        self.pool=[c for c in terrain_pool() if c.kind in KINDS.get("T-Mixed" if name=="SP-Terrain" else name,[])]
        self.task="hold"

    def reset(self,*,seed=None,options=None):
        options=dict(options or {})
        if seed is not None:self.sampler=np.random.default_rng(seed)
        rng=self.sampler
        if self.landing:
            self.task="landing"
            options.setdefault("speed",float(rng.choice([-.4,-.2,0.,0.,.2,.4])))
        elif self.pool:
            self.task="traverse"
            options.setdefault("terrain",self.pool[int(rng.integers(len(self.pool)))])
            options.setdefault("goal",.2)
            options.setdefault("speed",float(rng.choice([0.,.2])))
            options.setdefault("second",options["goal"])
            options.setdefault("ticks",1600)
        else:
            p=[.2,.2,.2,.4] if self.variant in ("A2","A-Extended") else [.25]*4
            self.task=rng.choice(["hold","change","reverse","brake"],p=p)
            speed=float(rng.choice([-.6,-.4,-.2,.2,.4,.6]))
            goal=float(rng.uniform(-.6,.6)) if rng.random()<.35 else float(rng.choice([-.6,-.4,-.2,-.1,-.05,.05,.1,.2,.4,.6]))
            target={"hold":speed,"reverse":-speed,"brake":0.,"change":goal}[self.task]
            options.setdefault("speed",speed if self.task!="change" or rng.random()<.5 else 0.)
            options.setdefault("goal",speed if self.task in ("reverse","brake") else target)
            options.setdefault("second",target)
        return super().reset(seed=seed,options=options)

    def step(self,u):
        robot=self.p.robot
        if self.landing:
            clearance=min(robot.clearances()[0][2:])
            normal_speed=max(0.,-min(robot.velocity("wheel_rl")[5],robot.velocity("wheel_rr")[5]))
            before=self.impulse
        x0=robot.data.xpos[robot.base,0]
        obs,reward,end,cut,info=super().step(u)
        self.exposure[self.task]+=1
        if self.landing:
            reward-=5*np.exp(-max(0.,clearance)/.06)*normal_speed**2*(before==0)
            if self.variant in ("SL-Impulse","SL-Extended"):reward-=.45*(self.impulse-before)
        elif self.pool:
            if self.variant=="T-Contact":reward-=4*float(not info["strict"])
            reward+=20*np.clip(info["x"]-x0,-.02,.02)
            if info["strict"] and info["x"]>=self.case.finish+.25:
                reward+=30
                end=True
        else:
            e=info["speed"]-info["goal"]
            w=1+2*np.exp(-(info["goal"]/.08)**2) if self.variant in ("A2","A-Extended") else 1.
            reward-=w*min(4.,(e/.20)**2)
        if self.layout=="3d":
            _,_,_,roll,_,_=self.p._orientation()
            reward-=2*roll**2+.4*robot.data.xpos[robot.base,1]**2
        return obs,float(reward),bool(end),cut,info


def train(name,budget,seed=1271,domain="true",nenv=2,parent=None,resume=False):
    torch.set_num_threads(1)
    dest=checkpoint(name,seed,domain).parent
    dest.mkdir(parents=True,exist_ok=True)
    source=Path(parent) if parent else checkpoint(PARENTS[name],seed,domain) if name in PARENTS else weights("SL-True" if name.startswith("SL") or name=="SP-Landing" else "A-Main-Error")
    state=read(dest/"progress.json") if (dest/"progress.json").exists() else None
    if state and parent is not None and digest(source)!=state["origin_sha256"]:
        raise ValueError("Explicit parent differs from the registered run")
    if state and state["step"]>=budget:return
    if state and not resume:raise ValueError("Existing training requires --resume")
    with backend(DOMAINS[domain]):
        vec=DummyVecEnv([lambda i=i:Refinement(name,domain,seed+i) for i in range(nenv)])
        val=Refinement(name,domain,seed+99)
        model=PPO.load(dest/state["latest"] if state else source,env=vec,device="cpu",seed=seed,learning_rate=5e-5)
        if not state:
            model.num_timesteps=0
            atomic_model(model,dest/"initial.zip")
        batch=model.n_steps*nenv
        if budget%batch:raise ValueError(f"Budget must be divisible by {batch}")
        history=state["validation"] if state else []
        previous=Counter(state["exposure"] if state else {})
        while model.num_timesteps<budget:
            step=model.num_timesteps
            model.set_logger(configure(str(dest/f"log_{step}"),["csv"]))
            model.learn(min(131072 if step>=16384 else 4096,budget-step),reset_num_timesteps=False)
            end=model.num_timesteps
            scores=[]
            for i,v in enumerate((-.2,0.,.2)):
                df,_=rollout(val,predict(model),dict(speed=v,goal=0. if val.landing else .2 if val.pool else -v,second=0. if val.landing else .2 if val.pool else -v,ticks=1350 if val.pool else 360),seed=17101+i)
                if val.landing:score=float(val.stable>=100)-min(1.,val.impulse/40)-float(val.contact_at is None)
                elif val.pool:score=float(df.strict.mean())+float(df.x.max())/val.case.finish
                else:score=float(df.strict.sum())/360-float(np.sqrt(((df.speed.tail(100)+v)**2).mean()))
                scores.append(score)
            score=float(np.mean(scores))
            latest=f"{end}.zip"
            atomic_model(model,dest/latest)
            if not history or score>max(x["score"] for x in history):atomic_model(model,dest/"validation_best.zip")
            history.append(dict(step=end,score=score))
            counts=sum((e.exposure for e in vec.envs),previous.copy())
            record=dict(name=name,seed=seed,domain=domain,step=end,latest=latest,origin=str(source),origin_sha256=state["origin_sha256"] if state else digest(source),validation=history,exposure=dict(counts))
            write_json(dest/"progress.json",record)
        atomic_model(model,dest/"final.zip")
        write_json(dest/"run.json",record|dict(checkpoint=str(checkpoint(name,seed,domain)),sha256=digest(checkpoint(name,seed,domain))))
        vec.close()
        val.close()
