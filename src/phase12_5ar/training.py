"""Pure PPO with common critic, optimizer and independently measured checkpoints."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter

from filelock import FileLock
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from .common import DOMAINS, MODELS, OUT, Z_STAR, actor_path, backend, digest, protocol, write_json
from .control import VelocityEnv
from .evaluation import evaluate, fixed_trials, task_trials, save


@dataclass(frozen=True)
class Job:
    group:str
    domain:str
    initialization:str
    seed:int
    target:float|None
    budget:int
    environments:int
    observation:str="VO2"
    reward:str="VR1"
    course:str="mixed"
    log_std:float=-1.5
    mode:str="fixed"
    source_override:str|None=None

    @property
    def target_key(self):
        return "goal" if self.target is None else ("positive" if self.target>0 else "negative" if self.target<0 else "zero")

    @property
    def dest(self):
        return MODELS/self.mode/self.group/str(self.seed)/self.target_key

    @property
    def source(self):
        if self.source_override:
            return Path(self.source_override)
        if self.initialization=="C3":
            return actor_path("Z0",2026)
        return Z_STAR if self.initialization=="ZStar" else None


def initialize(job,venv):
    cfg=protocol()["training"]
    source=PPO.load(job.source,device="cpu") if job.source else None
    model=PPO("MlpPolicy",venv,device="cpu",seed=job.seed,n_steps=cfg["rollout"],batch_size=cfg["batch"],
       learning_rate=cfg["learning_rate"],n_epochs=cfg["epochs"], gamma=cfg["gamma"],gae_lambda=cfg["gae_lambda"],
       clip_range=cfg["clip"],target_kl=cfg["target_kl"],max_grad_norm=.5,
       policy_kwargs=dict(net_arch=dict(pi=[128,128],vf=[128,128]),activation_fn=torch.nn.Tanh,log_std_init=job.log_std))
    equality=None
    if source:
        old=source.policy.state_dict()
        new=model.policy.state_dict()
        for name,weight in new.items():
            if not name.startswith(("mlp_extractor.policy_net","action_net")):
                continue
            baseline=old[name]
            if weight.shape==baseline.shape:
                weight.copy_(baseline)
            elif weight.ndim==2 and baseline.shape[1]==32 and weight.shape[1]==34 and weight.shape[0]==baseline.shape[0]:
                weight.zero_()
                weight[:,:32].copy_(baseline)
            else:
                raise ValueError(f"Cannot copy Actor feature semantics: {name} {baseline.shape} → {weight.shape}")
        model.policy.load_state_dict(new)
        rng=np.random.default_rng(12570311)
        observation_dim=source.observation_space.shape[0]
        probe=rng.uniform(-1,1,(128,observation_dim)).astype(np.float32)
        extra=rng.uniform(-1,1,(128,venv.observation_space.shape[0]-observation_dim)).astype(np.float32)
        before=source.predict(probe,deterministic=True)[0]
        after=model.predict(np.concatenate((probe,extra),axis=1),deterministic=True)[0]
        equality=float(np.max(abs(before-after)))
        if equality>1e-6:
            raise ValueError(f"Actor initialization copied incorrectly: {equality}")
    return model,dict(source=str(job.source) if job.source else None,sha256=digest(job.source) if job.source else None,
                      max_deterministic_difference=equality,common_random_critic=True,fresh_adam=True,
                      log_std=job.log_std,obs=job.observation,parameters=sum(p.numel() for p in model.policy.parameters()))


def stats(df,goal_conditioned):
    clean=df.complete.mean()
    result=dict(support=float(clean),success=float(df.passed.mean()),
                rmse=float(df.last_rmse.fillna(2.).median()),strict=float(df.strict.mean()))
    if goal_conditioned:
        block=df[df.profile.eq("fixed")]
        signs=block.groupby("target").passed.mean()
        result["worst_goal"]=float(signs.min()) if len(signs) else 0.
        result["switch_success"]=float(df[~df.profile.eq("fixed")].passed.mean())
    return result


def validation(model,job,split):
    if job.target is None:
        scenarios=fixed_trials(split,(-.2,-.1,.1,.2),2,"balanced",20.)
        scenarios+=task_trials(split,"C",1)
    else:
        scenarios=fixed_trials(split,(job.target,),4,"balanced",22.)
    summary,windows,*remaining=evaluate(scenarios,job.domain,2026,actor=model,obs=job.observation,profile=job.reward)
    return summary,stats(summary,job.target is None)


def score(rate):
    return float(rate["support"]>=.9),rate.get("worst_goal",rate["success"]),rate["success"],-rate["rmse"]


def atomic_model(model,path):
    temp=path.with_suffix(".tmp.zip")
    model.save(temp)
    temp.replace(path)


class Tracker(BaseCallback):
    def __init__(self,job,previous):
        super().__init__()
        self.job=job
        self.previous=previous
        self.best=tuple(previous.get("best",[]))
        self.best_at=previous.get("best_at")
        self.generated=set()
        self.started=perf_counter()
        self.last_stage=None
        self.clip_total=previous.get("clip_total",0)
        self.action_total=previous.get("action_total",0)
        self.deadband_total=previous.get("deadband_total",0)
        self.effective_min=previous.get("effective_min",0.)
        self.effective_max=previous.get("effective_max",0.)

    def archive(self):
        step=self.model.num_timesteps
        if step in self.generated or step==self.previous.get("step",-1):
            return
        self.generated.add(step)
        df,rates=validation(self.model,self.job,"validation")
        destination=self.job.dest
        df.to_csv(destination/f"validation_{step}.csv",index=False)
        ranked=score(rates)
        if not self.best or ranked>self.best:
            self.best,self.best_at=ranked,step
            atomic_model(self.model,destination/"validation_best.zip")
        if step in (0,65536,131072,262144,524288,1048576,self.job.budget):
            atomic_model(self.model,destination/("initial.zip" if not step else f"{step}.zip"))
        envs=self.training_env.envs
        tally=dict(self.previous.get("tally",{}))
        reward=dict(self.previous.get("reward_totals",{}))
        for env in envs:
            for key,value in env.tally.items():tally[key]=tally.get(key,0)+value
            for key,value in env.reward_totals.items():reward[key]=reward.get(key,0.)+value
        atomic_model(self.model,destination/"resume.zip")
        ledger=dict(step=step,best=self.best,best_at=self.best_at,latest=rates,
                    tally=tally,reward_totals=reward,
                    control_ticks=self.previous.get("control_ticks",0)+sum(e.physics_steps for e in envs),
                    wall_s=self.previous.get("wall_s",0.)+perf_counter()-self.started,
                    clip_total=self.clip_total,action_total=self.action_total,deadband_total=self.deadband_total,
                    effective_min=self.effective_min,effective_max=self.effective_max)
        write_json(destination/"resume.json",ledger)
        print(self.job.mode,self.job.group,self.job.seed,self.job.target,step,rates,flush=True)

    def _on_rollout_start(self):
        step=self.model.num_timesteps
        if step==0 or step%32768==0:
            self.archive()
        phase=[0.,.14,.36,.64] if self.job.target is not None else [0.,.20,.37,.51,.63,.77,.90]
        stage=int(np.searchsorted(phase,step/self.job.budget,side="right")-1)
        if stage!=self.last_stage:
            self.training_env.env_method("stage_set",stage)
            self.last_stage=stage

    def _on_step(self):
        action=np.asarray(self.locals["actions"])
        self.action_total+=action.size
        self.clip_total+=int(np.count_nonzero(abs(action)>1))
        self.deadband_total+=int(np.count_nonzero(abs(action)<=.06))
        if self.job.domain=="true":
            for env in self.training_env.envs:
                values=env.plant.robot.actuator.effective
                self.effective_min=min(self.effective_min,float(values.min()))
                self.effective_max=max(self.effective_max,float(values.max()))
        return True

    def _on_training_end(self):
        self.archive()


def train(job,resume=True,skip=True):
    torch.set_num_threads(1)
    dest=job.dest
    dest.mkdir(parents=True,exist_ok=True)
    with FileLock(str(dest/"run.lock")),backend(DOMAINS[job.domain]):
        config=asdict(job)
        if (dest/"job.json").exists() and json.loads((dest/"job.json").read_text(encoding="utf8"))!=config:
            raise ValueError(f"Different protocol already registered in {dest}")
        if skip and (dest/"run.json").is_file():
            return str(dest/"run.json")
        write_json(dest/"job.json",config)
        state=dest/"resume.json"
        previous=json.loads(state.read_text(encoding="utf8")) if resume and state.exists() else {}
        initial=previous.get("step",0)
        if job.budget%(job.environments*protocol()["training"]["rollout"]):
            raise ValueError("Budget must be divisible by environments × rollout length")
        venv=DummyVecEnv([lambda i=i:VelocityEnv(job.domain,job.seed+127*i+initial,job.observation,job.reward,
                                              job.target,job.course) for i in range(job.environments)])
        try:
            if "step" in previous:
                model=PPO.load(dest/"resume.zip",device="cpu",env=venv)
                if model.num_timesteps!=initial:
                    raise ValueError("Resume metadata does not match the model archive")
            else:
                model,metadata=initialize(job,venv)
                write_json(dest/"initialization.json",metadata)
            model.set_logger(configure(str(dest/f"log_{initial}"),["csv"]))
            if initial<job.budget:
                model.learn(job.budget-initial,reset_num_timesteps=False,callback=Tracker(job,previous))
            atomic_model(model,dest/"final.zip")
            past=json.loads(state.read_text(encoding="utf8"))
            best=PPO.load(dest/"validation_best.zip",device="cpu")
            independent,dev=validation(best,job,"development")
            independent.to_csv(dest/"development.csv",index=False)
            write_json(dest/"run.json",dict(config|past,development=dev,physics_substeps=10*past["control_ticks"],
                weights_sha256=digest(dest/"validation_best.zip")))
        finally:
            venv.close()
        return str(dest/"run.json")
