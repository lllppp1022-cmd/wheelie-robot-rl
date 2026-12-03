"""Train SB3 PPO on independent artificial and real joint-state reset distributions."""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from ..experiments import write_json
from ..model import ROOT, load_config
from ..phase12_3.evaluation import policy_path
from ..phase12_3.environment import EQ
from ..phase12_4.plant import Start
from ..phase12_4.training import append
from .capture import CaptureEnv, evaluate
from .common import SEEDS, digest, protocol
from .dataset import eval_cases


def artificial_cases(n=10,validation=True):
    s=protocol()["artificial_seed"]+(0 if validation else 101)
    r=np.random.default_rng(s)
    return [Start(float(np.degrees(EQ)+r.uniform(-2.8,2.8)),float(r.uniform(-.19,.19)),
                  float(r.uniform(-.07,.07))) for _ in range(n)]


def compact_metrics(rows):
    numeric=lambda name:float(np.mean([r[name] for r in rows])) if rows else 0.
    success=[r for r in rows if r["success_10"]]
    return {"success":numeric("success_10"),"strict":numeric("strict_10"),
            "low_speed":numeric("low_speed_10"),"seconds":numeric("seconds"),
            "tail_speed":float(np.mean([x["tail_velocity_rms"] for x in success])) if success else numeric("tail_velocity_rms")}


class Study(BaseCallback):
    def __init__(self,folder,bank,mode,group,seed,steps,start,quick,restored_stage=0):
        super().__init__()
        self.folder,self.bank,self.mode,self.group,self.seed=folder,bank,mode,group,seed
        self.steps,self.start,self.quick=steps,start,quick
        self.interval=max(2048,steps//2) if quick else protocol()["validation_interval"]
        self.next=start+self.interval
        self.baseline=group=="C0-Control"
        self.stage=restored_stage
        self.path=[]
        self.best=None
        self.wall=perf_counter()
        self.dynamic=eval_cases(bank,mode,"validation",4 if quick else 10)
        self.artificial=artificial_cases(4 if quick else 8)
        self.milestones={"early":start+steps//8,"middle":start+steps//2}
        self.episodes=[]
        self.stages=[{"steps":start,"stage":self.stage}]

    def save(self,tag):
        path=self.folder/f"{tag}.zip"
        self.model.save(path)
        self.path.append({"tag":tag,"steps":int(self.num_timesteps),"sha256":digest(path)})

    def assess(self,source):
        dynamic,_,_=evaluate(self.model,self.mode,self.dynamic,10.)
        static,_,_=evaluate(self.model,self.mode,self.artificial,10.)
        d,s=compact_metrics(dynamic),compact_metrics(static)
        good=(s["success"]>=.95,d["success"],s["success"],d["low_speed"],d["seconds"],-d["tail_speed"])
        if self.best is None or good>self.best:
            self.best=good
            self.save("best")
            write_json(self.folder/"best_validation.json",{"steps":int(self.num_timesteps),"dynamic":d,"artificial":s})
        old=self.stage
        if (not self.baseline and not self.quick and self.stage<3 and
                self.num_timesteps>=(self.stage+1)*protocol()["capture"]["curriculum_interval"]
                and s["success"]>=.70 and d["success"]>=.20):
            self.stage+=1
            self.training_env.env_method("set_stage",self.stage)
            self.stages.append({"steps":int(self.num_timesteps),"stage":self.stage})
        row=dict(steps=int(self.num_timesteps),source=source,stage=old,next_stage=self.stage,
                 **{f"dyn_{k}":v for k,v in d.items()},**{f"art_{k}":v for k,v in s.items()})
        append(self.folder/"validation.csv",row)
        print(f"{self.mode}/{self.group}/{self.seed} {self.num_timesteps}: 10 s {d['success']:.0%} dynamic, "
              f"{s['success']:.0%} artificial; low-speed {d['low_speed']:.0%}; C{old}->C{self.stage}",flush=True)

    def _on_training_start(self):
        if not self.start:
            self.save("initial")
        self.training_env.env_method("set_stage",self.stage)
        self.assess("initial")

    def _on_step(self):
        infos=self.locals["infos"]
        actual=np.asarray([i["action_executed"] for i in infos])
        if not np.array_equal(self.locals["clipped_actions"],actual):
            raise RuntimeError("PPO executed and sampled clipping paths diverged")
        for info in infos:
            if "episode" in info:
                self.episodes.append({"steps":int(self.num_timesteps),"reward":info["episode"]["r"],
                    "length":info["episode"]["l"],"stratum":info["start_type"],"stage":self.stage,
                    "reason":info["reason"],"strict_all":info["strict_all"]})
        if self.num_timesteps>=self.next:
            self.assess("interval")
            self.next+=self.interval
        for tag,step in tuple(self.milestones.items()):
            if self.num_timesteps>=step:
                self.save(tag)
                del self.milestones[tag]
        return True

    def _on_rollout_end(self):
        if self.episodes:
            f=self.folder/"episodes.csv"
            pd.DataFrame(self.episodes).to_csv(f,index=False,mode="a",header=not f.exists())
            self.episodes.clear()

    def _on_training_end(self):
        self.assess("end")
        self.save("last")
        wall=perf_counter()-self.wall
        settings=load_config(self.folder/"configuration.json")
        write_json(self.folder/"run.json",dict(**settings,interaction_steps=int(self.num_timesteps)-self.start,
               total_resume_steps=int(self.num_timesteps),actual_wall_seconds=wall,
               nominal_control_steps_per_second=(int(self.num_timesteps)-self.start)/wall,
               snapshots=self.path,course=self.stages,final_stage=self.stage))


def train_capture(job):
    root,folder,bank,group,mode,seed,steps,n_envs,resume,quick=job
    torch.set_num_threads(1)
    p=protocol()
    c=p["capture"]
    opt=p["ppo"]
    n_envs=n_envs or opt["n_env"]
    n_steps=64 if quick else opt["rollout"]
    batch=n_envs*n_steps
    steps=max(batch,(steps//batch)*batch)
    style="H-Compact" if group=="C3" else "Current"
    reset_mode="artificial_balance" if group=="C0-Control" else "mixed_capture"
    source=policy_path(ROOT,"G2",seed) if group=="C2" else None
    rate=c["warm_lr"] if group=="C2" else c["learning_rate"]
    settings={"backend":mode,"group":group,"seed":seed,"obs_style":style,"course_reset":reset_mode,
              "requested_steps":steps,"n_envs":n_envs,"learning_rate":rate,"resume":str(resume) if resume else None,
              "frozen_initial_policy":str(source) if source else None,"original_g2_steps":262144 if source else 0}
    folder.mkdir(parents=True,exist_ok=True)
    write_json(folder/"configuration.json",settings)
    def make(i):
        return Monitor(CaptureEnv(mode,bank=bank,style=style,reset_mode=reset_mode,seed=seed*1009+i))
    env=DummyVecEnv([lambda i=i:make(i) for i in range(n_envs)])
    if resume or source:
        actor=PPO.load(resume or source,env=env,device="cpu",n_steps=n_steps,batch_size=min(batch,opt["batch"]),
                       custom_objects={"learning_rate":rate,"lr_schedule":lambda _:rate})
        actor.set_random_seed(seed)
        offset=int(actor.num_timesteps) if resume else 0
    else:
        actor=PPO("MlpPolicy",env,learning_rate=rate,
                  n_steps=n_steps,batch_size=min(batch,opt["batch"]),n_epochs=opt["epochs"],
                  gamma=opt["gamma"],gae_lambda=opt["gae_lambda"],clip_range=opt["clip"],max_grad_norm=opt["max_grad_norm"],
                  seed=seed,device="cpu",policy_kwargs={"net_arch":{"pi":opt["hidden"],"vf":opt["hidden"]},
                              "activation_fn":torch.nn.Tanh,"log_std_init":c["log_std"]})
        offset=0
    course=0
    if resume and Path(resume).with_name("run.json").exists():
        course=load_config(Path(resume).with_name("run.json"))["final_stage"]
    actor.set_logger(configure(str(folder),["csv"]))
    actor.learn(steps,callback=Study(folder,bank,mode,group,seed,steps,offset,quick,course),
                reset_num_timesteps=not resume,log_interval=1)
    env.close()
    return str(folder)
