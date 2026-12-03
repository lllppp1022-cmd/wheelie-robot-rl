"""Independent random initialization, gated curricula and SB3-only policy updates."""
import csv
from dataclasses import asdict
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
from ..model import load_config
from .environment import SwingEnv
from .plant import DT, GROUPS, Start, actions, balance, digest, frozen_actor, protocol


def append(path,row):
    with path.open("a",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(row))
        if f.tell()==0:
            writer.writeheader()
        writer.writerow(row)


def ground_cases(seed,number=8,speed=.040):
    rng=np.random.default_rng(seed)
    return [Start(speed=float(rng.uniform(-speed,speed))) for _ in range(number)]


def validation(actor,env,cases,seeds,actor_seed,verify):
    results=[]
    for j,(case,episode_seed) in enumerate(zip(cases,seeds)):
        obs,_=env.reset(seed=episode_seed,options={"start":case})
        while True:
            u=actions(actor,obs[None])[0]
            obs,_,end,timeout,info=env.step(u)
            if end or timeout:
                break
        row=env.episode_metrics()
        row["capture_10"]=False
        row["capture_seconds"]=0.
        if verify and row["eligible"]:
            result=balance(env.plant,10.,frozen_actor(actor_seed),measured=env.measurement)
            row.update(capture_10=result["reason"]=="time_limit",capture_seconds=result["seconds"])
        results.append(row)
    attempts=len(results)
    values={c:sum(int(r[c]) for r in results)/attempts for c in ("rear_unload","two_wheel","eligible","capture_10")}
    return {**values,"mean_seconds":float(np.mean([x["swingup_seconds"] for x in results])),
            "max_pitch_deg":float(np.mean([x["max_swing_pitch_deg"] for x in results])),
            "mean_capture_seconds":float(np.mean([x["capture_seconds"] for x in results]))}


class Study(BaseCallback):
    def __init__(self,out,budget,base,settings,quick=False):
        super().__init__()
        self.out,self.budget,self.base,self.settings=out,budget,base,settings
        self.p=protocol()
        self.started=perf_counter()
        self.interval=max(budget//2,2048) if quick else self.p["ppo"]["validation_interval"]
        self.next=base+self.interval
        self.curriculum=0 if settings["curriculum"] else 3
        self.streak=0
        self.capture_mode="verify" if settings.get("refinement") else "swing"
        self.best=None
        self.verify_streak=0
        self.snapshots=[]
        self.milestones={"early":base+budget//8,"middle":base+budget//2}
        self.episode_rows=[]
        self.extra_validation_ticks=0
        seed=self.p["development_seed"]+708
        self.val_cases=ground_cases(seed,4 if quick else 8)
        self.seeds=list(range(seed,seed+len(self.val_cases)))
        self.env=SwingEnv(settings["actuator"],settings["physics"],settings["history"],stage=3)
        self.quick=quick

    def save(self,tag):
        path=self.out/f"{tag}.zip"
        self.model.save(path)
        self.snapshots.append({"tag":tag,"steps":int(self.num_timesteps),"sha256":digest(path)})

    def assess(self,source):
        group,seed=self.settings["group"],self.settings["seed"]
        self.env.stage=3
        native=validation(self.model,self.env,self.val_cases,self.seeds,self.settings["balance_seed"],not self.quick)
        self.extra_validation_ticks+=int(round(native["mean_capture_seconds"]*len(self.val_cases)/DT))
        self.env.stage=self.curriculum
        # Separate curriculum starts from fixed, all-ground model selection.
        course_cases=[]
        for test in self.seeds:
            self.env.reset(seed=test+77)
            course_cases.append(self.env.start)
        course=validation(self.model,self.env,course_cases,[s+77 for s in self.seeds],self.settings["balance_seed"],False)
        priority=(native["eligible"],native["capture_10"],native["two_wheel"],
                  native["max_pitch_deg"],-native["mean_seconds"])
        if self.settings.get("refinement"):
            priority=(native["capture_10"],native["eligible"],*priority[2:])
        if self.best is None or priority>self.best:
            self.best=priority
            self.save("best")
            write_json(self.out/"best_validation.json",{"steps":int(self.num_timesteps),**native})
        prev,mode=self.curriculum,self.capture_mode
        gate=self.p["course_gate"]
        passed=course["eligible"]>=gate["success"] and course["two_wheel"]>=gate["strict_capture"]
        self.streak=self.streak+1 if passed and source!="start" else 0
        if self.streak>=gate["streak"] and self.curriculum<3 and self.settings["curriculum"]:
            self.curriculum+=1
            self.streak=0
            self.training_env.env_method("set_stage",self.curriculum)
        self.verify_streak=self.verify_streak+1 if (native["eligible"]>=.65 and native["capture_10"]>=.50
                                                    and self.curriculum==3 and source!="start") else 0
        if self.verify_streak>=2 and self.capture_mode!="verify":
            self.capture_mode="verify"
            self.training_env.env_method("set_capture_mode","verify")
        append(self.out/"validation.csv",dict(steps=int(self.num_timesteps),source=source,stage=prev,next_stage=self.curriculum,
            mode=mode,course_eligible=course["eligible"],course_support=course["two_wheel"],**native))
        print(f"{group}/{seed} {self.num_timesteps}: ground support={native['two_wheel']:.0%}, "
              f"eligible={native['eligible']:.0%}, captured={native['capture_10']:.0%}, "
              f"course={prev}->{self.curriculum} {course['eligible']:.0%}, mode={mode}",flush=True)

    def _on_training_start(self):
        if not self.base:
            self.save("initial")
        resume=self.settings["resume"]
        if resume:
            previous=Path(resume).parent/"run.json"
            if previous.is_file():
                x=load_config(previous)
                if self.settings["curriculum"]:
                    self.curriculum=x["final_stage"]
                if not self.settings.get("refinement"):
                    self.capture_mode=x["final_mode"]
        self.training_env.env_method("set_stage",self.curriculum)
        self.training_env.env_method("set_capture_mode",self.capture_mode)
        self.assess("start")

    def _on_step(self):
        infos=self.locals["infos"]
        actual=self.locals["clipped_actions"]
        if not np.array_equal(actual,np.asarray([i["action_executed"] for i in infos])):
            raise RuntimeError("Executed command does not match SB3 clipped action")
        for info in infos:
            if "episode" in info:
                end=info["episode"]
                self.episode_rows.append({"steps":int(self.num_timesteps),"stage":self.curriculum,"capture_mode":self.capture_mode,
                    "episode_reward":end["r"],"episode_ticks":end["l"],
                    **{k:info.get(k) for k in ("rear_unload","two_wheel","eligible","verified","reason")}})
        if self.num_timesteps>=self.next:
            self.assess("interval")
            self.next+=self.interval
        for tag,step in tuple(self.milestones.items()):
            if self.num_timesteps>=step:
                self.save(tag)
                del self.milestones[tag]
        return True

    def _on_rollout_end(self):
        path=self.out/"episodes.csv"
        if self.episode_rows:
            pd.DataFrame(self.episode_rows).to_csv(path,index=False,mode="a",header=not path.exists())
            self.episode_rows.clear()
        raw=np.array(self.locals["actions"])
        append(self.out/"action_audit.csv",{"steps":int(self.num_timesteps),
               "clip_fraction_last_vector":float((abs(raw)>1.).mean()),
               "action_std":float(self.model.policy.log_std.detach().exp().mean())})

    def _on_training_end(self):
        self.assess("end")
        self.save("last")
        span=perf_counter()-self.started
        extra=sum(self.training_env.get_attr("extra_capture_steps"))
        write_json(self.out/"run.json",{**self.settings,"timesteps":int(self.num_timesteps),
            "executed_steps":int(self.num_timesteps)-self.base,"seconds":span,
            "steps_per_second":(int(self.num_timesteps)-self.base)/span,"extra_g2_train_control_steps":extra,
            "extra_g2_validation_control_steps":self.extra_validation_ticks,
            "train_substeps":(int(self.num_timesteps)-self.base+extra)*10,"final_stage":self.curriculum,
            "final_mode":self.capture_mode,"snapshots":self.snapshots})


def train(out,group,seed,*,budget=None,actuator=None,history=None,physics="planar",curriculum=True,
          balance_seed=None,num_envs=None,resume=None,quick=False,refinement=False):
    torch.set_num_threads(1)
    p=protocol()
    opts=p["ppo"]
    mode,hist,randomized=GROUPS[group]
    mode=actuator or mode
    hist=history or hist
    balance_seed=balance_seed or (seed if seed in p["seeds"] else 42)
    n=num_envs or opts["num_envs"]
    horizon=64 if quick else opts["rollout"]
    stride=n*horizon
    budget=max(stride,(budget or p["formal_timesteps"])//stride*stride)
    make=lambda i: Monitor(SwingEnv(mode,physics,hist,randomized=randomized,
                          stage=0 if curriculum else 3,env_seed=seed*1009+i,balance_seed=balance_seed,
                          refinement=refinement,verification_stride=8))
    env=DummyVecEnv([lambda i=i:make(i) for i in range(n)])
    if resume is not None:
        model=PPO.load(resume,env=env,device="cpu")
        step=model.num_timesteps
    else:
        model=PPO("MlpPolicy",env,learning_rate=opts["lr"],n_steps=horizon,batch_size=min(stride,opts["batch"]),
                    n_epochs=opts["epochs"],gamma=p["reward"]["gamma"],gae_lambda=opts["lambda"],
                    clip_range=opts["clip"],vf_coef=opts["vf"],max_grad_norm=opts["max_grad"],
                    device="cpu",seed=seed,policy_kwargs={"net_arch":{"pi":opts["hidden"],"vf":opts["hidden"]},
                              "activation_fn":torch.nn.Tanh,"log_std_init":opts["log_std"]})
        step=0
    out.mkdir(parents=True,exist_ok=True)
    settings={"group":group,"seed":seed,"actuator":mode,"history":hist,"obs_size":hist*7,
              "physics":physics,"randomized":randomized,"curriculum":bool(curriculum),"refinement":refinement,
              "training_verification_stride":8,
              "balance_seed":balance_seed,"budget":budget,"num_envs":n,"ppo_parameters":opts,
              "resume":str(resume) if resume else None,"resume_scope":"policy, optimizer and count; fresh envs" if resume else None,
              "startup":"PPO checkpoint" if resume else "independent orthogonal initialization",
              "torch":str(torch.__version__)}
    write_json(out/"configuration.json",settings)
    model.set_logger(configure(str(out),["csv"]))
    model.learn(budget,callback=Study(out,budget,step,settings,quick),reset_num_timesteps=resume is None,log_interval=1)
    env.close()
