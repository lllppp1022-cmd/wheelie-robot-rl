"""A Swing-up PPO episode receives measured, frozen-capture terminal credit."""
from collections import deque
from pathlib import Path
from time import perf_counter

import gymnasium as gym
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
from ..phase12_4.environment import SwingEnv
from ..phase12_4.evaluation import checkpoint
from ..phase12_4.plant import Start, g2_observation, snapshot
from ..phase12_4.training import append, ground_cases
from .capture import CaptureEnv, style_for
from .capture_study import chosen_checkpoint
from .common import DT, digest, evaluator, predict, protocol
from .guards import Latch, get_guard, training_guard


def terminal_credit(verified,duration,elapsed,rate,speed,jump):
    # A terminal score, never an extra PPO transition. Hold rewards are physically verified.
    score=(10.+.30*duration) if verified else -9.*max(.2,1.-elapsed/duration)
    return 4.+score-.50*(rate/1.5)**2-.26*(speed/.55)**2-.12*jump**2


class CaptureSwingEnv(gym.Env):
    metadata={"render_modes":[]}
    def __init__(self,mode,actor,*,group="U3",seed=None):
        super().__init__()
        self.swing=SwingEnv(mode,stage=3,permit_switch=False,refinement=True)
        self.action_space=self.swing.action_space
        self.observation_space=self.swing.observation_space
        self.actor=actor
        self.freeze_style=style_for(actor) if actor is not None else "Current"
        self.mode,self.group,self.seed=mode,group,seed
        self.stage=0
        self.events=0
        self.rollouts=0
        self.successes=0
        self.failures=0
        self.extra_steps=0
        self.terminal_credit_sum=0.
        self.natural_events=0
        self.natural_rollouts=0
        self.natural_captures=0
        self.course_counts=[0,0,0,0]
        self.history=deque(maxlen=protocol()["short_history"]+1)
        self.examples=[]
        self.finished=True

    def set_stage(self,stage):
        self.stage=int(stage)

    def reset(self,*,seed=None,options=None):
        if not hasattr(self,"initialized"):
            seed=self.seed if seed is None else seed
            self.initialized=True
        super().reset(seed=seed)
        s=(options or {}).get("start")
        rng=self.np_random
        if s is None:
            chance=(.78,.48,.25,0.)[self.stage]
            if rng.random()<chance:
                lo,hi,rate=((21.,27.8,.25),(12.,24.,.62),(6.,18.,.52),(0.,0.,0.))[self.stage]
                s=Start(float(rng.uniform(lo,hi)),float(rng.uniform(-.3*rate,rate)),
                        float(rng.uniform(-.055,.075)))
            else:
                s=Start(speed=float(rng.uniform(-.06,.06)))
        self.natural=s.pitch_deg==0.
        self.course_counts[self.stage]+=1
        obs,details=self.swing.reset(seed=int(rng.integers(0,2**31-1)),options={"start":s})
        self.latch=Latch(training_guard())
        self.history.clear()
        self.history.append(g2_observation(self.swing.plant,self.swing.measurement))
        self.finished=False
        return obs,details

    def step(self,action):
        if self.finished:
            raise RuntimeError("Episode already terminated")
        obs,r,terminated,truncated,info=self.swing.step(action)
        s=self.swing.s
        p=self.swing.plant
        self.history.append(g2_observation(p,self.swing.measurement))
        eligible=not terminated and not truncated and self.latch.step(p,s)
        score=0.
        verified=None
        elapsed=0.
        if eligible:
            self.events+=1
            self.natural_events+=int(self.natural)
            duration=(2.,5.,5.,10.)[self.stage]
            # The deterministic subsample limits CPU cost and is independent of outcomes.
            if self.actor is not None and (self.events-1)%6==0:
                self.rollouts+=1
                self.natural_rollouts+=int(self.natural)
                saved=snapshot(p)
                capture=CaptureEnv(self.mode,style=self.freeze_style)
                z=capture.attach(p,duration,self.history,self.swing.measurement)
                np.testing.assert_array_equal(saved["qpos"],p.robot.data.qpos)
                np.testing.assert_array_equal(saved["qvel"],p.robot.data.qvel)
                first=float(predict(self.actor,z[None])[0,0])
                for k in range(round(duration/DT)):
                    u=predict(self.actor,z[None])[0]
                    z,_,end,cut,status=capture.step(u)
                    if end or cut:
                        verified=cut
                        break
                self.extra_steps+=k+1
                elapsed=(k+1)*DT
                self.successes+=int(bool(verified))
                self.failures+=int(not verified)
                self.natural_captures+=int(bool(verified) and self.natural)
                score=terminal_credit(verified,duration,elapsed,s.rate,s.speed,abs(first-saved["previous_action"]))
                self.terminal_credit_sum+=score
                if len(self.examples)<12:
                    self.examples.append(dict(stage=self.stage,natural=self.natural,requested_s=duration,
                         actual_s=elapsed,verified=bool(verified),reward=score,reason=status["reason"],
                         swingup_action=saved["previous_action"],first_frozen_capture_action=first,
                         capture_steps=k+1,switch_time=float(saved["time"])))
            else:
                score=4.-.50*(s.rate/1.5)**2-.26*(s.speed/.55)**2
            terminated=True
        self.finished=terminated or truncated
        info.update(candidate=eligible,measured_capture=verified,verified_elapsed=elapsed,
                    terminal_score=score,natural=self.natural,stage=self.stage)
        if eligible:
            info["reason"]="capture_candidate"
        return obs,float(r+score),terminated,truncated,info


class Study(BaseCallback):
    def __init__(self,out,mode,group,seed,actor,rule,budget,start):
        super().__init__()
        self.out,self.mode,self.group,self.seed,self.actor,self.rule=out,mode,group,seed,actor,rule
        self.budget,self.start=budget,start
        self.stage=0
        self.next=start+16384
        self.plans={"early":start+budget//8,"middle":start+budget//2}
        self.path=[]
        self.best=None
        self.episodes=[]
        self.clock=perf_counter()
        self.enabled_cases=ground_cases(protocol()["guard_development_seed"]+805,8,.041)

    def save(self,tag):
        path=self.out/f"{tag}.zip"
        self.model.save(path)
        self.path.append(dict(tag=tag,steps=int(self.num_timesteps),sha256=digest(path)))

    def counters(self):
        totals={}
        for key in ("events","rollouts","successes","failures","extra_steps","terminal_credit_sum",
                    "natural_events","natural_rollouts","natural_captures"):
            totals[key]=sum(self.training_env.get_attr(key))
        return totals

    def assess(self,source):
        from .coordination import play
        stats,_,_=play(self.mode,self.enabled_cases,self.model,self.actor or evaluator(policy_path(ROOT,"G2",self.seed)),
                       self.rule,duration=10.)
        support=sum(t["two_wheel"] for t in stats)/len(stats)
        eligible=sum(t["eligible"] for t in stats)/len(stats)
        capture=sum(t["success_10"] for t in stats)/len(stats)
        rate=float(np.mean([t.get("max_swing_pitch_deg",0.) for t in stats]))
        key=(capture,eligible,support,-abs(29.92-rate))
        if self.best is None or key>self.best:
            self.best=key
            self.save("best")
            write_json(self.out/"best_validation.json",dict(steps=int(self.num_timesteps),support=support,
                       eligible=eligible,capture_10=capture))
        counts=self.counters()
        old=self.stage
        needed=(16384,32768,65536)
        if old<3 and self.num_timesteps>=self.start+needed[old] and (counts["rollouts"]>=8 or self.group=="U1") and (
                old<2 or support>=.5):
            self.stage+=1
            self.training_env.env_method("set_stage",self.stage)
        append(self.out/"validation.csv",dict(steps=int(self.num_timesteps),source=source,course=old,
                   next_course=self.stage,natural_support=support,natural_eligible=eligible,natural_capture_10=capture,**counts))
        print(f"{self.mode}/{self.group}/{self.seed} {self.num_timesteps}: course {old}->{self.stage}; "
              f"natural support/guard/10s {support:.0%}/{eligible:.0%}/{capture:.0%}; "
              f"terminal rollouts {counts['rollouts']}, natural {counts['natural_rollouts']}",flush=True)

    def _on_training_start(self):
        if not self.start:
            self.save("initial")
        self.assess("start")

    def _on_step(self):
        info=self.locals["infos"]
        if not np.array_equal(self.locals["clipped_actions"],np.asarray([x["action_executed"] for x in info])):
            raise RuntimeError("Captured policy actions escaped into Swing-up rollout accounting")
        for row in info:
            if "episode" in row:
                self.episodes.append(dict(steps=int(self.num_timesteps),episode_return=row["episode"]["r"],
                    n_swing_ticks=row["episode"]["l"],**{k:row[k] for k in ("reason","candidate","measured_capture",
                                                "verified_elapsed","terminal_score","natural","stage")}))
        if self.num_timesteps>=self.next:
            self.assess("interval")
            self.next+=16384
        for tag,step in tuple(self.plans.items()):
            if self.num_timesteps>=step:
                self.save(tag)
                del self.plans[tag]
        return True

    def _on_rollout_end(self):
        if self.episodes:
            f=self.out/"episodes.csv"
            pd.DataFrame(self.episodes).to_csv(f,index=False,mode="a",header=not f.exists())
            self.episodes.clear()

    def _on_training_end(self):
        self.assess("end")
        self.save("last")
        counts=self.counters()
        examples=[v for a in self.training_env.get_attr("examples") for v in a]
        pd.DataFrame(examples).to_csv(self.out/"captured_examples.csv",index=False)
        counts["terminal_reward_mean"]=counts["terminal_credit_sum"]/max(counts["rollouts"],1)
        info=load_config(self.out/"configuration.json")
        write_json(self.out/"run.json",dict(**info,**counts,executed_steps=int(self.num_timesteps)-self.start,
                  actual_wall_s=perf_counter()-self.clock,final_stage=self.stage,snapshots=self.path,
                  capture_policy_physics_substeps=counts["extra_steps"]*10))


def train_swing(job):
    root,out,folder,mode,group,seed,budget,n_env,resume,capture_override=job
    torch.set_num_threads(1)
    opt=protocol()["ppo"]
    n=n_env or opt["n_env"]
    checkpoint_capture=(policy_path(ROOT,"G2",seed) if group=="U2" else
                       None if group=="U1" else capture_override or chosen_checkpoint(root,out,mode,seed))
    actor=None if checkpoint_capture is None else evaluator(checkpoint_capture)
    rule=get_guard(out)
    origin=resume
    if origin is None and group=="U4":
        origin=checkpoint(ROOT,"S2" if mode=="learned_reference" else "S3",seed,"last")
    horizon=opt["rollout"]
    allocation=n*horizon
    budget=max(allocation,(budget//allocation)*allocation)
    env=DummyVecEnv([lambda i=i:Monitor(CaptureSwingEnv(mode,actor,group=group,seed=seed*1009+i)) for i in range(n)])
    if origin:
        model=PPO.load(origin,env=env,device="cpu",n_steps=horizon,batch_size=min(opt["batch"],allocation))
        start=int(model.num_timesteps) if resume else 0
    else:
        model=PPO("MlpPolicy",env,n_steps=horizon,batch_size=min(opt["batch"],allocation),
              n_epochs=opt["epochs"],gamma=opt["gamma"],gae_lambda=opt["gae_lambda"],clip_range=opt["clip"],
              learning_rate=3e-4,seed=seed,device="cpu",
              policy_kwargs={"net_arch":{"pi":opt["hidden"],"vf":opt["hidden"]},
                    "activation_fn":torch.nn.Tanh,"log_std_init":-.22})
        start=0
    folder.mkdir(parents=True,exist_ok=True)
    write_json(folder/"configuration.json",{"group":group,"backend":mode,"seed":seed,"budget":budget,
               "initial_weights":str(origin) if origin else "random_orthogonal",
               "capture_checkpoint":str(checkpoint_capture) if checkpoint_capture is not None else None,
               "capture_sha256":digest(checkpoint_capture) if checkpoint_capture is not None else None,
               "terminal_sample_stride":6,"training_candidates":"causal broad physical window",
               "terminal_horizons_s":[2,5,5,10]})
    model.set_logger(configure(str(folder),["csv"]))
    model.learn(budget,callback=Study(folder,mode,group,seed,actor,rule,budget,start),
                reset_num_timesteps=not resume,log_interval=1)
    env.close()
    return str(folder)
