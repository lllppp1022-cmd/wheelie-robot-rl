"""Pure PPO with SB3's rollout, Gaussian likelihood, GAE and time-limit bootstrap."""
import csv
from hashlib import sha256
import json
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
from ..model import ROOT
from .environment import BalanceEnv, Case, GROUPS, get_protocol


def case_list(seed,count,range_,*,spatial=False,perturbed=False):
    rng=np.random.default_rng(seed)
    a,b,c=np.asarray(range_)
    starts=[Case(),Case(float(a),0.,0.),Case(float(-a),0.,0.)]
    for j in range(3,count):
        d,w,v=rng.uniform([-a,-b,-c],[a,b,c])
        roll=float(rng.uniform(-.18,.18)) if spatial else 0.
        yaw=float(rng.uniform(-.08,.08)) if spatial else 0.
        force=(((2.75+.15*(j%5)),.08,8. if j%2 else -8., 3. if spatial else 0.),) if perturbed else ()
        starts.append(Case(float(d),float(w),float(v),roll,yaw,force))
    return starts[:count]


def validate(model,env,starts,seed):
    all_steps,success,strict,ang,speed,actions=[],[],[],[],[],[]
    for j,case in enumerate(starts):
        obs,_=env.reset(seed=seed+j,options={"case":case})
        done=False
        xs,vs,clip=[],[],[]
        while not done:
            action,_=model.predict(obs,deterministic=True)
            obs,_,terminated,truncated,info=env.step(action)
            done=terminated or truncated
            xs.append(np.degrees(info["pitch_error"]))
            vs.append(info["speed"])
            clip.append(float(np.any(abs(action)>=.999)))
        success.append(truncated)
        strict.append(truncated and info["strict_all"])
        all_steps.append(len(xs)*.02)
        ang.append(np.sqrt(np.mean(np.square(xs))))
        speed.append(np.sqrt(np.mean(np.square(vs))))
        actions.append(np.mean(clip))
    return {"success":float(np.mean(success)),"strict":float(np.mean(strict)),
            "seconds":float(np.mean(all_steps)),"pitch_rmse_deg":float(np.mean(ang)),
            "velocity_rms_m_s":float(np.mean(speed)), "saturation":float(np.mean(actions))}


def append_row(path,row):
    with path.open("a",encoding="utf-8",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(row))
        if stream.tell()==0:
            w.writeheader()
        w.writerow(row)


class StudyCallback(BaseCallback):
    def __init__(self,directory,settings,budget,start,interval):
        super().__init__()
        self.path=directory
        self.settings=settings
        self.p=get_protocol()
        self.start=start
        self.plan=budget
        self.interval=interval
        self.next_check=start+interval
        self.episode_rows=[]
        self.reward_bins=[]
        self.actor_saturated=0
        self.actor_samples=0
        self.curriculum=0
        self.streak=0
        self.best=None
        self.snapshot_table=[]
        self.wall=perf_counter()
        self.full_cases=case_list(self.p["validation_seed"]+617,8,self.p["curriculum"][2],
                                  spatial=self.settings["spatial"],perturbed=self.settings["randomized"])
        self.val=BalanceEnv(settings["actuator"],settings["physics"],settings["history"],
                            spatial_observations=settings["spatial"],reward=settings["reward"])
        self.shots=[start+max(2048,budget//8),start+budget//2]

    def _save(self,name):
        path=self.path/f"{name}.zip"
        self.model.save(path)
        self.snapshot_table.append({"checkpoint":path.name,"steps":int(self.num_timesteps),
                                   "sha256":sha256(path.read_bytes()).hexdigest()})

    def _on_training_start(self):
        if self.start==0:
            self._save("initial")
        if self.settings["resume"]:
            entry=Path(self.settings["resume"]).parent/"run.json"
            if entry.exists():
                self.curriculum=json.loads(entry.read_text(encoding="utf-8"))["curriculum_final"]
                self.training_env.env_method("set_stage",self.curriculum)
        self._assess("start")

    def _assess(self,source):
        value=validate(self.model,self.val,self.full_cases,self.p["validation_seed"]+2701)
        criterion=(value["success"],value["seconds"],
                   -value["pitch_rmse_deg"]-8*value["velocity_rms_m_s"],value["strict"])
        if self.best is None or criterion>self.best:
            self.best=criterion
            self._save("best")
            write_json(self.path/"best_validation.json",{"steps":int(self.num_timesteps),**value})
        stages=self.p["curriculum"]
        stage=self.curriculum
        stage_cases=case_list(self.p["validation_seed"]+stage*97,8,stages[stage])
        stage_result=validate(self.model,self.val,stage_cases,self.p["validation_seed"]+5670+stage*41)
        gate=self.p["curriculum_gate"]
        passed=(stage_result["success"]>=gate["success"] and stage_result["pitch_rmse_deg"]<=gate["pitch_rmse_deg"]
                and stage_result["velocity_rms_m_s"]<=gate["velocity_rms_m_s"] and stage_result["saturation"]<=gate["saturation"])
        self.streak=(self.streak+1) if passed and source!="start" else 0
        if self.streak>=gate["streak"] and stage<len(stages)-1 and self.settings["curriculum"]:
            self.curriculum+=1
            self.streak=0
            self.training_env.env_method("set_stage",self.curriculum)
        append_row(self.path/"validation.csv",dict(steps=int(self.num_timesteps),source=source,
                   curriculum=stage,next_curriculum=self.curriculum,stage_success=stage_result["success"],
                   stage_pitch_rmse_deg=stage_result["pitch_rmse_deg"],stage_velocity_rms=stage_result["velocity_rms_m_s"],
                   stage_saturation=stage_result["saturation"],**value))
        print(f"{self.settings['group']} seed {self.settings['seed']} steps {self.num_timesteps}: "
              f"fixed={value['success']:.0%}, stage {stage}={stage_result['success']:.0%}, "
              f"pitch={value['pitch_rmse_deg']:.2f}deg v={value['velocity_rms_m_s']:.3f}, next={self.curriculum}",flush=True)

    def _on_step(self):
        unclipped=np.asarray(self.locals["actions"])
        clipped=np.asarray(self.locals["clipped_actions"])
        self.actor_saturated+=int(np.any(abs(unclipped)>1.,axis=1).sum())
        self.actor_samples+=len(unclipped)
        infos=self.locals["infos"]
        if not np.array_equal(clipped,np.asarray([i["action_executed"] for i in infos])):
            raise RuntimeError("Policy action and executed command do not agree")
        for info in infos:
            if "episode" in info:
                item=info["episode"]
                self.episode_rows.append(dict(steps=int(self.num_timesteps),reward=float(item["r"]),
                    length=int(item["l"]),success=int(info["is_success"]),reason=info["reason"],
                    **{key:info[key] for key in ("episode_mass","episode_mu","episode_ballast_x","episode_ballast_z",
                                                  "episode_delay_s","episode_deadzone","episode_forces")}))
        if self.num_timesteps>=self.next_check:
            self._assess("scheduled")
            self.next_check+=self.interval
        names=("early","middle")
        for i,shot in enumerate(self.shots):
            if shot is not None and self.num_timesteps>=shot:
                self._save(names[i])
                self.shots[i]=None
        return True

    def _on_rollout_end(self):
        path=self.path/"episodes.csv"
        if self.episode_rows:
            frame=pd.DataFrame(self.episode_rows)
            frame.to_csv(path,mode="a",header=not path.exists(),index=False)
            self.episode_rows.clear()
        raw=np.asarray(self.locals["actions"]).reshape(-1)
        append_row(self.path/"action_audit.csv",{"steps":int(self.num_timesteps),
            "fraction_clipped_cumulative":self.actor_saturated/max(self.actor_samples,1),
            "distribution_std":float(self.model.policy.log_std.detach().exp().mean()),
            "last_batch_raw_max":float(np.max(abs(raw)))})

    def _on_training_end(self):
        self._assess("final")
        self._save("last")
        elapsed=perf_counter()-self.wall
        write_json(self.path/"run.json",{**self.settings,"steps":int(self.num_timesteps),
                   "elapsed_wall_s":elapsed,"steps_per_second":float((self.num_timesteps-self.start)/elapsed),
                   "curriculum_final":self.curriculum,"snapshots":self.snapshot_table,
                   "initialization":"orthogonal/random" if self.start==0 else "same task PPO resume",
                   "state_resume":"SB3 policy, optimizer, count; environments reset" if self.start else None,
                   "obs_size":int(self.model.observation_space.shape[0]),
                   "actor_parameters":sum(p.numel() for p in self.model.policy.mlp_extractor.policy_net.parameters())+
                                      sum(p.numel() for p in self.model.policy.action_net.parameters()),
                   "pytorch":str(torch.__version__)})


def train(directory,group,seed,*,steps=None,num_envs=None,history=None,actuator=None,
          physics=None,reward="velocity",curriculum=True,resume=None,quick=False):
    p=get_protocol()
    mode,hist,randomized=GROUPS[group]
    hist=hist if history is None else history
    mode=mode if actuator is None else actuator
    physics=physics or ("3d" if group=="S3" else "planar")
    spatial=group=="S3"
    opts=p["ppo"]
    torch.set_num_threads(1)
    n=num_envs or opts["num_envs"]
    horizon=64 if quick else opts["n_steps"]
    target=steps or p["formal_timesteps"]
    budget=max(n*horizon,(target//(n*horizon))*(n*horizon))
    directory.mkdir(parents=True,exist_ok=True)

    def make(index):
        return Monitor(BalanceEnv(mode,physics,hist,spatial_observations=spatial,
                                  randomized=randomized,reward=reward,env_seed=seed*1009+index))

    env=DummyVecEnv([lambda i=i:make(i) for i in range(n)])
    if resume:
        model=PPO.load(resume,env=env,device="cpu")
        start=model.num_timesteps
    else:
        model=PPO("MlpPolicy",env,device="cpu",seed=seed,learning_rate=opts["lr"],
                  n_steps=horizon,batch_size=min(opts["batch_size"],n*horizon),n_epochs=opts["n_epochs"],
                  gamma=opts["gamma"],gae_lambda=opts["gae_lambda"],clip_range=opts["clip_range"],
                  ent_coef=opts["ent_coef"],vf_coef=opts["vf_coef"],max_grad_norm=opts["max_grad_norm"],
                  policy_kwargs={"net_arch":{"pi":opts["hidden"],"vf":opts["hidden"]},
                                 "activation_fn":torch.nn.Tanh,"log_std_init":opts["log_std_init"]})
        start=0
    model.set_logger(configure(str(directory),["csv"]))
    settings={"group":group,"seed":seed,"actuator":mode,"history":hist,"randomized":randomized,"physics":physics,
              "spatial":spatial,"reward":reward,"curriculum":curriculum,"num_envs":n,
              "resume":str(Path(resume).resolve()) if resume else None,"budget_requested":target,
              "budget_aligned":budget,"start_timesteps":start,"ppo":{**opts,"n_steps":horizon}}
    write_json(directory/"configuration.json",settings)
    interval=opts["validation_interval"] if not quick else max(n*horizon,budget//2)
    cb=StudyCallback(directory,settings,budget,start,interval)
    model.learn(total_timesteps=budget,callback=cb,reset_num_timesteps=not resume,log_interval=1)
    env.close()
    return model
