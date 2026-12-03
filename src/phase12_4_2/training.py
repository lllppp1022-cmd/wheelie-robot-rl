"""Continuation PPO with a natural-ground course and measured terminal credit."""
from collections import deque
from functools import lru_cache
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
from ..model import load_config
from ..phase12_4.environment import SwingEnv, potential
from ..phase12_4.plant import DT, Start, frame, g2_observation, snapshot
from ..phase12_4.training import ground_cases
from ..phase12_4_1.capture import CaptureEnv, style_for
from ..phase12_4_1.common import predict
from ..phase12_4_1.coordination import play
from ..phase12_4_1.dataset import tracks
from ..phase12_4_1.guards import Latch, get_guard
from .common import BANK, PREVIOUS, capture, cfg, digest, evaluator, original


@lru_cache(maxsize=2)
def courses(mode):
    bins={"M":[],"N":[]}
    for t in tracks(BANK,mode,"train"):
        for r in t["states"][::5]:
            pitch,rate,speed=r["pitch"],r["rate"],r["speed"]
            if 7<=pitch<21 and abs(rate)<2.6 and abs(speed)<.85:
                bins["M"].append(r["state"])
            elif 21<=pitch<=33 and abs(rate)<1.55 and abs(speed)<.53:
                bins["N"].append(r["state"])
    if not all(bins.values()):
        raise RuntimeError(f"Incomplete causal training snapshot bank for {mode}")
    return bins


def validate(mode,actor,cap,cases):
    stats,_,_=play(mode,cases,actor,cap,get_guard(PREVIOUS),duration=10.)
    fields=("rear_unload","two_wheel","eligible","switch","success_10","strict_10","low_speed_10")
    row={key:float(np.mean([r[key] for r in stats])) for key in fields}
    for key in ("handover_rate","handover_speed","handover_pitch","action_jump","tail_velocity_rms"):
        v=[abs(r[key]) for r in stats if r.get(key) is not None]
        row[key]=float(np.median(v)) if v else None
    row["mean_peak_pitch"]=float(np.mean([r["max_swing_pitch_deg"] for r in stats]))
    return row


def score(row):
    return row["success_10"],row["strict_10"],row["eligible"],row["two_wheel"],-abs(29.92-row["mean_peak_pitch"])


def choose_job(job):
    mode,seed=job
    cases=ground_cases(cfg()["development_seed"],cfg()["validation_n"],.048)
    cap=evaluator(capture(mode,seed))
    trials=[]
    for tag in ("best","last"):
        p=original(mode,seed,tag)
        measures=validate(mode,evaluator(p),cap,cases)
        trials.append(dict(mode=mode,seed=seed,tag=tag,checkpoint=p.as_posix(),sha256=digest(p),**measures))
    return trials, max(trials,key=score)


def select(out,execute,mode):
    p=out/"initialization"
    p.mkdir(exist_ok=True,parents=True)
    data=execute(choose_job,[(mode,seed) for seed in cfg()["train_seeds"]])
    pd.DataFrame(row for x,_ in data for row in x).to_csv(p/f"{mode}_dev_selection.csv",index=False)
    spec={str(x["seed"]):x for _,x in data}
    write_json(p/f"{mode}_selected.json",spec)
    print(f"{mode} initializations: "+str({k:v["tag"] for k,v in spec.items()}),flush=True)
    return spec


class ContinuationEnv(gym.Env):
    metadata={"render_modes":[]}

    def __init__(self,mode,cap,group,seed):
        super().__init__()
        self.mode,self.cap,self.group,self.seed=mode,cap,group,seed
        self.e=SwingEnv(mode,stage=3,permit_switch=False,refinement=True)
        self.observation_space=self.e.observation_space
        self.action_space=self.e.action_space
        self.history=deque(maxlen=6)
        self.stage=0
        self.queue=[]
        self.initial=True
        self.done=True
        self.guard=get_guard(PREVIOUS)
        self.levels=(2.,5.,10.,10.)
        self.feedback_override=None
        self.ground_only=False
        self.counts={k:0 for k in ("natural_ground_episodes","natural_ground_candidates",
            "natural_ground_capture_rollouts","natural_ground_capture_success","curriculum_capture_rollouts",
            "curriculum_capture_success","capture_extra_control_steps","natural_with_support","mid_episodes","near_episodes")}
        self.credit=0.
        self.reward_components={}
        self.kind_counts={k:0 for k in "GMN"}
        self.capture_attempts={k:0 for k in "GMN"}
        self.samples=[]
        self.session_capture_steps=0

    def stage_update(self,stage):
        if stage!=self.stage:
            self.queue=[]
        self.stage=stage

    def draw(self):
        if self.ground_only:
            return "G"
        if not self.queue:
            ground=round(20*cfg()["ground_fraction"][self.stage])
            near=round(20*cfg()["near_fraction"][self.stage])
            rest=list("G"*(ground-1)+"M"*(20-ground-near)+"N"*near)
            self.np_random.shuffle(rest)
            self.queue=["G",*rest]
        return self.queue.pop(0)

    def restore(self,s):
        e=self.e
        if s["backend"]!=self.mode:
            raise ValueError("Continuation snapshots must use their original backend")
        e.robot.set_state(s["robot"])
        e.s=frame(e.plant)
        e.tick=round(s["time"]/DT)
        e.limit=e.tick+round(e.p["swing_seconds"]/DT)
        e.prev=float(s["previous_action"])
        e.phi=potential(e.s,e.p["reward"])
        e.momentum_ready=e.s.speed>=.65
        e.x=float(e.robot.data.xpos[e.robot.base,0])
        e.max_pitch=float(np.degrees(e.s.pitch))
        e.max_pitch_rate=abs(e.s.rate)
        e.history.reset(e.sensed(e.s))
        e.history.append(e.sensed(e.s),[e.prev])
        self.history.extend(s["observation_history"])
        return e.history.observation().copy()

    def reset(self,*,seed=None,options=None):
        super().reset(seed=self.seed if self.initial and seed is None else seed)
        self.initial=False
        kind=(options or {}).get("kind") or self.draw()
        self.kind=kind
        self.kind_counts[kind]+=1
        self.counts[{"G":"natural_ground_episodes","M":"mid_episodes","N":"near_episodes"}[kind]]+=1
        case=(options or {}).get("start") or Start(speed=float(self.np_random.uniform(-.063,.063)))
        self.e.limit=round(self.e.p["swing_seconds"]/DT)
        obs,info=self.e.reset(seed=int(self.np_random.integers(2**31-1)),options={"start":case})
        self.history.clear()
        if kind!="G":
            bank=courses(self.mode)[kind]
            obs=self.restore(bank[self.np_random.integers(len(bank))])
        else:
            if not info["four_wheels"] or info["hull_contact"]:
                raise RuntimeError("Invalid natural four-wheel initialization")
            self.history.append(g2_observation(self.e.plant,self.e.measurement))
        self.latch=Latch(self.guard)
        self.done=False
        self.session_capture_steps=0
        info["start_kind"]=kind
        return obs,info

    def verify(self,duration):
        plant=self.e.plant
        a=self.cap
        task=CaptureEnv(self.mode,style=style_for(a))
        at=plant.robot.data.time
        saved=snapshot(plant) if len(self.samples)<16 else None
        obs=task.attach(plant,duration,self.history,self.e.measurement)
        if saved is not None:
            np.testing.assert_array_equal(plant.robot.data.qpos,saved["qpos"])
            np.testing.assert_array_equal(plant.robot.data.qvel,saved["qvel"])
        first=None
        for i in range(round(duration/DT)):
            action=predict(a,obs[None])[0]
            if first is None:
                first=float(action[0])
            obs,_,end,cut,metrics=task.step(action)
            if end or cut:
                break
        ticks=i+1
        if not np.isclose(plant.robot.data.time-at,ticks*DT):
            raise RuntimeError("Capture ticks are inconsistent with MuJoCo time")
        return bool(cut),ticks,first,metrics["reason"]

    def step(self,action):
        if self.done:
            raise RuntimeError("Continuation episode needs reset")
        last=self.e.prev
        obs,r,end,cut,info=self.e.step(action)
        e=self.e
        s=e.s
        self.history.append(g2_observation(e.plant,e.measurement))
        pitch=np.degrees(s.pitch)
        phase=np.clip((pitch-9.)/18.,0,1)
        old=info["reward_terms"]
        terms={**old,"motion":-phase*(.035*s.rate**2+.055*(s.speed/.55)**2+
                    .018*(abs(e.robot.reference).max()/16.)**2+.017*(e.prev-last)**2),
               "strict_support":.022*float(s.lifted)}
        good=None
        terminal=0.
        measured=False
        duration=0.
        ticks=0
        eligible=not end and not cut and self.latch.step(e.plant,s)
        if eligible:
            if self.kind=="G":
                self.counts["natural_ground_candidates"]+=1
            self.capture_attempts[self.kind]+=1
            profile=self.feedback_override or ("none" if self.group.endswith("1") else
                                               "low" if self.group.endswith("4") else "dense")
            levels=cfg()["low_density"] if profile=="low" else cfg()["density"]
            rate=0. if profile=="none" else levels["GMN".index(self.kind)]
            support=min(float(s.normal[:2].min())/50.,1.)
            terminal=1.4*support-.35*((pitch-25.)/11.)**2-.55*(s.rate/2.)**2-.48*(s.speed/.50)**2
            measured=(self.cap is not None and rate>0 and (rate>=1 or
                      self.capture_attempts[self.kind]%int(round(1/rate))==0))
            if measured:
                duration=self.levels[self.stage]
                if self.kind!="G":
                    duration=min(duration,2. if self.kind=="N" else 5.)
                good,ticks,first,reason=self.verify(duration)
                prefix="natural_ground" if self.kind=="G" else "curriculum"
                self.counts[prefix+"_capture_rollouts"]+=1
                self.counts[prefix+"_capture_success"]+=int(good)
                self.counts["capture_extra_control_steps"]+=ticks
                self.session_capture_steps=ticks
                credit=9.*good+3.*(ticks*DT/duration)-5.*(not good)-.35*(e.prev-first)**2
                self.credit+=credit
                terminal+=credit
                if len(self.samples)<16:
                    self.samples.append(dict(kind=self.kind,stage=self.stage,horizon_s=duration,elapsed_s=ticks*DT,
                        success=good,reason=reason,swing_action=e.prev,frozen_capture_first=first,credit=credit))
            end=True
            info["reason"]="candidate"
        terms["terminal"]=terminal
        for name,value in terms.items():
            stat=self.reward_components.setdefault(name,[0,0.,0.])
            stat[0]+=1
            stat[1]+=value
            stat[2]+=value*value
        self.done=end or cut
        if self.done and self.kind=="G":
            self.counts["natural_with_support"]+=int(info["two_wheel"])
        info.update(start_kind=self.kind,measured_capture=good,feedback_evaluated=measured,candidate=eligible,
                    capture_ticks=ticks,capture_horizon=duration,reward_terminal=terminal)
        return obs,float(sum(terms.values())),end,cut,info


def reset_critic(model,seed):
    # Keep the original actor layers and initialize the value branch independently.
    with torch.random.fork_rng():
        torch.manual_seed(seed+419)
        modules=[model.policy.mlp_extractor.value_net,model.policy.value_net]
        for layer in modules:
            for child in layer.modules():
                if isinstance(child,torch.nn.Linear):
                    torch.nn.init.orthogonal_(child.weight,gain=1.)
                    torch.nn.init.zeros_(child.bias)


class Tracker(BaseCallback):
    def __init__(self,dest,mode,seed,cap,group,start,record_initial,end_to_end=False):
        super().__init__()
        self.dest,self.mode,self.seed,self.cap,self.group=dest,mode,seed,cap,group
        self.start=start
        self.record_initial=record_initial
        self.end_to_end=end_to_end
        self.cases=ground_cases(cfg()["development_seed"],cfg()["validation_n"],.048)
        self.stage=0
        self.due=start+cfg()["validation_interval"]
        self.best=None
        self.records=[]
        self.episodes=[]
        self.versions=[]
        self.clock=perf_counter()

    def save(self,name):
        path=self.dest/f"{name}.zip"
        self.model.save(path)
        self.versions.append(dict(name=name,new_steps=self.num_timesteps-self.start,sha256=digest(path)))

    def counters(self):
        records=self.training_env.get_attr("counts")
        data={k:sum(x[k] for x in records) for k in records[0]}
        credits=sum(self.training_env.get_attr("credit"))
        n=data["natural_ground_capture_rollouts"]+data["curriculum_capture_rollouts"]
        data["actual_capture_reward_mean"]=credits/max(1,n)
        data["capture_extra_physics_steps"]=data["capture_extra_control_steps"]*10
        return data

    def assess(self):
        if self.end_to_end:
            from .e2e import validate_single
            row=validate_single(self.mode,self.model,self.cases)
        else:
            row=validate(self.mode,self.model,self.cap,self.cases)
        n=self.num_timesteps-self.start
        measure=score(row)
        if n>0 and (self.best is None or measure>self.best):
            self.best=measure
            self.save("best")
        counters=self.counters()
        old=self.stage
        minimum=(32768,65536,131072)
        maximum=(65536,131072,196608)
        # A maximum stage allowance keeps natural four-wheel progression independent of assisted success.
        if old<3 and (n>=maximum[old] or (n>=minimum[old] and row["two_wheel"]>=.75)):
            self.stage+=1
            self.training_env.env_method("stage_update",self.stage)
        obs=np.stack([v for v in self.probe])
        with torch.inference_mode():
            dist=self.model.policy.get_distribution(torch.as_tensor(obs,device=self.model.device)).distribution
            kl=torch.distributions.kl_divergence(
                torch.distributions.Normal(self.init_mean,self.init_std),dist).mean().item()
        info=dict(steps=n,course=old,next_course=self.stage,gaussian_kl_to_initial=kl,**row,**counters)
        self.records.append(info)
        pd.DataFrame(self.records).to_csv(self.dest/"validation.csv",index=False)
        print(f"{self.mode}/{self.group}/{self.seed} {n}: ground support {row['two_wheel']:.0%}, "
              f"10s {row['success_10']:.0%}; actual ground feedback {counters['natural_ground_capture_rollouts']}",flush=True)

    def _on_training_start(self):
        rng=np.random.default_rng(cfg()["development_seed"]+443)
        self.probe=rng.uniform(-.8,.8,(192,self.model.observation_space.shape[0])).astype(np.float32)
        with torch.inference_mode():
            d=self.model.policy.get_distribution(torch.as_tensor(self.probe,device=self.model.device)).distribution
            self.init_mean=d.mean.clone()
            self.init_std=d.scale.clone()
        if self.record_initial:
            self.save("initial")
        self.assess()

    def _on_step(self):
        info=self.locals["infos"]
        if not np.array_equal(self.locals["clipped_actions"],np.asarray([x["action_executed"] for x in info])):
            raise RuntimeError("PPO buffer received an actuator command from another actor")
        for x in info:
            if "episode" in x:
                self.episodes.append(dict(steps=self.num_timesteps-self.start,return_=x["episode"]["r"],
                    policy_ticks=x["episode"]["l"],**{k:x[k] for k in ("start_kind","candidate","feedback_evaluated",
                    "measured_capture","capture_ticks","capture_horizon","reason","two_wheel","reward_terminal")}))
        if self.num_timesteps>=self.due:
            if (self.num_timesteps-self.start)%cfg()["checkpoint_interval"]==0:
                self.save(f"step_{self.num_timesteps-self.start}")
            self.assess()
            self.due+=cfg()["validation_interval"]
        return True

    def _on_rollout_end(self):
        if self.episodes:
            file=self.dest/"episodes.csv"
            pd.DataFrame(self.episodes).to_csv(file,mode="a",header=not file.exists(),index=False)
            self.episodes=[]

    def _on_training_end(self):
        self.assess()
        self.save("final")
        c=self.counters()
        scores={}
        for dictionary in self.training_env.get_attr("reward_components"):
            for k,values in dictionary.items():
                scores.setdefault(k,np.zeros(3))
                scores[k]+=values
        pd.DataFrame([dict(name=k,n=int(n),mean=s/n,variance=max(0.,x/n-(s/n)**2),sum=s)
                      for k,(n,s,x) in scores.items() if n>0]).to_csv(self.dest/"reward_components.csv",index=False)
        examples=[x for env in self.training_env.get_attr("samples") for x in env]
        pd.DataFrame(examples).to_csv(self.dest/"capture_examples.csv",index=False)
        write_json(self.dest/"run.json",dict(**load_config(self.dest/"configuration.json"),**c,
            steps=self.num_timesteps-self.start,wall_s=perf_counter()-self.clock,versions=self.versions))


def train(job):
    dest,mode,group,seed,budget,initial,critic,n_env,resume,options=job
    torch.set_num_threads(1)
    spec=cfg()
    n=n_env or spec["n_env"]
    batch=n*spec["rollout"]
    budget=max(batch,budget//batch*batch)
    end_to_end=group.startswith("E")
    capture_seed=options["capture_seed"] or seed
    cap=None if end_to_end else evaluator(capture(mode,capture_seed))
    if end_to_end:
        from .e2e import SingleEnv
        constructor=SingleEnv
    else:
        constructor=ContinuationEnv
    def factory(i):
        env=constructor(mode,cap,group,seed*1009+i)
        env.feedback_override=options["feedback_mode"]
        env.ground_only=options["curriculum"]=="ground"
        return Monitor(env)
    vec=DummyVecEnv([lambda i=i:factory(i) for i in range(n)])
    kwargs=dict(n_steps=spec["rollout"],batch_size=min(spec["batch"],batch),n_epochs=spec["epochs"],
                gamma=.99,gae_lambda=.95,clip_range=spec["clip"],max_grad_norm=.5,target_kl=spec["target_kl"],
                learning_rate=spec["continuation_lr"] if initial else spec["random_lr"])
    dest.mkdir(parents=True,exist_ok=True)
    source=resume or initial
    if source:
        model=PPO.load(source,env=vec,device="cpu",seed=seed,**kwargs)
        if not resume:
            with torch.no_grad():
                model.policy.log_std.fill_(spec["initial_log_std"])
            if critic=="reset":
                reset_critic(model,seed)
            model.policy.optimizer=model.policy.optimizer_class(model.policy.parameters(),lr=kwargs["learning_rate"],
                                                               **model.policy.optimizer_kwargs)
            model._last_obs=None
        else:
            model._last_obs=None
    else:
        model=PPO("MlpPolicy",vec,device="cpu",seed=seed,policy_kwargs=dict(net_arch=dict(pi=[128,128],vf=[128,128]),
                  activation_fn=torch.nn.Tanh,log_std_init=-.42),**kwargs)
    old_steps=0
    if initial:
        file=initial.with_name("run.json")
        historical=load_config(file) if file.exists() else {}
        old_steps=int(historical.get("interaction_steps",historical.get("timesteps",model.num_timesteps)))
    log={"mode":mode,"group":group,"seed":seed,"new_budget":budget,"initial_policy":str(initial) if initial else None,
         "initial_sha256":digest(initial) if initial else None,"historical_steps":old_steps,
         "initial_critic":critic,"reset_adam":bool(initial and not resume),"active_environments":n,
         "capture_checkpoint":str(capture(mode,capture_seed)) if cap else None,
         "capture_sha256":digest(capture(mode,capture_seed)) if cap else None,"training_backend":mode,
         "capture_seed":capture_seed if cap else None,"feedback_mode":options["feedback_mode"],
         "curriculum":options["curriculum"],"continued_from":str(resume) if resume else None}
    write_json(dest/"configuration.json",log)
    model.set_logger(configure(str(dest),["csv"]))
    start=int(model.num_timesteps) if resume else 0
    model.learn(budget,callback=Tracker(dest,mode,seed,cap,group,start,not resume,end_to_end),
                reset_num_timesteps=not resume,log_interval=1)
    vec.close()
    return str(dest)
