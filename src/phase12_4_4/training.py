"""Pure PPO continuation with paired initialization, curriculum and validation."""
from dataclasses import dataclass
from time import perf_counter
from itertools import product

from filelock import FileLock
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from .common import *
from .plant import ZeroEnv,terminal_bank,predict
from .evaluation import initial_state,body_speed,rms


@dataclass(frozen=True)
class Job:
    group:str
    domain:str
    seed:int
    observation:str
    reward:str
    budget:int
    envs:int
    curriculum:str="mixed"
    override_speed:float|None=None
    override_swing:int|None=None
    override_actor:Path|None=None
    resume:bool=False


def init_model(path,venv,job):
    p=spec()["ppo"]
    kwargs=dict(n_steps=p["rollout"],batch_size=p["batch"],n_epochs=p["epochs"],learning_rate=p["learning_rate"],
                clip_range=p["clip"],target_kl=p["target_kl"],gamma=p["gamma"],gae_lambda=.95,max_grad_norm=.5)
    stored=PPO.load(path,device="cpu")
    if stored.observation_space.shape==venv.observation_space.shape:
        model=PPO.load(path,env=venv,device="cpu",seed=job.seed,**kwargs)
    else:
        original=stored
        model=PPO("MlpPolicy",venv,device="cpu",policy_kwargs=original.policy_kwargs,seed=job.seed,**kwargs)
        source=original.policy.state_dict()
        target=model.policy.state_dict()
        for name,w in target.items():
            v=source[name]
            if w.shape==v.shape:
                w.copy_(v)
            else:
                if w.ndim!=2 or w.shape[1]!=33 or v.shape[1]!=32:
                    raise ValueError(f"Unsupported actor expansion {name}")
                w.zero_()
                w[:,:32].copy_(v)
        model.policy.load_state_dict(target)
        probe=np.random.default_rng(1244311).uniform(-1.,1.,(72,32)).astype(np.float32)
        np.testing.assert_allclose(original.predict(probe,deterministic=True)[0],
            model.predict(np.c_[probe,np.ones(len(probe),dtype="f")],deterministic=True)[0],rtol=0,atol=3e-6)
    with torch.no_grad():
        model.policy.log_std.fill_(p["log_std"])
    model.policy.optimizer=model.policy.optimizer_class(model.policy.parameters(),lr=p["learning_rate"],**model.policy.optimizer_kwargs)
    return model


def assess(model,job,split,seconds=10.):
    rows=[]
    for task in "ABC":
        # Keep a signed pair plus two distinct poses; validation stays independent.
        scenarios=cases(split,task)
        selection={"A":(0,1,2,3),"B":(1,2,5,6),"C":(0,1,2,3)}[task]
        envs=[]
        states=[]
        raw={}
        outcomes={}
        for i in selection:
            p,h,v,_,status=inital_state(job.domain,scenarios[i],job.seed,task,get_guard(PREVIOUS),{},"planar",job.group)
            raw[i]=[]
            outcomes[i]=status
            if status=="handover":
                env=ZeroEnv(job.domain,job.seed,job.observation,job.reward)
                states.append(env.attach(p,h,v,seconds))
                envs.append((i,env))
        for _ in range(round(seconds/DT)):
            if not envs:break
            actions=predict(model,np.asarray(states))
            care=[]
            next_obs=[]
            for (i,e),u in zip(envs,actions):
                obs,_,end,cut,info=e.step(u)
                raw[i].append((info["body_speed"],np.degrees(info["pitch_error"]),info["strict_support"]))
                if end or cut:
                    outcomes[i]=info["reason"]
                else:
                    care.append((i,e))
                    next_obs.append(obs)
            envs,states=care,next_obs
        for i,a in raw.items():
            success=outcomes[i]=="time_limit"
            if a:
                array=np.asarray(a)
                speed,pitch,strict=array[-250:].T
                vr,pr=rms(speed),rms(pitch)
            else:
                vr,pr=3.,90.
            rows.append(dict(task=task,case=i,support=success,low=success and vr<=.10 and pr<=3,
                             high=success and vr<=.05 and pr<=3,v_rms=vr,pitch_rms=pr))
    df=pd.DataFrame(rows)
    return {"mean_support":float(df.support.mean()),"mean_low":float(df.low.mean()),"mean_high":float(df.high.mean()),
         "median_rms":float(df.v_rms.median()),**{f"{t}_{m}":float(df[df.task.eq(t)][m].mean()) for t in "ABC" for m in ("support","low")}}


class Track(BaseCallback):
    def __init__(self,job,dest,start):
        super().__init__()
        self.job,self.dest,self.start=job,dest,start
        self.interval=spec()["ppo"]["validation_interval"]
        self.next=(start//self.interval+1)*self.interval
        self.rows=[]
        self.prior_counts={}
        counter=dest/"resume_counter.json"
        if start and counter.exists():
            self.prior_counts=load_config(counter).get("counts",{})
        self.best=(0.,0.,0.,-np.inf)
        self.best_support=-1.
        self.best_low=-1.
        self.stage=0
        self.clock=perf_counter()
        self.episodes=[]
        path=self.dest/"validation.csv"
        if start and path.exists():
            self.rows=pd.read_csv(path).to_dict("records")
            valid=[r for r in self.rows if r["step"]>0]
            if valid:
                self.best=max(self.rank(r) for r in valid)
                self.best_support=max(r["mean_support"] for r in valid)
                self.best_low=max(r["mean_low"] for r in valid)

    @staticmethod
    def rank(metrics):
        # The mandatory capture/support floor, then complete low-speed quality.
        return (float(metrics["C_support"]>=.75 and metrics["mean_support"]>=.83),
                metrics["mean_low"] if metrics["mean_support"]>=.83 else metrics["mean_support"],
                metrics["mean_support"],-metrics["median_rms"])

    def _on_training_start(self):
        if not self.start:
            self.model.save(self.dest/"initial")
        self.stage=int(np.searchsorted(spec()["curriculum"]["boundaries"],self.start,side="right"))
        self.training_env.env_method("set_stage",self.stage)
        if not self.start:self.validate(0,False)

    def counters(self):
        values=self.training_env.get_attr("tally")
        return {k:sum(row[k] for row in values)+self.prior_counts.get(k,0) for k in values[0]}

    def validate(self,step,can_select=True):
        split="development" if self.job.group.startswith("pilot") else "validation"
        performance=assess(self.model,self.job,split)
        counts=self.counters()
        if can_select:
            score=self.rank(performance)
            if score>self.best:
                self.best=score
                self.model.save(self.dest/"validation_best")
            if performance["mean_support"]>self.best_support:
                self.best_support=performance["mean_support"]
                self.model.save(self.dest/"best_support")
            if performance["mean_low"]>self.best_low:
                self.best_low=performance["mean_low"]
                self.model.save(self.dest/"best_low_speed")
            # The same boundaries apply to every group. Validation measures the achieved
            # skills and records any transition below the nominal support threshold.
            desired=int(np.searchsorted(spec()["curriculum"]["boundaries"],step,side="right"))
            if desired!=self.stage:
                self.stage=desired
                self.training_env.env_method("set_stage",desired)
        self.rows.append(dict(step=step,course=self.stage,validated_support_floor=performance["mean_support"]>=.83,
                              **performance,**counts,elapsed_s=perf_counter()-self.clock))
        pd.DataFrame(self.rows).to_csv(self.dest/"validation.csv",index=False)
        print(self.job.group,self.job.domain,self.job.seed,step,
              f"support={performance['mean_support']:.2f} low={performance['mean_low']:.2f} rms={performance['median_rms']:.4f}",flush=True)

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                self.episodes.append(dict(tick=self.num_timesteps,return_=info["episode"]["r"],length=info["episode"]["l"],
                    reason=info["reason"],**info["zero_reward"]))
        return True

    def _on_rollout_start(self):
        if self.num_timesteps>=self.next:
            self.validate(self.num_timesteps)
            self.model.save(self.dest/"resume")
            write_json(self.dest/"resume_counter.json",{"counts":self.counters()})
            self.next+=self.interval

    def _on_rollout_end(self):
        if self.episodes:
            p=self.dest/"episodes.csv"
            pd.DataFrame(self.episodes).to_csv(p,mode="a",header=not p.exists(),index=False)
            self.episodes.clear()

    def _on_training_end(self):
        self.validate(self.num_timesteps)
        self.model.save(self.dest/"final")
        counts=self.counters()
        r={}
        for t in self.training_env.get_attr("reward_totals"):
            for k,v in t.items():r[k]=r.get(k,0.)+v
        initial=self.job.override_actor or actor_path("Z0",self.job.seed)
        json_job={**asdict(self.job),"override_actor":str(self.job.override_actor) if self.job.override_actor else None}
        write_json(self.dest/"run.json",{**json_job,"zero_target":0.,"initial_actor":digest(initial),
            "actuator_sha":digest(DOMAINS[self.job.domain]) if DOMAINS[self.job.domain] else self.job.domain,
            "initial_historical_steps":PPO.load(initial,device="cpu").num_timesteps,"steps":self.num_timesteps,
            "wall_s":perf_counter()-self.clock,"physics_substeps":10*(self.num_timesteps+counts["prefix_ticks"]),
            "reward_totals":r,"curriculum_tally":counts,
            "validation_best":digest(self.dest/"validation_best.zip")})


def train(job):
    dest=folder(MODELS/job.group/str(job.seed))
    torch.set_num_threads(1)
    with FileLock(str(dest/"run.lock")):
        if (dest/"run.json").exists():
            prev=load_config(dest/"run.json")
            if prev["steps"]==job.budget:return
            if not job.resume or prev["steps"]>=job.budget:raise ValueError("Incompatible simulation budget")
        if job.budget%(job.envs*spec()["ppo"]["rollout"]):
            raise ValueError("Budget must be divisible by environment count times rollout length")
        with backend(DOMAINS[job.domain]):
            env=DummyVecEnv([lambda j=j:Monitor(ZeroEnv(job.domain,job.seed*101+j,job.observation,job.reward,job.curriculum,
                    job.override_speed,job.override_swing if job.override_swing is not None else job.seed)) for j in range(job.envs)])
            checkpoint=dest/"resume.zip"
            if job.resume and (dest/"final.zip").exists():
                checkpoint=dest/"final.zip"
                if (dest/"run.json").exists():
                    write_json(dest/"resume_counter.json",{"counts":load_config(dest/"run.json")["curriculum_tally"]})
            model=PPO.load(checkpoint,env=env,device="cpu") if job.resume and checkpoint.exists() else init_model(job.override_actor or actor_path("Z0",job.seed),env,job)
            start=int(model.num_timesteps) if job.resume and checkpoint.exists() else 0
            # PPO.load preserves the historical step count for continued policies. The
            # first learning call starts the new formal budget at zero.
            model.set_logger(configure(str(dest),["csv"]))
            model.learn(job.budget-start,callback=Track(job,dest,start),reset_num_timesteps=start==0)
            env.close()


def build_bank(item):
    domain,seed=item
    import gzip,pickle
    with backend(DOMAINS[domain]):
        bank=terminal_bank(domain,seed)
    dest=folder(OUT/"curriculum"/"snapshots")
    with gzip.open(dest/f"{domain}_{seed}.pkl.gz","wb") as f:pickle.dump(bank,f)
    return dict(domain=domain,seed=seed,eligible=len(bank),attempts=36,
        physics_substeps=sum(r[-1] for r in bank)*10,sha256=digest(dest/f"{domain}_{seed}.pkl.gz"))


def study(stage,a,execute):
    p=spec()["ppo"]
    envs=a.num_envs or p["environments"]
    if stage=="braking-curriculum":
        rows=execute(build_bank,list(product(("true","V1","V2"),SEEDS)))
        pd.DataFrame(rows).to_csv(OUT/"curriculum/terminal_inventory.csv",index=False)
        return
    obs="O3"
    if (OUT/"recipe.json").exists():obs=load_config(OUT/"recipe.json")["observation"]
    groups={
        "quick":[("quick","true","O3","R2")],
        "zero-margin-pilot":[("Z7","true",obs,"R3")],
        "reward-pilot":[("pilot_"+o+"_"+r,"true",o,r) for o,r in (("O0","R1"),("O0","R2"),("O2","R2"),("O3","R2"),("O4","R2"))],
        "observation-reward-ablation":[("A00","true","O0","R1"),("A01","true","O0","R2"),("A10","true",obs,"R1"),("A11","true",obs,"R2")],
        "train-true":[("TZ","true",obs,"R2")],"train-v1":[("LZ1","V1",obs,"R2")],
        "train-v2":[("LZ2","V2",obs,"R2")],"train-oracle":[("Z6","true","O4","R2")]
    }[stage]
    budget=a.timesteps or (8192 if stage=="quick" else p["pilot_steps"] if stage in ("reward-pilot","zero-margin-pilot") else p["steps"])
    seeds=(a.seed or 42,) if stage in ("quick","reward-pilot","zero-margin-pilot") else (a.seed,) if a.seed else SEEDS
    if not (OUT/"physics/braking_episodes.csv").exists() and stage!="quick":
        raise RuntimeError("Run the physical braking and static feasibility audit before PPO")
    execute(train,[Job(g,a.actuator or d,seed,a.observation_mode or o,a.reward_mode or r,budget,envs,a.curriculum or "mixed",
                       a.initial_velocity,a.swingup_seed,a.checkpoint or (actor_path("TZ",seed) if g=="Z7" else None),a.resume) for seed in seeds for g,d,o,r in groups])
    if stage=="reward-pilot":
        result=[]
        for g,d,o,r in groups:
            x=pd.read_csv(MODELS/g/str(seeds[0])/"validation.csv")
            for row in x.to_dict("records"):result.append(dict(group=g,observation=o,reward=r,**row))
        df=pd.DataFrame(result)
        df.to_csv(folder(OUT/"reward_pilot")/"diagnostics.csv",index=False)
        deploy=df[df.observation.isin(["O2","O3"]) & df.step.gt(0)]
        best=max(deploy.to_dict("records"),key=Track.rank)
        write_json(OUT/"recipe.json",dict(observation=best["observation"],reward="R2",critic="inherit",gamma=p["gamma"],
                   selection="independent development deterministic support floor then low-speed success; observer O2/O3 only"))
