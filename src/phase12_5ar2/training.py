"""PPO jobs with matched conditions and exact rollout-boundary continuation."""
from dataclasses import asdict, dataclass
from io import BytesIO
import pickle
import random
from time import perf_counter
from zipfile import ZipFile

from filelock import FileLock
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from ..phase12_5ar.common import DOMAINS, backend
from ..phase12_5ar.training import atomic_model
from .common import MODELS, PARENT_GOAL, atomic_csv, config, digest, read, write_json
from .curriculum import CourseEnv, course_stage
from .evaluation import rank, validation
from .parents import initialize, source


@dataclass(frozen=True)
class Job:
    group: str
    parent: str
    course: str
    seed: int
    budget: int
    environments: int
    log_std: float = -2.5
    domain: str = "true"
    mode: str = "formal"
    parent_seed: int | None = None
    checkpoint: str | None = None

    @property
    def target(self):
        return PARENT_GOAL[self.parent]

    @property
    def dest(self):
        return MODELS / self.mode / self.group / str(self.seed)


ENV_TRANSIENT=("initial","stage","steps","first_state_label","tally","reward_totals","physics_steps",
               "command_hist","episode_hist","episode_reward","episode_counter","program","horizon","targets",
               "history","estimator","previous_velocity","previous")
VEC_TRANSIENT=("buf_obs","buf_dones","buf_rews","buf_infos","reset_infos","_seeds","_options")


def capture_random(vec):
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                action_space=vec.action_space.np_random.bit_generator.state)


def restore_random(vec,snapshot):
    random.setstate(snapshot["python"])
    np.random.set_state(snapshot["numpy"])
    torch.set_rng_state(snapshot["torch"])
    vec.action_space.np_random.bit_generator.state=snapshot["action_space"]


def snapshot(vec):
    return dict(vector={key:getattr(vec,key) for key in VEC_TRANSIENT},rng=capture_random(vec),
        envs=[dict(active={key:getattr(env,key) for key in ENV_TRANSIENT}, plant=env.plant.get_state(),
                   rng=env.np_random.bit_generator.state, command_rng=env.command_rng.bit_generator.state)
              for env in vec.envs])


def restore(vec,saved):
    for env,data in zip(vec.envs,saved["envs"],strict=True):
        env.plant=env.base
        env.plant.set_state(data["plant"])
        env.__dict__.update(data["active"])
        # BalanceEnv snapshots retain the physical tick but omit the episode
        # deadline. Causal-prefix ticks precede the current velocity program.
        env.plant.limit=env.plant.k-env.steps+env.horizon
        env.np_random.bit_generator.state=data["rng"]
        env.command_rng.bit_generator.state=data["command_rng"]
    for key,value in saved["vector"].items():
        setattr(vec,key,value)
    restore_random(vec,saved["rng"])


def archive_resume(path,model,vec,control):
    blob=BytesIO()
    model.save(blob)
    joined=path.with_suffix(".tmp.zip")
    with ZipFile(joined,"w") as out:
        out.writestr("policy.zip",blob.getvalue())
        out.writestr("environment.pkl",pickle.dumps(snapshot(vec),protocol=5))
        out.writestr("ledger.pkl",pickle.dumps(control,protocol=5))
    joined.replace(path)


def load_resume(path,vec):
    with ZipFile(path) as bundle:
        model=PPO.load(BytesIO(bundle.read("policy.zip")),env=vec,device="cpu",force_reset=False)
        restore(vec,pickle.loads(bundle.read("environment.pkl")))
        ledger=pickle.loads(bundle.read("ledger.pkl"))
    if model.num_timesteps!=ledger["step"] or model._last_obs is None:
        raise ValueError("Inconsistent PPO resume bundle")
    return model,ledger


def gradient_diagnostic(model):
    """Measure per-sign gradients of the actual on-policy PPO policy surrogate."""
    buffer=model.rollout_buffer
    obs=torch.tensor(buffer.observations.reshape(-1,34))
    actions=torch.tensor(buffer.actions.reshape(-1,1))
    labels=obs[:,-1]
    advantages=torch.tensor(buffer.advantages.reshape(-1))
    advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
    _,lp,_=model.policy.evaluate_actions(obs,actions)
    old=torch.tensor(buffer.log_probs.reshape(-1))
    ratio=(lp-old).exp()
    clip=float(model.clip_range(1.))
    surrogate=torch.minimum(advantages*ratio,advantages*ratio.clip(1-clip,1+clip))
    params=[p for k,p in model.policy.named_parameters() if k.startswith(("mlp_extractor.policy_net","action_net"))]
    vectors={}
    for name,mask in (("negative",labels<-.02),("zero",abs(labels)<=.02),("positive",labels>.02)):
        indices=torch.nonzero(mask).flatten()
        if len(indices)>=16:
            indices=indices[:512]
            v=torch.autograd.grad(-surrogate[indices].mean(),params,retain_graph=True)
            vectors[name]=torch.cat([x.flatten() for x in v]).detach()
    return {a+"_"+b:float(torch.nn.functional.cosine_similarity(vectors[a],vectors[b],dim=0))
            for a,b in (("negative","zero"),("negative","positive"),("zero","positive"))
            if a in vectors and b in vectors}


class Tracker(BaseCallback):
    def __init__(self,job,ledger):
        super().__init__()
        self.job=job
        self.ledger=ledger
        self.events=list(ledger.get("events",[]))
        self.best=tuple(ledger.get("best",[]))
        self.best_at=ledger.get("best_at",0)
        self.stage=ledger.get("stage",0)
        self.archive_step=ledger.get("step",-1)
        self.evaluation_steps=ledger.get("evaluation_steps",0)
        self.action_count=ledger.get("action_count",0)
        self.clipped=ledger.get("clipped",0)
        self.dead=ledger.get("dead",0)
        self.action_sum=ledger.get("action_sum",0.)
        self.action_squares=ledger.get("action_squares",0.)
        self.effective_min=ledger.get("effective_min",0.)
        self.effective_max=ledger.get("effective_max",0.)
        self.started=perf_counter()

    def archive(self):
        step=self.num_timesteps
        if step==self.archive_step:
            return
        self.archive_step=step
        dest=self.job.dest
        if step in (*config()["checkpoints"],self.job.budget):
            stable=capture_random(self.training_env)
            try:
                rows,metrics,count=validation(self.model,self.job.domain,self.job.target,"validation")
                self.evaluation_steps+=count
            finally:
                restore_random(self.training_env,stable)
            atomic_csv(rows,dest/f"validation_{step}.csv")
            if not self.best or rank(metrics)>self.best:
                self.best,self.best_at=rank(metrics),step
                atomic_model(self.model,dest/"validation_best.zip")
            atomic_model(self.model,dest/("initial.zip" if step==0 else f"{step}.zip"))
            grad=gradient_diagnostic(self.model) if step in (131072,262144) and self.job.mode in ("pilot","formal") else {}
            log_std=float(self.model.policy.log_std.detach().item())
            empirical_std=(max(0.,self.action_squares/self.action_count-
                         (self.action_sum/self.action_count)**2)**.5 if self.action_count else None)
            diag=dict(step=step,stage=self.stage,log_std=log_std,
                policy_std=float(np.exp(log_std)),policy_entropy=float(.5*np.log(2*np.pi*np.e)+log_std),
                sampled_action_std=empirical_std,
                clip_action=self.clipped/max(1,self.action_count),deadzone=self.dead/max(1,self.action_count),
                effective_min=self.effective_min,effective_max=self.effective_max,
                gradient_cosine=grad,**metrics)
            self.events.append(diag)
            write_json(dest/"validation_log.json",self.events)
            print(self.job.mode,self.job.group,self.job.seed,step,metrics,flush=True)
        if step%32768==0 or step==self.job.budget:
            elapsed=perf_counter()-self.started+self.ledger.get("elapsed_s",0.)
            state=dict(events=self.events,step=step,stage=self.stage,best=self.best,best_at=self.best_at,
                       evaluation_steps=self.evaluation_steps,action_count=self.action_count,
                       clipped=self.clipped,dead=self.dead,action_sum=self.action_sum,
                       action_squares=self.action_squares,effective_min=self.effective_min,
                       effective_max=self.effective_max,elapsed_s=elapsed)
            archive_resume(dest/"resume_bundle.zip",self.model,self.training_env,state)
            write_json(dest/"resume.json",state)

    def _on_rollout_start(self):
        if self.num_timesteps%32768==0:
            self.archive()
        stage=course_stage(self.num_timesteps)
        if stage!=self.stage:
            self.stage=stage
            self.training_env.env_method("stage_set",stage)
            # Open a new training episode at each registered rollout boundary
            # so S5 has exactly the same target law for all 262,144 samples.
            self.model._last_obs=self.training_env.reset()
            self.model._last_episode_starts=np.ones(self.training_env.num_envs,dtype=bool)

    def _on_step(self):
        actions=self.locals["actions"]
        self.action_count+=actions.size
        raw=actions.astype(np.float64,copy=False)
        self.action_sum+=float(raw.sum())
        self.action_squares+=float(np.square(raw).sum())
        self.clipped+=int(np.count_nonzero(abs(actions)>1))
        self.dead+=int(np.count_nonzero(abs(actions)<=.06))
        for env in self.training_env.envs:
            effective=getattr(env.plant.robot.actuator,"effective",None)
            if effective is not None:
                self.effective_min=min(self.effective_min,float(effective.min()))
                self.effective_max=max(self.effective_max,float(effective.max()))
        return True

    def _on_training_end(self):
        self.archive()


def combined(vec,key):
    totals={}
    for env in vec.envs:
        for label,value in getattr(env,key).items():
            totals[label]=totals.get(label,0)+value
    return totals


def train(item,skip=True):
    job=item
    torch.set_num_threads(1)
    dest=job.dest
    dest.mkdir(parents=True,exist_ok=True)
    with FileLock(str(dest/"run.lock")),backend(DOMAINS[job.domain]):
        manifest=asdict(job)
        existing=read(dest/"job.json")
        if existing is not None and existing!=manifest:
            raise ValueError(f"Existing job has different settings at {dest}")
        if skip and (dest/"run.json").is_file():
            return str(dest/"run.json")
        if job.budget%(job.environments*config()["training"]["rollout"]):
            raise ValueError("Training budget must be a whole number of rollouts")
        lineage=source(job.parent,job.parent_seed)
        if job.checkpoint:
            from pathlib import Path
            supplied=Path(job.checkpoint).resolve()
            if digest(supplied)!=lineage["sha"]:
                raise ValueError("Checkpoint must match the registered parent and seed")
        write_json(dest/"job.json",manifest)
        write_json(dest/"lineage.json",lineage)
        vec=DummyVecEnv([lambda i=i:CourseEnv(job.domain,job.seed+127*i,job.parent,job.course)
                         for i in range(job.environments)])
        try:
            resume=dest/"resume_bundle.zip"
            if skip and resume.exists():
                model,ledger=load_resume(resume,vec)
            else:
                _,model=initialize(lineage,vec,job.seed,job.log_std)
                ledger={}
            initial=model.num_timesteps
            model.set_logger(configure(str(dest/f"log_{initial}"),["csv"]))
            tracker=Tracker(job,ledger)
            if initial<job.budget:
                model.learn(job.budget-initial,reset_num_timesteps=False,callback=tracker)
            atomic_model(model,dest/"final.zip")
            checkpoint=dest/"validation_best.zip"
            best=PPO.load(checkpoint,device="cpu")
            evaluated,metrics,development_steps=validation(best,job.domain,job.target,"development")
            atomic_csv(evaluated,dest/"development.csv")
            saved=read(dest/"resume.json")
            physical=sum(x.physics_steps for x in vec.envs)
            budget=dict(step=model.num_timesteps,physics_substeps=10*physical,
                        frozen_prefix_steps=physical-model.num_timesteps,
                        evaluation_steps=saved["evaluation_steps"]+development_steps)
            write_json(dest/"training_distribution.json",dict(steps=combined(vec,"command_hist"),
                                                             sampled_knots=combined(vec,"episode_hist")))
            write_json(dest/"run.json",dict(manifest|budget,development=metrics,validation=saved["events"],
                best_at=saved["best_at"],wall_s=saved["elapsed_s"],weights_sha256=digest(checkpoint),lineage=lineage,
                curriculum_boundary_policy="Start fresh legal training episodes at a registered rollout boundary",
                vec_normalize="none; frozen observation encoding"))
        finally:
            vec.close()
    return str(dest/"run.json")
