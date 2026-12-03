"""Pure PPO continuation with explicit input and action expansion."""
from contextlib import contextmanager
import os
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv
from ..phase12_5ar.common import backend, DOMAINS
from ..phase12_5ar.training import atomic_model
from .core import parent,selected,read,write_json,digest
from .control import Spatial

def expand(old, env, seed):
    if old.observation_space.shape==env.observation_space.shape and old.action_space.shape==env.action_space.shape:
        old.set_env(env)
        old.num_timesteps=0
        old.set_random_seed(seed)
        return old,0.
    model=PPO("MlpPolicy",env,seed=seed,device="cpu",n_steps=512,batch_size=256,n_epochs=5,gamma=.995,
              clip_range=.15,learning_rate=.00008,policy_kwargs=dict(net_arch=dict(pi=[128,128],vf=[128,128]),log_std_init=-2.6))
    a,b=old.policy.state_dict(),model.policy.state_dict()
    for key,value in a.items():
        dest=b[key]
        if dest.shape==value.shape:
            dest.copy_(value)
        elif key in ("mlp_extractor.policy_net.0.weight","mlp_extractor.value_net.0.weight"):
            dest.zero_()
            dest[:,:35].copy_(value[:,:35])
            if value.shape[1]>35:
                offset=dest.shape[1]-(value.shape[1]-35)
                dest[:,offset:].copy_(value[:,35:])
        elif key in ("action_net.weight","action_net.bias","log_std"):
            if key!="log_std":dest.zero_()
            dest[:value.shape[0]].copy_(value)
        else:
            raise ValueError(f"Unmapped PPO parameter {key}")
    model.policy.load_state_dict(b)
    rng=np.random.default_rng(seed)
    x=rng.normal(0,.3,(64,old.observation_space.shape[0])).astype(np.float32)
    y=np.zeros((64,env.observation_space.shape[0]),dtype=np.float32)
    y[:,:35]=x[:,:35]
    if x.shape[1]>35:y[:,-(x.shape[1]-35):]=x[:,35:]
    old_u=old.predict(x,deterministic=True)[0]
    new_u=model.predict(y,deterministic=True)[0]
    err=float(abs(old_u-new_u[:,:old_u.shape[1]]).max())
    if err>1.e-6 or (new_u.shape[1]>old_u.shape[1] and new_u[:,1].any()):
        raise ValueError(f"Deterministic initialization drift: {err}")
    return model,err

def assess(env,model):
    out=[]
    terrains=([None]*3 if env.turn or env.landing_variant or env.planar else [None,env.cases[3],env.cases[-1] if env.dual else env.cases[6]])
    for i,case in enumerate(terrains):
        options=dict(case=case,speed=0. if env.landing_variant else .2,goal=0. if env.landing_variant else .2,ticks=500)
        if env.variant=="Turn-Symmetric": options.update(heading=np.radians((-30,30,45)[i]),yaw_rate=(-.24,.24,.24)[i])
        obs,_=env.reset(seed=128990+i,options=options)
        strict=[];error=[]
        for _ in range(env.horizon):
            act=model.predict(obs,deterministic=True)[0]
            obs,_,done,cut,info=env.step(act)
            strict.append(info["strict"])
            error.append(info["speed"]-info["goal"])
            if done or cut:break
        if env.landing_variant:
            score=float(env.stable>=100 and env.contact_at is not None)-min(1.,env.impulse/40)-float(env.contact_at is None)
        elif env.turn:
            score=sum(strict)/500-abs(info["heading_error"])-.3*np.sqrt(np.mean(np.square(error)))
        else:
            score=sum(strict)/500-np.sqrt(np.mean(np.square(error)))
        out.append(score)
    return float(np.mean(out))

@contextmanager
def exclusive_run(folder):
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"writer.lock").open("a+b") as handle:
        if os.name=="nt":
            import msvcrt
            if not handle.tell():
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def train(name,budget=131072,seed=1281,domain="true",nenv=2,source=None,resume=False,scratch=False,group=None):
    folder=selected(group or name,seed,domain).parent
    with exclusive_run(folder):
        return _train(name,budget,seed,domain,nenv,source,resume,scratch,group)


def _train(name,budget,seed,domain,nenv,source,resume,scratch,group):
    torch.set_num_threads(1)
    dest=selected(group or name,seed,domain).parent
    dest.mkdir(parents=True,exist_ok=True)
    state=read(dest/"progress.json") if (dest/"progress.json").exists() else None
    origin=None if scratch else Path(source or parent(name,seed,domain))
    if state:
        if source is not None and not scratch and state["origin_sha256"]!=digest(origin):raise ValueError("Resume parent changed")
        if state["budget_steps"]>=budget and (dest/"run.json").exists():return
        if not resume:raise ValueError("Resume requires --resume")
    with backend(DOMAINS[domain]):
        vec=DummyVecEnv([lambda i=i:Spatial(name,domain,seed+i) for i in range(nenv)])
        dev=Spatial(name,domain,seed+891)
        if state:
            model=PPO.load(dest/state["latest"],env=vec,device="cpu")
            record=state
        else:
            if origin:
                old=PPO.load(origin,device="cpu",learning_rate=.00006)
                model,err=expand(old,vec,seed)
            else:
                model=PPO("MlpPolicy",vec,seed=seed,device="cpu",n_steps=512,batch_size=256,n_epochs=5,
                          gamma=.995,clip_range=.15,learning_rate=.00008,policy_kwargs=dict(net_arch=dict(pi=[128,128],vf=[128,128])))
                err=None
            atomic_model(model,dest/"initial.zip")
            score=assess(dev,model)
            atomic_model(model,dest/"validation_best.zip")
            record=dict(name=group or name,environment=name,domain=domain,seed=seed,origin=str(origin) if origin else None,
                        origin_sha256=digest(origin) if origin else None,deterministic_init_error=err,
                        validation=[dict(step=0,score=score)],obs=vec.observation_space.shape[0],actions=vec.action_space.shape[0])
        if budget%(model.n_steps*nenv):raise ValueError("Budget must align with rollout length")
        while model.num_timesteps<budget:
            t=model.num_timesteps
            interval=131072 if t>=131072 else 131072-t
            model.set_logger(configure(str(dest/f"log_{t}"),["csv"]))
            model.learn(min(interval,budget-t),reset_num_timesteps=False)
            t=model.num_timesteps
            score=assess(dev,model)
            ck=f"{t}.zip"
            atomic_model(model,dest/ck)
            if score>max(r["score"] for r in record["validation"]):
                atomic_model(model,dest/"validation_best.zip")
            record["validation"].append(dict(step=t,score=score))
            record.update(latest=ck,budget_steps=t)
            write_json(dest/"progress.json",record)
            print(name,domain,seed,t,score,flush=True)
        atomic_model(model,dest/"final.zip")
        best=dest/"validation_best.zip"
        write_json(dest/"run.json",dict(record,sha256=digest(best),checkpoint=str(best)))
        vec.close()
        dev.close()
