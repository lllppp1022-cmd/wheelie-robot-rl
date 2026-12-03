from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.logger import configure
from ..phase12_5ar.common import DOMAINS,backend,evaluator,atomic_csv,digest,write_json
from ..phase12_5ar.training import atomic_model
from .common import MODELS,parent,read
from .environment import Motion,GOALS

def initialize(env,name,seed,checkpoint=None):
    policy=PPO("MlpPolicy",env,seed=seed,device="cpu",n_steps=512,batch_size=256,n_epochs=5,
               gamma=.995,gae_lambda=.95,clip_range=.15,learning_rate=.00010,target_kl=.018,
               policy_kwargs=dict(net_arch=dict(pi=[128,128],vf=[128,128]),log_std_init=-1.6 if name.startswith("SL") else -2.25))
    initial=checkpoint or (None if name.startswith("SL") else parent("Z-Star" if "Compact" in name or "Zero" in name else "V-Plus" if name in ("MT","DR-Fixed") else "GC1"))
    if initial:
        old=evaluator(Path(initial)).policy.state_dict()
        state=policy.policy.state_dict()
        key="mlp_extractor.policy_net.0.weight"
        for k in old:
            if k.startswith(("mlp_extractor.policy_net","action_net")) and k!=key:state[k].copy_(old[k])
        state[key].zero_()
        state[key][:,:32].copy_(old[key][:,:32])
        if old[key].shape[1]==34 and state[key].shape[1]>=34:
            state[key][:,32].copy_(old[key][:,32]*.6/.35)
            state[key][:,33].copy_(old[key][:,33]*.6/.2)
        elif old[key].shape==state[key].shape:state[key].copy_(old[key])
        policy.policy.load_state_dict(state)
    return policy,str(initial) if initial else "random"
def rollout(env,actor,opts,seed=12181,record=False):
    obs,_=env.reset(seed=seed,options=opts)
    rows=[]
    poses=[]
    for k in range(env.horizon):
        u=actor(obs,k,env)
        obs,_,done,cut,info=env.step([u])
        rows.append(dict(info,t=env.tick*.02,u=u))
        if record:poses.append(env.p.robot.data.qpos.copy())
        if done or cut:break
    return pd.DataFrame(rows),np.asarray(poses)
def predict(model):
    return lambda x,k,e:float(model.predict(x,deterministic=True)[0].item())
def validate(env,policy):
    scores=[]
    for i,v in enumerate((-.4,0.,.4)):
        df,_=rollout(env,predict(policy),dict(speed=v,goal=-v,second=-v,ticks=350),seed=1783+i)
        if env.landing:scores.append(float(env.stable>=100)-.1*min(1,env.impulse/50)-.15*abs(df.speed.iloc[-1]))
        else:scores.append(df.strict.sum()/350-float(np.sqrt(((df.speed.tail(75)+v)**2).mean())))
    return float(np.mean(scores))
def train(name,domain="true",seed=1701,budget=262144,nenv=4,checkpoint=None):
    torch.set_num_threads(1)
    dest=MODELS/name/domain/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"run.json").exists() and read(dest/"run.json")["step"]>=budget and (dest/"validation_best.zip").is_file():
        return
    with backend(DOMAINS[domain]):
        vec=DummyVecEnv([lambda i=i:Motion(name,domain,seed+i) for i in range(nenv)])
        val=Motion(name,domain,seed+13001)
        state=read(dest/"progress.json") if (dest/"progress.json").exists() else {}
        if state:
            policy=PPO.load(dest/state["latest"],env=vec,device="cpu")
            origin=state["origin"]
        else:
            policy,origin=initialize(vec,name,seed,checkpoint)
            atomic_model(policy,dest/"initial.zip")
        if budget%(nenv*512):raise ValueError("budget must contain whole rollout batches")
        history=state.get("validation",[])
        best=max((r["score"] for r in history),default=-np.inf)
        clock=time.monotonic()
        while policy.num_timesteps<budget:
            current=policy.num_timesteps
            policy.set_logger(configure(str(dest/f"log_{current}"),["csv"]))
            size=min(131072 if budget>131072 else 65536,budget-current)
            policy.learn(size,reset_num_timesteps=False)
            step=policy.num_timesteps
            score=validate(val,policy)
            file=f"{step}.zip"
            atomic_model(policy,dest/file)
            if score>best:
                best=score
                atomic_model(policy,dest/"validation_best.zip")
            history.append(dict(step=step,score=score))
            write_json(dest/"progress.json",dict(name=name,backend=domain,seed=seed,origin=origin,latest=file,step=step,validation=history))
            print(name,domain,seed,step,score,flush=True)
        atomic_model(policy,dest/"final.zip")
        write_json(dest/"run.json",dict(name=name,backend=domain,seed=seed,step=policy.num_timesteps,
              checkpoint=str(dest/"validation_best.zip"),sha256=digest(dest/"validation_best.zip"),origin=origin,
              validation=history,wall_this_invocation=time.monotonic()-clock))
        vec.close()
        val.close()
