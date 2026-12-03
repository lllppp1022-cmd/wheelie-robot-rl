"""Train and load the episode-aligned SoftSign wheel predictors."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..experiments import write_json
from .dataset import COL, GROUP_INDEX

BASE_FEATURES=("command","target_history")
LOAD_FEATURES=("pitch","pitch_rate","imu_ax")
FEATURES={"A":(), "B":(), "C":LOAD_FEATURES}
MODEL_DIR={"A":"measured","B":"reference","C":"load_aware"}


def simultaneous(arr, kind, extras=()):
    target = "reference_pre" if kind=="B" else "wheel_speed"
    label = "wheel_ref" if kind=="B" else "wheel_speed_next"
    parts=[arr[:,GROUP_INDEX["command"]],arr[:,GROUP_INDEX[target]]]
    parts.extend(np.repeat(arr[:,COL[key],None],4,axis=1) for key in extras)
    return np.stack(parts,axis=2),arr[:,GROUP_INDEX[label]]


def windows(series, points, stride, times=None):
    """Earliest-to-latest features, with reset-consistent virtual prehistory."""
    if times is None:
        times=np.arange(len(series))
    offsets=np.arange(points-1,-1,-1)*stride
    inds=times[:,None]-offsets[None]
    item=series[np.maximum(inds,0)].transpose(0,2,1,3).copy()
    item[:,:,:,0]*=(inds>=0)[:,None,:]
    return item.reshape(len(times)*series.shape[1],-1)


def matrix(episodes, kind, extras, points, stride):
    xs,ys=[],[]
    for _,arr in episodes:
        seq,y=simultaneous(arr,kind,extras)
        xs.append(windows(seq,points,stride))
        ys.append(y.reshape(-1,1))
    return np.concatenate(xs),np.concatenate(ys)


def network(in_features):
    return nn.Sequential(nn.Linear(in_features,32),nn.Softsign(),
                         nn.Linear(32,32),nn.Softsign(),
                         nn.Linear(32,32),nn.Softsign(),nn.Linear(32,1))


def norm(x,y):
    return {"x_mean": x.mean(0,dtype=np.float64).astype(np.float32),
            "x_scale": np.maximum(x.std(0,dtype=np.float64),1e-4).astype(np.float32),
            "y_mean": float(y.mean(dtype=np.float64)),
            "y_scale": max(float(y.std(dtype=np.float64)),1e-4)}


def episode_digest(episodes):
    digest=hashlib.sha256()
    for meta, arr in episodes:
        digest.update(meta["id"].encode())
        digest.update(np.ascontiguousarray(arr).tobytes())
    return digest.hexdigest()


def model_folder(root, kind):
    return root/"models/phase12_2"/MODEL_DIR[kind]


def fit(root, output, kind, training, validation, seed, protocol, *, name=None,
        points=None, extras=None, cap=100000, epochs=None, resume=None, rollout=0):
    points=protocol["history"] if points is None else points
    stride=protocol["stride"]
    extras=tuple(FEATURES[kind] if extras is None else extras)
    epochs=protocol["epochs"] if epochs is None else epochs
    x,y=matrix(training,kind,extras,points,stride)
    xv,yv=matrix(validation,kind,extras,points,stride)
    norms=norm(x,y)
    torch.manual_seed(seed)
    model=network(x.shape[1])
    if resume:
        prior=torch.load(resume,map_location="cpu",weights_only=True)
        if prior["config"]["kind"] != kind or prior["config"]["points"] != points or prior["config"]["stride"] != stride or tuple(prior["config"]["extras"]) != extras:
            raise ValueError("Checkpoint architecture/time convention differs")
        norms={k:np.array(v,dtype=np.float32) if k.startswith("x") else v for k,v in prior["norms"].items()}
        model.load_state_dict(prior["state"])
    xn=torch.from_numpy((x-norms["x_mean"])/norms["x_scale"])
    yn=torch.from_numpy((y-norms["y_mean"])/norms["y_scale"])
    xvn=torch.from_numpy((xv-norms["x_mean"])/norms["x_scale"])
    yvn=torch.from_numpy((yv-norms["y_mean"])/norms["y_scale"])
    settings=dict(kind=kind, points=points, stride=stride, extras=list(extras),seed=seed,
                  epochs=epochs,lr=protocol["lr"],batch=protocol["batch"],sample_hz=50,
                  units={"command":"dimensionless","speed":"rad/s","pitch":"rad","pitch_rate":"rad/s","imu_ax":"m/s^2"},
                  features_at_each_time=[*BASE_FEATURES,*extras], horizon=1, rollout_loss_steps=rollout,
                  train_rows=len(x),validation_rows=len(xv),training_episode_count=len(training),
                  train_content_sha256=episode_digest(training),validation_content_sha256=episode_digest(validation),
                  validation_episode_count=len(validation),samples_per_epoch=min(cap,len(x)))
    opt=torch.optim.Adam(model.parameters(),lr=protocol["lr"]*(.3 if rollout else 1.))
    if resume and not rollout and "optimizer" in prior:
        opt.load_state_dict(prior["optimizer"])
    rng=torch.Generator().manual_seed(seed+99)
    validation_indices=torch.randperm(len(xvn),generator=rng)[:70000]
    roll_data = [simultaneous(arr,kind,extras) for _,arr in training if len(arr)>rollout] if rollout else []
    validation_roll = [simultaneous(arr,kind,extras) for _,arr in validation if len(arr)>rollout] if rollout else []
    roll_rng=np.random.default_rng(seed+159)
    train_rows=[]
    best=float("inf")
    best_state=deepcopy(model.state_dict())
    best_optimizer=deepcopy(opt.state_dict())
    best_epoch=-1
    validation_blocks=make_blocks(validation_roll,rollout,points,stride,roll_rng,160) if rollout else None
    for epoch in range(epochs):
        if rollout:
            indices=torch.randperm(len(xn),generator=rng)[:min(cap,42000)]
        else:
            indices=torch.randperm(len(xn),generator=rng)[:cap]
        total=0.
        for ix in indices.split(settings["batch"]):
            opt.zero_grad()
            loss=(model(xn[ix])-yn[ix]).square().mean()
            loss.backward()
            opt.step()
            total+=loss.item()*len(ix)
        if rollout:
            for _ in range(24):
                blocks=make_blocks(roll_data,rollout,points,stride,roll_rng,40)
                opt.zero_grad()
                loss=roll_loss(model,blocks,norms,points,stride)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
        with torch.no_grad():
            err=(model(xvn[validation_indices])-yvn[validation_indices]).square().mean().item()
            score=err if not rollout else err+float(roll_loss(model,validation_blocks,norms,points,stride))
        train_rows.append(dict(epoch=epoch,training_mse=total/len(indices),validation_mse=err,
                               validation_rmse_rad_s=np.sqrt(err)*norms["y_scale"],selection_score=score))
        if score<best-1e-7:
            best,best_epoch,best_state,best_optimizer=score,epoch,deepcopy(model.state_dict()),deepcopy(opt.state_dict())
        if epoch-best_epoch>=protocol["patience"]:
            break
    name=name or f"{kind.lower()}_seed{seed}"
    where=model_folder(root,kind)
    where.mkdir(parents=True,exist_ok=True)
    output.mkdir(parents=True,exist_ok=True)
    path=where/f"{name}.pt"
    serial={key:value.tolist() if isinstance(value,np.ndarray) else value for key,value in norms.items()}
    metadata={**settings,"best_epoch":best_epoch,"selection_score":best,"checkpoint":str(path.relative_to(root))}
    torch.save({"state":best_state,"norms":serial,"config":metadata,"optimizer":best_optimizer},path)
    metadata["sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(where/f"{name}.json",{**metadata,"normalization":serial})
    pd.DataFrame(train_rows).to_csv(output/f"{name}_loss.csv",index=False)
    print(f"{name}: epochs={len(train_rows)}, best={best_epoch}, selection={best:.6f}",flush=True)
    return path


def make_blocks(sequences, steps, points, stride, rng, size):
    # Each block contains enough input history for every predicted tick. Future target
    # channel values are zeroed and then replaced by differentiable predictions.
    span=(points-1)*stride
    blocks,targets=[],[]
    for i in rng.integers(0,len(sequences),size=size):
        series,y=sequences[int(i)]
        start=int(rng.integers(0,len(series)-steps+1))
        indices=np.arange(start-span,start+steps)
        block=series[indices.clip(0)].copy()
        block[indices<0,:,0]=0.
        block[span+1:,:,1]=0.
        blocks.append(block)
        targets.append(y[start:start+steps])
    return np.asarray(blocks).transpose(0,2,1,3),np.asarray(targets).transpose(0,2,1)


def roll_loss(model, batch, stats, points, stride):
    block,target=map(torch.from_numpy,batch)
    span=(points-1)*stride
    predictions=[]
    mean=torch.from_numpy(stats["x_mean"])
    scale=torch.from_numpy(stats["x_scale"])
    features=block.shape[-1]
    for step in range(target.shape[-1]):
        items=[]
        for idx in range(step,span+step+1,stride):
            fields=block[:,:,idx,:]
            if idx>span:
                fields=torch.cat((fields[:,:,:1],predictions[idx-span-1],fields[:,:,2:]),dim=2)
            items.append(fields)
        x=torch.cat(items,dim=2)
        result=model((x-mean)/scale)
        predictions.append(result*stats["y_scale"]+stats["y_mean"])
    pred=torch.cat(predictions,dim=-1)
    return ((pred-target)/stats["y_scale"]).square().mean()


class Predictor:
    """NumPy inference over the exact frozen PyTorch linear layers."""
    def __init__(self,path):
        bundle=torch.load(path,map_location="cpu",weights_only=True)
        self.config=bundle["config"]
        self.stats=bundle["norms"]
        self.x_mean=np.asarray(self.stats["x_mean"],dtype=np.float32)
        self.x_scale=np.asarray(self.stats["x_scale"],dtype=np.float32)
        self.layers=[(bundle["state"][f"{i}.weight"].numpy().T.copy(),bundle["state"][f"{i}.bias"].numpy().copy())
                     for i in (0,2,4,6)]
        self.features=tuple(self.config["extras"])
        self.points=self.config["points"]
        self.stride=self.config["stride"]
        self.width=2+len(self.features)

    def predict(self, x):
        x=(np.asarray(x,dtype=np.float32)-self.x_mean)/self.x_scale
        for weight,bias in self.layers[:-1]:
            x=x@weight+bias
            x=x/(1.+abs(x))
        w,b=self.layers[-1]
        return (x@w+b).reshape(-1)*self.stats["y_scale"]+self.stats["y_mean"]


class LearnedActuator:
    def __init__(self,predictor,history_mode="predicted",limit=24.):
        self.predictor=predictor
        self.history_mode=history_mode
        self.limit=limit
        self.reset(np.zeros(4))

    def reset(self,initial_measured_wheel_speed):
        p=self.predictor
        self.ring=np.zeros(((p.points-1)*p.stride+1,4,p.width),dtype=np.float32)
        speed=np.array(initial_measured_wheel_speed,dtype=np.float32)
        if p.config["kind"]=="B":
            speed=np.clip(speed,-self.limit,self.limit)
        self.ring[:,:,1]=speed
        self.predicted=speed.copy()
        self.raw=speed.copy()
        self.sensor=np.zeros(len(p.features),dtype=np.float32)
        self.initial=True

    def observe(self, signals):
        self.sensor=np.asarray([signals[key] for key in self.predictor.features],dtype=np.float32)
        if self.initial:
            self.ring[:,:,2:]=self.sensor

    def step(self,command,measured_wheel_speed,dt):
        if not np.isclose(dt,.02,rtol=0,atol=1e-12):
            raise ValueError("Frozen model requires 50 Hz")
        p=self.predictor
        self.ring[:-1]=self.ring[1:]
        self.ring[-1,:,0]=np.clip(command,-1.,1.)
        self.ring[-1,:,1]=self.predicted if self.history_mode=="predicted" else measured_wheel_speed
        self.ring[-1,:,2:]=self.sensor
        self.raw=p.predict(self.ring[::p.stride].transpose(1,0,2).reshape(4,-1))
        self.predicted=np.clip(self.raw,-self.limit,self.limit)
        self.initial=False
        return self.predicted.copy()

    def get_state(self):
        return {key:deepcopy(getattr(self,key)) for key in ("ring","predicted","raw","sensor","initial")}

    def set_state(self,state):
        self.__dict__.update(deepcopy(state))
