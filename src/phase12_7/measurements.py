"""Dynamic response metrics derived from logged commands, contact and progress."""
import numpy as np
import pandas as pd
import subprocess
import torch
import mujoco
import stable_baselines3
from ..phase12_5ar.common import atomic_csv,write_json
from .baseline import OUT

def response(time,velocity,position,target):
    t=np.asarray(time)-time.iloc[0];v=np.asarray(velocity);x=np.asarray(position)
    tol=.08 if abs(target)>.4 else .06 if abs(target)>.2 else .03 if abs(abs(target)-.10)<1e-5 else .05
    good=abs(v-target)<=tol
    hits=np.flatnonzero(np.convolve(good.astype(int),np.ones(50),"valid")==50) if len(v)>=50 else []
    cross=np.flatnonzero(v*np.sign(v[0])<=0) if abs(v[0])>.03 else []
    i=int(hits[0]) if len(hits) else None
    direction=np.sign(target-v[0])
    return dict(overshoot=max(0.,max((v-target)*direction)),settle_s=t[i] if i is not None else None,
                first_crossing_s=t[cross[0]] if len(cross) else None,brake_distance_m=abs(x[i]-x[0]) if target==0. and i is not None else None,
                cumulative_distance_m=sum(abs(np.diff(x))),net_distance_m=x[-1]-x[0],signed_bias=np.mean(v[-150:]-target),
                tail_rmse=np.sqrt(np.mean((v[-150:]-target)**2)),ticks=len(t),tolerance=tol)

def build():
    rows=[]
    for folder in sorted((OUT/"replays").glob("*")):
        if not (folder.name.startswith("nine_") or folder.name.startswith("speed_")):continue
        d=pd.read_csv(folder/"trace.csv.gz");index=(d.target_velocity.diff().abs().fillna(1)>.0001).cumsum()
        for i,q in d.groupby(index):
            rows.append(dict(record=folder.name,segment=i,goal=q.target_velocity.iloc[0],**response(q.time,q.actual_velocity,q.base_position_x,q.target_velocity.iloc[0])))
    atomic_csv(pd.DataFrame(rows),OUT/"velocity/maneuver_metrics.csv")
    hw=subprocess.check_output(["powershell","-NoProfile","-Command","(Get-CimInstance Win32_Processor).Name"],text=True).strip()
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],text=True).strip()
    write_json(OUT/"resources.json",dict(cpu=hw,gpu=gpu,torch=torch.__version__,mujoco=mujoco.__version__,sb3=stable_baselines3.__version__,cuda=torch.cuda.is_available()))
