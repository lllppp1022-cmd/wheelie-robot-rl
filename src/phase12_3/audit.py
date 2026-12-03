"""Verify the exact frozen assets and benchmark the actual runtime."""
from hashlib import sha256
from importlib.metadata import version
import platform
from time import perf_counter
import tracemalloc

import numpy as np
import pandas as pd
import torch
from stable_baselines3.common.env_checker import check_env

from ..experiments import write_json
from ..model import ROOT, load_config
from .environment import BalanceEnv, Case, PHASE22, frozen_network


def freeze(out):
    out.mkdir(parents=True,exist_ok=True)
    old=load_config(PHASE22/"baseline_freeze.json")
    b=load_config(PHASE22/"selection/freeze_manifest.json")
    rel=b["checkpoints"]["B"]
    hashes={**old["files_sha256"],rel:b["sha256"]["B"]}
    for key,digest in hashes.items():
        if sha256((ROOT/key).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Prior validated file was changed: {key}")
    for key in ("configs/phase12_2/actuator_true_nominal.yaml","configs/phase12_2/feedback_frozen.yaml",
                "src/phase12_2/actuator.py","src/phase12_2/learning.py",
                "results/phase12_2/selection/freeze_manifest.json"):
        hashes[key]=sha256((ROOT/key).read_bytes()).hexdigest()
    readiness=load_config(PHASE22/"selection/phase12_3_readiness.json")
    data=load_config(PHASE22/"data_audit/audit.json")
    a={"files":hashes,"phase12_2":readiness,"dataset":data,
       "mass":old["mass"],"com":old["com"],"Iyy":old["Iyy"],"equilibrium_deg":old["balance_deg"],
       "wheel_pd":old["wheel_pd"],"B_checkpoint":rel,"B_sha256":b["sha256"]["B"],
       "B_config":frozen_network().config,"B_zero_15s_rad_s":-0.312449,
       "environment":{"platform":platform.platform(),"packages":{p:version(p) for p in
       ("torch","stable-baselines3","gymnasium","mujoco","numpy","pandas","python-docx")},
       "cuda_available":torch.cuda.is_available()}}
    write_json(out/"freeze_manifest.json",a)
    for physics in ("planar","3d"):
        for actuator in ("ideal","learned_reference","true"):
            env=BalanceEnv(actuator,physics)
            obs,info=env.reset(seed=1,options={"case":Case()})
            assert info["initial_rear_gap"]>.18 and info["initial_hull_gap"]>.08
            check_env(env,skip_render_check=True,warn=False)
    return a


def benchmark(out):
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    rows=[]
    for backend in ("ideal","learned_reference","true"):
        for n in (1,8,16,32):
            env=[BalanceEnv(backend,duration=10.) for _ in range(n)]
            for j,e in enumerate(env):
                e.reset(seed=101+j)
            rng=np.random.default_rng(221+n)
            actions=rng.uniform(-.12,.12,((250 if n<=8 else 100),n,1)).astype(np.float32)
            start=perf_counter()
            for block in actions:
                for actor,u in zip(env,block):
                    _,_,done,cut,_=actor.step(u)
                    if done or cut:
                        actor.reset()
            seconds=perf_counter()-start
            rows.append({"actuator":backend,"envs":n,"seconds":seconds,"steps":actions.shape[0]*n,
                         "steps_s":actions.shape[0]*n/seconds})
    pd.DataFrame(rows).to_csv(out/"throughput.csv",index=False)
    net=torch.nn.Sequential(torch.nn.Linear(210,128),torch.nn.Tanh(),torch.nn.Linear(128,128),
                            torch.nn.Tanh(),torch.nn.Linear(128,1))
    opt=torch.optim.Adam(net.parameters(),lr=3e-4)
    infer=[]
    for size in (1,8,16,32):
        x=torch.zeros(size,210)
        with torch.no_grad():
            for _ in range(20):net(x)
            t=perf_counter()
            for _ in range(400):net(x)
            infer.append({"environments":size,"cpu_net_ms":(perf_counter()-t)/400*1000})
    tracemalloc.start()
    x=torch.rand(256,210)
    t=perf_counter()
    for _ in range(150):
        opt.zero_grad();net(x).square().mean().backward();opt.step()
    upd=(perf_counter()-t)/150
    _,peak=tracemalloc.get_traced_memory()
    tracemalloc.stop()
    pd.DataFrame(infer).to_csv(out/"inference.csv",index=False)
    write_json(out/"compute.json",{"single_mlp_adam_step_s":upd,"python_traced_allocation_bytes":peak,
                                   "cuda_available":torch.cuda.is_available(),"torch_threads":torch.get_num_threads(),
                                   "rss": "Use host process statistics for total resident memory"})
    return rows
