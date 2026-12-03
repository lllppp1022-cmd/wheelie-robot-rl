"""Execute the registered study by stage and retain evidence on failed gates."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path
from shutil import which
import platform
import subprocess
from time import perf_counter

import mujoco
import numpy as np
import pandas as pd
import stable_baselines3
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from .common import GROUPS, MODELS, OUT, ROOT, SEEDS, atomic_csv, config, read, record_paths, state, write_json
from .curriculum import CourseEnv, goal_range
from .evaluation import freeze_evaluation
from .parents import freeze, goal_expansion, inherited_goal_sensitivity, reproduce, source
from .training import Job, train


def parallel(fn, items, workers):
    if workers==1 or len(items)<=1:
        return [fn(i) for i in items]
    with ProcessPoolExecutor(max_workers=min(workers,len(items))) as pool:
        return list(pool.map(fn,items,chunksize=1))


def train_worker(item):
    job,resume=item
    return train(job,skip=resume)


def resources():
    dest=OUT/"resources.json"
    gpu=which("nvidia-smi")
    board_info=subprocess.check_output([gpu,"--query-gpu=name,memory.total","--format=csv,noheader"],
                                      text=True).strip() if gpu else None
    if dest.is_file():
        original=read(dest)
        if original.get("nvidia_board")!=board_info:
            write_json(dest,dict(original,nvidia_board=board_info))
        return
    data=dict(nvidia_board=board_info,cpu=platform.processor(),cuda_available=torch.cuda.is_available(),torch=torch.__version__,
              mujoco=mujoco.__version__,sb3=stable_baselines3.__version__,throughput=[])
    if platform.system()=="Windows":
        command="Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress"
        from json import loads
        data["cpu_info"]=loads(subprocess.check_output(["powershell","-NoProfile","-Command",command]).decode())
        command="Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Json -Compress"
        data["graphics_info"]=loads(subprocess.check_output(["powershell","-NoProfile","-Command",command]).decode())
    for count in (1,4,8):
        vec=DummyVecEnv([lambda x=x:CourseEnv("true",442+x,"Z-Star","direct") for x in range(count)])
        try:
            vec.reset()
            t=perf_counter()
            for _ in range(350):
                vec.step(np.zeros((count,1),dtype=np.float32))
            data["throughput"].append(dict(environments=count,ticks_per_second=350*count/(perf_counter()-t)))
        finally:
            vec.close()
    write_json(dest,data)


def make_job(group,seed,budget,args,mode,domain="true",noise=None):
    p,c=GROUPS[group]
    defaults=config()["training"]
    if args.initialization and args.initialization!=p or args.curriculum and args.curriculum!=c:
        return None
    if args.group and args.group!=group or args.seed is not None and args.seed!=seed:
        return None
    if args.actuator and args.actuator!=domain:
        return None
    cases=dict(timesteps=args.timesteps,num_envs=args.num_envs,log_std=args.log_std,
               parent_seed=args.parent_seed,checkpoint=args.checkpoint)
    if mode=="formal" and any(value is not None for value in cases.values()):
        mode="custom"
    return Job(group,p,c,seed,args.timesteps or budget,args.num_envs or defaults["envs"],
               float(args.log_std if args.log_std is not None else defaults["log_std"] if noise is None else noise),
               domain,mode,args.parent_seed,args.checkpoint)


def launch(jobs,args):
    return parallel(train_worker,[(j,args.skip_completed) for j in jobs if j is not None],args.workers)


def ledger():
    rows=[]
    for path in sorted(MODELS.glob("*/*/*/run.json")):
        r=read(path)
        rows.append(dict(mode=r["mode"],group=r["group"],parent=r["parent"],parent_seed=r["lineage"]["parent_seed"],
            continuation_seed=r["seed"],actuator=r["domain"],initial_log_std=r["log_std"],actual_ppo_steps=r["step"],
            training_budget=r["budget"],selected_step=r["best_at"],frozen_prefix_steps=r["frozen_prefix_steps"],
            evaluation_steps=r["evaluation_steps"],physics_substeps=r["physics_substeps"],
            historical_parent_selected_steps=r["lineage"]["selected_steps"],
            historical_parent_inherited_steps=r["lineage"]["historical_inherited_steps"],
            historical_parent_budget=r["lineage"]["historical_budget"],wall_s=r["wall_s"],sha=r["weights_sha256"]))
    if rows:
        atomic_csv(pd.DataFrame(rows),OUT/"training_budget_ledger.csv")
    return rows


def training_stage(stage,args):
    cfg=config()["training"]
    dev=config()["development_seed"]
    if stage=="quick":
        jobs=[make_job(g,dev,cfg["quick"],args,"quick") for g in GROUPS]
    elif stage=="low-noise-pilot":
        jobs=[]
        for g,n in product(("GC2","GC4"),(-2.5,-1.5)):
            job=make_job(g,dev,cfg["noise_pilot"],args,"exploration",noise=n)
            if job:
                from dataclasses import replace
                jobs.append(replace(job,group=f"{job.group}-std{n:+.1f}"))
    elif stage=="curriculum-pilot":
        jobs=[make_job(g,dev,cfg["pilot"],args,"pilot") for g in GROUPS]
    elif stage=="train-ablation":
        if len(record_paths("pilot"))<6 or len(record_paths("exploration"))<4:
            state(stage,"BLOCKED","The six development courses and the paired exploration contrast must complete first.")
            return
        compatibility=OUT/"goal_expansion"/"summary.csv"
        evidence=OUT/"parent_reproduction"/"summary.csv"
        if not (compatibility.exists() and evidence.exists()):
            state(stage,"BLOCKED","Historical parent replay and actual observation equivalence are required.")
            return
        rows=pd.read_csv(compatibility)
        if len(rows)!=7 or not (rows.max_abs<=1e-6).all():
            state(stage,"BLOCKED","Frozen initialization equivalence failed.")
            return
        write_json(OUT/"formal_protocol.json",dict(config=config(),groups=GROUPS,
            inherited={p:source(p) for p,_ in GROUPS.values()},
            rule="Run all 18 cells regardless of development success once engineering checks pass.",
            exploration_selection="Common initial log_std=-2.5 as preregistered; paired exploration pilot remains diagnostic.",
            stage_boundary="Start new legal episodes on rollout boundaries; same final 262144-step distribution."))
        jobs=[make_job(g,s,cfg["formal"],args,"formal") for g,s in product(GROUPS,SEEDS)]
    else:
        from .assessment import qualified_group
        choice=qualified_group()
        if not choice:
            state(stage,"NOT RUN","The independent True single-Actor and three-seed gates were not reached.")
            return
        domain="V1" if stage=="train-v1" else "V2"
        jobs=[make_job(choice,s,cfg["formal"],args,f"transfer_{domain}",domain=domain) for s in SEEDS]
    results=launch(jobs,args)
    ledger()
    for mode in sorted({j.mode for j in jobs if j is not None}):
        entries=[read(p) for p in record_paths(mode)]
        flat=[{key:r[key] for key in ("group","parent","course","domain","seed","log_std","step","best_at")}|
              {("parent_rate" if k=="parent" else k):v for k,v in r["development"].items()} for r in entries]
        if flat:
            atomic_csv(pd.DataFrame(flat),OUT/"training"/f"{mode}.csv")
    if stage=="train-ablation":
        n=len(record_paths("formal"))
        state(stage,"PASS" if n==18 else "PARTIAL",f"{n}/18 registered equal-budget training units finished.")
    return results


def dispatch(stage,args):
    if stage=="freeze":
        freeze(args.skip_completed)
        freeze_evaluation()
        resources()
    elif stage=="parent-reproduction":
        reproduce(args.skip_completed)
    elif stage=="goal-expansion":
        goal_expansion(args.skip_completed)
        inherited_goal_sensitivity()
    elif stage in ("quick","low-noise-pilot","curriculum-pilot","train-ablation","train-v1","train-v2"):
        training_stage(stage,args)
    elif stage in ("test","render","report"):
        from .delivery import deliver
        deliver(stage,args)
    else:
        from .assessment import assess
        assess(stage,args)
