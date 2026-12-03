import json,platform,shutil,subprocess,time
from itertools import product
import numpy as np
import pandas as pd
import mujoco,torch,stable_baselines3
from ..phase12_5ar.common import write_json,atomic_csv
from .common import OUT,MODELS,ROOT,read
from .environment import Motion
def resources():
    old=read(ROOT/"results/phase12_5ar2/resources.json")
    rates={}
    for n in (4,8):
        envs=[Motion("A-True-Error") for i in range(n)]
        for i,e in enumerate(envs):e.reset(seed=734+i)
        t=time.perf_counter()
        for _ in range(100):
            for e in envs:
                _,_,done,cut,_=e.step([0.])
                if done or cut:e.reset()
        rates[str(n)]=n*100/(time.perf_counter()-t)
    write_json(OUT/"resources.json",dict(cpu=old["cpu_info"],gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],text=True).strip() if shutil.which("nvidia-smi") else None,
        cuda=torch.cuda.is_available(),torch=torch.__version__,mujoco=mujoco.__version__,sb3=stable_baselines3.__version__,
        sequential_vector_physics_ticks_per_second=rates))
def ledger():
    rows=[]
    for path in sorted(MODELS.glob("*/*/*/run.json")):
        r=read(path)
        r.pop("validation",None)
        rows.append(r)
    if rows:atomic_csv(pd.DataFrame(rows),OUT/"training_budget_ledger.csv")
    return pd.DataFrame(rows)
def feasibility():
    from .experiments import trial
    from .stages import save
    return save("feasibility",[trial("Reference",g=g,v=0.,ticks=800,rep=i) for g,i in product((-.6,-.4,.4,.6),range(2))])
