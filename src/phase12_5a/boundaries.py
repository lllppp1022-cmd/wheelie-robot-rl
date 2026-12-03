"""Small, preregistered actuator and mechanics boundary probes for the frozen candidate."""
from concurrent.futures import ProcessPoolExecutor
import json

import pandas as pd
import torch

from ..phase12_4_4.common import evaluator
from .common import MODELS, OUTPUT, split_cases, write_json
from .control import fixed
from .evaluation import Trial, run_trials, save_trials

PLANAR_CONDITIONS = ("delay40","delay60","delay100","delay120","dz0.03","dz0.06","mass18","mass22",
                     "com-0.012","com0.012","mu0.80","mu0.90","mu1.00")


def evaluate(item):
    group, obs, checkpoint, layout, condition = item
    torch.set_num_threads(1)
    actor=evaluator(checkpoint)
    ground=split_cases("disturbance","ground",1)[0]
    balance=split_cases("disturbance","boundary-balance",1)[0]
    trials=[Trial(ground,fixed(0),((0,60,0),),"A","natural-zero",60.,True),
            Trial(balance,fixed(.1),((0,60,.1),),"B","supported-+0.10",60.)]
    if layout=="3d":
        trials.append(Trial(balance,fixed(-.1),((0,60,-.1),),"B","supported--0.10",60.))
    key = condition.replace(".", "p")
    root=OUTPUT/"boundaries/runs"/f"{group}_{layout}_{key}"
    if not root.with_suffix(".csv").is_file():
        rows,windows,arrays,prefixes,_,_=run_trials(actor,obs,"true",2026,trials,condition=condition,layout=layout)
        rows.insert(0,"group",group)
        save_trials(root,rows,windows,arrays,prefixes)
        print(group,layout,condition,rows.finished.tolist(),flush=True)
    return pd.read_csv(root.with_suffix(".csv"),dtype={"domain":str})


def run():
    config=json.loads((OUTPUT/"pilot_gate.json").read_text(encoding="utf8"))
    group,obs=config["group"],config["observation"]
    checkpoint=MODELS/group/"2026/validation_best.zip"
    write_json(OUTPUT/"boundaries/protocol.json",dict(planar=list(PLANAR_CONDITIONS),
               spatial=["push10_0.2","push-10_0.2"],strength_s=.2,seed=2026,track=["natural-zero","supported-+0.10"]))
    items=[(group,obs,checkpoint,"planar",c) for c in PLANAR_CONDITIONS]
    items += [(group,obs,checkpoint,"3d",c) for c in ("push10_0.2","push-10_0.2")]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=pd.concat(list(pool.map(evaluate,items)),ignore_index=True)
    rows.to_csv(OUTPUT/"boundaries/summary.csv",index=False)


if __name__=="__main__":
    run()
