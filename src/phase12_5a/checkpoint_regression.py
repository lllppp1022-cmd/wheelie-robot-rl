"""Exercise saved checkpoints on short paired sets of independent 60 s zero tasks."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import torch

from ..phase12_4_4.common import evaluator
from .common import MODELS, OUTPUT, digest, split_cases
from .control import fixed
from .evaluation import Trial, run_trials, save_trials


def policy_digest(path):
    with ZipFile(path) as archive:
        return hashlib.sha256(archive.read("policy.pth")).hexdigest()


def run_job(description):
    file, training, actor_hash, requesters = description
    torch.set_num_threads(1)
    model = evaluator(file)
    seed = training["seed"]
    kind = (
        ("static", 0., False), ("moving_negative", -.14, False), ("moving_positive", .14, False),
        ("terminal", 0., True), ("natural", 0., True)
    )
    tests = [Trial(split_cases("validation", ("ground" if name=="natural" else "terminal") if ground else "zero_at_checkpoints",
                              3 if name=="terminal" else 1, v)[-1],
                   fixed(0.), ((0.,60.,0.),), name, name,60.,ground) for name,v,ground in kind]
    key = OUTPUT/"checkpoint-regression/runs"/f"{training['domain']}_{seed}_{training['observation']}_{actor_hash[:18]}"
    if not key.with_suffix(".csv").exists():
        records, windows, cases, prefixes, _, _ = run_trials(model, training["observation"], training["domain"], seed, tests)
        save_trials(key, records, windows, cases, prefixes)
    print(training["domain"], seed, actor_hash[:12],len(requesters),flush=True)
    return requesters, key.with_suffix(".csv")


def run(workers=1):
    requests={}
    for file in sorted(MODELS.glob("*/*/run.json")):
        config=json.loads(file.read_text(encoding="utf8"))
        for checkpoint in file.parent.glob("*.zip"):
            if checkpoint.stem in ("resume",) or checkpoint.name.endswith(".tmp.zip"):
                continue
            policy=policy_digest(checkpoint)
            key=(config["domain"],config["seed"],config["observation"],policy)
            data=requests.setdefault(key,[checkpoint,config,policy,[]])
            data[3].append(dict(group=config["group"],seed=config["seed"],domain=config["domain"],checkpoint=checkpoint.stem,
                                checkpoint_sha256=digest(checkpoint),policy_sha256=policy))
    if not requests:
        raise RuntimeError("Checkpoint regression requires saved training runs")
    if workers == 1:
        result=[run_job(x) for x in requests.values()]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            result=list(pool.map(run_job,requests.values()))
    rows=[]
    for metadata,file in result:
        data=pd.read_csv(file)
        for row in metadata:
            rows.append(dict(**row,raw_csv=str(file),trials=len(data),support=int(data.finished.sum()),
                             low_60=int(data.low_60.sum()),high_60=int(data.high_60.sum()),speed_rms=data.v_rms.median()))
    pd.DataFrame(rows).to_csv(OUTPUT/"checkpoint-regression/summary.csv",index=False)
    print(f"{len(rows)} saved checkpoints mapped to {len(requests)} actual independent paired cohort executions",flush=True)


if __name__ == "__main__":
    run()
