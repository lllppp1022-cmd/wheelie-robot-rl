"""Shared independent Phase 12.4.1 configuration and immutable policy routes."""
import hashlib
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
import torch

from ..experiments import write_json
from ..model import ROOT, load_config
from ..phase12_3.evaluation import policy_path, read_actor
from ..phase12_4.evaluation import checkpoint
from ..phase12_4.handover import early_region, region

CONFIG=ROOT/"configs/phase12_4_1/evaluation_protocol.yaml"
SEEDS=(42,73,2026)
OUT=ROOT/"results/phase12_4_1"
BANK=ROOT/"data/processed/phase12_4_1"
MODE=("learned_reference","true")
GROUPS=("C0-Control","C1","C2","C3")
DT=.02


@lru_cache(maxsize=1)
def protocol():
    return load_config(CONFIG)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def new_path(root,skill,group,backend,seed,tag="best"):
    return root/"models/phase12_4_1"/skill/backend/group/str(seed)/f"{tag}.zip"


@lru_cache(maxsize=40)
def evaluator(path):
    actor=read_actor(path)
    actor.policy.requires_grad_(False)
    return actor


def predict(actor,x):
    with torch.inference_mode():
        command=actor.policy._predict(torch.from_numpy(np.asarray(x,dtype=np.float32)),deterministic=True).cpu().numpy()
    return np.clip(command,-1.,1.)


def audit(out):
    old=load_config(ROOT/"results/phase12_4/freeze_manifest.json")
    files=dict(old["files"])
    for group in ("S1","S2","S3","S4","S5","S6","S7"):
        for seed in SEEDS:
            for tag in ("best","last"):
                f=checkpoint(ROOT,group,seed,tag)
                m=load_config(f.with_name("run.json"))
                checks=[x["sha256"] for x in m["snapshots"] if x["tag"]==tag]
                files[f.relative_to(ROOT).as_posix()]=checks[-1]
    for name,sha in files.items():
        if digest(ROOT/name)!=sha:
            raise RuntimeError(f"Original file no longer matches its published SHA-256: {name}")
    supporting=(
        "configs/phase12_3/experiment.yaml","configs/phase12_4/experiment.yaml",
        "configs/phase12_4/capture_region.yaml","configs/phase12_4/early_capture_region.yaml",
        "src/phase12_4/handover.py","src/phase12_4/evaluation.py",
        "results/phase12_4/exploratory_window/initial_early.json",
        "results/phase12_4/transfer/initial_nominal.json",
        "results/phase12_4/handover/restore.csv","results/phase12_4/acceptance.json")
    for name in supporting:
        actual=(ROOT/name).read_bytes()
        recorded=subprocess.check_output(["git","show",f"45eff42:{name}"],cwd=ROOT)
        if actual.replace(b"\r\n",b"\n")!=recorded.replace(b"\r\n",b"\n"):
            raise RuntimeError(f"Original protocol or evidence changed: {name}")
        files[name]=digest(ROOT/name)
    clip=ROOT/"media/videos/phase12_4/full_task_60s_balance.mp4"
    out.mkdir(parents=True,exist_ok=True)
    early=evaluator(checkpoint(ROOT,"S3",42,"last"))
    a={"files":files,"previous_commit":"45eff42","protocol_sha256":digest(CONFIG),
       "phase12_4":load_config(ROOT/"results/phase12_4/verification.json"),
       "early_video_sha256":digest(clip) if clip.is_file() else None,
       "early_checkpoint":"S3/42/last.zip","observation_shape":list(early.observation_space.shape),
       "true_actuator":old["true_actuator"],"robot_mechanics":old["mechanics"],
       "equilibrium_deg":old["equilibrium_deg"],"Iyy":old["Iyy"],
       "B_checkpoint":load_config(ROOT/"results/phase12_3/freeze_manifest.json")["B_checkpoint"],
       "cuda":torch.cuda.is_available()}
    write_json(out/"freeze_manifest.json",a)
    print(f"Frozen: {len(files)} files",flush=True)
    return a
