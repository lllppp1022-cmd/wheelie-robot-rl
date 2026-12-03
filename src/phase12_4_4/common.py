"""Frozen sources and independent study splits."""
from dataclasses import asdict
from pathlib import Path
from functools import lru_cache
import os
import platform
import subprocess

import mujoco
import numpy as np
import pandas as pd
import stable_baselines3
import torch

from ..experiments import write_json
from ..model import ROOT,load_config
from ..phase12_2.simulation import nominal
from ..phase12_3.environment import EQ
from ..phase12_4.plant import Start
from ..phase12_4.training import ground_cases
from ..phase12_4_1.guards import get_guard
from ..phase12_4_2.common import capture,digest,evaluator,PREVIOUS,SEEDS
from ..phase12_4_3.ppo import backend
from ..phase12_4_3.evaluation import policy
from ..phase12_4_3.common import V1,V2

DEFAULT=ROOT/"results/phase12_4_4"
OUT=Path(os.environ.get("WHEELIE_1244_OUT",DEFAULT)).resolve()
OLD=ROOT/"results/phase12_4_3"
MODELS=ROOT/"models/phase12_4_4" if OUT==DEFAULT else OUT/"models"
REPORTS=ROOT/"reports" if OUT==DEFAULT else OUT/"reports"
VIDEO=ROOT/"media/videos/phase12_4_4" if OUT==DEFAULT else OUT/"videos"
DOMAINS={"true":None,"V1":V1,"V2":V2,"ideal":None}
SPLITS={"train":12444101,"development":12444202,"validation":12444303,"test":12444404,"physical":12444505,"disturbance":12444606,"history":12439071}
DT=.02
VELOCITIES=(-.60,-.40,-.20,-.10,.10,.20,.40,.60)


def folder(path):
    path.mkdir(exist_ok=True,parents=True)
    return path


@lru_cache
def spec():
    return load_config(ROOT/"configs/phase12_4_4/protocol.yaml")


def report(name,text):
    (folder(REPORTS)/f"PHASE12_4_4_{name}.md").write_text(text.strip()+"\n",encoding="utf8")


def mode_for(domain):
    return "learned_reference" if domain in ("V1","V2") else domain


def actor_path(group,seed):
    if group=="P2":return policy("P2",seed)
    if group=="Z0":return capture("learned_reference",seed)
    if group=="C2":return capture("true",seed)
    if group in ("Z1","Z2","Z3"):return ROOT/"models/phase12_4_3/low_speed"/group/"final.zip"
    return MODELS/group/str(seed)/"validation_best.zip"


def cases(split,task):
    rng=np.random.default_rng(SPLITS[split]+len(task)*11)
    formal=split in ("test","history")
    if task=="C":
        return ground_cases(SPLITS[split],30 if formal else 10,.046)
    if task=="A":
        velocities=[0.]*(20 if formal else 8)
    else:
        speeds=(-.05,.05) if task=="B05" else VELOCITIES
        velocities=np.repeat(speeds,5 if formal else 1)
    return [Start(float(np.degrees(EQ)+p),float(w),float(v)) for v,(p,w) in
            zip(velocities,rng.uniform([-1.1,-.065],[1.1,.065],(len(velocities),2)))]


def verify_frozen():
    parent="7f72f91"
    old=load_config(OLD/"freeze_manifest.json")
    names=subprocess.check_output(["git","-c","core.quotepath=false","ls-tree","-r","--name-only",parent],cwd=ROOT).decode().splitlines()
    names=[p for p in names if "phase12_4_3" in p.lower() or "任务相关执行器模型再辨识" in p]
    names=sorted(set(names).union(old["files"]))
    changed=subprocess.check_output(["git","-c","core.quotepath=false","diff","--name-only",parent,"--"],cwd=ROOT).decode().splitlines()
    if set(changed).intersection(names):raise ValueError("Frozen files changed")
    hashes={p:digest(ROOT/p) for p in names}
    if any(hashes[k]!=v for k,v in old["files"].items()):raise ValueError("Historical SHA-256 mismatch")
    h=pd.read_csv(OLD/"transfer/summary.csv",dtype={"domain":str})
    t=h[(h.group=="P2")&(h.domain=="true")].set_index("condition")
    spatial=pd.read_csv(OLD/"spatial/episodes.csv")
    hist=pd.read_csv(OLD/"low_speed/episodes.csv")
    assert t.loc["nominal","success_60"]==90 and t.loc["nominal","strict_60"]==88
    assert t.loc["sensor","success_60"]==90 and spatial.success_60.sum()==36
    assert hist[hist.cohort.eq("complete")].groupby("group").low_quality_60.sum().eq(0).all()
    assert digest(V2)==load_config(V2.with_name("freeze_manifest.json"))["sha256"]
    for g in ("P2","Z0","C2"):
        assert all(actor_path(g,s).exists() for s in SEEDS)
    p,d,a=nominal()
    def probe(cmd):
        try:return subprocess.check_output(cmd,text=True,cwd=ROOT).strip()
        except (OSError,subprocess.CalledProcessError):return None
    hardware=dict(cpu=probe(["powershell","-NoProfile","-Command","(Get-CimInstance Win32_Processor).Name"]),
        threads=os.cpu_count(),gpu=probe(["nvidia-smi","--query-gpu=name,memory.free","--format=csv,noheader"]),
        python=platform.python_version(),torch=torch.__version__,cuda=torch.cuda.is_available(),
        mujoco=mujoco.__version__,sb3=stable_baselines3.__version__)
    folder(OUT)
    write_json(OUT/"freeze_manifest.json",dict(parent=parent,files=hashes,previous_verified=len(old["files"]),
        hardware=hardware,mechanics=p,drive=d,true_actuator=a,history=dict(nominal=90,strict=88,sensor=90,spatial=36),
        v1=digest(V1),v2=digest(V2)))
    write_json(OUT/"evaluation_protocol.json",dict(seeds=SPLITS,guard=asdict(get_guard(PREVIOUS)),
        sensor=asdict(get_guard(PREVIOUS,"sensor")),duration_s=60,velocity_reference="Base Link origin, world x planar, horizontal yaw-forward projection spatial",
        low=dict(rms=.10,pitch_rms_deg=3),high=dict(rms=.05,max=.10,absolute_mean=.03,pitch_rms_deg=3),
        cases={s:{t:[asdict(c) for c in cases(s,t)] for t in "ABC"} for s in ("development","validation","test","disturbance")}))
    report("BASELINE_AUDIT",f"""# Phase 12.4.4 历史冻结核查

基准提交 {parent}。共核对 {len(hashes)} 项 SHA-256，复核上一阶段清单的 {len(old['files'])} 项。P2 迁移 90/90，严格支撑 88/90，传感规则 90/90，空间 36/36；Z0–Z3 历史完整任务低速均为 0/30。原始模型、底层控制和接管保持冻结。

20 kg 标称车辆，静态理论角 {np.degrees(EQ):.5f}°。True 时滞 {a['delay']:.2f} s，死区 {a['deadzone']:.2f}。评测协议记录开发、验证与正式初态，正式新测试独立于 12.4.3。

工作站 {hardware['cpu']}，{hardware['gpu']}。Python {hardware['python']}、PyTorch {hardware['torch']}、MuJoCo {hardware['mujoco']}、SB3 {hardware['sb3']}。
""")
    print("Frozen files",len(hashes),flush=True)
