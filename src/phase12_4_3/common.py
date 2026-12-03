"""Versioned experiment inputs, freeze verification and prospective pairing."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import time

import numpy as np
import pandas as pd
import torch

from ..experiments import write_json
from ..model import ROOT, load_config
from ..phase12_4.training import ground_cases
from ..phase12_4_2.common import OUT as OLD, PREVIOUS, SEEDS, capture, digest, evaluator, original
from ..phase12_4_2.study import ready
from ..phase12_4_1.guards import get_guard

DEFAULT_OUT=ROOT/"results/phase12_4_3"
OUT=Path(os.environ.get("WHEELIE_1243_OUTPUT",DEFAULT_OUT)).resolve()
DATA=(ROOT/"data/processed/phase12_4_3" if OUT==DEFAULT_OUT else OUT/"data")
MODELS=(ROOT/"models/phase12_4_3" if OUT==DEFAULT_OUT else OUT/"models")
V1=ROOT/"models/phase12_2/reference/b_roll10.pt"
V2=MODELS/"actuator/learned_b_v2.pt"
SIZES={"train":42,"validation":9,"test":9}
CONTROL_SEED=12439071


def folder(path):
    path.mkdir(exist_ok=True,parents=True)
    return path


def report(name,body):
    (folder(ROOT/"reports" if OUT==DEFAULT_OUT else OUT/"reports")/f"PHASE12_4_3_{name}.md").write_text(body.strip()+"\n",encoding="utf8")


def cases(n=30):
    return ground_cases(CONTROL_SEED,n,.046)


def audit():
    folder(OUT)
    prior=load_config(OLD/"freeze_manifest.json")
    parent="b9db172"
    paths=subprocess.check_output(["git","-c","core.quotepath=false","ls-tree","-r","--name-only",parent],cwd=ROOT).decode().splitlines()
    paths=[k for k in paths if "phase12_4_2" in k.lower() or "自然四轮起立策略继续" in k]
    paths+=list(prior["files"])
    for f in (ROOT/"data/synthetic/phase12_2/full").glob("*"):
        if f.is_file():
            paths.append(f.relative_to(ROOT).as_posix())
    changed=subprocess.check_output(["git","diff","--name-only",parent,"--"],cwd=ROOT).decode()
    if set(changed.splitlines()).intersection(paths):
        raise RuntimeError(changed)
    hashes={p:digest(ROOT/p) for p in sorted(set(paths))}
    if any(hashes[k]!=v for k,v in prior["files"].items()):
        raise ValueError("Historical SHA-256 mismatch")
    h=pd.read_csv(OLD/"coordination/by_seed.csv",dtype={"test_actuator":str})
    common=h[h.variant.eq("common") & h.test_actuator.eq("true")]
    history=common.groupby("combo")[["episodes","eligible","success_60","strict_60","low_speed_10"]].sum().to_dict("index")
    assert [history[k]["success_60"] for k in ["A","B","C","D","T-D"]]==[10,15,14,60,90]
    assert common[common.combo.eq("D")].sort_values("seed").success_60.tolist()==[28,2,30]
    meta=load_config(V1.with_suffix(".json"))
    assert meta["rollout_loss_steps"]==10 and hashes[V1.relative_to(ROOT).as_posix()]==meta["sha256"]
    write_json(OUT/"freeze_manifest.json",dict(files=hashes,parent=parent,old_verified=len(prior["files"]),history=history,
        mechanics=prior["mechanics"],true_actuator=prior["true_actuator"],Iyy=prior["Iyy"],balance_angle=prior["balance_angle"],
        v1=meta,device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"))
    write_json(OUT/"formal_protocol.json",dict(test_seed=CONTROL_SEED,starts=[asdict(s) for s in cases()],
        guard=asdict(get_guard(PREVIOUS)),seeds=list(SEEDS),duration=60,identification_seeds=list(SEEDS),
        selection="validation only: median dynamic 2s RMSE then E5 reference RMSE then original envelope and pitch",
        minimum_transfer=.8,minimum_seed=.7,minimum_conditional=.9))
    report("BASELINE_FREEZE",f"""# 历史工程冻结与独立协议

基准提交 {parent}。核对上一阶段 92 项 SHA-256，纳入历史交付和原辨识数据共 {len(hashes)} 项。本机设备为 {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}。

从配对逐种子原始汇总重算，True 匹配 90/90，迁移 60/90，严格逐拍分别 86/90 与 58/90，迁移种子分别为 28、2、30。此前正式队列仅作历史证据。新正式队列固定种子 {CONTROL_SEED}。

V1 的 b_roll10 从既有单步 B 检查点开始，以单步批次和每轮 24 次、每次 40 条的 10 步自由递推批次继续优化。输入是 30 个间隔 3 拍的命令和先前参考，输出是下一参考轮速的物理值。网络为三层 32 单元 SoftSign，标准化随各实例保存。机械参数、True 时滞、WheelPD 和接管条件见冻结清单及正式协议。
""")
    print(f"Frozen {len(hashes)} files",flush=True)
