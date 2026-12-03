"""Pin the AD release and prepare a disjoint geometric evaluation set."""
import os
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..phase_ad.common import ROOT, read, digest, write_json
from ..phase_ad.program import evaluate_program
from ..phase12_5a_terrain.geometry import Terrain, catalog

AD = ROOT / "results/phase_ad"
DEFAULT=ROOT/"results/phase12_7"
OUT=Path(os.environ.get("WHEELIE_127_OUT",DEFAULT)).resolve()
MODELS=ROOT/"models/phase12_7" if OUT==DEFAULT else OUT/"models"
REPORTS=ROOT/"reports" if OUT==DEFAULT else OUT/"reports"
MEDIA=ROOT/"media/videos/phase12_7" if OUT==DEFAULT else OUT/"videos"
BASE = "phase12.5-12.6-ad"


def reserved():
    rng = np.random.default_rng(127030)
    cases = []
    for i in range(10):
        for kind in ("T1", "T2", "T3"):
            params = dict(angle=float(rng.uniform(3, 8)) * (-1 if i % 2 else 1)) if kind == "T1" else dict(
                height=float(rng.uniform(.005, .025)), length=float(rng.uniform(.5, 1.1) if kind == "T2" else rng.uniform(.22, .48)))
            cases.append(Terrain(kind, split="heldout", seed=127030+i, offset=float(rng.uniform(.01,.4)), **params))
    return cases


def freeze():
    commit = subprocess.check_output(["git","rev-parse",BASE],cwd=ROOT,text=True).strip()
    historical = read(AD/"freeze_manifest.json")["files"]
    files = dict(historical)
    tracked = subprocess.check_output(["git","ls-tree","-rz","--name-only",commit],cwd=ROOT).decode().split("\0")
    selected = [p for p in tracked if p and ("phase_ad" in p.lower() or "多技能强化学习动态控制与复杂地形通过研究报告" in p)]
    changed = subprocess.check_output(["git","diff","--name-only","-z",commit],cwd=ROOT).decode().split("\0")
    if set(selected).intersection(changed): raise ValueError("AD release differs from its tagged commit")
    for p in sorted(set(selected).union(historical)):
        actual = digest(ROOT/p)
        if p in historical and historical[p] != actual: raise ValueError(p)
        files[p] = actual
    reg = read(AD/"policy_registry.json")
    for seed in (42,73,2026):
        p = ROOT/f"models/phase12_4_1/capture/learned_reference/C3/{seed}/best.zip"
        reg[f"C3-{seed}"] = dict(path=str(p.relative_to(ROOT)),sha256=digest(p))
    for name in "A-True-Error A-Main-Error DR-Zero DR-Fixed DR-Goal MT MT-DR SL-True SL-DR SL-Impact SL-NoImpact".split():
        run = read(ROOT/f"models/phase_ad/{name}/true/1701/run.json")
        if digest(Path(run["checkpoint"])) != run["sha256"]: raise ValueError(name)
        reg[name] = run
    sources = {n:read(ROOT/f"media/videos/phase_ad/Video-{n}.json") for n in ("02","14","15","16")}
    if sources["02"]["sources"][0]["metadata"]["checkpoint"] != reg["A-Main-Error"]["checkpoint"]: raise ValueError("Video-02 provenance")
    write_json(OUT/"freeze_manifest.json",dict(commit=commit,pre_ad="a53381b",files=files))
    write_json(OUT/"policy_registry.json",reg)
    write_json(OUT/"system_d_baseline.json",dict(code="src/phase_ad/system.py",sha256=files["src/phase_ad/system.py"],videos=sources))
    write_json(OUT/"evaluation_protocol.json",dict(cases=[asdict(c) for c in reserved()],layouts=["planar","3d"],evaluation_only=True,selection="development only",primary_velocity_rmse={"0":.05,"0.2":.05,"0.4":.06,"0.6":.08}))
    text = f"# Phase 12.7 冻结基线\n\nAD 发布提交为 {commit}，其父阶段为 a53381b。已校验 {len(files)} 个文件。\n\nVideo-02 使用 True Synthetic 上从 A-True-Error 追加 1,048,576 步训练的 A-Main-Error。部署使用确定性策略，输入由 32 维 H-Compact 和估计速度、目标速度、速度误差组成，后三者均除以 0.6 m/s。\n\n历史开发几何 {len(catalog())} 组，历史保留几何 {len(catalog(split='heldout'))} 组。新测试集登记 30 组独立参数，分别适用平面及三维。\n"
    REPORTS.mkdir(parents=True,exist_ok=True)
    (REPORTS/"PHASE12_7_BASELINE_FREEZE.md").write_text(text,encoding="utf8")


def reproduce():
    rows = [row for rep in range(3) for row in evaluate_program("A-Main-Error",rep)]
    dst = OUT/"velocity"
    dst.mkdir(parents=True,exist_ok=True)
    d = pd.DataFrame(rows)
    old = pd.read_csv(AD/"velocity/program.csv").query("policy == 'A-Main-Error'").sort_values(["rep","segment"])
    if not np.allclose(d.rmse,old.rmse,equal_nan=True,atol=1e-7): raise ValueError("A0 reproduction mismatch")
    d.to_csv(dst/"A0_reproduction.csv",index=False)
