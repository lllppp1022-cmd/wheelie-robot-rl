"""Independent Phase 12.8 protocol and frozen lineage."""
import os
import subprocess
from pathlib import Path
from dataclasses import asdict

from ..phase12_7.baseline import ROOT, read, write_json, digest
from ..phase12_7.refinement import checkpoint

PREVIOUS=ROOT/"results/phase12_7"
DEFAULT=ROOT/"results/phase12_8"
OUT=Path(os.environ.get("WHEELIE_128_OUT",DEFAULT)).resolve()
MODELS=ROOT/"models/phase12_8" if OUT==DEFAULT else OUT/"models"
VIDEOS=ROOT/"media/videos/phase12_8" if OUT==DEFAULT else OUT/"videos"
REPORTS=ROOT/"reports" if OUT==DEFAULT else OUT/"reports"
PARENTS={"Single":"SP-Terrain","Diff":"SP-Terrain","Turn":"Diff","Path":"Turn","Turn-Symmetric":"Turn","DR":"Diff",
         "SL-P1":"SP-Landing","SL-P2":"SP-Landing","SL-P3":"SL-P2","SL-P4":"SL-P3","SL-P5":"SL-P4","Velocity":"A-Extended"}

def selected(name, seed=1281, domain="true"):
    return MODELS/name/domain/str(seed)/"validation_best.zip"

def parent(name, seed, domain):
    n=PARENTS[name]
    if n in PARENTS:return selected(n,seed,domain)
    return checkpoint(n,1271,"true")

def freeze():
    from .terrain import reserved, turn_cases
    tag="phase12.7"
    commit=subprocess.check_output(["git","rev-parse",tag],cwd=ROOT,text=True).strip()
    previous=read(PREVIOUS/"freeze_manifest.json")["files"]
    tracked=subprocess.check_output(["git","ls-tree","-rz","--name-only",tag],cwd=ROOT).decode().split("\0")
    new={n for n in tracked if "phase12_7" in n.lower() or "低冲击柔和着陆性能强化研究报告" in n}
    changed=set(subprocess.check_output(["git","diff","--name-only","-z",tag],cwd=ROOT).decode().split("\0"))
    if changed.intersection(new):raise ValueError("Phase 12.7 tagged files changed")
    files={n:digest(ROOT/n) for n in sorted(set(previous)|new)}
    if any(files[n]!=sha for n,sha in previous.items()):raise ValueError("Pre-12.7 hash mismatch")
    write_json(OUT/"freeze_manifest.json",dict(commit=commit,files=files))
    reg=read(PREVIOUS/"policy_registry.json")
    for n in ("SP-Terrain","SP-Landing","SP-Velocity","SL-Extended","SL-Impulse","A-Extended","A2","T-Mixed"):
        p=checkpoint(n,1271,"true")
        reg[n]=dict(path=str(p.relative_to(ROOT)),sha256=digest(p),run=read(p.parent/"run.json"))
    write_json(OUT/"policy_registry.json",reg)
    write_json(OUT/"sp7_baseline.json",dict(historical_system_d=read(PREVIOUS/"system_d_baseline.json"),
        video=read(ROOT/"media/videos/phase12_7/Video-20.json"),mission_hash=files["src/phase12_7/mission.py"],
        results=files["results/phase12_7/system_seeds/episodes.csv"]))
    write_json(OUT/"protocol.json",dict(terrain=[asdict(c) for c in reserved()],turn=turn_cases(),selection="development only"))
    REPORTS.mkdir(parents=True,exist_ok=True)
    (REPORTS/"PHASE12_8_BASELINE_FREEZE.md").write_text(
        f"# Phase 12.8 基线冻结\n\n锁定 Phase 12.7 提交 {commit} 和 {len(files):,} 个文件。"
        "保存 SP7 完整轨迹及 AD System-D 的历史入口。独立测试集在训练前登记。\n",encoding="utf8")
