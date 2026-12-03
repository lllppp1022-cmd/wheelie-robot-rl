"""Release integrity checks and separate distribution archives for large evidence."""
from pathlib import Path
import json
import subprocess
import zipfile

import imageio_ffmpeg
import numpy as np
import pandas as pd

from .policy_registry import ROOT,OUT,FINAL,MEDIA,FIGURES,MODELS,read,write_json,digest,relative,candidate_specs,package
from .evaluation import TESTS

def enrich_registry():
    previous=read(ROOT/"FINAL_POLICY_REGISTRY.json")
    data=candidate_specs()
    phases=previous["policies"]
    for id,s in data.items():
        if "release_development" in phases[id]:s["release_development"]=phases[id]["release_development"]
        if id==previous["default"]["landing"]:
            s["deployment_status"]="VERIFIED"
            s["scope"]="Only after the registered stationary brake dwell; independent rolling and low-impact success remain limited"
            s["test_metrics"]="results/phase13_0/evaluation.csv and landing_comparison.csv"
        if id=="Turn-Mirrored":s["parent_policy"]="models/phase12_8/Diff/true/1281/validation_best.zip"
    return package(data,previous["default"])

def quick():
    p=MODELS/"policy_registry.json"
    if not p.exists():
        raise FileNotFoundError("Missing models/release/policy_registry.json. See docs/INSTALLATION.md.")
    reg=read(p)
    for name,row in reg["policies"].items():
        path=ROOT/row["release_path"]
        if not path.is_file() or digest(path)!=row["checkpoint_sha256"]:
            raise ValueError(f"Missing or invalid checkpoint {name}. See docs/INSTALLATION.md.")
    for name,row in reg["actuators"].items():
        path=ROOT/row["release_path"]
        if not path.is_file() or digest(path)!=row["sha256"]:
            raise ValueError(f"Missing or invalid actuator {name}. See docs/INSTALLATION.md.")
    from .runtime import Runtime
    from .evaluation import command
    import torch
    torch.set_num_threads(1)
    r=Runtime(registry=reg,record=False)
    assert command(r,"swing") and command(r,"landing")
    assert r.state=="FOUR_WHEEL_STOP"
    print("Frozen policies and live 3D swing-up / landing verified",flush=True)

def verify():
    f=read(OUT/"freeze_manifest.json")
    if any(digest(ROOT/p)!=h for p,h in f["files"].items()):raise ValueError("Historical asset hash changed")
    reg=read(MODELS/"policy_registry.json")
    for name,r in reg["policies"].items():
        if r["checkpoint_sha256"]!=digest(ROOT/r["checkpoint_path"]) or r["checkpoint_sha256"]!=digest(ROOT/r["release_path"]):
            raise ValueError(name)
    for r in reg.get("actuators",{}).values():
        if digest(ROOT/r["release_path"])!=r["sha256"] or digest(ROOT/r["origin"])!=r["sha256"]:raise ValueError(r)
    inv=pd.read_csv(OUT/"checkpoint_inventory.csv")
    if len(inv)!=len([p for p in (ROOT/"models").rglob("*.zip") if MODELS not in p.parents]):
        raise ValueError("Incomplete historical checkpoint inventory")
    e=pd.read_csv(OUT/"evaluation.csv")
    s=pd.read_csv(OUT/"staged_evaluation.csv")
    counts=e.groupby("task").size().to_dict()
    if counts!={k:v[2] for k,v in TESTS.items()} or len(s)!=20:raise ValueError("Release episode count")
    if not e.continuity.all() or not s.continuity.all() or e.illegal_resets.any() or s.illegal_resets.any():
        raise ValueError("Control transition changed the integration state")
    studio=read(OUT/"studio_smoke.json")
    if not studio["passed"] or {c["command_source"] for c in studio["commands"]}!={"keyboard","gui"}:
        raise ValueError("Studio did not verify both kinds of user input")
    videos=read(MEDIA/"manifest.json")
    if {v["number"] for v in videos}!=set(range(1,11)):raise ValueError("Incomplete final video catalog")
    for v in videos:
        p=ROOT/v["video"]
        frames,seconds=imageio_ffmpeg.count_frames_and_secs(str(p))
        if digest(p)!=v["sha256"] or frames!=v["frames"] or abs(seconds-frames/25)>.06:
            raise ValueError(f"Video frame integrity: {p}")
        src=v.get("sources") or [dict(source=v["source"],log_sha256=v["trace_sha256"])]
        for r in src:
            q=ROOT/r["source"]
            if digest(q/"trace.csv.gz")!=r["log_sha256"]:raise ValueError(q)
            if "poses_sha256" in r and digest(q/"poses.npz")!=r["poses_sha256"]:raise ValueError(q)
            d=pd.read_csv(q/"trace.csv.gz");pose=np.load(q/"poses.npz")["qpos"]
            if len(d)!=len(pose) or not (np.diff(d.time)>0).all():raise ValueError(f"Non-continuous logs: {q}")
    test=(OUT/"tests.txt").read_text(encoding="utf8",errors="replace").strip().splitlines()[-1]
    if "passed" not in test or "failed" in test:raise ValueError(test)
    write_json(OUT/"release_verification.json",dict(historical_files=len(f["files"]),historical_checkpoints=len(inv),release_policies=len(reg["policies"]),
              training_steps=0,scored_episodes=len(e)+len(s),strict_integrity_checks=len(e)+len(s),decoded_videos=len(videos),tests=test,
              graphic_and_keyboard=True,local_release_only=True))
    rows=subprocess.check_output(["git","log","-4","--oneline"],cwd=ROOT,text=True).splitlines()
    write_json(OUT/"git_audit.json",dict(recent_commits=rows,remotes=subprocess.check_output(["git","remote","-v"],cwd=ROOT,text=True).splitlines()))

def archives():
    target=ROOT/"dist"
    target.mkdir(exist_ok=True)
    def create(name,files):
        p=target/name
        with zipfile.ZipFile(p,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for f in sorted(set(files)):
                z.write(f,relative(f),compress_type=zipfile.ZIP_STORED if f.suffix in (".mp4",".gz",".zip",".npz") else zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(p) as z:
            if z.testzip() is not None:raise ValueError(p)
        return dict(path=relative(p),size=p.stat().st_size,sha256=digest(p))
    essentials=[p for p in MODELS.iterdir() if p.is_file()]
    essentials.extend(ROOT/n for n in ("configs/phase13_0/release.json","requirements.txt","environment.yml",
                                       "docs/PHASE13_0_INSTALL_AND_MODELS.md","results/phase13_0/frozen_mechanics.json"))
    studio_path=ROOT/read(OUT/"studio_smoke.json")["source"]
    files=[p for folder in (MEDIA,OUT/"replays",OUT/"scenes",studio_path) for p in folder.rglob("*") if p.is_file() and ".tmp." not in p.name]
    files.extend(p for p in FIGURES.iterdir() if p.is_file())
    files.extend(p for p in OUT.iterdir() if p.is_file() and p.suffix in (".csv",".json") and p.name not in ("distribution.json","word_source.json","career_word_source.json"))
    files.extend(p for p in FINAL.glob("*") if p.is_file())
    files.extend([p for p in (ROOT/"reports").glob("*项目最终综合报告.*")])
    files.extend([ROOT/"career/机器人强化学习控制项目_技术介绍.docx",ROOT/"FINAL_CAPABILITY_MATRIX.md"])
    write_json(OUT/"distribution.json",dict(models=create("wheelie-phase13.0-rc1-models.zip",essentials),
        evidence=create("wheelie-phase13.0-rc1-evidence.zip",files),note="Local packages. The evidence archive may contain historical references in raw metadata."))
