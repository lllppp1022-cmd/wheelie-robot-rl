"""Verify lineage, historical SHA-256, video decoding and matched sample counts."""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import imageio_ffmpeg
import numpy as np
import pandas as pd
import torch
from ..phase12_5ar.common import atomic_csv,digest,write_json
from .baseline import ROOT,OUT,MODELS,read
from .evaluation import MEDIA

def parameters(path):
    with zipfile.ZipFile(path) as z:
        state=torch.load(io.BytesIO(z.read("policy.pth")),map_location="cpu",weights_only=True)
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode());h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()

def verify():
    hist=read(OUT/"freeze_manifest.json")["files"]
    for p,sha in hist.items():
        if digest(ROOT/p)!=sha:raise ValueError(p)
    rows=[]
    for run in sorted(MODELS.glob("*/*/*/run.json")):
        j=read(run);origin=Path(j["origin"])
        signature=parameters(run.parent/"initial.zip")
        candidates=[origin,*sorted(origin.parent.glob("[0-9]*.zip"))]
        match=next((p for p in candidates if p.is_file() and parameters(p)==signature),None)
        if not match:raise ValueError(f"Parent policy mismatch: {run}")
        if j["sha256"]!=digest(Path(j["checkpoint"])):raise ValueError(run)
        rows.append(dict(name=j["name"],seed=j["seed"],domain=j["domain"],step=j["step"],origin_at_training=str(match),parent_sha256=digest(match),
                         selected=j["checkpoint"],sha256=j["sha256"],initial_state_sha256=signature))
    atomic_csv(pd.DataFrame(rows),OUT/"verified_lineage.csv")
    videos=read(MEDIA/"manifest.json")
    for v in videos:
        p=Path(v["video"])
        frames,seconds=imageio_ffmpeg.count_frames_and_secs(str(p))
        if frames!=v["frames"] or abs(v["duration_s"]-seconds)>.05 or digest(p)!=v["sha256"]:raise ValueError(p)
        for src in v["sources"]:
            folder=Path(src["source"])
            if digest(folder/"trace.csv.gz")!=src["log_sha256"] or digest(folder/"poses.npz")!=src["poses_sha256"]:raise ValueError(folder)
            f=pd.read_csv(folder/"trace.csv.gz")
            with np.load(folder/"poses.npz") as q:
                if len(q["qpos"])!=len(f) or not (np.diff(f.time)>0).all():raise ValueError(folder)
    counts={"exit_missions":80,"system_seeds":60,"formal_validation":750,"new_terrain":240,"contact_diagnostics":36,"historical_terrain":117,"matched_transfer":27}
    for k,n in counts.items():
        df=pd.read_csv(OUT/k/"episodes.csv")
        if len(df)!=n:raise ValueError(f"{k}: {len(df)} vs {n}")
    write_json(OUT/"release_verification.json",dict(historical_files=len(hist),models=len(rows),steps=sum(r["step"] for r in rows),decoded_videos=len(videos),episode_counts=counts))
