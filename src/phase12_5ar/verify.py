"""Independently check immutable files, saved checkpoints and synchronized replays."""
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd
from PIL import Image

from .common import MEDIA, MODELS, OUT, ROOT, digest, write_json
from .evaluation import I
from .study import read


def require(condition,message):
    if not condition:
        raise ValueError(message)


def verify():
    archive=read(OUT/"freeze_manifest.json")
    require(bool(archive),"Missing freeze manifest")
    for name,sha in archive["files"].items():
        require(digest(ROOT/name)==sha,f"Frozen bytes changed: {name}")

    terrain=read(OUT/"terrain_freeze_manifest.json")
    require(terrain["heldout"]==42 and terrain["development"]==210,"Incorrect terrain split")
    rows=read(OUT/"evaluation_protocol.json")
    require(bool(rows),"Missing frozen evaluation protocol")

    runs=[]
    for path in sorted(MODELS.glob("*/*/*/*/run.json")):
        item=read(path)
        for unit in ("initial","validation_best","final","resume"):
            require((path.parent/(unit+".zip")).is_file(),f"Missing {unit} in {path}")
        require(digest(path.parent/"validation_best.zip")==item["weights_sha256"],f"Actor hash mismatch in {path}")
        require(item["step"]==item["budget"] and item["physics_substeps"]==item["control_ticks"]*10,
                f"Inconsistent budget in {path}")
        runs.append(item)

    trials=0
    for path in sorted(p for p in OUT.rglob("*.npz") if p.parent.name=="runs"):
        estimates=pd.read_csv(path.with_suffix(".csv"))
        with np.load(path) as traces:
            fields=traces["columns"].tolist()
            require(fields[I["time"]]=="time","Time schema changed")
            for i in range(len(estimates)):
                values=traces[f"case_{i}"]
                require(values.shape[1]==len(fields) and (len(values)>0 or not estimates.capture.iloc[i]),
                        f"Broken trace {i} in {path}")
                require(np.allclose(np.diff(values[:,I["time"]]),.02,atol=5e-6),f"Physical clock discontinuity {i} in {path}")
                trials+=1

    entries=read(MEDIA/"manifest.json",[])
    require(bool(entries),"No captured MuJoCo videos")
    encoded=0
    for entry in entries:
        mp4=MEDIA/entry["file"]
        frames=pd.read_csv(mp4.with_name(mp4.stem+"_frames.csv"))
        require(len(frames)==entry["frames"],f"Wrong frame count in {mp4}")
        require(np.allclose(frames.playback_s,np.arange(len(frames))/entry["fps"]),f"Invalid playback clock in {mp4}")
        with imageio.get_reader(mp4) as reader:
            require(reader.count_frames()==len(frames),f"Encoded frame count mismatch for {mp4}")
            info=reader.get_meta_data()
            require(list(info["size"])==entry["dimensions"],f"Encoded dimensions mismatch for {mp4}")
            require(abs(info["fps"]-entry["fps"])<=1e-6,f"Encoded rate mismatch for {mp4}")
        for j,source in enumerate(entry["sources"]):
            timeline=pd.read_csv(Path(source["trace"]) if Path(source["trace"]).is_absolute() else ROOT/source["trace"])
            pose=Path(source["poses"])
            with np.load(pose if pose.is_absolute() else ROOT/pose) as physical:
                require(len(physical["qpos"])==len(timeline),f"Raw pose length mismatch in {mp4}")
                require(np.allclose(timeline.time,physical["time"]),f"Pose timestamps and plot disagree in {mp4}")
            indices=frames[f"log_index_{j}"].to_numpy(dtype=int)
            live=indices>=0
            require(np.allclose(frames[f"log_time_{j}"][live],timeline.time.iloc[indices[live]].to_numpy()),
                    f"Encoded plot and raw clock disagree in {mp4}")
        encoded+=len(frames)
    with Image.open(MEDIA/"preview.gif") as preview:
        require(preview.is_animated and preview.n_frames>1,"Preview GIF has no recorded motion")
    log=(OUT/"jobs/pytest.txt").read_text(encoding="utf-8-sig").strip().splitlines()[-1]
    require(" passed " in log and "failed" not in log,"Tests did not pass")
    result=dict(frozen_files=len(archive["files"]),terrain_development=terrain["development"],terrain_heldout=terrain["heldout"],
                completed_ppo_runs=len(runs),ppo_steps=sum(j["step"] for j in runs),
                physics_substeps=sum(j["physics_substeps"] for j in runs),archived_episodes=trials,
                videos=len(entries),encoded_frames=encoded,tests=log)
    write_json(OUT/"verified_delivery.json",result)
    print(result)


if __name__=="__main__":
    verify()
