"""Check phase evidence and replay timing against immutable sources before delivery."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import MODELS, OUTPUT, ROOT, VIDEOS, Z_STAR, digest, write_json
from ..phase12_5a_terrain.geometry import OUT as TERRAIN


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def verify_replays(folder):
    manifest=read(folder/"manifest.json")
    for item in manifest:
        video=folder/item["file"]
        assert video.is_file() and video.stat().st_size>0,video
        timeline=pd.read_csv(video.with_name(video.stem+"_frames.csv"))
        assert len(timeline)==item["frames"]
        np.testing.assert_allclose(np.diff(timeline.playback_s),1./item["fps"],rtol=0,atol=1e-9)
        for key in (k for k in timeline if k.startswith("log_time")):
            value=timeline[key].dropna().to_numpy()
            assert np.all(np.diff(value)>0)
    return len(manifest)


def verify():
    freeze=read(OUTPUT/"freeze_manifest.json")
    for key, expected in freeze["files"].items():
        assert digest(ROOT/key)==expected,key
    assert digest(Z_STAR)==read(OUTPUT/"z_star_manifest.json")["checkpoint_sha256"]
    protocol=read(OUTPUT/"evaluation_protocol.json")
    assert digest(ROOT/"src/phase12_5a/evaluation.py")==protocol["evaluation_code_sha256"]
    assert digest(OUTPUT/"command_schedule_60s.csv")==protocol["command_sha256"]
    for path in MODELS.glob("*/*/run.json"):
        row=read(path)
        assert row["steps"]==row["step"] and row["physical_substeps"]>=10*row["step"],path
        assert digest(path.parent/"validation_best.zip")==row["validation_best"]
    for parent in ("zero-regression","constant-velocity","reversal","full-task","transfer","robustness","spatial"):
        for file in (OUTPUT/parent/"runs").glob("*.npz"):
            raw=pd.read_csv(file.with_suffix(".csv"))
            with np.load(file) as archive:
                for row in raw.itertuples():
                    recorded=archive[f"case_{row.case}"]
                    assert len(recorded)==row.ticks
                    if len(recorded):
                        np.testing.assert_allclose(np.diff(recorded[:,0]),.02,rtol=0,atol=5e-6)
    frozen=read(TERRAIN/"terrain_benchmark_manifest.json")
    for entry in frozen["terrain"]:
        assert digest(ROOT/entry["mjcf"])==entry["sha256"]
        for asset,expected in entry["assets"].items():
            assert digest(ROOT/asset)==expected
    result={"historical_files":len(freeze["files"]),"terrain_scenes":len(frozen["terrain"]),
            "main_videos":verify_replays(VIDEOS),
            "terrain_videos":verify_replays(ROOT/"media/videos/phase12_5a_terrain")}
    write_json(OUTPUT/"verified_delivery.json", result)
    print(result,flush=True)


if __name__=="__main__":
    verify()
