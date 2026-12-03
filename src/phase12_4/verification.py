"""Verify frozen hashes, formal denominators and every video-to-log mapping."""
from pathlib import Path

import imageio.v2 as iio
import numpy as np
import pandas as pd
from PIL import Image

from ..experiments import write_json
from ..model import ROOT, load_config
from .plant import GROUPS, SEEDS, digest, protocol
from .study import variants


def verify(out,root=ROOT):
    frozen=load_config(out/"freeze_manifest.json")["files"]
    for path,checksum in frozen.items():
        assert digest(ROOT/path)==checksum,path
    for g in GROUPS:
        for seed in SEEDS:
            model=root/"models/phase12_4"/g/str(seed)
            log=load_config(model/"run.json")
            assert log["executed_steps"]==protocol()["formal_timesteps"]
            for tag in ("initial","early","middle","best","last"):
                sha=[r["sha256"] for r in log["snapshots"] if r["tag"]==tag][-1]
                assert digest(model/f"{tag}.zip")==sha,(g,seed,tag)
    t=pd.read_csv(out/"full_task/episodes.csv")
    for g in GROUPS:
        q=t[t.group==g]
        assert len(q)==60 and q.groupby("training_seed").case_id.nunique().eq(20).all(),g
        for seed in SEEDS:
            f=root/"models/phase12_4"/g/str(seed)/"best.zip"
            assert q[q.training_seed==seed].swing_checkpoint_sha256.eq(digest(f)).all()
    for g in ("B0","B1"):
        assert len(t[t.group==g])==20
    transfer=pd.read_csv(out/"transfer/episodes.csv")
    spatial=pd.read_csv(out/"spatial/episodes.csv")
    robust=pd.read_csv(out/"robustness/episodes.csv")
    assert len(transfer)==680 and len(spatial)==520 and len(robust)==6*len(list(variants()))*6
    assert restore_pass(out)
    media=root/"media/videos/phase12_4"
    manifest=load_config(media/"manifest.json")
    for entry in manifest:
        path=media/entry["file"]
        frames=pd.read_csv(media/f"{path.stem}_frames.csv")
        assert len(frames)==entry["frames"]
        for j,name in enumerate(entry["csv"]):
            f=Path(name)
            raw=pd.read_csv(f)
            if not "outcomes" in entry:
                entry["outcomes"]=[]
            if len(entry["outcomes"])==j:
                v=load_config(f.with_suffix(".json"))
                entry["outcomes"].append({k:v[k] for k in ("controller","testing_actuator","balance_seed",
                                 "switch_s","success_10","success_60","stop_reason","model_sha256")})
            ids=frames[f"log_index_{j}"].to_numpy()
            use=ids>=0
            assert (abs(frames.loc[use,"playback_s"]-frames.loc[use,f"log_time_{j}"])<=.010001).all()
            np.testing.assert_allclose(raw.time.to_numpy()[ids[use]],frames.loc[use,f"log_time_{j}"])
            if path.name=="main_protocol_full_task_60s.mp4":
                switch=raw.loc[raw.status=="HANDOVER","time"]
                assert len(switch)==1 and raw.contact_mode.iloc[0]=="four_wheels"
                stable=raw[raw.time>=float(switch.iloc[0])+.0199]
                assert len(stable)==3000 and stable.contact_mode.eq("front_only").all()
        with iio.get_reader(path,format="ffmpeg") as read:
            assert read.count_frames()==entry["frames"]
            assert read.get_meta_data()["fps"]==25.
    gifs=list(media.glob("*.gif"))
    for p in gifs:
        with Image.open(p) as img:
            assert img.n_frames>1
    write_json(media/"manifest.json",manifest)
    collection=pd.read_csv(out/"handover/collection_index.csv")
    report={"frozen_files":len(frozen),"formal_runs":len(GROUPS)*len(SEEDS),"main_true_trials":len(t),
           "transfer_trials":len(transfer),"spatial_trials":len(spatial),"robustness_trials":len(robust),
           "handover_trajectories":int(collection.trajectories.sum()),"handover_states":int(collection.snapshots.sum()),
           "figures":len(list((out/"figures").glob("*.png"))),"mp4_files":len(manifest),"gif_files":len(gifs),
           "decoded_frames":sum(v["frames"] for v in manifest)}
    write_json(out/"verification.json",report)
    return report


def restore_pass(out):
    x=pd.read_csv(out/"handover/restore.csv")
    return len(x)==6 and bool(x.passed.all())
