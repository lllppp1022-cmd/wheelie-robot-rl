"""Project paths, experiment identities, and durable data helpers."""
from functools import lru_cache
import json
import os
from pathlib import Path

from ..phase12_5ar.common import ROOT, atomic_csv, digest, load_config, write_json

DEFAULT = ROOT / "results/phase12_5ar2"
OUT = Path(os.environ.get("WHEELIE_125AR2_OUT", DEFAULT)).resolve()
MODELS = ROOT / "models/phase12_5ar2" if OUT == DEFAULT else OUT / "models"
REPORTS = ROOT / "reports" if OUT == DEFAULT else OUT / "reports"
MEDIA = ROOT / "media/videos/phase12_5ar2" if OUT == DEFAULT else OUT / "videos"
OLD = ROOT / "results/phase12_5ar"
BASELINE = "ab8fe883bcdedb9014aa71dece1f1ad5132c987c"
SEEDS = (42, 73, 2026)
GOALS = (-.20, -.10, 0., .10, .20)
MIDDLE = (-.15, -.05, .05, .15)
PARENT_GOAL = {"Z-Star": 0., "V-Plus": .20, "V-Minus": -.20}
GROUPS = dict(zip((f"GC{x}" for x in range(1, 7)),
                  ((p, c) for p in PARENT_GOAL for c in ("direct", "progressive"))))


@lru_cache
def config():
    return load_config(ROOT / "configs/phase12_5ar2/protocol.yaml")


def read(path, fallback=None):
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else fallback


def report(name, body):
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"PHASE12_5AR2_{name}.md").write_text(body.rstrip() + "\n", encoding="utf8")


def state(stage, status, reason):
    print(stage, status, reason, flush=True)
    write_json(OUT / "stage_status" / (stage + ".json"), dict(stage=stage, status=status, reason=reason))


def record_paths(mode):
    return sorted((MODELS / mode).glob("*/*/run.json"))
