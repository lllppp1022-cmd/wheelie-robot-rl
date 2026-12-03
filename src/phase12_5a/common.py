"""Independent paths, immutable inputs and registered initial states."""
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import json
import os

import numpy as np

from ..model import ROOT, load_config
from ..phase12_3.environment import EQ
from ..phase12_4.plant import Start
from ..phase12_4_4.common import DT, SEEDS, actor_path, digest

PREVIOUS_MODELS = ROOT / "models/phase12_4_4"
PREVIOUS_RESULTS = ROOT / "results/phase12_4_4"
Z_STAR = PREVIOUS_MODELS / "A01/2026/validation_best.zip"
PARENT = "add04ca"
DEFAULT = ROOT / "results/phase12_5a"
OUTPUT = Path(os.getenv("WHEELIE_125A_OUT", str(DEFAULT))).resolve()
MODELS = ROOT / "models/phase12_5a" if OUTPUT == DEFAULT else OUTPUT / "models"
REPORTS = ROOT / "reports" if OUTPUT == DEFAULT else OUTPUT / "reports"
VIDEOS = ROOT / "media/videos/phase12_5a" if OUTPUT == DEFAULT else OUTPUT / "videos"
SPEED_SCAN = (-.60, -.40, -.30, -.20, -.10, -.05, 0., .05, .10, .20, .30, .40, .60)


@lru_cache
def protocol():
    return load_config(ROOT / "configs/phase12_5a/protocol.yaml")


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    temporary.replace(path)


def report(name, content):
    REPORTS.mkdir(exist_ok=True, parents=True)
    (REPORTS / f"PHASE12_5A_{name}.md").write_text(content.strip() + "\n", encoding="utf8")


def split_cases(split, kind, count, speed=0.):
    key = protocol()["seed"][split] + 83 * sum(map(ord, kind))
    rng = np.random.default_rng(key)
    if kind == "ground":
        return [
            Start(pitch_deg=float(p), rate=float(w), speed=float(v))
            for p, w, v in rng.uniform([-.12, -.012, -.046], [.12, .012, .046], (count, 3))
        ]
    return [
        Start(float(np.degrees(EQ) + p), float(w), float(speed + dv))
        for p, w, dv in rng.uniform([-.85, -.055, -.005], [.85, .055, .005], (count, 3))
    ]


def registered_cases():
    return {
        split: {
            key: [asdict(c) for c in split_cases(split, key, count)]
            for key, count in (("ground", numbers[0]), ("static", numbers[1]))
        }
        for split, numbers in (("development", (8, 8)), ("validation", (8, 8)), ("test", (30, 10)), ("disturbance", (6, 6)))
    }
