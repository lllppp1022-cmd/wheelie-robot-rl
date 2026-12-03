"""Experiment paths, protocol and shared seed registration."""
from dataclasses import asdict
from functools import lru_cache
import os
from pathlib import Path

import numpy as np

from ..model import ROOT, load_config
from ..phase12_3.environment import EQ
from ..phase12_4.plant import DT, Start
from ..phase12_4_4.common import DOMAINS, PREVIOUS, actor_path, backend, digest, evaluator, get_guard, mode_for
from ..phase12_5a.common import Z_STAR, write_json

DEFAULT = ROOT / "results/phase12_5ar"
OUT = Path(os.environ.get("WHEELIE_125AR_OUT", DEFAULT)).resolve()
MODELS = ROOT / "models/phase12_5ar" if OUT == DEFAULT else OUT / "models"
REPORTS = ROOT / "reports" if OUT == DEFAULT else OUT / "reports"
MEDIA = ROOT / "media/videos/phase12_5ar" if OUT == DEFAULT else OUT / "videos"
SOURCE = ROOT / "results/phase12_5a"
TERRAIN = ROOT / "results/phase12_5a_terrain"
GOALS = (-.2, -.1, 0., .1, .2)
SEEDS = (42, 73, 2026)


@lru_cache
def protocol():
    return load_config(ROOT / "configs/phase12_5ar/protocol.yaml")


def report(name, text):
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"PHASE12_5AR_{name}.md").write_text(text.rstrip()+"\n", encoding="utf8")


def cases(split, count, speed=0., kind="balance"):
    key = protocol()["seed"][split] + sum(ord(c) for c in kind)*97
    rng = np.random.default_rng(key)
    if kind == "ground":
        return [Start(float(pitch), float(angular), float(v))
                for pitch, angular, v in rng.uniform([-.08,-.01,-.046],[.08,.01,.046],size=(count,3))]
    return [Start(float(np.degrees(EQ)+pitch),float(angular),float(speed+v))
            for pitch, angular, v in rng.uniform([-.48,-.04,-.018],[.48,.04,.018],size=(count,3))]


def atomic_csv(frame, path):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(".tmp.csv")
    frame.to_csv(temp,index=False)
    temp.replace(path)
