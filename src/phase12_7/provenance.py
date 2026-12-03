"""Resolve actual model, evaluation and parent seeds in replay metadata."""
from pathlib import Path
from .baseline import ROOT,OUT,MEDIA,read,write_json

def repair_metadata():
    for f in (OUT/"replays").glob("*/meta.json"):
        m=read(f)
        if m.get("checkpoint"):
            p=Path(m["checkpoint"])
            if p.parent.name.isdigit():m["training_seed"]=int(p.parent.name)
            else:continue
            m["seed"]=m["training_seed"]
            m["initial_condition_seed"]=190001 if f.parent.name.startswith("nine_") else 19181+int(m.get("rep",0))
            write_json(f,m)
    # Each video has its own JSON; invalidate its cache when displayed metadata changed.
    for f in MEDIA.glob("Video-*.json"):
        v=read(f)
        if any(s["metadata"]!=read(Path(s["source"])/"meta.json") for s in v["sources"]):
            v["trace_hashes"]=[]
            write_json(f,v)
