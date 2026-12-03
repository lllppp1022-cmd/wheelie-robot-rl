from pathlib import Path
import json
import os
import subprocess
from ..phase12_5ar.common import ROOT, Z_STAR, actor_path, digest, write_json
from ..phase12_5ar2.parents import source
from ..phase12_5a_terrain.geometry import catalog

OUT=Path(os.environ.get("WHEELIE_AD_OUT",ROOT/"results/phase_ad")).resolve()
DEFAULT=OUT==ROOT/"results/phase_ad"
MODELS=ROOT/"models/phase_ad" if DEFAULT else OUT/"models"
MEDIA=ROOT/"media/videos/phase_ad" if DEFAULT else OUT/"videos"
REPORTS=ROOT/"reports" if DEFAULT else OUT/"reports"
BASE="a53381b"
def read(path):
    return json.loads(path.read_text(encoding="utf8"))
def parent(name):
    if name=="GC1":
        return ROOT/"models/phase12_5ar2/formal/GC1/73/validation_best.zip"
    return ROOT/source(name)["path"]
def freeze():
    previous=read(ROOT/"results/phase12_5ar2/freeze_manifest.json")["files"]
    tracked=subprocess.check_output(["git","ls-tree","-rz","--name-only",BASE],cwd=ROOT).decode().split("\0")
    paths=set(previous)|{p for p in tracked if "phase12_5ar2" in p.lower() or "phase12_5ar3" in p.lower()}
    hashes={key:digest(ROOT/key) for key in sorted(paths)}
    if any(hashes[k]!=v for k,v in previous.items()):raise RuntimeError("Frozen source changed")
    changed=subprocess.check_output(["git","diff","--name-only","-z",BASE],cwd=ROOT).decode().split("\0")
    if paths.intersection(changed):raise RuntimeError("Historical R2 source changed")
    reg={name:str(parent(name).relative_to(ROOT)) for name in ("Z-Star","V-Plus","V-Minus","GC1")}
    reg.update({f"P2-{s}":str(actor_path("P2",s).relative_to(ROOT)) for s in (42,73,2026)})
    write_json(OUT/"policy_registry.json",{k:dict(path=v,sha256=digest(ROOT/v)) for k,v in reg.items()})
    write_json(OUT/"freeze_manifest.json",dict(baseline=BASE,files=hashes,terrain={c.key:("3d" if c.kind=="T5" else "planar/3d") for c in catalog(split="heldout")}))
    REPORTS.mkdir(exist_ok=True,parents=True)
    (REPORTS/"PHASE_AD_BASELINE_FREEZE.md").write_text(f"# AD 历史冻结\n\n已核验 {len(paths)} 个历史文件。独立地形仅登记适用模型。\n",encoding="utf8")
    print(len(paths),flush=True)
