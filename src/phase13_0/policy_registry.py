"""Freeze the historical release and resolve each deployed policy to an exact checkpoint."""
from dataclasses import asdict, dataclass
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

import pandas as pd
import torch
from stable_baselines3 import PPO
from ..phase_ad.common import ROOT, digest, read, write_json
from ..phase_ad.experiments import weights
from ..phase12_4_4.common import actor_path
from ..phase12_7.refinement import checkpoint
from ..phase12_8.core import selected

OUT=ROOT/"results/phase13_0"
FINAL=ROOT/"results/final"
MEDIA=ROOT/"media/videos/final"
FIGURES=ROOT/"media/figures/final"
MODELS=ROOT/"models/release"
BASELINE="phase12.8"

@dataclass(frozen=True)
class Candidate:
    source: Path
    adapter: str
    skill: str
    maturity: str
    phase: str
    seed: int
    scope: str
    evidence: str

def candidates():
    result={}
    def add(name,path,adapter,skill,status,phase,seed,scope,evidence):
        result[name]=Candidate(path,adapter,skill,status,phase,seed,scope,evidence)
    add("P2",actor_path("P2",2026),"swing","swing","VERIFIED","12.4.3",2026,"natural four-wheel starts","results/phase12_8/systems/episodes.csv")
    add("Z-Star",weights("Z-Star"),"compact","balance","VERIFIED","12.4.4",2026,"zero speed and braking","results/phase_ad/skill_handover/episodes.csv")
    for n,s,goal in [("V-Plus",73,.2),("V-Minus",2026,-.2)]:
        add(n,weights(n),"fixed","forward" if goal>0 else "reverse","VERIFIED","12.5A-R",s,f"{goal:+.2f} m/s on flat",
            "results/phase_ad/skill_handover/episodes.csv")
    p=checkpoint("SP-Terrain",1271,"true")
    add("SP-Terrain",p,"Single","terrain","VERIFIED","12.7",1271,"known course and documented layouts","results/phase12_8/holdout/episodes.csv")
    add("SP8-Single",selected("Single"),"Single","terrain","LIMITED","12.8",1281,"explicit developed high obstacle configuration","results/phase12_8/terrain/episodes.csv")
    turn=selected("Turn").parent/"131072.zip"
    add("Turn-Mirrored",turn,"Turn-Symmetric","turn","VERIFIED","12.8",1281,"relative ±30° from rolling double support","results/phase12_8/turn/episodes.csv")
    add("Turn-Symmetric",selected("Turn-Symmetric"),"Turn-Symmetric","turn","LIMITED","12.8",1281,"experimental expanded steering policy","results/phase12_8/turn/episodes.csv")
    add("SP-Landing",checkpoint("SP-Landing",1271,"true"),"SL-Frozen","landing","VERIFIED","12.7",1271,"landing after Z-Star stop","results/phase12_7/exit_missions/episodes.csv")
    for n in ("SL-P2","SL-P3","SL-P4","SL-P5"):
        add(n,selected(n),n,"landing","LIMITED" if n=="SL-P4" else "EXPERIMENTAL","12.8",1281,"documented rolling starts only","results/phase12_8/landing/episodes.csv")
    for n in ("A-Extended","A2"):
        add(n,checkpoint(n,1271,"true"),"Single","velocity","EXPERIMENTAL","12.7",1271,"signed speed command up to ±0.60 m/s","results/phase12_8/velocity/episodes.csv")
    for n,adapter in (("SP8-Diff","Diff"),("SP8-DR","DR")):
        add(n,selected(adapter),adapter,"terrain","EXPERIMENTAL","12.8",1281,"lateral differential terrain research","results/phase12_8/holdout/episodes.csv")
    add("SL-True",weights("SL-True"),"SL-Frozen","landing","LIMITED","12.6 AD",1701,"historical planar baseline","results/phase_ad/soft_landing/episodes.csv")
    return result

def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()

def freeze():
    commit=subprocess.check_output(["git","rev-parse",BASELINE],cwd=ROOT,text=True).strip()
    prefixes=("src/","tests/","assets/","configs/","models/","data/","results/","media/","terrains/","reports/","scripts/","run_phase")
    raw=subprocess.check_output(["git","ls-tree","-rz","--name-only",commit],cwd=ROOT)
    paths=[f for f in raw.decode().split("\0") if f.startswith(prefixes)]
    changed=subprocess.check_output(["git","diff","--name-only","-z",commit],cwd=ROOT).decode().split("\0")
    if set(paths).intersection(changed):raise ValueError("Historical tagged paths have changed")
    previous=read(ROOT/"results/phase12_8/freeze_manifest.json")["files"]
    manifest={f:digest(ROOT/f) for f in sorted(set(paths)|set(previous))}
    for f,h in previous.items():
        if manifest.get(f)!=h:raise ValueError(f"Prior frozen asset differs: {f}")
    write_json(OUT/"freeze_manifest.json",dict(commit=commit,files=manifest))
    archive=dict.fromkeys(paths,True)
    pd.DataFrame([dict(path=f,sha256=h,size=(ROOT/f).stat().st_size,
          source_phase=next((q for q in Path(f).parts if q.lower().startswith("phase")), "shared"),
          status="tagged and unchanged" if f in archive else "inherited local hash verified") for f,h in manifest.items()]).to_csv(
          OUT/"frozen_file_index.csv",index=False)
    from ..phase12_2.simulation import nominal
    robot,drive,actuator=nominal()
    write_json(OUT/"frozen_mechanics.json",dict(robot=robot,wheel_pd=drive,true=actuator,backend=["true","V1","V2","ideal"]))
    (ROOT/"reports/PHASE13_0_BASELINE_FREEZE.md").write_text(
        f"# 历史成果冻结\n\n已核验历史提交 {commit} 中 {len(manifest):,} 个源码、模型、配置和证据文件。\n",encoding="utf8")

def network(path):
    with zipfile.ZipFile(path) as archive:
        if "policy.pth" not in archive.namelist():return None
        state=torch.load(io.BytesIO(archive.read("policy.pth")),map_location="cpu",weights_only=True)
        metadata=json.loads(archive.read("data")) if "data" in archive.namelist() else {}
    layers=[v for k,v in state.items() if k.startswith("mlp_extractor.policy_net.") and k.endswith(".weight")]
    out=state.get("action_net.weight")
    if not layers or out is None:raise ValueError("Unrecognized policy tensor layout")
    return dict(observation_dimension=int(layers[0].shape[1]),action_dimension=int(out.shape[0]),
                network_architecture=[int(v.shape[0]) for v in layers],checkpoint_steps=metadata.get("num_timesteps"),
                checkpoint_seed=metadata.get("seed"))

def inventory():
    torch.set_num_threads(1)
    rows=[]
    for path in sorted((ROOT/"models").rglob("*.zip")):
        if MODELS in path.parents:continue
        row=dict(checkpoint_path=relative(path),checkpoint_sha256=digest(path))
        try:
            info=network(path)
            row.update(info or {},status="PPO tensors read" if info else "not a PPO checkpoint")
        except (OSError,RuntimeError,ValueError,KeyError,zipfile.BadZipFile) as e:
            row.update(status="unreadable",error=str(e))
        rows.append(row)
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT/"checkpoint_inventory.csv",index=False)

def candidate_specs():
    torch.set_num_threads(1)
    specs={}
    for name,c in candidates().items():
        info=network(c.source)
        actor=PPO.load(c.source,device="cpu")
        if actor.observation_space.shape!=(info["observation_dimension"],) or actor.action_space.shape!=(info["action_dimension"],):
            raise ValueError(name)
        run_path=c.source.parent/"run.json"
        run=read(run_path) if run_path.exists() else {}
        old_parent=(run.get("origin") or run.get("parent") or run.get("initial_policy") or run.get("initial_actor") or run.get("initialization"))
        if old_parent and Path(old_parent).is_absolute():
            try:old_parent=relative(old_parent)
            except ValueError:old_parent=None
        a=c.adapter
        schema={"swing":"P2 SwingEnv observation (frozen simulator)", "compact":"H-Compact 32",
                "fixed":"H-Compact + signed estimated speed / 0.35 + trained target / 0.20"}.get(a,
                "H-Compact + estimated speed, target, and error / 0.60; Spatial variant "+a)
        specs[name]=dict(policy_id=name,source_phase=c.phase,checkpoint_path=relative(c.source),
                         checkpoint_sha256=digest(c.source),parent_policy=old_parent,training_seed=c.seed,
                         training_backend=run.get("training_backend",run.get("backend",run.get("domain",run.get("mode","true")))),training_steps=info["checkpoint_steps"],
                         adapter=a,skill=c.skill,deployment_status=c.maturity,scope=c.scope,observation_schema=schema,
                         observation_normalization=schema,required_history=6,action_mapping="Phase 12.8 common-scale mix" if info["action_dimension"]==2 else "shared signed command",
                         compatible_robot_model=["3d"],compatible_actuator_backends=["true"],supported_tasks=[c.skill],evidence=c.evidence,
                         validation_metrics=run.get("validation"),test_metrics=c.evidence,known_failure_modes=c.scope,**info)
    return specs

def package(specs,default):
    MODELS.mkdir(exist_ok=True,parents=True)
    sums=[]
    for name,row in specs.items():
        p=MODELS/(name+".zip")
        src=ROOT/row["checkpoint_path"]
        if not p.exists():shutil.copyfile(src,p)
        if digest(p)!=row["checkpoint_sha256"]:raise ValueError(p)
        row["release_path"]=relative(p)
        sums.append(f"{row['checkpoint_sha256']}  {p.name}")
    from ..phase12_4_3.common import V1,V2
    actuators={}
    for domain,origin in (("V1",V1),("V2",V2)):
        dst=MODELS/f"actuator_{domain}.pt"
        if not dst.exists():shutil.copyfile(origin,dst)
        sha=digest(origin)
        if digest(dst)!=sha:raise ValueError(dst)
        sums.append(f"{sha}  {dst.name}")
        actuators[domain]=dict(origin=relative(origin),release_path=relative(dst),sha256=sha,deployment="EXPERIMENTAL")
    reg=dict(default=default,policies=specs,actuators=actuators,release_training_steps=0)
    write_json(ROOT/"FINAL_POLICY_REGISTRY.json",reg)
    write_json(MODELS/"policy_registry.json",reg)
    (MODELS/"checksums.sha256").write_text("\n".join(sums)+"\n",encoding="ascii")
    return reg
