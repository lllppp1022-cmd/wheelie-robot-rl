"""Registered comparisons, actuator isolation and final workflow audits."""
from itertools import product
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import torch
import mujoco
import stable_baselines3
import imageio_ffmpeg
from ..phase12_3.environment import BalanceEnv
from ..phase12_5ar.common import atomic_csv,DOMAINS,backend,mode_for
from ..phase12_7.refinement import checkpoint
from .core import OUT,ROOT,MODELS,VIDEOS,selected,digest,read,write_json
from .control import sides
from .evaluate import trajectory,save_csv
from .mission import mission,LONG,ASYM
from .train import train
from .terrain import development

def actuator():
    rows=[]
    for domain in ("true","ideal","V1","V2"):
        with backend(DOMAINS[domain]):
            def make():
                env=BalanceEnv(mode_for(domain),"3d",1)
                env.reset(seed=128118)
                return env.robot.actuator
            left,right=make(),make()
            max_error=0.;max_right=0.;max_left=0.
            for tick in range(75):
                u=float(.55*np.sin(tick/12))
                speed=np.zeros(4)
                a=left.step(sides([u,0]),speed,.02)
                b=right.step(np.repeat(u,4),speed,.02)
                max_error=max(max_error,float(abs(a-b).max()))
            l,r=make(),make()
            for tick in range(75):
                a=l.step(sides([.35,.35]),np.zeros(4),.02)
                b=r.step(np.array([0.,0.,0.,0.]),np.zeros(4),.02)
                max_right=max(max_right,float(abs(a[[1,3]]-b[[1,3]]).max()))
                max_left=max(max_left,float(abs(a[[0,2]]-b[[0,2]]).max()))
                if tick%5==0:
                    rows.append(dict(domain=domain,tick=tick,left_ref=a[0],right_ref=a[1],no_input_right_ref=b[1],common_error=max_error))
            if max_error>1e-7 or max_left>1e-7 or max_right<.01:raise ValueError(f"Actuator isolation {domain}")
    save_csv("actuator",rows)

def velocity():
    rows=[]
    # Reuse the AD continuous clock and produce paired single-actor tracking traces.
    from ..phase_ad import program
    from unittest.mock import patch
    for n,p in (("A-Extended",checkpoint("A-Extended",1271,"true")),("Velocity",selected("Velocity"))):
        with patch.object(program,"OUT",OUT),patch.object(program,"weights",lambda _n:p):
            for i in range(5):
                rows.extend(program.evaluate_program(n,i,f"velocity_{n}" if i==0 else None))
        records=[]
        for v,g,i in product((-.6,0.,.6),(-.6,-.4,-.2,0.,.2,.4,.6),range(5)):
            records.append(trajectory("Velocity",p,128444+i,speed=v,goal=g,ticks=650,save=f"velocity_fixed_{g}" if i==0 and v==0. else None)|dict(label=n))
        save_csv("velocity_fixed_"+n,records)
    d=pd.DataFrame(rows)
    d["ad_pass"]=d.passed
    d["passed"]=d.passed & ((d.target!=0.)|(d.rmse<=.05))
    save_csv("velocity",d.to_dict("records"))

def transfer(kind):
    scenarios=[("terrain","Diff",selected("Diff"),[c for c in development() if c.kind=="T-A1"][:1]),
               ("landing","SL-P3",selected("SL-P3"),[None])]
    train_domains=("V1","V2","true","ideal") if kind=="matched" else ("V1","V2","true")
    rows=[]
    if kind=="independent":scenarios=scenarios[:1]
    for task,name,source,cases in scenarios:
        for training in (("true",) if kind=="zero" else train_domains):
            group=f"{kind}-{name}"
            if kind!="zero":
                train(name,131072,12833,training,source=source,resume=True,scratch=kind=="independent",group=group)
            p=source if kind=="zero" else selected(group,12833,training).parent/"131072.zip"
            for test,case,i in product(("V1","V2","true","ideal"),cases,range(4)):
                rows.append(trajectory(name,p,128770+i,test,case=case,speed=0. if task=="landing" else .2,
                     goal=0. if task=="landing" else .2,ticks=360 if task=="landing" else 1700,stop_on_exit=task=="terrain",
                     save=f"transfer_{training}" if kind=="matched" and task=="terrain" and test=="true" and i==0 else None)
                     |dict(task=task,training_backend=training,train_seed=12833,steps=0 if kind=="zero" else 131072,
                           origin="random" if kind=="independent" else str(source)))
                save_csv("transfer_"+kind,rows)

def formal():
    table=OUT/"formal"/"episodes.csv"
    rows=pd.read_csv(table).to_dict("records") if table.exists() else []
    done_groups=len(rows)//4
    if len(rows)%4:raise ValueError("Partial formal group")
    lock=OUT/"formal"/"registration.json"
    parents={k:digest(selected(k)) for k in ("Diff","Turn","SL-P3")}
    protocol=dict(parent_hashes=parents,seeds=[42,73,2026],steps=131072,repeats=20)
    if lock.exists() and read(lock)!=protocol:raise ValueError("Formal protocol parent mismatch")
    write_json(lock,protocol)
    for seed_index,seed in enumerate(protocol["seeds"]):
        if done_groups>=(seed_index+1)*protocol["repeats"]:continue
        for n in parents:
            train(n,protocol["steps"],seed,source=selected(n),resume=True)
        for i in range(protocol["repeats"]):
            if seed_index*protocol["repeats"]+i<done_groups:continue
            for label,c in (("long",LONG),("asym",ASYM)):
                rows.append(mission("SP8-Diff",c,i,seed,travel_path=selected("Diff",seed),
                        landing_path=selected("SL-P4"),save=f"formal_{label}_{seed}" if i==0 else None)|dict(task=label))
            rows.append(trajectory("Turn",selected("Turn",seed),128501+i,heading=np.radians(30*(-1)**i),
                         yaw_rate=.25*(-1)**i,ticks=650)|dict(task="turn",train_seed=seed))
            rows.append(trajectory("SL-P3",selected("SL-P3",seed),128601+i,goal=0.,speed=(-.2,0.,.2)[i%3],
                         ticks=360)|dict(task="landing",train_seed=seed))
            save_csv("formal",rows)

def verify():
    manifest=read(OUT/"freeze_manifest.json")
    for p,h in manifest["files"].items():
        if digest(ROOT/p)!=h:raise ValueError(p)
    rows=[]
    for f in sorted(MODELS.glob("*/*/*/run.json")):
        r=read(f)
        if r["sha256"]!=digest(Path(r["checkpoint"])):raise ValueError(f)
        if r["origin"] and r["origin_sha256"]!=digest(Path(r["origin"])):
            paths=list(Path(r["origin"]).parent.glob("[0-9]*.zip"))
            if not any(digest(p)==r["origin_sha256"] for p in paths):raise ValueError(f"{f}: invalid parent")
        rows.append({k:r[k] for k in ("name","seed","domain","budget_steps","environment","origin","origin_sha256",
                                     "checkpoint","sha256","obs","actions","deterministic_init_error")})
    atomic_csv(pd.DataFrame(rows),OUT/"training_budget_ledger.csv")
    v=read(VIDEOS/"manifest.json") if (VIDEOS/"manifest.json").exists() else []
    for row in v:
        src=Path(row["video"])
        frames,seconds=imageio_ffmpeg.count_frames_and_secs(str(src))
        if digest(src)!=row["sha256"] or frames!=row["frames"] or abs(seconds-row["duration_s"])>.06:raise ValueError(src)
        for s in row["sources"]:
            f=Path(s["source"])
            if digest(f/"trace.csv.gz")!=s["log_sha256"] or digest(f/"poses.npz")!=s["poses_sha256"]:raise ValueError(f)
            d=pd.read_csv(f/"trace.csv.gz");q=np.load(f/"poses.npz")["qpos"]
            if len(d)!=len(q) or not np.all(np.diff(d.time)>0):raise ValueError(f)
    expected={"terrain":168,"holdout":168,"turn":320,"landing":245,"landing_extension":49,"landing_asymmetric":60,"path":60,
              "transfer_zero":32,"transfer_matched":128,"transfer_independent":48,"systems":110,"formal":240,"formal_integrated":180,"formal_integrated_fixed":180,"velocity":90}
    result={}
    evaluation_ticks={}
    pending=[]
    for name,n in expected.items():
        file=OUT/name/"episodes.csv"
        if not file.exists():
            pending.append(name)
            continue
        scored=pd.read_csv(file)
        length=len(scored)
        result[name]=length
        if "duration" in scored and "ticks" in scored:
            ticks=scored.ticks.fillna((scored.duration/.02).round())
            evaluation_ticks[name]=int(ticks.sum())
        elif "duration" in scored:
            evaluation_ticks[name]=int((scored.duration/.02).round().sum())
        elif "ticks" in scored:
            evaluation_ticks[name]=int(scored.ticks.sum())
        if length!=n:pending.append(name)
    write_json(OUT/"release_verification.json",dict(frozen_files=len(manifest["files"]),models=len(rows),
               steps=sum(r["budget_steps"] for r in rows),decoded_videos=len(v),episode_counts=result,evaluation_control_ticks=evaluation_ticks,unfinished=sorted(pending)))
    cpu=subprocess.check_output(["powershell","-NoProfile","-Command","(Get-CimInstance Win32_Processor).Name"],text=True).strip()
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],text=True).strip()
    write_json(OUT/"resources.json",dict(cpu=cpu,gpu=gpu,torch=torch.__version__,mujoco=mujoco.__version__,sb3=stable_baselines3.__version__,cuda=torch.cuda.is_available()))
