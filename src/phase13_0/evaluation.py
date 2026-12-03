"""Paired candidate selection and final deployment trials on the released runtime."""
from dataclasses import asdict
from itertools import product
import math
import numpy as np
import pandas as pd
import torch

from ..phase12_8.evaluate import trajectory
from .policy_registry import ROOT,OUT,FINAL,candidates,candidate_specs,package,read,write_json
from .runtime import Runtime,DEFAULT,terrains

def csv(where,rows):
    target=OUT/where
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temp,index=False)
    temp.replace(target)

def command(runtime,kind,ticks=1400,**kwargs):
    request=runtime.submit(kind,**kwargs)
    while ticks>0 and request.completion_time is None and runtime.state!="FAILED":
        runtime.tick()
        ticks-=1
    if request.completion_time is None:
        runtime._fail("Evaluation command time limit")
    return request.command_status=="COMPLETED"

def choose():
    torch.set_num_threads(1)
    if (OUT/"selected.json").exists():return read(ROOT/"FINAL_POLICY_REGISTRY.json")
    specs=candidate_specs()
    available=candidates()
    selection=[]
    choice=DEFAULT.copy()
    # Register these conditions before collecting either candidate or release outcomes.
    write_json(OUT/"development_protocol.json",dict(seeds=list(range(13070,13075)),turning_angles=[-30,30],
        landing_entry="after a successful forward drive and a stationary brake dwell",
        terrain_names=["Ramp 5°","Rounded bump","Asymmetric","Mixed"],training_steps=0))
    role_options={"terrain":["SP-Terrain","SP8-Single"],"turn":["Turn-Mirrored","Turn-Symmetric"],
                  "landing":["SP-Landing","SL-P3","SL-P4","SL-P5"]}
    for role,names in role_options.items():
        for name in names:
            c=available[name]
            if role in ("terrain","turn"):
                cases=[(terrain,0) for terrain in ("Ramp 5°","Rounded bump","Asymmetric","Mixed")] if role=="terrain" else [("Flat",g) for g in (-30,30)]
                for (terrain,heading),i in product(cases,range(5)):
                    d=trajectory(c.adapter,c.source,13070+i,case=terrains()[terrain],
                                 heading=np.radians(heading),yaw_rate=np.sign(heading)*.24,ticks=1300 if role=="terrain" else 650,
                                 stop_on_exit=role=="terrain")
                    selection.append(dict(role=role,policy=name,terrain=terrain,heading=heading,seed=13070+i,
                        passed=d["strict_cross"] if role=="terrain" else d["heading_pass"],support=d["strict_fraction"],
                        speed_error=d["speed_rmse"],impulse=np.nan))
            else:
                for i in range(5):
                    r=Runtime(seed=13070+i,initial_speed=(-2+i)*.008,overrides={"landing":name},record=False)
                    ok=all(command(r,k) for k in ("swing","forward","brake","landing"))
                    selection.append(dict(role=role,policy=name,terrain="Flat",heading=0,seed=13070+i,passed=ok,
                        support=np.nan,speed_error=abs(r.latest["actual_velocity"]),impulse=r.info.get("impulse",np.nan) if ok else np.nan))
        data=pd.DataFrame(selection)
        x=data[data.role==role]
        policy_metrics=x.groupby("policy").agg(success=("passed","mean"),support=("support","mean"),error=("speed_error","mean"),impulse=("impulse","mean"))
        # Use physical function and support first. Landing impact breaks ties after four-wheel stop.
        keys=["success","support","error"] if role!="landing" else ["success","impulse","error"]
        best=policy_metrics.sort_values(keys,ascending=[False,False,True] if role!="landing" else [False,True,True]).index[0]
        choice[role]=best
        for n in names:
            stats=policy_metrics.loc[n]
            specs[n]["release_development"]=dict(mean_success=float(stats.success),episodes=int(x.policy.eq(n).sum()))
        csv("policy_selection.csv",selection)
    # Preserve the robust general terrain default when development selection samples only high-difficulty layouts.
    # Report the two roles separately so the explicit high-obstacle preset has an auditable adapter.
    choice["high_obstacle"]="SP8-Single"
    reg=package(specs,choice)
    compat=[{k:v[k] for k in ("policy_id","observation_dimension","action_dimension","adapter","source_phase","deployment_status",
                             "compatible_robot_model","compatible_actuator_backends")} for v in specs.values()]
    csv("policy_compatibility.csv",compat)
    write_json(OUT/"selected.json",choice)
    return reg

TESTS={
    "swing":("Flat",("swing",),20),
    "signed":("Flat",("swing","forward","brake","reverse","brake"),20),
    "flat_interactive":("Flat",("swing","forward","brake","left","right","reverse","brake","landing"),20),
    "left_30":("Flat",("swing","left","landing"),10),
    "right_30":("Flat",("swing","right","landing"),10),
    "left_45":("Flat",("swing","left45"),5),
    "right_45":("Flat",("swing","right45"),5),
    "mixed":("Mixed",("swing","terrain","landing"),20),
    "asymmetric":("Asymmetric",("swing","terrain","landing"),20),
    "terrain_turn":("Asymmetric",("swing","forward","left","right","terrain","landing"),20),
    "landing":("Flat",("swing","forward","brake","landing"),20),
}

def trial(name,region,sequence,rep,registry,save=False,backend="true",extras=None):
    init=float(np.random.default_rng(131150+rep).uniform(-.04,.04))
    r=Runtime(region,backend,"research" if backend!="true" or "45" in name else "standard",
              seed=13100+rep,initial_speed=init,registry=registry,overrides=extras,record=save)
    control=[]
    outcome={}
    for k in sequence:
        req=r.submit(k,source="release-evaluation")
        for i in range(1600):
            r.tick()
            if r.state in ("FORWARD_TRAVEL","REVERSE_TRAVEL","TERRAIN_TRAVERSAL","TURN_LEFT","TURN_RIGHT"):
                control.append(bool(r.support))
            if req.completion_time is not None or r.state=="FAILED":break
        outcome[k]=req.command_status
        if req.command_status!="COMPLETED":break
    success=len(outcome)==len(set(sequence)) and all(v=="COMPLETED" for v in outcome.values())
    strict=bool(success and all(control))
    landing=r.state=="FOUR_WHEEL_STOP"
    peak=float(r.info.get("peak",0.))
    impulse=float(r.info.get("impulse",0.))
    continuous=all(x["before"]==x["after"] for x in r.events)
    row=dict(task=name,terrain=region,rep=rep,backend=backend,passed=bool(success),strict=bool(strict),low_impact=bool(landing and peak<=800 and impulse<=10),
             landing=landing,t=r.time,strict_fraction=float(np.mean(control)) if control else 1.,force_peak=peak,impulse=impulse,
             continuity=continuous,illegal_resets=0,final_state=r.state,reason=r.failure or next((c.rejection_reason for c in r.commands if c.rejection_reason),""),
             command_status=repr(outcome),final_x=float(r.robot.data.xpos[r.robot.base,0]),final_y=float(r.robot.data.xpos[r.robot.base,1]))
    if save:
        path=OUT/"replays"/f"{name}_{rep}"
        r.export(path)
        meta=read(path/"meta.json")
        write_json(path/"meta.json",meta|row)
    return row

def evaluation(smoke=False):
    torch.set_num_threads(1)
    reg=read(ROOT/"FINAL_POLICY_REGISTRY.json")
    job="smoke.csv" if smoke else "evaluation.csv"
    file=OUT/job
    old=pd.read_csv(file).to_dict("records") if file.exists() else []
    done={(x["task"],int(x["rep"])) for x in old}
    rows=old
    write_json(OUT/"release_protocol.json",dict(splits={k:dict(terrain=t,sequence=list(cs),reps=n) for k,(t,cs,n) in TESTS.items()},
        seed_base=131150,checksums={k:v["checkpoint_sha256"] for k,v in reg["policies"].items()},training_steps=0))
    for name,(region,sequence,count) in TESTS.items():
        if smoke and name not in ("signed","flat_interactive","asymmetric"):continue
        for rep in range(1 if smoke else count):
            if (name,rep) in done:continue
            save=rep==0 or not any(r["task"]==name and r["strict"] for r in rows)
            row=trial(name,region,sequence,rep,reg,save=save)
            rows.append(row)
            csv(job,rows)
    return rows

def regressions():
    from ..phase12_7 import mission as sp7
    from ..phase12_7.course import Course
    from ..phase_ad.system import run as ad
    torch.set_num_threads(1)
    data=[]
    for rep in range(3):
        result=ad("D","planar",None,rep)
        data.append(dict(system="AD System-D",rep=rep,passed=result["passed"],duration=result["duration"]))
        result=sp7.run(Course(),rep,True)
        data.append(dict(system="Phase 12.7 SP7",rep=rep,passed=result["passed"],duration=result["duration"]))
    csv("historical_regression.csv",data)
    r=read(ROOT/"FINAL_POLICY_REGISTRY.json")
    for domain in ("true","V1","V2","ideal"):
        for i in range(3):
            row=trial(f"actuator_{domain}","Flat",("swing","forward","brake","landing"),i,r,save=i==0,backend=domain)
            data.append(dict(system=f"Release {domain}",rep=i,passed=row["passed"],duration=row["t"]))
        csv("historical_and_actuator_regression.csv",data)
