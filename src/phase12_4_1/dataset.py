"""Collect causal endpoint histories and split by independent ground-start trajectories."""
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
import gzip
from itertools import product
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from ..experiments import write_json
from ..model import ROOT, WHEELS
from ..phase12_4.environment import SwingEnv
from ..phase12_4.evaluation import checkpoint
from ..phase12_4.handover import read_traces
from ..phase12_4.plant import Start, baseline_actions, g2_observation, pending, snapshot
from .common import MODE, SEEDS, evaluator, predict, protocol


def design(quick=False):
    p=protocol()
    rng=np.random.default_rng(p["trajectory_seed"])
    tasks=[]
    for backend in MODE:
        sources=[("B0",-1,"open",48)]
        sources.extend((g,s,"best",24) for g,s in product(("S2","S3"),SEEDS))
        sources.extend([("S6",42,"last",16),("S3",42,"last",20)])
        for group,seed,tag,n in sources:
            n=5 if quick else n
            nids=np.arange(n)
            code=sum(ord(x) for x in backend+group+tag)+seed
            split_rng=np.random.default_rng(p["split_seed"]+code)
            split_rng.shuffle(nids)
            for j in range(n):
                split="unseen" if group=="S6" else "train" if nids[j]<int(.70*n) else (
                        "validation" if nids[j]<int(.85*n) else "test")
                name=f"{backend}-{group}-{seed}-{tag}-{j:03d}"
                speed=float(rng.uniform(-.07,.07))
                forces=()
                if (j%5)==4:
                    forces=((float(rng.uniform(.48,.78)),.08,float(rng.choice((-1.,1.)))*5.,0.),)
                    if split=="test":
                        split="perturbed_test"
                spec={"trajectory_id":name,"backend":backend,"source":group,"seed":seed,"tag":tag,"split":split,
                      "start":Start(speed=speed,forces=forces),"rng_seed":int(rng.integers(0,2**31-1))}
                if group=="B0":
                    spec["commands"]=(baseline_actions() if j%4!=2 else
                        np.r_[np.full(13+int(rng.integers(-1,2)),rng.uniform(.86,.94)),
                              np.full(12+int(rng.integers(-1,2)),rng.uniform(-1.,-.94)),np.zeros(21)])
                tasks.append(spec)
    return tasks


def layer(s):
    if abs(s["speed"])>.43:
        return "D5"
    if s["pending"]>.65:
        return "D4"
    rate=abs(s["rate"])
    if rate>2.75:
        return "D6"
    if rate>1.65:
        return "D3"
    if rate>.48:
        return "D2"
    return "D1"


def build_trace(spec):
    group,seed,tag,mode=(spec[k] for k in ("source","seed","tag","backend"))
    env=SwingEnv(mode,history=1,stage=3,permit_switch=False)
    observation,_=env.reset(seed=spec["rng_seed"],options={"start":spec["start"]})
    actor=None if group=="B0" else evaluator(checkpoint(ROOT,group,seed,tag))
    previous=deque(maxlen=protocol()["short_history"]+1)
    previous.append(g2_observation(env.plant,env.measurement))
    states=[]
    support=0
    for k in range(1,env.limit+1):
        if actor is None:
            sequence=spec["commands"]
            if k>len(sequence)+16:
                break
            u=sequence[k-1] if k<=len(sequence) else 0.
        else:
            u=predict(actor,observation[None])[0,0]
        observation,_,end,cut,_=env.step([u])
        s=env.s
        row=g2_observation(env.plant,env.measurement)
        previous.append(row)
        support=support+1 if s.lifted else 0
        angle=float(np.degrees(s.pitch))
        if s.lifted and 9.4<=angle<=50. and abs(s.rate)<=5.6 and abs(s.speed)<=1.35:
            right=snapshot(env.plant)
            c=dict(tick=k,time=k*.02,pitch=angle,rate=float(s.rate),speed=float(s.speed),
                   previous_action=float(u),pending=pending(env.plant),
                   ref=float(env.robot.reference.mean()),ref_peak=float(abs(env.robot.reference).max()),
                   fl=float(s.normal[0]),fr=float(s.normal[1]),rear=float(s.normal[2:].sum()),
                   rear_gap=float(s.rear_gap),wheel_speed=env.robot.speeds.tolist(),support_ticks=support)
            c["stratum"]=layer(c)
            right["observation_history"]=np.stack(previous)
            right["normalization"]=env.plant.protocol["observation"]
            right["sensor_bias"]=env.plant.sensor_bias.copy()
            right["sensor_rng"]=deepcopy(env.plant.np_random.bit_generator.state)
            right["sensor_measurement"]=env.measurement.copy()
            c["state"]=right
            states.append(c)
        if end or cut:
            break
    return {**spec,"states":states,"metrics":env.episode_metrics()}


def legacy_traces():
    source=ROOT/"results/phase12_4"
    for index,trace in enumerate(read_traces(source,"development")):
        data=[]
        for j,(r,s) in enumerate(zip(trace["rows"],trace["snapshots"])):
            if not r["strict_support"] or not 10<=r["pitch_deg"]<=48 or abs(r["pitch_rate"])>5.6:
                continue
            state=dict(s,observation_history=np.asarray([x["g2_observation"]
                       for x in trace["snapshots"][max(0,j-protocol()["short_history"]):j+1]]))
            q={"tick":j,"time":r["time"],"pitch":r["pitch_deg"],"rate":r["pitch_rate"],
               "speed":r["body_speed"],"previous_action":r["command_linear"],"pending":r["pending_max"],
               "ref":float(s["robot"]["reference"].mean()),"ref_peak":float(abs(s["robot"]["reference"]).max()),
               "fl":r["contact_force_fl"],"fr":r["contact_force_fr"],"rear":r["rear_normal_force"],
               "rear_gap":r["rear_gap"],"support_ticks":r["support_ticks"],
               "wheel_speed":[r[f"wheel_speed_{w}"] for w in WHEELS],"state":state}
            q["stratum"]=layer(q)
            data.append(q)
        yield {"trajectory_id":f"legacy-B0-{index:03d}","backend":"true","source":"legacy_B0","seed":-1,
               "tag":"open","split":"train","start":trace["case"]["start"],"rng_seed":41682+index,
               "states":data,"metrics":{"two_wheel":bool(data),"failure_reason":"legacy_integrated"}}


def build(out,bank,execute,quick=False):
    bank.mkdir(parents=True,exist_ok=True)
    p=protocol()
    planned=design(quick)
    write_json(bank/"trajectory_design.json",
        [{k:(asdict(v) if k=="start" else v.tolist() if isinstance(v,np.ndarray) else v) for k,v in tr.items()}
         for tr in planned])
    tracks=execute(build_trace,planned)
    if not quick:
        tracks.extend(legacy_traces())
    ids,rows=[],[]
    for t in tracks:
        key={k:t[k] for k in ("trajectory_id","backend","source","seed","tag","split","rng_seed")}
        ids.append({**key,"candidate_count":len(t["states"]),"initial_speed":t["start"].speed,
                    "initial_force_schedule":repr(t["start"].forces),"valid_lift":t["metrics"]["two_wheel"],
                    "rollout_reason":t["metrics"]["failure_reason"]})
        for s in t["states"]:
            rows.append({**key,**{k:v for k,v in s.items() if k!="state"}})
    by=pd.DataFrame(ids)
    by.to_csv(bank/"trajectories.csv",index=False)
    pd.DataFrame(rows).to_csv(bank/"states.csv",index=False)
    for backend in MODE:
        for split in ("train","validation","test","unseen","perturbed_test"):
            data=[t for t in tracks if t["backend"]==backend and t["split"]==split]
            with gzip.open(bank/f"{backend}_{split}.pkl.gz","wb",compresslevel=2) as stream:
                pickle.dump(data,stream,protocol=5)
    stats=by.groupby(["backend","split"],as_index=False).agg(trajectories=("trajectory_id","size"),
              candidates=("candidate_count","sum"),with_candidates=("candidate_count",lambda x:int((x>0).sum())))
    dest=out/"dataset_audit"
    dest.mkdir(parents=True,exist_ok=True)
    stats.to_csv(dest/"split.csv",index=False)
    if rows:
        pd.DataFrame(rows).groupby(["backend","split","stratum"]).size().rename("states").to_csv(dest/"strata.csv")
    write_json(dest/"data_protocol.json",{"directory":str(bank),"split_seed":p["split_seed"],
        "input_for_ppo":"initial state and genuinely executed preceding observations",
        "trajectory_count":len(tracks),"state_count":len(rows),"unique_trajectories":int(by.trajectory_id.nunique()),
        "source_separation":True,"uses_target_data_for_Learned_B_training":False})
    print(stats.to_string(index=False),flush=True)


@lru_cache(maxsize=12)
def tracks(bank,backend,split):
    # Load only the local state banks generated by build(), never external pickle input.
    with gzip.open(Path(bank)/f"{backend}_{split}.pkl.gz","rb") as f:
        return pickle.load(f)


def instance(track,state):
    return {"state":state["state"],"record":state,"source":track["source"],"trajectory_id":track["trajectory_id"],
            "seed":track["seed"],"tag":track["tag"],"split":track["split"],"backend":track["backend"]}


def eval_cases(bank,backend,split,n=None):
    """Select one fixed physical state per independent trajectory, before reading outcomes."""
    source=[t for t in tracks(bank,backend,split) if t["states"]]
    pools=defaultdict(list)
    for t in source:
        pools[t["source"]].append(t)
    ordered=[]
    while any(pools.values()):
        for key in sorted(pools):
            if pools[key]:
                ordered.append(pools[key].pop(0))
    if n:
        ordered=ordered[:n]
    data=[]
    for i,t in enumerate(ordered):
        # Equal thirds sample an earlier event, the nominal passage, and a hard later state.
        target=[17.,24.,31.][i%3]
        s=min(t["states"],key=lambda q:(abs(q["pitch"]-target),q["tick"]))
        data.append(instance(t,s))
    return data
