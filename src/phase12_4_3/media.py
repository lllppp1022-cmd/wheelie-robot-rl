"""Render synchronized MuJoCo poses, actions and outcomes from independent integration."""
from contextlib import nullcontext
from shutil import copyfile

from ..phase12_3.media import video
from ..phase12_4.media import record_replay
from ..phase12_4.plant import Start, make_plant, swing_step
from ..phase12_4_1.coordination import play
from .common import *
from .evaluation import policy,params
from .ppo import backend
from .slow import low_context

DEST=ROOT/"media/videos/phase12_4_3"


def task(group,domain,seed,i,duration=6.,capture_group="Z0",condition="nominal",layout="planar"):
    key=f"{group}_{domain}_{seed}_{i}_{duration:g}_{capture_group}_{condition}_{layout}"
    meta=OUT/"replays"/(key+".json")
    if meta.exists():return key
    model=policy(group,seed)
    cap=capture("learned_reference",seed) if capture_group=="Z0" else MODELS/"low_speed"/capture_group/"final.zip"
    path={"true":None,"V1":V1,"V2":V2}[domain]
    mode="true" if path is None else "learned_reference"
    kwargs,offset=(None,0) if condition=="nominal" else params(condition)
    from dataclasses import replace
    s=replace(cases()[i],speed=cases()[i].speed+offset)
    with backend(path),low_context(capture_group):
        rs,traces,ep=play(mode,[s],evaluator(model),evaluator(cap),get_guard(PREVIOUS),duration=duration,
            record=True,plant_options=kwargs,layout=layout)
    row=rs[0]
    rows,x,v=zip(*ep[0].replay)
    metrics=dict(switch_s=row.get("switch_s"),failure_reason=row["reason"],capture_10=row["success_10"],balance_60=row["success_60"])
    record_replay(OUT,key,rows,x,v,ep[0].swing.robot,s,metrics,model,group,domain,seed)
    write_json(meta,{**load_config(meta),"actuator_sha":digest(path) if path else "true","capture_sha":digest(cap),
        "capture_path":str(cap),"condition":condition,"case":i,"formal_seed":CONTROL_SEED})
    return key


def same(id,domain):
    key=id+"_"+domain
    meta=OUT/"replays"/(key+".json")
    if meta.exists():return key
    item=load_config(DATA/"raw"/(id+".json"))
    with np.load(DATA/"raw"/(id+".npz")) as z:
        commands=z["command"]
    mode="true" if domain=="true" else "learned_reference"
    path={"true":None,"V1":V1,"V2":V2}[domain]
    start=Start(**item["start"])
    rows=[];qs=[];vs=[]
    with backend(path):
        plant=make_plant(mode,"planar",start,seed=item["seed"])
        robot=plant.robot
        for k in range(len(commands)+1):
            if k:swing_step(plant,commands[k-1])
            rows.append(dict(robot.sample(),status="rolling",skill="matched",external_x_N=0.,external_y_N=0.))
            qs.append(robot.data.qpos.copy());vs.append(robot.data.qvel.copy())
    record_replay(OUT,key,rows,qs,vs,robot,start,dict(failure_reason="command_source_end"),None,"Recorded commands",domain,item["source_seed"])
    write_json(meta,{**load_config(meta),"actuator_sha":digest(path) if path else "true","id":id,"command_sha":digest(DATA/"raw"/(id+".npz"))})
    return key


def render():
    folder(DEST);folder(OUT/"figures")
    inventory=DEST/"manifest.json"
    saved=load_config(inventory) if inventory.exists() else []
    def add(name,title,keys,labels,gif=False):
        if any(r["file"]==name+".mp4" for r in saved):return
        row=video(OUT,DEST,name,title,keys,labels,gif=gif)
        row["traces"]=[load_config(OUT/"replays"/(k+".json")) for k in keys]
        saved.append(row)
        write_json(inventory,saved)
        if gif:copyfile(DEST/(name+".gif"),DEST/"preview.gif")
    idx=pd.read_csv(DATA/"test_trajectories.csv")
    for g,n,title in (("D7","matched_command_v1_v2_true","Identical held-out swing-up commands"),("D3","reversal_dynamics_comparison","Held-out reversal and braking sequence")):
        id=idx[idx.source_type==g].iloc[0].trajectory_id
        domains=("V1","V2","true")
        add(n,title,[same(id,m) for m in domains],list(domains))
    add("frozen_policy_backend_comparison","Frozen swing-up actor and capture actor, seed 73",
        [task("P0",d,73,0) for d in ("V1","V2","true")],["V1","V2","True Synthetic"])
    if not (OUT/"transfer/episodes.csv").exists():return
    d=pd.read_csv(OUT/"transfer/episodes.csv",dtype={"domain":str})
    v=d[(d.domain=="true")&(d.condition=="nominal")&(d.group=="P2")]
    add("seed73_transfer_comparison","Paired True Synthetic trial, training seed 73",
        [task(g,"true",73,0) for g in ("P0","P1","P2")],["Frozen","V1 continued","V2 continued"])
    add("equal_budget_ppo_comparison","Same initial weights and new PPO budget",
        [task(g,"true",42,0) for g in ("P1","P2")],["V1 trained","V2 trained"])
    for good,name,title in ((True,"learned_b_v2_to_true_60s","Continuous balance after learned-model training"),
                             (False,"failure_cases","Observed failure on a paired nominal trial")):
        subset=v[v.success_60==good]
        if len(subset):
            r=subset.iloc[0]
            add(name,title,[task("P2","true",int(r.seed),int(r.case_id),60.)],["V2-trained actor in True"],good)
    if (OUT/"robustness/episodes.csv").exists():
        add("domain_randomization_comparison","Unseen absolute delay of 120 ms",
            [task(g,"true",73,0,6.,condition="delay120") for g in ("P2","R11")],["V2 nominal training","V2 randomized training"])
        if not any(x["file"]=="failure_cases.mp4" for x in saved):
            add("failure_cases","Two observed failures before continuous capture",
                [task("P1","true",73,0),task("P2","true",73,0,6.,condition="delay120")],
                ["V1-trained nominal","V2-trained at 120 ms"])
    if (OUT/"low_speed/episodes.csv").exists():
        add("low_speed_balance_comparison","Zero-speed objective after a common physical handover",
            [task("P2","true",42,0,10.,z) for z in ("Z0","Z1","Z2")],["Original C3","Zero-speed PPO","Encoder and gyro PPO"])
        df=pd.read_csv(OUT/"low_speed/episodes.csv")
        e=df[(df.cohort=="complete")&(df.group=="Z2")]
        r=e.sort_values(["low_speed_10","success_60"],ascending=False).iloc[0]
        add("full_task_low_speed","Continuous zero-target trial with measured final motion",
            [task("P2","true",42,int(r["case"]),60.,"Z2")],["Z2 in True Synthetic"])
    if (OUT/"spatial/episodes.csv").exists():
        add("spatial_full_task","Direct deployment into full spatial physics",[task("P2","true",42,0,60.,layout="3d")],["3D planar-policy transfer"])
