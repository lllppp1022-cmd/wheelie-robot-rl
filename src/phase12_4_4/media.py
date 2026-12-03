"""Synchronize MuJoCo replays with velocity, pitch, wheel and braking telemetry."""
from contextlib import contextmanager
from dataclasses import replace
from shutil import copyfile
from time import perf_counter
from unittest.mock import patch

import imageio.v2 as imageio
from PIL import Image,ImageDraw

from ..phase12_3.media import aligned_frame_indices,spark
from ..phase12_4.media import record_replay
from ..phase12_4.plant import swing_step
from ..render import Replay,font
from .common import *
from .evaluation import batch,LOG,conditions,force_setting
from .plant import Velocity,initialize,body_speed,wheel_velocity


def add_telemetry(file,trace=None):
    d=pd.read_csv(file)
    v=d.base_velocity_x.to_numpy(copy=True)
    wheel=(d.wheel_speed_fl+d.wheel_speed_fr)/2
    est=wheel_velocity(wheel,np.radians(d.pitch_deg),d.pitch_rate)
    estimate=est.to_numpy(copy=True)
    if trace is not None and len(trace):
        indices=np.searchsorted(d.time.to_numpy(),trace[:,0]-1e-6)
        indices=np.clip(indices,0,len(d)-1)
        v[indices]=trace[:,1]
        estimate[indices]=trace[:,12]
    d["actual_speed"]=v
    d["estimated_speed"]=estimate
    d["rolling_speed_rms"]=pd.Series(v*v).rolling(250,min_periods=1).mean().pow(.5)
    d["net_distance"]=d.base_position_x-d.base_position_x.iloc[0]
    d["travel"]=d.base_position_x.diff().abs().fillna(0).cumsum()
    d["pitch_error"]=d.pitch_deg-np.degrees(EQ)
    d.to_csv(file,index=False)


def task(group,domain,seed,task_,case,seconds=60.,label="nominal",layout="planar",checkpoint=None,subset="test"):
    from . import evaluation
    tag=checkpoint or "best"
    key=f"{group}_{domain}_{seed}_{task_}_{case}_{label}_{layout}_{seconds:g}_{tag}"
    meta=OUT/"replays"/(key+".json")
    if meta.exists():return key
    s=cases(subset,task_)[case]
    if label=="roll":s=replace(s,roll_deg=.10)
    source=actor_path(group,seed) if group not in ("Traditional","B0") else None
    if checkpoint:source=source.with_name(checkpoint+".zip")
    if checkpoint:
        actor=evaluator(source)
        ob="O0" if actor.observation_space.shape==(32,) else load_config(actor_path(group,seed).parent/"run.json")["observation"]
        with patch.object(evaluation,"controller",lambda g,s:(actor,ob)):
            rows,traces,rec,robot=batch(domain,group,seed,task_,[s],seconds,label,layout,0)
    else:
        rows,traces,rec,robot=batch(domain,group,seed,task_,[s],seconds,label,layout,0)
    data,x,v=zip(*rec)
    row=rows[0]
    record_replay(OUT,key,data,x,v,robot,s,dict(switch_s=row["prefix_ticks"]*.02 if task_=="C" and row["handover"] else None,
       failure_reason=row["reason"],capture_10=row["success_10"],balance_60=row["success_60"]),source,group,domain,seed)
    add_telemetry(meta.with_suffix(".csv"),traces[0])
    training={"TZ":"true","LZ1":"V1","LZ2":"V2","A00":"true","A01":"true","A10":"true","A11":"true",
              "Z0":"V1","Z1":"V2","Z2":"V2","Z3":"V2","Z6":"true"}.get(group,"independent")
    write_json(meta,{**load_config(meta),"training_actuator":training,"testing_actuator":domain,"low_60":row["low_60"],
        "high_60":row["high_60"],"brake_time":row["brake_time"],"actuator_sha":digest(DOMAINS[domain]) if DOMAINS[domain] else domain,
        "condition":label,"split":subset,"case_index":case,"prefix_actor":digest(actor_path("P2",seed)) if task_=="C" and group!="B0" else None})
    return key


def signal(domain,config_label):
    key=f"signal_{domain}_{config_label}"
    meta=OUT/"replays"/(key+".json")
    if meta.exists():return key
    from ..phase12_3.environment import BalanceEnv
    spec=conditions(config_label)
    start=Start()
    poses=[];vels=[];rows=[]
    with backend(DOMAINS[domain]):
        plant=BalanceEnv(mode_for(domain),"planar",1,act_config=spec.get("actuator"))
        initialize(plant,start,12442214)
        seq=np.r_[0,np.repeat([.03,-.03,.06,-.06,.08,-.08,.15,-.15,0],36)]
        for i,u in enumerate(seq):
            if i:swing_step(plant,u)
            robot=plant.robot
            rows.append(dict(robot.sample(),skill="input scan",status="rolling",external_x_N=0.,external_y_N=0.))
            poses.append(robot.data.qpos.copy());vels.append(robot.data.qvel.copy())
    record_replay(OUT,key,rows,poses,vels,robot,start,dict(failure_reason="sequence_complete"),None,"Fixed small-signal sequence",domain,42)
    add_telemetry(meta.with_suffix(".csv"))
    write_json(meta,{**load_config(meta),"condition":config_label,"training_actuator":"fixed input",
                     "actuator_sha":digest(DOMAINS[domain]) if DOMAINS[domain] else domain})
    return key


def encode_video(name,title,keys,labels,gif=False):
    folder(VIDEO);folder(OUT/"figures")
    out=VIDEO/(name+".mp4")
    n=len(keys);slot=1280//n
    width=slot-14 if n>1 else 940
    views=[Replay(OUT/"replays",key,width=width,height=380 if n>1 else 460) for key in keys]
    rates=[view.time[-1] for view in views]
    duration=max(rates)
    clocks=np.arange(max(1,int(np.ceil(duration*25-1e-7))))/25
    indices=[aligned_frame_indices(clocks,r.time) for r in views]
    buffers=[]
    fonts={n:font(n) for n in (14,16,18,25)}
    t0=perf_counter()
    try:
        with imageio.get_writer(out,fps=25,codec="libx264",quality=7,macro_block_size=1,pixelformat="yuv420p",ffmpeg_params=["-preset","ultrafast"]) as stream:
            for k,t in enumerate(clocks):
                canvas=Image.new("RGB",(1280,720),"#142c42")
                draw=ImageDraw.Draw(canvas)
                draw.text((18,12),f"{title}  |  {t:5.2f} s",font=fonts[25],fill="white")
                for panel,(r,ix,label) in enumerate(zip(views,indices,labels)):
                    x=panel*slot+7
                    j=ix[k]
                    draw.text((x+8,48),label,font=fonts[16],fill="#d7eaf8")
                    focal="oblique" if r.info["model"]=="3d" else "fixed_side" if n==1 and k<250 else "side"
                    if j<0:
                        draw.text((x+10,245),f"Ended at {r.time[-1]:.2f} s",font=fonts[18],fill="white")
                        draw.text((x+10,276),r.info["stop_reason"].replace("_"," "),font=fonts[14],fill="#d7eaf8")
                        continue
                    canvas.paste(r.render(int(j),focal,telemetry=False),(x,75))
                    z=r.log.iloc[j]
                    vx=z.actual_speed
                    ref=(z.wheel_ref_fl+z.wheel_ref_fr)/2
                    worn=(z.wheel_speed_fl+z.wheel_speed_fr)/2
                    tau=max(abs(z.wheel_torque_fl),abs(z.wheel_torque_fr))
                    btime=r.info.get("brake_time")
                    brake="in window" if abs(vx)<=.1 else "outside window"
                    lines=[
                        f"{r.info.get('training_actuator','fixed')} -> {r.info['testing_actuator']}   seed {r.info['balance_seed']}   {z.skill}",
                        f"v* 0.00  v {vx:+.3f}  est {z.estimated_speed:+.3f}",
                        f"5 s RMS {z.rolling_speed_rms:.3f} m/s   {brake}",
                        f"Pitch {z.pitch_deg:+.2f}  error {z.pitch_error:+.2f} deg",
                        f"Rate {z.pitch_rate:+.2f} rad/s   u {z.command_linear:+.3f}",
                        f"Ref {ref:+.2f}  enc {worn:+.2f} rad/s  torque {tau:.2f} Nm",
                        f"F/R {z.front_normal_force:.0f}/{z.rear_normal_force:.0f} N  gap {z.rear_gap*1000:.1f} mm",
                        f"dx {z.net_distance:+.2f}  travel {z.travel:.2f} m",
                    ]
                    for h,line in enumerate(lines):
                        draw.text((x+5 if n>1 else 972,461+17*h if n>1 else 117+27*h),line,font=fonts[14],fill="#edf5fb")
                    tail=r.log.iloc[max(0,j-220):j+1]
                    start=x+6 if n>1 else 26
                    usable=slot-28 if n>1 else 1220
                    section=usable//3-8
                    for a,(key,keylabel,limits) in enumerate((("actual_speed","v",(-.75,.75)),("pitch_error","Pitch",(-6,6)),("net_distance","Position",(-3,3)))):
                        xx=start+a*(section+8);yy=608 if n>1 else 574
                        draw.text((xx,yy),keylabel,font=fonts[14],fill="#cee5f5")
                        draw.rectangle((xx,yy+18,xx+section,yy+62),fill="#244052")
                        spark(draw,xx,yy+18,section,44,tail.time,tail[key],"#78d8dc",limits)
                stream.append_data(np.asarray(canvas))
                if k in (min(40,len(clocks)-1),) or gif and k==min(1400,len(clocks)-1):
                    tail_id="" if k<100 else "_tail"
                    canvas.save(OUT/"figures"/(name+"_snapshot"+tail_id+".png"))
                if gif and k%5==0 and k<250:
                    buffers.append(canvas.resize((640,360)).quantize(128))
        if buffers:
            target=VIDEO/(name+".gif")
            buffers[0].save(target,save_all=True,append_images=buffers[1:],loop=0,duration=200,disposal=2)
            copyfile(target,VIDEO/"preview.gif")
        with imageio.get_reader(out,format="ffmpeg") as reader:
            assert reader.count_frames()==len(clocks)
        data={"playback_s":clocks}
        for p,(r,ids) in enumerate(zip(views,indices)):
            data[f"log_index_{p}"]=ids
            data[f"log_time_{p}"]=np.where(ids>=0,r.time[np.maximum(ids,0)],np.nan)
        pd.DataFrame(data).to_csv(VIDEO/(name+"_frames.csv"),index=False)
        print(name,len(clocks),flush=True)
        return dict(file=out.name,fps=25,frames=len(clocks),dimensions=[1280,720],playback_s=len(clocks)/25,
                    simulation_s=rates,csv=[str(r.log_path) for r in views],panels=labels,
                    replay=[r.info for r in views],encoding_s=perf_counter()-t0)
    finally:
        for r in views:r.close()


def render():
    manifest=VIDEO/"manifest.json"
    saved=load_config(manifest) if manifest.exists() else []
    def add(name,title,labels,replay,gif=False):
        if any(m["file"]==name+".mp4" for m in saved) and (VIDEO/(name+".mp4")).exists():return
        saved.append(encode_video(name,title,replay,labels,gif))
        write_json(manifest,saved)
    add("historical_low_speed_comparison","Historical C3 and low-speed pilot policies",["Z0 frozen","Z1 shaped","Z2 estimate"],
        [task(g,"true",42,"C",0,12,subset="history") for g in ("Z0","Z1","Z2")])
    add("actuator_deadzone_comparison","Matched small commands and nominal physical dynamics",["True deadzone 0","True nominal","V1","V2"],
        [signal(d,k) for d,k in (("true","dz0"),("true","dz0.06"),("V1","nominal"),("V2","nominal"))])
    add("braking_feasibility","Independent traditional braking reference",["Initial -0.60 m/s","Initial +0.60 m/s"],
        [task("Traditional","true",42,"B",i,9) for i in (0,36)])
    if (MODELS/"TZ"/"42"/"run.json").exists():
        add("zero_speed_learning_progress","Same held-out condition across real PPO updates",
            ["C3 initialization","Validation-best PPO","Final PPO"],
            [task("TZ","true",42,"B",2,12,checkpoint=tag) for tag in ("initial",None,"final")])
        add("bidirectional_braking","Pure PPO response to opposite injected initial velocities",["Negative initial speed","Positive initial speed"],
            [task("TZ","true",42,"B",i,12) for i in (8,31)])
        add("traditional_vs_zero_speed_ppo","Same true actuator and natural initial state",["Traditional feedback","Frozen P2 + pure PPO"],
            [task(g,"true",42,"C",0,12) for g in ("B0","TZ")])
    if (OUT/"full_task/summary.csv").exists():
        add("observation_reward_2x2","Observation x reward with paired natural starts",["A00 fixed","A01 dynamic","A10 estimate","A11 combined"],
            [task(g,"true",42,"C",0,12) for g in ("A00","A01","A10","A11")])
        ablation=pd.read_csv(OUT/"full_task/episodes.csv",dtype={"domain":str})
        high=ablation[ablation.task.eq("C")&ablation.high_60]
        if len(high):
            r=high.sort_values("v_rms").iloc[0]
            add("high_quality_zero_speed_60s","Independently verified high-quality zero-speed trial",
                [f"{r.group} seed {r.seed} | Tier 5"],
                [task(r.group,"true",int(r.seed),"C",int(r.case),60)])
    primary_paths=[p for p in (OUT/"transfer/runs").glob("*_true_*_C_test_nominal_planar.csv")
                   if p.name.startswith(("TZ_","LZ1_","LZ2_"))]
    if len(primary_paths)==9:
        tests=pd.concat([pd.read_csv(p,dtype={"domain":str}) for p in primary_paths],ignore_index=True)
        candidates=tests[tests.group.isin(["TZ","LZ2","LZ1"])&tests.domain.eq("true")&tests.task.eq("C")&tests.condition.eq("nominal")]
        selected=candidates.sort_values(["low_60","success_60","v_rms"],ascending=[False,False,True]).iloc[0]
        still="Measured low-speed performance" if not selected.low_60 else "Observed low-speed balance"
        add("full_swingup_zero_speed_60s","Complete task and final velocity outcome",[f"{selected.group} | {still}"],
            [task(selected.group,"true",int(selected.seed),"C",int(selected.case),60)],True)
        add("v1_v2_equal_budget_transfer","Same initial weights and complete True transfer",["V1 trained","V2 trained"],
            [task(g,"true",73,"C",0,12) for g in ("LZ1","LZ2")])
        failed=candidates[~candidates.low_60].sort_values(["success_60","v_rms"],ascending=[True,False])
        if len(failed):
            worst=failed.iloc[0]
            add("failure_cases","Actual low-speed failure on a registered nominal case",[f"{worst.group} seed {worst.seed}"],
                [task(worst.group,"true",int(worst.seed),"C",int(worst.case),60 if worst.success_60 else 12)])
    if (OUT/"robustness/summary.csv").exists():
        add("disturbance_recovery","20 N longitudinal perturbation after capture",["Traditional reference","True-trained pure PPO"],
            [task(g,"true",42,"A",0,20,label="push20_0.2",subset="disturbance") for g in ("Traditional","TZ")])
    if (OUT/"spatial/summary.csv").exists():
        add("spatial_zero_speed_task","Direct planar policy deployment in complete 3D",["Spatial two-wheel dynamics"],
            [task("TZ","true",42,"C",0,60,layout="3d")])
