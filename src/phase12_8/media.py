"""Render measured trajectories at the MuJoCo physical clock."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
from ..phase_ad import media
from ..render import font
from .core import OUT,VIDEOS,ROOT,read,write_json,digest

def mission_movie(label,number,title,contact_detail=False):
    f=OUT/"replays"/label
    if not (f/"meta.json").exists():return None
    m=read(f/"meta.json")
    contact=OUT/"contact"/(label+".csv.gz")
    detail=pd.read_csv(contact) if contact_detail and contact.exists() else None
    d=pd.read_csv(f/"trace.csv.gz")
    poses=np.load(f/"poses.npz")["qpos"]
    files=dict(source=str(f),log_sha256=digest(f/"trace.csv.gz"),poses_sha256=digest(f/"poses.npz"),metadata=m)
    name=f"Video-{number:02}"
    dst=VIDEOS/(name+".mp4")
    meta=VIDEOS/(name+".json")
    if dst.exists() and meta.exists() and read(meta)["sources"]==[files] and read(meta).get("render_version")==2:return read(meta)
    v=mj.MjModel.from_xml_path(m["model"]);s=mj.MjData(v)
    clock=np.arange(d.time.iloc[0],d.time.iloc[-1]+1e-8,.04)
    ix=np.maximum(0,np.searchsorted(d.time.to_numpy(),clock+1e-10,side="right")-1)
    if detail is not None:
        source=detail.loc[detail.left+detail.right>=2.,"t"]
        picture=int(np.argmin(abs(clock-(source.iloc[0]-.08)))) if len(source) else int(len(clock)*.2)
    else:picture=int(len(clock)*.56)
    png=OUT/"figures"/(name+".png")
    png.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_suffix(".tmp.mp4")
    renderer=mj.Renderer(v,width=620,height=370)
    heading,body=font(23),font(16)
    charts=Image.new("RGB",(1280,123),"#0e2434")
    draw=ImageDraw.Draw(charts)
    d["u_differential"]=d.get("u_differential",0.)
    axes=(("Velocity m/s",["target_velocity","actual_velocity"]),("Roll / yaw deg",["roll_deg","yaw_deg"]),
          ("Left and right command",["command_left","command_right"]),("Axle force N",["front_normal_force","rear_normal_force"]))
    t=(d.time-d.time.iloc[0])/(d.time.iloc[-1]-d.time.iloc[0]+1e-9)
    for j,(lab,keys) in enumerate(axes):
        vals=[d[c].to_numpy() for c in keys]
        lo=min(z.min() for z in vals);hi=max(z.max() for z in vals);ran=max(hi-lo,1e-6)
        x0=320*j
        draw.text((x0+9,4),f"{lab}    {lo:.2f} .. {hi:.2f}",font=body,fill="white")
        for y,col in zip(vals,("#5bcde9","#efbf70")):
            draw.line([(x0+8+int(xx*302),113-int((yy-lo)/ran*79)) for xx,yy in zip(t,y)],fill=col,width=2)
    try:
        with imageio.get_writer(tmp,fps=25,codec="libx264",quality=7,macro_block_size=1,ffmpeg_params=["-preset","ultrafast","-threads","2"]) as writer:
            for j,i in enumerate(ix):
                q=d.iloc[i]
                s.qpos[:]=poses[i];mj.mj_forward(v,s)
                frame=Image.new("RGB",(1280,720),"#112c41");draw=ImageDraw.Draw(frame)
                draw.text((15,6),f"{title}    {q.time:.2f} s    {q.status}",font=heading,fill="white")
                for k in range(2):
                    cam=mj.MjvCamera()
                    cam.azimuth=90 if k else 112;cam.elevation=-19 if k else -17
                    cam.distance=1.25 if detail is not None and k==0 else 1.75 if k==0 else max(2.4 if detail is not None else 5.4,float(d.base_position_x.max()-d.base_position_x.min())*1.13)
                    cam.lookat[:]=[q.base_position_x-(.16 if detail is not None else 0.) if k==0 else .5*(d.base_position_x.max()+d.base_position_x.min()),q.base_position_y if k==0 else 0.,.14]
                    renderer.update_scene(s,camera=cam);frame.paste(Image.fromarray(renderer.render()),(14+k*633,40))
                steer=m.get("steering_policy")
                if not steer and m.get("checkpoints",{}).get("turn","").endswith("131072.zip"):steer="Turn-Mirrored"
                display=steer if steer and q.status in ("TURN_LEFT","TURN_BACK") else q.skill
                lines=[f"{display} | follow / world     x {q.base_position_x:+.2f} m     y {q.base_position_y:+.2f} m    pitch {q.pitch_deg:+.2f} deg   roll {q.roll_deg:+.2f} deg   yaw {q.yaw_deg:+.2f} deg",
                       f"Goal / actual / estimated {q.target_velocity:+.3f} / {q.actual_velocity:+.3f} / {q.estimated_velocity:+.3f} m/s    PITCH RATE {q.pitch_rate:+.2f} rad/s",
                       f"PPO longitudinal {q.u:+.3f}  differential {q.u_differential:+.3f}   left / right {q.command_left:+.3f} / {q.command_right:+.3f}   delayed {q.delayed_left:+.3f} / {q.delayed_right:+.3f}",
                       f"Front wheel reference {q.wheel_ref_fl:+.2f}/{q.wheel_ref_fr:+.2f} rad/s   torque {q.wheel_torque_fl:+.2f}/{q.wheel_torque_fr:+.2f} Nm   rear gap {1000*q.rear_gap:.1f} mm",
                       f"Rear peak {q.impact:.1f} N   120 ms impulse {q.impulse:.2f} N s   rebound {1000*q.rebound:.1f} mm   outcome {m.get('reason','paired deployment')}"]
                if detail is not None:
                    sample=detail.iloc[max(0,detail.t.searchsorted(q.time,side="right")-1)]
                    lines[-1]=f"Rear approach L/R {sample.v_left:.2f}/{sample.v_right:.2f} m/s    TTC L/R {sample.ttc_left:.3f}/{sample.ttc_right:.3f} s    First-window impulse {q.impulse:.2f} N s"
                for k,line in enumerate(lines):draw.text((15,420+32*k),line,font=body,fill="#e3f2fc")
                frame.paste(charts,(0,595))
                draw=ImageDraw.Draw(frame)
                for k in range(4):
                    xx=k*320+8+int(j*302/max(1,len(ix)-1));draw.line((xx,619,xx,711),fill="white",width=1)
                if j==picture:frame.save(png)
                writer.append_data(np.asarray(frame))
    finally:
        renderer.close()
    tmp.replace(dst)
    out=dict(number=number,title=title,video=str(dst),frames=len(clock),fps=25,duration_s=len(clock)/25,
             sha256=digest(dst),sources=[files],trace_hashes=[files["log_sha256"]],render_version=2)
    write_json(meta,out)
    return out

def render():
    VIDEOS.mkdir(parents=True,exist_ok=True)
    for p in (OUT/"replays").glob("*/meta.json"):
        meta=read(p)
        ck=Path(meta["checkpoint"]) if "checkpoint" in meta else None
        if ck is not None and ck.parent.name.isdigit() and "evaluation_seed" not in meta:
            write_json(p,meta|dict(evaluation_seed=meta["seed"],seed=int(ck.parent.name)))
    for p in VIDEOS.glob("Video-*.json"):
        item=read(p)
        if any(src["metadata"]!=read(Path(src["source"])/"meta.json") for src in item["sources"]):
            write_json(p,item|dict(trace_hashes=[]))
    with ExitStack() as stack:
        stack.enter_context(patch.object(media,"OUT",OUT));stack.enter_context(patch.object(media,"MEDIA",VIDEOS))
        spec=[(2,["terrain_Single_3","terrain_Single_4","terrain_Single_5"],"5, 8 and 10 degree ramps",22),
              (3,["terrain_Single_6","terrain_Single_8","terrain_Single_10"],"Wave amplitude comparison",22),
              (4,["terrain_Single_12","terrain_Single_14","terrain_Single_16"],"Rounded bumps: 20 to 50 mm",20),
              (5,["terrain_Diff_18","terrain_Diff_20"],"Asymmetric wheel tracks",20),
              (6,["terrain_Diff_22"],"Offset left and right waves",20),
              (7,["terrain_Diff_26","terrain_Diff_34"],"Banking and split friction",20),
              (8,["terrain_DR_18"],"New random spatial heightfield",18),
              (9,["turn_Single_30","turn_Diff_30","turn_Turn_30"],"Single and differential heading",None),
              (10,["turn_Turn-Mirrored_30","turn_Turn-Mirrored_-30"],"Opposite two-wheel turns",None),
              (11,["turn_Turn-Symmetric_30","turn_Turn-Symmetric_45","turn_Turn-Symmetric_90"],"Heading commands 30, 45, 90 degrees",None),
              (12,["path_Single","path_Path"],"Known S-shaped path",None),
              (13,["terrain_Single_38","terrain_Diff_38"],"Differential asymmetrical traversal",None),
              (14,["land_SL-P0_0.0","land_SL-P3_0.0"],"Frozen and predictive landing",None),
              (17,["land_passive_0.0","land_SL-P2_0.0","land_SL-P4_0.0"],"Paired landing at zero speed",None),
              (18,["land_SL-P3_-0.6","land_SL-P3_0.0","land_SL-P3_0.6"],"Landing across signed initial speeds",None),
              (19,["landing_push_SL-P5_-8.0","landing_push_SL-P5_8.0"],"Landing with independent rear wheel contact",None),
              (25,["transfer_V1","transfer_V2","transfer_true"],"Matched training backends deployed in True",None)]
        result=[]
        old_path=ROOT/"media/videos/phase12_7/Video-20.json"
        old=read(old_path)
        import shutil
        dst=VIDEOS/"Video-01.mp4"
        if not dst.exists():shutil.copyfile(Path(old["video"]),dst)
        result.append(old|dict(number=1,video=str(dst),title="Frozen Phase 12.7 spatial mission"))
        for number,replays,title,limit in spec:
            if all((OUT/"replays"/i/"meta.json").exists() for i in replays):
                video=media.movie(number,replays,title,limit)
                if video:result.append(video)
        video=mission_movie("land_SL-P3_0.0",15,"Pre-contact time and measured wheel motion",True)
        if video:result.append(video)
        for n,label,title in [(20,"mission_SP8-Final_flat_turn","Spatial flat steering mission"),
                              (21,"mission_SP8-Final_long","Spatial longitudinal course"),
                              (22,"mission_SP8-Final_asym","Spatial asymmetric course"),
                              (23,"mission_SP8-Final_terrain_turn","Steering, traverse and stop"),
                              (24,"mission_SP8-Final_push","Disturbance push trial"),
                              (26,"preview_asym","Differential development candidate stalled")]:
            if (OUT/"replays"/(label+"_success")/"meta.json").exists():label+="_success"
            video=mission_movie(label,n,title)
            if video:result.append(video)
        write_json(VIDEOS/"manifest.json",sorted(result,key=lambda r:r["number"]))
