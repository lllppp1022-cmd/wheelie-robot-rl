"""Render at the physical clock from archived poses and measured telemetry."""
import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
from ..render import font
from .common import MEDIA,OUT,digest,read,write_json

def movie(number,ids,title,limit=None):
    folders=[OUT/"replays"/s for s in ids]
    if not all((p/"meta.json").exists() for p in folders):return None
    traces=[pd.read_csv(p/"trace.csv.gz") for p in folders]
    meta=[read(p/"meta.json") for p in folders]
    poses=[np.load(p/"poses.npz")["qpos"] for p in folders]
    assert all(len(d)==len(q) for d,q in zip(traces,poses))
    duration=max(d.time.iloc[-1]-d.time.iloc[0] for d in traces)
    if limit is not None:duration=min(duration,limit)
    clock=np.arange(0,duration+1e-8,.04)
    if not len(clock):return None
    MEDIA.mkdir(parents=True,exist_ok=True)
    figs=OUT/"figures";figs.mkdir(parents=True,exist_ok=True)
    name=f"Video-{number:02}"
    models=[mj.MjModel.from_xml_path(x["model"]) for x in meta]
    render=[mj.Renderer(m,height=330,width=620) for m in models]
    states=[mj.MjData(m) for m in models]
    txt=font(13 if len(traces)>2 else 19);head=font(26)
    ix=[np.maximum(0,np.searchsorted(d.time.to_numpy()-d.time.iloc[0],clock+.00001,side="right")-1) for d in traces]
    files=[dict(source=str(p),log_sha256=digest(p/"trace.csv.gz"),poses_sha256=digest(p/"poses.npz"),metadata=m) for p,m in zip(folders,meta)]
    hashes=[r["log_sha256"] for r in files]
    info=MEDIA/(name+".json")
    if info.exists() and (MEDIA/(name+".mp4")).exists() and read(info)["trace_hashes"]==hashes:return read(info)
    try:
        with imageio.get_writer(MEDIA/(name+".tmp.mp4"),fps=25,codec="libx264",quality=7,macro_block_size=1,
                                ffmpeg_params=["-preset","ultrafast","-threads","2"]) as writer:
            for k,t in enumerate(clock):
                frame=Image.new("RGB",(1280,720),"#112a40");draw=ImageDraw.Draw(frame)
                draw.text((16,5),f"{name}   {title}    {t:.2f} s",font=head,fill="white")
                for j in range(max(2,len(traces))):
                    i=j if len(traces)>1 else 0
                    d=traces[i];q=poses[i];row=d.iloc[ix[i][k]];left=12+(1268//max(2,len(traces)))*j
                    states[i].qpos[:]=q[ix[i][k]]
                    mj.mj_forward(models[i],states[i])
                    cam=mj.MjvCamera();cam.azimuth=90;cam.elevation=-16
                    span=d.base_position_x.max()-d.base_position_x.min()
                    cam.distance=max(2.2,float(span)*1.2) if j==0 else 2.15
                    cam.lookat[:]=[(d.base_position_x.max()+d.base_position_x.min())/2 if j==0 else row.base_position_x,0,.17]
                    render[i].update_scene(states[i],camera=cam)
                    if len(traces)<=2:frame.paste(Image.fromarray(render[i].render()),(left,45))
                    if len(traces)>2:
                        frame.paste(Image.fromarray(render[i].render()).resize((408,217)),(left,45))
                    err=row.actual_velocity-row.target_velocity
                    peak=row.get("impact",0);imp=row.get("impulse",0);reb=row.get("rebound",0)
                    lines=[f"{ids[i]}   |   {'fixed world' if j==0 else 'follow'}",
                        f"{row.skill}   {row.status}    train/test: {meta[i].get('training_domain','true')}/{meta[i].get('domain','true')}",
                        f"Goal {row.target_velocity:+.3f}   actual {row.actual_velocity:+.3f}   est {row.estimated_velocity:+.3f} m/s",
                        f"Error {err:+.3f} m/s    pitch {row.pitch_deg:+.2f} deg    rate {row.pitch_rate:+.2f} rad/s",
                        f"Roll {row.roll_deg:+.2f}    yaw {row.yaw_deg:+.2f} deg    action {row.u:+.3f}",
                        f"Wheel ref {row.wheel_ref_fl:+.2f} / actual {row.wheel_speed_fl:+.2f} rad/s    torque {row.wheel_torque_fl:+.2f} Nm",
                        f"Front / rear load {row.front_normal_force:.0f} / {row.rear_normal_force:.0f} N    x {row.base_position_x:+.2f} m",
                        f"Rear impact {peak:.1f} N    impulse {imp:.2f} Ns    rebound {1000*reb:.1f} mm",
                        f"Scenario: {str(meta[i].get('scenario','flat'))[:48]}",
                        f"Policy seed: {meta[i].get('seed','registry')}    Outcome: {meta[i].get('passed','see log')}"]
                    if t>d.time.iloc[-1]-d.time.iloc[0]+.02:lines[0]="Episode ended; last measured state"
                    for n,line in enumerate(lines):draw.text((left,389+n*29),line,font=txt,fill="#e2eff7")
                writer.append_data(np.asarray(frame))
                if k==min(90,len(clock)-1):frame.save(figs/(name+".png"))
    finally:
        for r in render:r.close()
    path=MEDIA/(name+".mp4");(MEDIA/(name+".tmp.mp4")).replace(path)
    rec=dict(number=number,video=str(path),title=title,sha256=digest(path),fps=25,frames=len(clock),duration_s=len(clock)/25,
             trace_hashes=hashes,sources=files)
    write_json(info,rec)
    return rec

def render():
    spec=[(1,["system_planar_D_flat"],"Autonomous rise and capture",9),(2,["single_actor"],"One actor, nine signed commands",None),
          (3,["speed_+0.6","speed_-0.6"],"High speed commands",14),(4,["switch_+0.6","switch_-0.6"],"Signed reversals",19),
          (5,["system_planar_D_flat"],"Independent skill handovers",None),(6,["push"],"Applied force and recovery",12),
          (7,["terrain_T1","uphill"],"Slope traversal",25),(8,["terrain_T2"],"Wave traversal",25),
          (9,["terrain_T3"],"Smooth obstacle",20),(10,["terrain_T5"],"Rough ground",22),
          (11,["composite"],"Combined terrain",None),(12,["land_SL-B0_+0.0","land_SL-True_+0.0"],"Passive and PPO landing",None),
          (13,["land_SL-True_+0.2","land_SL-True_-0.2"],"Rolling start landing",None),
          (14,["system_planar_D_flat"],"Continuous flat four-skill mission",None),(15,["mission_T5"],"Continuous terrain four-skill mission",None),
          (16,["system_3d_D_T1"],"Spatial mission",None),(17,["transfer_V1","transfer_V2","transfer_true"],"Learned policies deployed in True",12),
          (18,["system_planar_C_T1"],"Conditioned terrain trial",None)]
    result=[]
    for i,ids,title,limit in spec:
        entry=movie(i,ids,title,limit)
        result.append(entry or dict(number=i,title=title,status="NOT RUN"))
        write_json(MEDIA/"manifest.json",result)
