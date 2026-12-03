"""Physical-time full mission video with synchronized telemetry and two viewpoints."""
import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
from ..render import font
from .baseline import OUT,read,digest,write_json
from .evaluation import MEDIA
from .course import elevation

def mission_video():
    n="Video-20";folder=OUT/"replays/exit_3d_compound"
    d=pd.read_csv(folder/"trace.csv.gz")
    q=np.load(folder/"poses.npz")["qpos"]
    meta=read(folder/"meta.json")
    assert len(d)==len(q) and np.all(np.diff(d.time)>0)
    m=mj.MjModel.from_xml_path(meta["model"]);state=mj.MjData(m)
    renderer=mj.Renderer(m,height=370,width=620)
    step=.04;clock=np.arange(d.time.iloc[0],d.time.iloc[-1]+1.e-8,step)
    timeline=np.maximum(0,np.searchsorted(d.time,clock+1e-9,side="right")-1)
    title=font(23);txt=font(16);small=font(14)
    chart=Image.new("RGB",(1280,160),"#0c2132");draw=ImageDraw.Draw(chart)
    panels=[("Speed (m/s)",["target_velocity","actual_velocity"]),("Pitch (deg)",["pitch_deg"]),("Axle loads (N)",["front_normal_force","rear_normal_force"]),("Terrain (mm)",[])]
    x=d.base_position_x.to_numpy()
    for j,(label,cols) in enumerate(panels):
        values=[d[c].to_numpy() for c in cols] if cols else [elevation(x)*1000]
        lo=min(a.min() for a in values);hi=max(a.max() for a in values);span=max(hi-lo,.01)
        ox=j*320
        draw.text((ox+8,5),label,font=txt,fill="white");draw.text((ox+8,28),f"{lo:.2f} to {hi:.2f}",font=small,fill="#9eb5c6")
        for v,col in zip(values,["#59c8e5","#f4bb61"]):
            draw.line([(ox+8+int(300*t),144-int(95*(val-lo)/span)) for t,val in zip((d.time-d.time.iloc[0])/(d.time.iloc[-1]-d.time.iloc[0]),v)],fill=col,width=2)
    dest=MEDIA/(n+".mp4");tmp=dest.with_suffix(".tmp.mp4");MEDIA.mkdir(exist_ok=True,parents=True)
    try:
        with imageio.get_writer(tmp,fps=25,codec="libx264",quality=7,macro_block_size=1,ffmpeg_params=["-preset","ultrafast","-threads","2"]) as writer:
            for k,i in enumerate(timeline):
                row=d.iloc[i];state.qpos[:]=q[i];mj.mj_forward(m,state)
                frame=Image.new("RGB",(1280,720),"#102b40");o=ImageDraw.Draw(frame)
                o.text((18,7),f"SP7   |   Compound terrain     {row.time:6.2f} s     {row.status}     {row.skill}",font=title,fill="white")
                for j in (0,1):
                    c=mj.MjvCamera();c.azimuth=91 if j==0 else 103;c.elevation=-15 if j==0 else -22
                    c.distance=1.75 if j==0 else 6.8;c.lookat[:]=[row.base_position_x if j==0 else 2.65,0,.12]
                    renderer.update_scene(state,camera=c);frame.paste(Image.fromarray(renderer.render()),(15+633*j,42))
                lines=[f"Follow view     |     {row.skill}     |     x {row.base_position_x:.2f} m      pitch {row.pitch_deg:.2f} deg      rate {row.pitch_rate:.2f} rad/s",
                       f"Goal / measured / estimated {row.target_velocity:+.2f} / {row.actual_velocity:+.2f} / {row.estimated_velocity:+.2f} m/s     roll {row.roll_deg:+.2f} deg    yaw {row.yaw_deg:+.2f} deg",
                       f"Action {row.u:+.3f}    wheel ref / measured {row.wheel_ref_fl:+.2f} / {row.wheel_speed_fl:+.2f} rad/s    torque {row.wheel_torque_fl:+.2f} Nm",
                       f"Rear clearance {1000*row.rear_gap:.1f} mm    rear force {row.rear_normal_force:.1f} N    impact {row.impact:.1f} N    impulse {row.impulse:.2f} Ns    rebound {1000*row.rebound:.1f} mm"]
                for j,line in enumerate(lines):o.text((18,421+j*27),line,font=txt,fill="#f4f8fb")
                o.text((650,422),"World view    |    3 deg grades, longitudinal wave, 10 mm rounded bump",font=small,fill="#72d6cf")
                frame.paste(chart,(0,560));o=ImageDraw.Draw(frame)
                for j in range(4):
                    xx=j*320+8+int(300*k/max(1,len(clock)-1));o.line((xx,604,xx,709),fill="white",width=1)
                writer.append_data(np.asarray(frame))
                if k==int(.53*len(clock)):frame.save(OUT/"figures/Video-20.png")
    finally:renderer.close()
    tmp.replace(dest)
    src=dict(source=str(folder),log_sha256=digest(folder/"trace.csv.gz"),poses_sha256=digest(folder/"poses.npz"),metadata=meta)
    record=dict(number=20,title="Continuous spatial compound mission",fps=25,frames=len(clock),duration_s=len(clock)/25,sha256=digest(dest),video=str(dest),trace_hashes=[src["log_sha256"]],sources=[src])
    write_json(MEDIA/(n+".json"),record)
    entries=[e for e in read(MEDIA/"manifest.json") if e["number"]!=20]
    write_json(MEDIA/"manifest.json",sorted(entries+[record],key=lambda e:e["number"]))
