"""Synchronized film of all seven independently initialized fixed-command trials."""
import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
from ..render import font
from .baseline import OUT,MEDIA,read,write_json,digest

def fixed_speeds():
    goals=(-.6,-.4,-.2,0.,.2,.4,.6)
    folders=[OUT/"replays"/f"speed_0.0_{g}" for g in goals]
    df=[pd.read_csv(f/"trace.csv.gz") for f in folders]
    poses=[np.load(f/"poses.npz")["qpos"] for f in folders]
    m=mj.MjModel.from_xml_path(read(folders[0]/"meta.json")["model"])
    state=mj.MjData(m);renderer=mj.Renderer(m,height=150,width=300)
    clock=np.arange(0,max(d.time.iloc[-1]-d.time.iloc[0] for d in df)+1e-9,.04)
    inds=[np.maximum(0,np.searchsorted(d.time-d.time.iloc[0],clock+1e-9,side="right")-1) for d in df]
    title=font(26);body=font(18);sm=font(14)
    path=MEDIA/"Video-02.mp4";tmp=path.with_suffix(".tmp.mp4")
    try:
        with imageio.get_writer(tmp,fps=25,codec="libx264",quality=8,macro_block_size=1,ffmpeg_params=["-preset","ultrafast","-threads","2"]) as wr:
            for k,t in enumerate(clock):
                im=Image.new("RGB",(1280,720),"#102b40");draw=ImageDraw.Draw(im)
                draw.text((20,18),f"One frozen A2 actor   /   seven independent velocity commands     {t:.2f} s",font=title,fill="white")
                for j,(g,d,q,ix) in enumerate(zip(goals,df,poses,inds)):
                    i=ix[k];row=d.iloc[i];state.qpos[:]=q[i];mj.mj_forward(m,state)
                    cam=mj.MjvCamera();cam.azimuth=90;cam.elevation=-16;cam.distance=1.6;cam.lookat[:]=[row.base_position_x,0,.15]
                    renderer.update_scene(state,camera=cam)
                    x=13+(j%4)*317;y=82+int(j//4)*280
                    draw.text((x,y),f"Goal {g:+.2f} m/s",font=body,fill="#60d2cc")
                    im.paste(Image.fromarray(renderer.render()),(x,y+28))
                    draw.text((x,y+185),f"Measured {row.actual_velocity:+.3f} m/s",font=body,fill="white")
                    draw.text((x,y+211),f"Pitch {row.pitch_deg:.1f} deg    action {row.u:+.2f}",font=sm,fill="#b0c9d7")
                draw.text((20,667),"Same True Synthetic plant and initial condition seed   /   Normal playback   /   Independently simulated panels",font=body,fill="#d2e2ea")
                wr.append_data(np.asarray(im))
                if k==min(100,len(clock)-1):im.save(OUT/"figures/Video-02.png")
    finally:renderer.close()
    tmp.replace(path)
    sources=[dict(source=str(f),log_sha256=digest(f/"trace.csv.gz"),poses_sha256=digest(f/"poses.npz"),metadata=read(f/"meta.json")) for f in folders]
    rec=dict(number=2,title="Seven fixed goals with one frozen actor",fps=25,frames=len(clock),duration_s=len(clock)/25,video=str(path),sha256=digest(path),sources=sources,trace_hashes=[s["log_sha256"] for s in sources])
    write_json(MEDIA/"Video-02.json",rec)
    entries={v["number"]:v for v in read(MEDIA/"manifest.json")};entries[2]=rec
    write_json(MEDIA/"manifest.json",[entries[k] for k in sorted(entries)])
