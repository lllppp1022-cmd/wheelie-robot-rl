"""Render only recorded MuJoCo states and publish portable evidence references."""
from pathlib import Path
from unittest.mock import patch
import shutil

import imageio.v2 as imageio
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw

from ..phase12_8 import media as spatial_media
from ..phase_ad import media as paired_media
from ..render import font
from .policy_registry import ROOT,OUT,MEDIA,FIGURES,read,write_json,digest,relative

def representative(task,table):
    found=table[(table.task==task)&table.rep.map(lambda i:(OUT/"replays"/f"{task}_{int(i)}"/"meta.json").exists())]
    if found.empty:return None
    line=found.sort_values(["strict","passed"],ascending=False).iloc[0]
    return f"{task}_{int(line.rep)}"

def _movie(number,names,title):
    dest=MEDIA/f"Final-Video-{number:02}.mp4"
    info=dest.with_suffix(".json")
    sources=[OUT/"replays"/n for n in names]
    hashes=[digest(p/"trace.csv.gz") for p in sources]
    rev=1
    if info.exists() and dest.exists():
        past=read(info)
        if past.get("trace_hashes")==hashes and past.get("render_protocol")==rev:return past
    scratch=OUT/"render"
    scratch.mkdir(parents=True,exist_ok=True)
    with patch.object(spatial_media,"OUT",OUT),patch.object(spatial_media,"VIDEOS",scratch),patch.object(paired_media,"OUT",OUT),patch.object(paired_media,"MEDIA",scratch):
        raw=(spatial_media.mission_movie(names[0],number,title) if len(names)==1
             else paired_media.movie(number,names,title,limit=None))
    if not raw:return None
    shutil.copyfile(raw["video"],dest)
    still=OUT/"figures"/f"Video-{number:02}.png"
    if still.exists():shutil.copyfile(still,FIGURES/f"Final-Video-{number:02}.png")
    records=[]
    for source in sources:
        metadata=read(source/"meta.json")
        records.append(dict(source=relative(source),log_sha256=digest(source/"trace.csv.gz"),
                           poses_sha256=digest(source/"poses.npz"),metadata=metadata))
    row=dict(number=number,title=title,video=relative(dest),sha256=digest(dest),fps=raw["fps"],frames=raw["frames"],
             duration_s=raw["duration_s"],trace_hashes=hashes,sources=records,render_protocol=rev,
             source_type="continuous simulation" if len(names)==1 else "independent synchronized comparisons")
    write_json(info,row)
    return row

def _reel(records):
    clips=[(i,next((x for x in records if x["number"]==i),None)) for i in (1,3,4,5,6)]
    clips=[(i,r) for i,r in clips if r]
    if not clips:return None
    out=MEDIA/"Final-Video-10.mp4"
    frames=0
    with imageio.get_writer(out,fps=25,codec="libx264",quality=7,macro_block_size=2,ffmpeg_params=["-preset","ultrafast","-threads","2"]) as wr:
        for number,clip in clips:
            with imageio.get_reader(ROOT/clip["video"]) as reader:
                offset=min(int(clip["frames"]*.34),max(0,clip["frames"]-100))
                for i in range(offset,min(clip["frames"],offset+125)):
                    img=Image.fromarray(reader.get_data(i)).resize((1280,720))
                    draw=ImageDraw.Draw(img)
                    draw.rectangle((0,0,1280,39),fill="#101f33")
                    draw.text((14,7),f"PROJECT HIGHLIGHTS  /  Independent episode {number:02}  /  {clip['title']}",
                              font=font(20),fill="white")
                    frames+=1
                    wr.append_data(np.asarray(img))
    row=dict(number=10,title="Highlights from distinct experiments",video=relative(out),sha256=digest(out),fps=25,frames=frames,
             duration_s=frames/25,source_type="montage of explicitly labeled independent episodes",
             source_videos=[i for i,_ in clips],sources=[s for _,c in clips for s in c["sources"]])
    write_json(out.with_suffix(".json"),row)
    return row

def render(early=False):
    MEDIA.mkdir(parents=True,exist_ok=True)
    FIGURES.mkdir(parents=True,exist_ok=True)
    table=pd.read_csv(OUT/"evaluation.csv")
    if (OUT/"staged_evaluation.csv").exists():table=pd.concat([table,pd.read_csv(OUT/"staged_evaluation.csv")],ignore_index=True)
    jobs=[(1,[representative("flat_interactive",table)],"Flat full mission: forward, turn, reverse and land"),
          (3,[representative("left_30",table),representative("right_30",table)],"Paired left and right 30 degree turns"),
          (4,[representative("mixed",table)],"Known mixed terrain full mission"),
          (5,[representative("asymmetric",table)],"Asymmetric course full mission"),
          (6,[representative("terrain_turn_staged",table) or representative("terrain_turn",table)],"Known approach: turn, negotiate terrain, brake and land"),
          (7,[f"actuator_{d}_0" for d in ("V1","V2","true")],"Frozen deployment across actuator models"),
          (8,["landing_default_comparison_0","landing_frozen_comparison_0"],"Paired active landing comparison"),
          (9,[representative("left_45",table)],"Experimental 45 degree turn: observed outcome")]
    rows=[]
    gui=MEDIA/"Final-Video-02.json"
    if gui.exists():rows.append(read(gui)|dict(number=2))
    for i,names,title in jobs:
        if any(n is None or not (OUT/"replays"/n/"meta.json").exists() for n in names):continue
        row=_movie(i,names,title)
        if row:rows.append(row)
        write_json(MEDIA/"manifest.json",sorted(rows,key=lambda s:s["number"]))
    if not early:
        row=_reel(rows)
        if row:rows.append(row)
    write_json(MEDIA/"manifest.json",sorted(rows,key=lambda s:s["number"]))
    scientific_figures(table)
    previews()

def previews():
    for number,name,start,end in ((1,"swing-preview",0.,4.),(3,"turn-preview",10.,14.)):
        video=MEDIA/f"Final-Video-{number:02}.mp4"
        if not video.exists():continue
        path=FIGURES/(name+".gif")
        frames=[]
        with imageio.get_reader(video) as reader:
            count=reader.count_frames()
            for i in range(round(start*25),min(count,round(end*25)),2):
                frames.append(Image.fromarray(reader.get_data(i)).resize((432,243)))
        if frames:frames[0].save(path,save_all=True,append_images=frames[1:],duration=80,loop=0)

def scientific_figures(table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGURES.mkdir(parents=True,exist_ok=True)
    label=representative("flat_interactive",table)
    d=pd.read_csv(OUT/"replays"/label/"trace.csv.gz")
    x,y,z=(d[f"base_position_{i}"].to_numpy() for i in "xyz")
    fig=plt.figure(figsize=(10,4.1))
    ax=fig.add_subplot(121,projection="3d")
    ax.plot(x,y,z,color="#0f7782",lw=1.8);ax.set(xlabel="X (m)",ylabel="Y (m)",zlabel="Z (m)")
    ax=fig.add_subplot(122)
    ax.plot(x,y,color="#0f7782");ax.scatter(x[0],y[0],label="start");ax.scatter(x[-1],y[-1],label="lateral position at stop")
    ax.set(xlabel="World X (m)",ylabel="World Y (m)",aspect="equal");ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(FIGURES/"flat_xyz_xy.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(9,7),sharex=True)
    for ax,keys,label in zip(axes,[["target_velocity","actual_velocity","estimated_velocity"],["pitch_deg","roll_deg","yaw_deg"],
                                  ["front_normal_force","rear_normal_force"]],["Velocity (m/s)","Angle (deg)","Axle load (N)"]):
        for k in keys:ax.plot(d.time,d[k],label=k.replace("_"," "),lw=1)
        ax.set_ylabel(label);ax.grid(alpha=.2);ax.legend(loc="upper right",fontsize=8)
    axes[-1].set_xlabel("Simulation time (s)")
    fig.tight_layout();fig.savefig(FIGURES/"flat_telemetry.png",dpi=160);plt.close(fig)
    ax=table.groupby("task")[["passed","strict","low_impact"]].mean().plot.barh(figsize=(8,5),color=["#268fa3","#344e77","#d68d47"])
    ax.set(xlabel="Fraction of scored episodes");ax.grid(alpha=.2,axis="x")
    plt.tight_layout();plt.savefig(FIGURES/"release_success.png",dpi=160);plt.close()
