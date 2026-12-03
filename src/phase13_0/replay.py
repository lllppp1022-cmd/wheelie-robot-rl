"""Inspect recorded poses interactively without re-simulating the policy."""
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import mujoco
import numpy as np
import pandas as pd
from PIL import Image,ImageTk

from .policy_registry import ROOT,OUT,read

def resolve(path):
    p=Path(str(path).replace("\\","/"))
    if p.is_file():return p
    if ROOT.name in p.parts:
        return ROOT.joinpath(*p.parts[p.parts.index(ROOT.name)+1:])
    return ROOT/p

def play(folder=None):
    directory=Path(folder or OUT/"replays"/"flat_interactive_0")
    d=pd.read_csv(directory/"trace.csv.gz")
    meta=read(directory/"meta.json")
    q=np.load(directory/"poses.npz")["qpos"]
    if len(q)!=len(d) or not np.all(np.diff(d.time)>0):raise ValueError("Replay chronology or pose count differs")
    model=mujoco.MjModel.from_xml_path(str(resolve(meta["model"])))
    renderer=mujoco.Renderer(model,height=440,width=620)
    data=mujoco.MjData(model)
    root=tk.Tk()
    root.title("Wheelie Robot RL | Recorded trajectory replay")
    canvas=tk.Label(root)
    canvas.pack()
    status=tk.StringVar(value="")
    tk.Label(root,textvariable=status,font=("Consolas",11)).pack(fill="x")
    index=tk.IntVar(value=0)
    tk.Scale(root,from_=0,to=len(d)-1,variable=index,orient="horizontal",showvalue=False,length=610).pack()
    paused=tk.BooleanVar(value=False)
    camera=tk.StringVar(value="Follow")
    tk.Checkbutton(root,text="Pause / scrub",variable=paused).pack(side="left")
    ttk.Combobox(root,state="readonly",textvariable=camera,values=("Follow","World","Overhead")).pack(side="right")
    def show():
        i=int(index.get());r=d.iloc[i]
        data.qpos[:]=q[i];mujoco.mj_forward(model,data)
        cam=mujoco.MjvCamera()
        cam.azimuth=90;cam.elevation=-18;cam.distance=2.3
        cam.lookat[:]=[r.base_position_x,r.base_position_y,.16]
        if camera.get()=="World":cam.distance=8.;cam.lookat[:]=[2.,0.,.15]
        if camera.get()=="Overhead":cam.elevation=-88;cam.distance=5.
        renderer.update_scene(data,cam)
        canvas.picture=ImageTk.PhotoImage(Image.fromarray(renderer.render()))
        canvas.configure(image=canvas.picture)
        status.set(f"{r.time:6.2f}s   {r.status}   {r.skill}   {r.actual_velocity:+.3f} m/s")
        if not paused.get():index.set(min(i+2,len(d)-1))
        root.after(40,show)
    root.after(0,show)
    try:root.mainloop()
    finally:renderer.close()
