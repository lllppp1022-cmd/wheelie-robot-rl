"""Interactive Tk control studio with a single offscreen MuJoCo owner thread."""
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import math
import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox,ttk

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image,ImageOps,ImageTk

from .runtime import KEYS,RESEARCH,Runtime,terrains,PERIOD
from .manual import GROUND_STATES, MANUAL_KEYS
from .policy_registry import OUT,ROOT,read

BG="#0c1624"; PANEL="#142337"; LINE="#263d56"; TEXT="#eaf2fa"; DIM="#9db3c8"; ACCENT="#59d5cc"
PLOT_COLORS=("#64d7e0","#f2b66e","#bca9ff","#ee80a0")
DEFAULT_VIEW=(760,426)
RENDER_LIMIT=(1280,800)
VIEW_BORDER=1
STANDARD_TERRAINS=("Flat","Mixed","Asymmetric","Asymmetric with approach")


def fit_size(width,height,available_width,available_height):
    scale=min(available_width/width,available_height/height)
    return max(1,round(width*scale)),max(1,round(height*scale))

@dataclass(frozen=True)
class Settings:
    terrain: str="Flat"
    backend: str="true"
    mode: str="standard"
    variant: str="A-Extended"

@dataclass(frozen=True)
class Display:
    row: dict
    history: tuple
    image: np.ndarray
    statuses: tuple
    message: str
    mode: str="standard"

class Worker(threading.Thread):
    """All reads and writes of live MuJoCo Data are confined to this thread."""
    def __init__(self,settings,live_driving=True):
        super().__init__(daemon=True)
        self.settings=settings
        self.live_driving=live_driving
        self.input=queue.Queue()
        self.frames=queue.Queue(1)
        self.stopped=threading.Event()
        self.message=""
        self.capture=None
        self.camera="Follow"
        self.speed=1.
        self.renderer=None
        self.render_size=DEFAULT_VIEW

    def new_run(self,settings):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer=None
        if hasattr(self,"runtime"):
            self.stop_capture()
            self.export()
        registry_path=ROOT/"models/release/policy_registry.json"
        registry=read(registry_path) if registry_path.exists() else None
        overrides={}
        if settings.mode=="research":
            for role,names in RESEARCH.items():
                if settings.variant in names:overrides["velocity" if role=="continuous" else role]=settings.variant
        self.runtime=Runtime(settings.terrain,settings.backend,settings.mode,registry=registry,overrides=overrides,
                             live_driving=self.live_driving)
        self.resize_renderer(self.render_size)
        self.message="Hold WASD or arrow keys to drive. Press U to swing up." if self.live_driving else "Press U to swing up."
        self.baseline_history=0

    def resize_renderer(self,size):
        if self.renderer is not None:
            if self.render_size==size:return
            self.renderer.close()
            self.renderer=None
        w,h=size
        scene=self.runtime.robot.model
        scene.vis.global_.offwidth=max(w,scene.vis.global_.offwidth)
        scene.vis.global_.offheight=max(h,scene.vis.global_.offheight)
        self.renderer=mujoco.Renderer(scene,height=h,width=w)
        self.render_size=size

    def export(self):
        target=OUT/"studio_sessions"/self.runtime.session_id
        self.runtime.export(target)
        self.message=f"Saved {target.relative_to(ROOT)}"
        return target

    def render(self):
        r=self.runtime.robot
        cam=mujoco.MjvCamera()
        cam.azimuth=119.;cam.elevation=-19.;cam.distance=3.0
        if self.live_driving:cam.azimuth+=np.degrees(self.runtime.yaw)
        pos=r.data.xpos[r.base].copy()
        if self.camera=="Overhead":
            cam.azimuth=90.;cam.elevation=-88.;cam.distance=5.
        elif self.camera=="World":
            cam.azimuth=105.;cam.elevation=-28.;cam.distance=8.;pos=np.array([2.,0.,.0])
        cam.lookat[:]=pos+[0.,0.,.12]
        opt=mujoco.MjvOption()
        opt.frame=mujoco.mjtFrame.mjFRAME_WORLD
        opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT]=True
        self.renderer.update_scene(r.data,cam,scene_option=opt)
        return self.renderer.render().copy()

    def stop_capture(self):
        if not self.capture:return
        writer,path,_=self.capture
        self.capture=None
        writer.close()
        self.export()
        self.message=f"Saved video {path.name}"

    def execute(self,event,value):
        r=self.runtime
        if event=="command":
            kind,source,target,angle=value
            c=r.submit(kind,source,target,angle)
            self.message=c.rejection_reason or f"Command #{c.command_id} · {c.requested_skill}"
        elif event=="drive":
            r.set_manual(*value)
            throttle,steer=value
            if throttle or steer:
                directions=[{-1:"reverse",0:"",1:"forward"}[throttle],{-1:"right",0:"",1:"left"}[steer]]
                self.message="Held input · "+" / ".join(filter(None,directions))
            else:self.message="Drive released"
        elif event=="camera":self.camera=value
        elif event=="viewport":self.resize_renderer(value)
        elif event=="speed":self.speed=float(value)
        elif event=="reset":self.new_run(value)
        elif event=="pause":
            r.set_manual(0,0)
            r.paused=not r.paused
            self.message="Paused" if r.paused else "Simulation resumed"
        elif event=="export":self.export()
        elif event=="record":
            if self.capture:self.stop_capture()
            else:
                folder=OUT/"studio_sessions"/r.session_id
                folder.mkdir(parents=True,exist_ok=True)
                path=folder/("capture_"+datetime.now().strftime("%H%M%S")+".mp4")
                writer=imageio.get_writer(path,fps=25,codec="libx264",macro_block_size=2,
                                          ffmpeg_params=["-preset","ultrafast","-threads","2"])
                self.capture=(writer,path,self.render_size)
                self.baseline_history=len(r.rows)
                self.message="Recording simulation time at 25 FPS"
        elif event=="stop":self.stopped.set()

    def run(self):
        try:
            import torch
            torch.set_num_threads(1)
            self.new_run(self.settings)
            next_step=time.perf_counter()
            next_frame=next_step
            while not self.stopped.is_set():
                try:
                    while True:self.execute(*self.input.get_nowait())
                except queue.Empty:pass
                now=time.perf_counter()
                step=PERIOD/self.speed
                next_step=max(next_step,now-3*step)
                while now>=next_step and not self.stopped.is_set():
                    self.runtime.tick()
                    next_step+=step
                frame_due=now>=next_frame
                capture_due=self.capture and len(self.runtime.rows)>=self.baseline_history+2
                if frame_due or capture_due:
                    img=self.render()
                if frame_due:
                    self._frame(img)
                    next_frame=now+1/25
                if capture_due:
                    writer,_,size=self.capture
                    if img.shape[1::-1]!=size:
                        img=np.asarray(ImageOps.pad(Image.fromarray(img),size,Image.Resampling.BILINEAR))
                    writer.append_data(img)
                    self.baseline_history+=2
                time.sleep(.001)
        except Exception as e:
            self.message=f"Simulation error · {e}"
            if hasattr(self,"runtime"):
                self.runtime._fail(str(e))
                self._frame(None)
            else:
                self.frames.put_nowait(Display({},(),np.zeros((426,760,3),np.uint8),(),self.message))
        finally:
            if hasattr(self,"runtime"):
                self.stop_capture()
                self.export()
            if self.renderer is not None:self.renderer.close()

    def _frame(self,image):
        r=self.runtime
        if image is None:image=np.zeros((426,760,3),np.uint8)
        state=Display(r.latest,tuple(r.rows[-350:]),image,tuple((c.command_id,c.requested_skill,c.command_source,c.command_status,c.rejection_reason) for c in r.commands[-4:]),self.message,r.mode)
        try:self.frames.get_nowait()
        except queue.Empty:pass
        self.frames.put_nowait(state)

PLOTS={
    "Velocity · m/s":("actual_velocity","target_velocity","estimated_velocity"),
    "Attitude · °":("pitch_deg","roll_deg","yaw_deg"),
    "PPO and wheel commands":("u","u_differential","command_left","command_right"),
    "Wheel torque · N·m":tuple(f"wheel_torque_{w}" for w in ("fl","fr","rl","rr")),
    "Normal contact · N":tuple(f"contact_force_{w}" for w in ("fl","fr","rl","rr")),
    "XY trajectory · m":(),
    "3D trajectory · m":(),
}

class Studio:
    def __init__(self,root,settings=Settings(),keyboard_only=False,*,live_driving=True):
        self.root=root
        title="Wheelie Robot RL | Keyboard Control" if keyboard_only else "Wheelie Robot RL | Interactive Control Studio"
        root.title(title+(" · Live Drive" if live_driving else ""))
        root.geometry("1360x910")
        root.minsize(1090,760)
        root.configure(bg=BG)
        self.latest=None
        self.worker=Worker(settings,live_driving)
        self.worker.start()
        self.camera=tk.StringVar(value="Follow")
        self.mode=tk.StringVar(value=settings.mode)
        self.terrain=tk.StringVar(value=settings.terrain)
        self.backend=tk.StringVar(value=settings.backend)
        self.variant=tk.StringVar(value=settings.variant)
        self.speed=tk.StringVar(value="1.0")
        self.target=tk.StringVar(value="0.20")
        self.terrain_hint=tk.StringVar(value="Flat ground · nominal friction 0.90")
        self.describe_terrain()
        self.plot=tk.StringVar(value="Velocity · m/s")
        self.status=tk.StringVar(value="Loading release checkpoints…")
        self.tilt=tk.StringVar(value="···")
        self.keyboard_only=keyboard_only
        self.live_driving=live_driving
        self.held={}
        self.pressed_commands=set()
        self.drive_input=(0,0)
        self.last_frame=None
        self.viewport_size=DEFAULT_VIEW
        self.viewport_resize=None
        self.closing=False
        self._layout()
        root.bind_class("WheelieKeys","<KeyPress>",self.key)
        if live_driving:
            root.bind_class("WheelieKeys","<KeyRelease>",self.key_up)
            root.bind("<FocusOut>",self.check_focus,add="+")
        def bind_tree(widget):
            widget.bindtags(("WheelieKeys",*widget.bindtags()))
            for child in widget.winfo_children():bind_tree(child)
        bind_tree(root)
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.refresh_job=root.after(33,self.refresh)

    def send(self,kind,args=None):self.worker.input.put((kind,args))

    def set_held(self,key,direction=None):
        if direction is None:self.held.pop(key,None)
        else:self.held[key]=direction
        self.update_drive_input()

    def update_drive_input(self):
        held=set(self.held.values())
        drive=(int("forward" in held)-int("reverse" in held),
               int("left" in held)-int("right" in held))
        if self.drive_input!=drive:
            self.drive_input=drive
            self.send("drive",drive)

    def release_controls(self):
        self.held.clear()
        self.update_drive_input()

    def check_focus(self,_event):
        if not self.closing:self.root.after_idle(self._release_if_unfocused)

    def _release_if_unfocused(self):
        if not self.closing and self.root.focus_displayof() is None:
            self.release_controls()
            self.pressed_commands.clear()

    def _pause(self):
        self.release_controls()
        self.send("pause")

    def _resize_viewport(self,event):
        if self.closing:return
        size=(event.width-2*VIEW_BORDER,event.height-2*VIEW_BORDER)
        if min(size)<2 or size==self.viewport_size:return
        self.viewport_size=size
        if self.viewport_resize is not None:self.root.after_cancel(self.viewport_resize)
        self.viewport_resize=self.root.after(140,self._update_render_size)

    def _update_render_size(self):
        self.viewport_resize=None
        width,height=self.viewport_size
        if width>RENDER_LIMIT[0] or height>RENDER_LIMIT[1]:
            width,height=fit_size(width,height,*RENDER_LIMIT)
        # Even dimensions also work when recording starts after resizing.
        self.send("viewport",(max(2,width//2*2),max(2,height//2*2)))

    def _label(self,parent,text,font=("Segoe UI",10),fg=TEXT,**options):
        return tk.Label(parent,text=text,bg=parent.cget("bg"),fg=fg,font=font,**options)

    def _button(self,parent,label,callback,primary=False):
        return tk.Button(parent,text=label,command=callback,relief="flat",bd=0,highlightthickness=0,
                    bg=ACCENT if primary else "#21405a",fg="#102333" if primary else TEXT,
                    activebackground="#78e0d8",activeforeground="#142337",font=("Segoe UI",10,"bold"),pady=5,cursor="hand2")

    def _layout(self):
        style=ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TCombobox",fieldbackground="#1b2e44",background="#234059",foreground=TEXT,padding=4,
                        arrowcolor=ACCENT,bordercolor=LINE,lightcolor=LINE,darkcolor=LINE)
        style.map("TCombobox",fieldbackground=[("readonly","#1b2e44")],foreground=[("readonly",TEXT)],
                  selectbackground=[("readonly","#1b2e44")],selectforeground=[("readonly",TEXT)])
        self.root.option_add("*TCombobox*Listbox.background","#1b2e44")
        self.root.option_add("*TCombobox*Listbox.foreground",TEXT)
        nav=tk.Frame(self.root,bg=BG,padx=16,pady=10)
        nav.pack(fill="x")
        self._label(nav,"Wheelie Robot RL",("Segoe UI",21,"bold")).pack(side="left")
        self._label(nav,"INTERACTIVE CONTROL STUDIO",("Segoe UI",10,"bold"),ACCENT,padx=14).pack(side="left")
        tk.Label(nav,textvariable=self.tilt,bg="#16364a",fg=TEXT,font=("Segoe UI",11,"bold"),padx=12,pady=5).pack(side="right")
        body=tk.Frame(self.root,bg=BG)
        body.pack(fill="both",expand=True,padx=14,pady=(0,10))
        body.columnconfigure(0,weight=1)
        body.columnconfigure(1,weight=0,minsize=420)
        body.rowconfigure(0,weight=1)
        left=tk.Frame(body,bg=PANEL,padx=10,pady=8)
        left.grid(row=0,column=0,sticky="nsew",padx=(0,8))
        row=tk.Frame(left,bg=PANEL);row.pack(fill="x",pady=(0,6))
        self._label(row,"Live MuJoCo",("Segoe UI",13,"bold")).pack(side="left")
        self._label(row,"50 Hz controller   /   Spatial model",fg=DIM).pack(side="right")
        self.viewport=tk.Canvas(left,bg="#08121d",highlightthickness=VIEW_BORDER,highlightbackground=LINE,height=390)
        self.viewport.pack(fill="both",expand=True)
        self.image_slot=self.viewport.create_image(0,0,anchor="nw")
        self.viewport.bind("<Configure>",self._resize_viewport)
        tool=tk.Frame(left,bg=PANEL)
        tool.pack(fill="x",pady=(6,2))
        self._label(tool,"Telemetry",("Segoe UI",13,"bold")).pack(side="left")
        ttk.Combobox(tool,textvariable=self.plot,values=list(PLOTS),state="readonly",width=28).pack(side="right")
        self.canvas=tk.Canvas(left,bg="#0e1b2b",highlightthickness=1,highlightbackground=LINE,height=160)
        self.canvas.pack(fill="x",pady=(2,0))
        right=tk.Frame(body,bg=PANEL,padx=10,pady=8,width=424)
        right.grid(row=0,column=1,sticky="ns")
        if self.live_driving:
            self._label(right,"Hold to drive · WASD / arrows",("Segoe UI",12,"bold")).pack(anchor="w")
            drive_row=tk.Frame(right,bg=PANEL)
            drive_row.pack(fill="x",pady=(3,7))
            for label,direction in (("▲","forward"),("▼","reverse"),("◀","left"),("▶","right")):
                button=self._button(drive_row,label,lambda:None)
                button.pack(side="left",fill="x",expand=True,padx=2)
                token=f"mouse-{direction}"
                button.bind("<ButtonPress-1>",lambda event,k=token,d=direction:self.set_held(k,d))
                button.bind("<ButtonRelease-1>",lambda event,k=token:self.set_held(k))
                button.bind("<Leave>",lambda event,k=token:self.set_held(k))
        self._label(right,"Motion commands",("Segoe UI",14,"bold")).pack(anchor="w")
        grid=tk.Frame(right,bg=PANEL);grid.pack(fill="x",pady=(6,10))
        self.command_buttons={}
        buttons=[("Swing up","swing"),("Balance","balance"),("Brake","brake"),("Cruise forward","forward"),("Cruise reverse","reverse"),("Terrain","terrain"),
                 ("Left 30°","left"),("Right 30°","right"),("Landing","landing"),("Left 45°","left45"),("Right 45°","right45"),("Research speed","velocity")]
        for i,(label,value) in enumerate(buttons):
            b=self._button(grid,label,lambda n=value:self.command(n),value=="swing")
            b.grid(row=i//3,column=i%3,sticky="ew",padx=2,pady=2)
            grid.columnconfigure(i%3,weight=1)
            self.command_buttons[value]=b
        self._label(right,"Episode settings",("Segoe UI",14,"bold")).pack(anchor="w",pady=(0,2))
        setting=tk.Frame(right,bg=PANEL);setting.pack(fill="x")
        self.setting_boxes={}
        values=[("Mode",self.mode,("standard","research")),("Actuator",self.backend,("true","V1","V2","ideal")),
                ("Terrain",self.terrain,tuple(terrains())),("Research actor",self.variant,tuple(v for vv in RESEARCH.values() for v in vv)),
                ("Camera",self.camera,("Follow","World","Overhead")),("Playback",self.speed,("0.25","0.5","1.0","2.0")),
                ("Target m/s",self.target,("-0.60","-0.40","-0.20","0.00","0.20","0.40","0.60"))]
        for i,(label,var,options) in enumerate(values):
            self._label(setting,label,fg=DIM).grid(row=i//2*2,column=i%2,sticky="w",padx=2)
            box=ttk.Combobox(setting,textvariable=var,values=options,state="readonly",width=23)
            self.setting_boxes[label]=box
            box.grid(row=i//2*2+1,column=i%2,sticky="ew",padx=2,pady=(1,6))
            if var is self.camera:box.bind("<<ComboboxSelected>>",lambda e:self.send("camera",self.camera.get()))
            if var is self.speed:box.bind("<<ComboboxSelected>>",lambda e:self.send("speed",self.speed.get()))
            if var is self.terrain:box.bind("<<ComboboxSelected>>",lambda e:self.describe_terrain())
            if var is self.mode:box.bind("<<ComboboxSelected>>",lambda e:self.configure_mode())
            box.bind("<<ComboboxSelected>>",lambda e:self.viewport.focus_set(),add="+")
        self.configure_mode()
        tk.Label(right,textvariable=self.terrain_hint,bg=PANEL,fg=DIM,anchor="w",font=("Segoe UI",9)).pack(fill="x",pady=(0,4))
        control=tk.Frame(right,bg=PANEL);control.pack(fill="x",pady=(2,7))
        for label,callback in [("Pause",self._pause),("Apply / Reset",self.reset),("Record",lambda:self.send("record")),("Export",lambda:self.send("export"))]:
            self._button(control,label,callback).pack(side="left",padx=(0,3),fill="x",expand=True)
        self._label(right,"Live state",("Segoe UI",14,"bold")).pack(anchor="w")
        self.telemetry=tk.Label(right,text="Awaiting simulation…",justify="left",anchor="w",bg="#0e1b2b",fg=TEXT,font=("Consolas",9),width=57)
        self.telemetry.pack(fill="x",pady=(5,5),ipadx=6,ipady=5)
        self.statuses=tk.Label(right,text="",justify="left",anchor="w",bg=PANEL,fg=DIM,font=("Consolas",9),width=57)
        self.statuses.pack(fill="x")
        footer=tk.Frame(self.root,bg="#102032",padx=14,pady=7);footer.pack(fill="x")
        tk.Label(footer,textvariable=self.status,bg="#102032",fg=TEXT,font=("Segoe UI",10)).pack(side="left")
        self._label(footer,"H · keyboard help",fg=ACCENT).pack(side="right")

    def describe_terrain(self):
        selected=self.terrain.get()
        case=terrains().get(selected)
        if case is None:text="Flat ground · nominal friction 0.90"
        elif abs(getattr(case,"angle",0.))>0:text=f"Grade {case.angle:+.0f}° · nominal friction {case.friction:.2f}"
        elif getattr(case,"kind","")=="T6":text=f"Friction transition · low section μ {case.friction:.2f}"
        elif hasattr(case,"magnitude"):text=f"Spatial surface · {case.magnitude*1000:.0f} mm scale · path {case.finish-case.start:.2f} m"
        else:text=f"Height / amplitude {getattr(case,'height',0)*1000:.0f} mm · length {case.length:.2f} m"
        maturity=("VERIFIED" if selected in ("Flat","Asymmetric") else
                  "LIMITED" if selected in STANDARD_TERRAINS else "EXPERIMENTAL")
        self.terrain_hint.set(f"{maturity} · {text}")

    def configure_mode(self):
        research=self.mode.get()=="research"
        terrain_options=tuple(terrains()) if research else STANDARD_TERRAINS
        self.setting_boxes["Terrain"].configure(values=terrain_options)
        if self.terrain.get() not in terrain_options:self.terrain.set("Flat")
        if not research:self.backend.set("true")
        for name in ("Actuator","Research actor","Target m/s"):
            self.setting_boxes[name].configure(state="readonly" if research else "disabled")
        self.describe_terrain()

    def command(self,kind,source="gui"):
        self.release_controls()
        value=float(self.target.get()) if kind=="velocity" else None
        self.send("command",(kind,source,value,None))

    def reset(self,confirmed=False):
        self.release_controls()
        settings=Settings(self.terrain.get(),self.backend.get(),self.mode.get(),self.variant.get())
        if settings.backend!="true" and settings.mode!="research":
            self.status.set("V1, V2 and Ideal require Research mode.")
            return
        if confirmed or messagebox.askokcancel("New episode","Apply settings and start a new natural pose?"):
            self.send("reset",settings)

    def key(self,event):
        if isinstance(event.widget,(ttk.Combobox,tk.Entry)):return
        key=event.keysym.lower()
        if self.live_driving and key in MANUAL_KEYS:
            self.set_held(key,MANUAL_KEYS[key])
        elif key in KEYS:
            if key not in self.pressed_commands:self.command(KEYS[key],"keyboard")
            if self.live_driving:self.pressed_commands.add(key)
        elif key=="p":self._pause()
        elif key=="r":self.reset()
        elif key=="v":self.send("record")
        elif key=="escape":self.close()
        elif key=="c":
            a=("Follow","World","Overhead")
            self.camera.set(a[(a.index(self.camera.get())+1)%3]);self.send("camera",self.camera.get())
        elif key in ("plus","equal","minus"):
            value=float(self.target.get())+(.05 if key!="minus" else -.05)
            self.target.set(f"{np.clip(value,-.6,.6):.2f}")
            self.command("velocity","keyboard")
        elif key=="h":
            self.release_controls()
            manual=("Hold WASD or arrows to drive. Release to slow.\n"
                    "Four wheels: press A/D alone to pivot.\n"
                    "Two wheels: steer while rolling forward.\n") if self.live_driving else "W/S cruise · A/D ±30°\n"
            messagebox.showinfo("Keyboard help",manual+"U swing · B balance · Space brake · L land\n30° turns: buttons · Q/E ±45° in Research · T terrain\nP pause · R reset · C camera · V record · Esc quit")
        else:return None
        return "break"

    def key_up(self,event):
        key=event.keysym.lower()
        self.pressed_commands.discard(key)
        if key in MANUAL_KEYS:
            self.set_held(key)
            return "break"

    def _draw_plot(self,rows):
        c=self.canvas
        c.delete("all")
        w,h=c.winfo_width(),c.winfo_height()
        x0,y0=36,26
        c.create_rectangle(x0,y0,w-12,h-22,outline=LINE)
        if not rows:return
        cols=PLOTS[self.plot.get()]
        if cols:
            xs=np.array([r["time"] for r in rows])
            ys=[np.array([r.get(k,0.) for r in rows]) for k in cols]
        else:
            x=np.array([r["base_position_x"] for r in rows])
            y=np.array([r["base_position_y"] for r in rows])
            z=np.array([r["base_position_z"] for r in rows])
            if self.plot.get().startswith("3D"):
                xs=(x-.56*y);ys=[.30*x+.55*y+z]
            else:xs=x;ys=[y]
            cols=("projected XYZ" if self.plot.get().startswith("3D") else "XY world",)
        lo=min(np.min(y) for y in ys);hi=max(np.max(y) for y in ys)
        sx=max(np.ptp(xs),1.e-6);sy=max(hi-lo,1.e-5)
        for j,(name,y) in enumerate(zip(cols,ys)):
            xx=x0+(xs-xs.min())/sx*(w-x0-12);yy=h-22-(y-lo)/sy*(h-22-y0)
            if len(xx)>=2:c.create_line(*[a for xy in zip(xx,yy) for a in xy],fill=PLOT_COLORS[j],width=2)
            c.create_text(x0+j*(w-x0)/max(len(cols),1),9,text=name.replace("_"," "),fill=PLOT_COLORS[j],anchor="nw",font=("Segoe UI",8))
        c.create_text(3,y0,text=f"{hi:.2f}",fill=DIM,anchor="nw",font=("Consolas",8))
        c.create_text(3,h-21,text=f"{lo:.2f}",fill=DIM,anchor="sw",font=("Consolas",8))

    def refresh(self):
        if self.closing:return
        try:self.latest=self.worker.frames.get_nowait()
        except queue.Empty:pass
        d=self.latest
        if d is not None and d is not self.last_frame:
            self.last_frame=d
            r=d.row
            self.status.set(d.message)
            if r:
                self.tilt.set(f"{r['status']}  ·  {r['time']:.2f} s")
                lines=[f"Controller {r['skill']}   {r['policy_source']}   {r['maturity']}",
                       f"Goal {r['target_velocity']:+.2f}   v {r['actual_velocity']:+.2f}   estimate {r['estimated_velocity']:+.2f} m/s",
                       f"Roll {r['roll_deg']:+.1f}°   Pitch {r['pitch_deg']:+.1f}°   Yaw {r['yaw_deg']:+.1f}°",
                       f"Rates  {r['roll_rate']:+.2f} / {r['pitch_rate']:+.2f} / {r['yaw_rate']:+.2f} rad/s",
                       f"XYZ  {r['base_position_x']:+.2f} / {r['base_position_y']:+.2f} / {r['base_position_z']:+.2f} m",
                       f"Drive {r['u']:+.2f}   steer {r['u_differential']:+.2f}   L/R {r['command_left']:+.2f}/{r['command_right']:+.2f}",
                       f"Wheel speeds  {r['wheel_speed_fl']:+.1f} {r['wheel_speed_fr']:+.1f} {r['wheel_speed_rl']:+.1f} {r['wheel_speed_rr']:+.1f} rad/s",
                       f"Wheel torque  {r['wheel_torque_fl']:+.1f} {r['wheel_torque_fr']:+.1f} {r['wheel_torque_rl']:+.1f} {r['wheel_torque_rr']:+.1f} N m",
                       f"Axle contact {r['front_normal_force']:.0f}/{r['rear_normal_force']:.0f} N   impulse {r['impulse']:.2f} N s"]
                self.telemetry.configure(text="\n".join(lines))
                self.statuses.configure(text="\n".join(f"#{a:<3} {b:<8} {c:<9} {s}" for a,b,c,s,e in d.statuses))
                for k,b in self.command_buttons.items():
                    state=r["status"]
                    if state in GROUND_STATES:enabled=k in ("swing","brake")
                    elif state in ("FAILED","ACTIVE_LANDING"):enabled=False
                    else:enabled=k!="swing" and ("45" not in k and k!="velocity" or d.mode=="research")
                    b.configure(state="normal" if enabled else "disabled")
            w,h=self.viewport_size
            img=Image.fromarray(d.image)
            size=fit_size(*img.size,w,h)
            if size!=img.size:img=img.resize(size,Image.Resampling.BILINEAR)
            self.picture=ImageTk.PhotoImage(img)
            self.viewport.itemconfigure(self.image_slot,image=self.picture)
            self.viewport.coords(self.image_slot,VIEW_BORDER+(w-img.width)//2,VIEW_BORDER+(h-img.height)//2)
            self._draw_plot(d.history)
        self.refresh_job=self.root.after(25,self.refresh)

    def close(self):
        if self.closing:return
        self.closing=True
        self.root.after_cancel(self.refresh_job)
        if self.viewport_resize is not None:self.root.after_cancel(self.viewport_resize)
        self.send("stop")
        self.root.after(50,self._finish)

    def _finish(self):
        if self.worker.is_alive():self.root.after(50,self._finish)
        else:self.root.destroy()

def launch(keyboard_only=False):
    root=tk.Tk()
    Studio(root,keyboard_only=keyboard_only)
    root.mainloop()
