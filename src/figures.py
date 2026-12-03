"""Render scientific panels from saved CSV, using simulation data only."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = ("#236589", "#bd4a3d", "#af7922", "#368575")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#26384a", "grid.alpha": .25, "legend.frameon": False})


def series(ax, curves, owner, x="time", xlabel="Simulation time [s]"):
    for i, (frame, column, label) in enumerate(curves):
        ax.plot(frame[x], frame[column], color=COLORS[i % len(COLORS)], label=label, lw=1.2)
    ax.set(xlabel=xlabel, ylabel=owner)
    ax.grid(True)
    if len(curves) > 1:
        ax.legend(ncols=2)


def save(fig, path, title):
    fig.suptitle(title, x=.065, y=.981, ha="left", fontsize=15, fontweight="bold", color="#172d42")
    fig.text(.065,.012,"Wheelie Robot RL   |   MuJoCo simulation · wr20-v1", fontsize=8, color="#52697c")
    fig.tight_layout(rect=(.045,.042,.99,.945))
    fig.savefig(path,dpi=200,facecolor="white")
    plt.close(fig)


def panel(path,title,spec,ncols=2):
    count = len(spec)
    nrows = int(np.ceil(count/ncols))
    fig, axes = plt.subplots(nrows,ncols,figsize=(5.1*ncols,2.4*nrows+0.65),squeeze=False)
    for ax, args in zip(axes.flat, spec):
        series(ax,*args)
    for ax in list(axes.flat)[count:]:
        ax.set_visible(False)
    save(fig,path,title)


def build_figures(phase, media, *, quick=False):
    design = phase / "design"
    exps = phase / "experiments"
    target = media / "figures/phase12_1"
    target.mkdir(parents=True, exist_ok=True)
    def load(name):
        return pd.read_csv(exps / f"{name}.csv")
    def exists(name):
        return (exps / f"{name}.csv").exists()

    if quick:
        f=load("quick")
        panel(target/"quick_smoke.png","Quick simulation check",[([(f,"base_velocity_x","base")],"Speed [m/s]")],1)
        return
    if (design/"tilt_scan.csv").exists():
        f=pd.read_csv(design/"tilt_scan.csv")
        sweep=pd.read_csv(design/"com_parameter_sweep.csv")
        nominal=sweep.iloc[-1]
        for name, title, values, unit in (
            ("equilibrium_angle","Balance angle from the center-of-mass projection",[("com_arm_m","CoM lever")],"Horizontal lever [m]"),
            ("gravity_moment_vs_pitch","Gravity moment about front support",[("gravity_moment_Nm","gravity")],"Pitch moment [N m]"),
            ("clearance_vs_pitch","Rear wheel and hull clearance",[("rear_gap_m","rear wheel"),("hull_gap_m","closest hull")],"Vertical clearance [m]"),
        ):
            fig, ax=plt.subplots(figsize=(7.8,3.6))
            series(ax,[(f,key,label) for key,label in values],unit,"pitch_deg","Pitch [deg]")
            ax.axvline(nominal.pitch_deg,color=COLORS[2],ls="--",label=f"equilibrium {nominal.pitch_deg:.2f} deg")
            ax.axhline(0.,color="#768895",lw=.65)
            ax.legend()
            save(fig,design/f"{name}.png",title)
        fig,axes=plt.subplots(1,3,figsize=(9.2,3.4))
        for ax,key,label in zip(axes,["pitch_deg","rear_N","rise_J"],["Balance pitch [deg]","Static rear load [N]","Rise in potential [J]"]):
            ax.bar(sweep.variant,sweep[key],color=[COLORS[0]]*3+[COLORS[2]])
            ax.set_ylabel(label)
            ax.grid(axis="y")
        save(fig,design/"design_selection.png","Ballast variants")
        fig,ax=plt.subplots(figsize=(7.8,3.65))
        body=pd.read_csv(design/"mass_properties.csv")
        for _,r in body.iloc[:2].iterrows():
            ax.scatter(r.x_m,r.z_m+.1,s=r.mass_kg*34,color=COLORS[0])
            ax.text(r.x_m,r.z_m+.126,f"{r.component}  {r.mass_kg:g} kg",ha="center")
        for x in (-.2,.2):
            ax.add_patch(plt.Circle((x,.1),.1,fill=False,color="#718495"))
            ax.text(x,.068,"2 × 0.75 kg",ha="center")
        ax.scatter(nominal.com_x_m,nominal.com_z_m+.1,marker="D",s=70,color=COLORS[2],label="System CoM")
        ax.annotate("0.40 m wheelbase",xy=(.20,.02),xytext=(-.20,.02),
                    va="center",arrowprops={"arrowstyle":"<->","color":"#657888"})
        ax.arrow(-.27,.12,.08,0.,head_width=.009,color=COLORS[1])
        ax.text(-.18,.12,"+x")
        ax.arrow(-.27,.12,0.,.08,head_width=.009,color=COLORS[0])
        ax.text(-.27,.22,"+z",ha="center")
        ax.set(xlim=(-.34,.37),ylim=(-.01,.45),xlabel="Longitudinal position [m]",ylabel="Ground height [m]",aspect="equal")
        ax.grid(True)
        ax.legend()
        save(fig,target/"mass_geometry.png","CoM, axle locations and longitudinal dimensions")
    if exists("ground") and exists("air"):
        f,air=load("ground"),load("air")
        wheels=("fl","fr","rl","rr")
        for frame in (f,air):
            frame["wheel_mean"]=frame[[f"wheel_speed_{n}" for n in wheels]].mean(axis=1)
        f["rolling_proxy"]=f.wheel_mean*.1
        panel(target/"driving_and_load.png","Matched speed commands on fixture and ground",[
            ([(f,"command_linear","longitudinal u")],"Command [1]"),
            ([(f,"base_velocity_x","chassis vx"),(f,"rolling_proxy","r × mean wheel speed")],"Speed [m/s]"),
            ([(f,"wheel_ref_fl","reference"),(f,"wheel_mean","ground"),(air,"wheel_mean","fixture")],"Wheel speed [rad/s]"),
            ([(f,"wheel_torque_fl","FL"),(f,"wheel_torque_rl","RL")],"Motor torque [N m]"),
            ([(f,f"contact_force_{n}",n.upper()) for n in wheels],"Wheel normal load [N]"),
            ([(f,"pitch_deg","pitch")],"Pitch [deg]"),
            ([(f,"com_accel_x","CoM x")],"Acceleration [m/s²]"),
            ([(f,"slip_velocity_fl","front left"),(f,"slip_velocity_rl","rear left")],"Contact slip [m/s]")])
    if all(exists("3d_"+n) for n in ("forward","reverse","turn","spin")):
        fig,ax=plt.subplots(figsize=(7.8,4))
        series(ax,[(load(f"3d_{name}"),"base_position_y",name) for name in ("forward","reverse","turn","spin")],
               "World Y [m]","base_position_x","World X [m]")
        ax.axis("equal")
        save(fig,target/"three_dimensional_tracks.png","Straight and differential driving in 3D")
    if exists("wheelie_capture"):
        f=load("wheelie_capture").query("time < 2.2").copy()
        f["mode_id"]=f.contact_mode.map({"unloaded":0,"mixed":1,"front_only":2,"four_wheels":3,"body_contact":4})
        f["pitch_rate_deg_s"]=np.degrees(f.pitch_rate)
        panel(target/"dynamic_wheelie.png","Wheel-driven contact change and capture",[
            ([(f,"front_normal_force","front"),(f,"rear_normal_force","rear")],"Axle force [N]"),
            ([(f,"pitch_deg","pitch")],"Pitch [deg]"),
            ([(f,"rear_gap","rear gap")],"Rear clearance [m]"),
            ([(f,"pitch_rate_deg_s","trajectory")],"Pitch rate [deg/s]","pitch_deg","Pitch [deg]"),
            ([(f,"kinetic_energy","kinetic"),(f,"potential_energy","potential"),(f,"motor_work","motor work")],"Energy [J]"),
            ([(f,"mode_id","mode")],"Contact mode code [0–4]")])
    if exists("equilibrium") and all(exists(f"{case}_{d:+d}") for case in ("free","feedback") for d in (-3,-1,1,3)):
        fig,axes=plt.subplots(2,1,figsize=(8.6,5.6))
        for ax,case in zip(axes,("free","feedback")):
            series(ax,[(load(f"{case}_{d:+d}"),"pitch_deg",f"{d:+d} deg") for d in (-3,-1,1,3)],f"{case.title()} pitch [deg]")
            ax.axhline(load("equilibrium").pitch_deg.iloc[0],ls=":",color="#748698")
        save(fig,target/"free_and_feedback.png","Free and feedback trajectories near the balance pose")
    if exists("landing_2ms"):
        f=[(load(f"landing_{d}ms").query("time < .45").copy(),d) for d in (1,2,4) if exists(f"landing_{d}ms")]
        for data,d in f:
            data["rear_impulse"]=data.rear_normal_force.cumsum()*(d/1000)
        panel(target/"landing_sensitivity.png","Passive landing at three integration timesteps",[
            ([(data,key,f"{d} ms") for data,d in f],label) for key,label in
            (("rear_normal_force","Rear load [N]"),("com_accel_z","CoM acceleration [m/s²]"),
             ("rear_impulse","Rear cumulative impulse [N s]"),("pitch_deg","Pitch [deg]"))])
