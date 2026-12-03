"""Research figures and synchronized rendering from logged MuJoCo states."""
from pathlib import Path
import json

import imageio.v2 as iio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from ..experiments import write_json
from ..model import WHEELS
from ..render import Replay, font

COLORS=["#2c659a","#b54b37","#39967e","#8062a9","#cc9440","#537282"]


def panel(path,title,spec,source="Wheelie Robot RL  ·  Phase 12.2  ·  Synthetic / MuJoCo logs"):
    ncols=2 if len(spec)>1 else 1
    nrows=int(np.ceil(len(spec)/ncols))
    fig,axs=plt.subplots(nrows,ncols,squeeze=False,figsize=(5.35*ncols,2.65*nrows+.55))
    for ax,(ylabel,xlabel,curves) in zip(axs.flat,spec):
        for i,(x,y,label) in enumerate(curves):
            ax.plot(x,y,label=label,color=COLORS[i%len(COLORS)],lw=1.1)
        ax.set(xlabel=xlabel,ylabel=ylabel)
        ax.grid(alpha=.25)
        if len(curves)>1:
            ax.legend(frameon=False,fontsize=8,ncols=2)
    for ax in list(axs.flat)[len(spec):]:
        ax.set_visible(False)
    fig.suptitle(title,x=.07,y=.98,ha="left",color="#183552",fontweight="bold")
    fig.text(.07,.012,source,fontsize=8,color="#546a80")
    fig.tight_layout(rect=(.02,.035,1,.945))
    fig.savefig(path,dpi=175,facecolor="white")
    plt.close(fig)


def bars(path,title,x,series,ylabel):
    fig,ax=plt.subplots(figsize=(9.2,4.2))
    idx=np.arange(len(x))
    width=.82/len(series)
    for i,(key,y) in enumerate(series.items()):
        ax.bar(idx+(i-(len(series)-1)/2)*width,y,width,color=COLORS[i%len(COLORS)],label=key)
    ax.set_xticks(idx,x,rotation=14 if len(x)>4 else 0,ha="right" if len(x)>4 else "center")
    ax.set(ylabel=ylabel)
    ax.grid(axis="y",alpha=.2)
    ax.legend(frameon=False)
    ax.set_title(title,loc="left",fontweight="bold",color="#183552")
    fig.tight_layout()
    fig.savefig(path,dpi=175,facecolor="white")
    plt.close(fig)


def render_diagrams(out):
    fig,axs=plt.subplots(3,1,figsize=(11.5,5.8))
    rows=[
        ("True Synthetic", ["Command u(t)","FIFO\n60 ms","Deadzone\n6%","Valve\n45 ms","Tanh\n±24 rad/s",
                            "Reference\n75/120/150 ms","WheelPD","MuJoCo\nmeasured speed"]),
        ("Figure 5A family", ["A · command + meas.","B · command + ref.","C · command + meas. + IMU",
                                "3 × 32 SoftSign","1 scalar per wheel","WheelPD → MuJoCo"]),
        ("Prediction clock", ["t−87","t−84","…","t−3","t\nCurrent sample","t+1\nTarget 20 ms ahead"])
    ]
    for ax,(heading,labels) in zip(axs,rows):
        ax.set_axis_off()
        ax.text(.015,.87,heading,transform=ax.transAxes,color="#193c59",fontweight="bold",fontsize=13)
        x=np.linspace(.076,.93,len(labels))
        for i,(value,label) in enumerate(zip(x,labels)):
            if i and (heading!="Figure 5A family" or i>=3):
                ax.annotate("",xy=(value-.041,.40),xytext=(x[i-1]+.047,.40),
                            xycoords=ax.transAxes,arrowprops={"arrowstyle":"->","color":"#557589"})
            ax.text(value,.40,label,transform=ax.transAxes,ha="center",va="center",color="#173650",fontsize=9,
                    bbox={"boxstyle":"round,pad=0.38","facecolor":"#eaf2f7","edgecolor":"#a9c1d1"})
    fig.tight_layout()
    fig.savefig(out/"actuator_architecture_history.png",dpi=180,facecolor="white")
    plt.close(fig)


def figures(output,data_path,selected=None):
    from .dataset import COL, GROUP_INDEX, load_episodes
    dest=output/"figures"
    dest.mkdir(parents=True,exist_ok=True)
    render_diagrams(dest)
    av=output/"actuator_validation"
    if (av/"standalone.csv").exists():
        f=pd.read_csv(av/"standalone.csv")
        m=pd.read_csv(av/"mapping.csv")
        block=[
            ("Command [–]","Time [s]",[(f.time,f.command,"input"),(f.time,f.delayed,"FIFO output")]),
            ("Deadzone output [–]","Command [–]",[(m.command,m.deadzone_output,"continuous map")]),
            ("Static reference [rad/s]","Command [–]",[(m.command,m.static_reference,"tanh map")]),
            ("Reference [rad/s]","Time [s]",[(f.time,f.reference,"reference"),(f.time,f.target,"internal target")]),
            ("Time constant [s]","Time [s]",[(f.time,f.tau,"selected regime")]),
            ("Valve state [–]","Time [s]",[(f.time,f.effective,"after deadzone"),(f.time,f.valve,"first-order valve")])]
        panel(dest/"synthetic_actuator_response.png","FIFO, deadzone, saturation and asymmetric response",block)
        ff={(a,b):pd.read_csv(av/f"{a}_{b}.csv") for a in ("ideal","true") for b in ("air","ground")}
        spec=[]
        for key,title in (("command_linear","Command [–]"),("wheel_ref_fl","Reference [rad/s]"),
                          ("wheel_speed_fl","FL wheel speed [rad/s]"),("wheel_torque_fl","Torque [N m]"),
                          ("base_velocity_x","Base velocity [m/s]"),("pitch_deg","Pitch [deg]")):
            spec.append((title,"Time [s]",[(f.time,f[key],f"{a} {b}") for (a,b),f in ff.items()]))
        panel(dest/"load_matched_command.png","Matched-command fixture and grounded response",spec)
    audit=output/"data_audit"
    if (audit/"coverage.csv").exists():
        cov=pd.read_csv(audit/"coverage.csv")
        nominal=cov[cov.split.isin(("train","validation","test"))]
        grouped=nominal.pivot(index="scenario",columns="split",values="seconds").fillna(0)
        bars(dest/"dataset_coverage.png","Independent episode splits by acquisition condition",grouped.index,
             {k:grouped[k]/60 for k in grouped},"Simulation time [min]")
        events=nominal.groupby("scenario")[["rear_unload_transitions","rear_load_transitions"]].sum()
        bars(dest/"data_contact_events.png","Rear contact transitions in the nominal dataset",events.index,
             {k:events[k] for k in events},"Events")
        episodes=load_episodes(data_path,"train")
        values=np.concatenate([x for _,x in episodes])
        fig,axes=plt.subplots(2,3,figsize=(11,5.9))
        for ax,item,key,title in zip(axes.flat,("command","wheel_speed","command","pitch","pitch_rate","wheel_torque"),
                                    ("group","group","near","scalar","scalar","group"),
                                    ("Command [–]","Measured speed [rad/s]","Near-deadzone command [–]",
                                     "Pitch [rad]","Pitch rate [rad/s]","Motor torque [N m]")):
            v=values[:,COL[item]] if key=="scalar" else values[:,GROUP_INDEX[item]].ravel()
            if key=="near":v=v[abs(v)<.16]
            ax.hist(v,bins=52,color=COLORS[0])
            ax.set(xlabel=title,ylabel="Count",yscale="log")
            ax.grid(alpha=.18)
        fig.suptitle("Observed training data",x=.05,ha="left",color="#183552",fontweight="bold")
        fig.tight_layout()
        fig.savefig(dest/"data_distribution.png",dpi=175,facecolor="white")
        plt.close(fig)
        samples=[]
        for name in ("step","ramp","chirp","sine","hold","prbs","reversal","zero"):
            pick=next(((m,x) for m,x in episodes if m["excitation"]==name and m["scenario"]=="ground"),None)
            if pick:
                _,x=pick
                samples.append((f"{name} command [–]","Time [s]",[(x[:,0],x[:,GROUP_INDEX["command"]][:,0],name)]))
        panel(dest/"dataset_excitation_samples.png","Excitation traces recorded at 50 Hz",samples)
    iddir=output/"identification"
    fits=[p for p in iddir.glob("*_loss.csv") if "_seed" in p.stem]
    if fits:
        datasets={p.stem[:-5]:pd.read_csv(p) for p in sorted(fits)}
        curves=[]
        for kind in ("a","b","c"):
            subset=[(k,x) for k,x in datasets.items() if k.startswith(kind+"_")]
            curves.extend([("Training normalized MSE","Epoch",[(x.epoch,x.training_mse,k) for k,x in subset]),
                           ("Validation RMSE [rad/s]","Epoch",[(x.epoch,x.validation_rmse_rad_s,k) for k,x in subset])])
        panel(dest/"training_seed_curves.png","SoftSign training and held-out validation",curves)
    pr=output/"prediction"
    if (pr/"one_step.csv").exists() and selected:
        m=pd.read_csv(pr/"one_step.csv")
        h=pd.read_csv(pr/"free_running.csv")
        traces=pd.read_csv(pr/"representative_traces.csv.gz")
        names={k:Path(x).stem for k,x in selected["checkpoints"].items()}
        active=m[(m.split=="test") & m.model.isin(names.values())]
        for group,name in (("scenario","prediction_conditions"),("wheel","prediction_wheels"),
                           ("event","prediction_events"),("contact","prediction_contact")):
            subset=active[active.group==group]
            if len(subset):
                p=subset.pivot(index="condition",columns="kind",values="rmse")
                bars(dest/f"{name}.png",f"Target-specific test error by {group}",p.index,
                     {k:p[k] for k in p},"RMSE [rad/s]")
        hh=h[(h.split=="test")&(h.scenario=="all")]
        spec=[]
        for kind,model in names.items():
            matched=hh[hh.model==model]
            if len(matched):
                spec.append((f"{kind} RMSE [rad/s]","Horizon [s]",
                             [(x.horizon*.02,x.rmse,str(tag)) for tag,x in matched.groupby("limit")]))
        if spec:
            panel(dest/"free_running_horizons.png","Prediction drift by rollout horizon",spec)
        spec=[]
        for kind,model in names.items():
            for sc in ("ground","low_speed"):
                x=traces[(traces.model==model)&(traces.scenario==sc)]
                if x.empty:
                    continue
                spec.append((f"{kind} {sc} [rad/s]","Time [s]",
                    [(x.time,x[name],name) for name in ("target","teacher","free_raw","free_clipped")]))
        if spec:
            panel(dest/"prediction_examples.png","Teacher-forced and free-running prediction",spec)
        if (pr/"residual_load.csv.gz").exists():
            f=pd.read_csv(pr/"residual_load.csv.gz").iloc[::11]
            fig,axs=plt.subplots(2,3,figsize=(10.3,5.4))
            for ax,key in zip(axs.flat,("force","torque","pitch","pitch_rate","imu_ax")):
                ax.scatter(f[key],f.residual,s=4,alpha=.23,color=COLORS[0])
                ax.set(xlabel=key,ylabel="Wheel speed residual [rad/s]")
            axs.flat[-1].hist(f.residual,bins=60,color=COLORS[1])
            axs.flat[-1].set(xlabel="Residual [rad/s]",ylabel="Count")
            fig.tight_layout()
            fig.savefig(dest/"residual_load_proxies.png",dpi=175,facecolor="white")
            plt.close(fig)
        if (iddir/"feature_history_ablation.csv").exists():
            f=pd.read_csv(iddir/"feature_history_ablation.csv")
            f=f[f.split=="test"].copy()
            f["label"]=f.kind+" "+f.history.astype(str)+" "+f.features.fillna("")
            bars(dest/"history_load_ablation.png","History and available-sensor ablations",f.label,{"target RMSE":f.rmse},"RMSE [rad/s]")
    closed=output/"closed_loop/traces"
    for scenario in ("ground","balance","wheelie","landing"):
        data={}
        for label in ("ideal","true","A1","A2","B","C"):
            path=closed/f"controller_{scenario}_nominal_{label}.csv"
            if path.exists():
                data[label]=pd.read_csv(path)
        if not data:
            continue
        fields=[("wheel_speed_fl","FL speed [rad/s]"),("base_velocity_x","Base vx [m/s]"),
                ("pitch_deg","Pitch [deg]"),("wheel_torque_fl","Front torque [N m]"),
                ("front_normal_force","Front axle force [N]"),("rear_normal_force","Rear axle force [N]")]
        if scenario=="wheelie":
            fields.extend([("rear_gap","Rear gap [m]"),("motor_work","Motor work [J]")])
        if scenario=="landing":
            fields=[("rear_normal_force","Rear force [N]"),("front_normal_force","Front force [N]"),
                    ("com_accel_z","CoM z acc. [m/s²]"),("pitch_deg","Pitch [deg]")]
        panel(dest/f"closed_loop_{scenario}.png",f"Matched-controller comparison · {scenario}",
              [(unit,"Time [s]",[(f.time,f[field],name) for name,f in data.items()]) for field,unit in fields])
    if (output/"sensitivity/sensitivity.csv").exists():
        f=pd.read_csv(output/"sensitivity/sensitivity.csv").query("scenario=='ground'")
        spec=[("Wheel speed RMSE [rad/s]",key,[(x.value,x.wheel_speed_rmse,key)])
              for key,x in f.groupby("parameter") if len(x)>1]
        if spec:
            panel(dest/"sensitivity_sweep.png","Out-of-distribution parameter sweeps",spec)


VIDEOS={
    "actuator_suspended_comparison":("command","air","nominal",None),
    "four_wheel_actuator_comparison":("controller","ground","differential",None),
    "forward_reverse_comparison":("command","ground","nominal",(3.0,6.8)),
    "two_wheel_balance_comparison":("controller","balance","nominal",None),
    "dynamic_wheelie_comparison":("controller","wheelie","nominal",None),
    "landing_comparison":("controller","landing","active",None),
    "learned_true_matched_command":("command","wheelie","nominal",None),
    "spatial_wheelie_comparison":("controller","wheelie","3d",None)}


def timeline(replay,clocks):
    r=np.clip(np.searchsorted(replay.time,clocks),1,len(replay.time)-1)
    idx=np.where(abs(clocks-replay.time[r-1])<=abs(clocks-replay.time[r]),r-1,r)
    dt=np.median(np.diff(replay.time))
    assert float(np.max(abs(clocks-replay.time[idx])))<=dt/2+1e-7
    return idx


def videos(output,dest,mode,quick=False,only=None):
    dest.mkdir(parents=True,exist_ok=True)
    traces=output/"closed_loop/traces"
    figure=output/"figures"
    figure.mkdir(parents=True,exist_ok=True)
    manifest=[]
    cases={"quick_comparison":("command","air","nominal",None)} if quick else VIDEOS
    if only:
        cases={only:cases[only]}
        index=dest/"manifest.json"
        if index.exists():
            manifest=[row for row in json.loads(index.read_text(encoding="utf-8")) if Path(row["file"]).stem!=only]
    for name,(scheme,scenario,case,crop) in cases.items():
        labels=("ideal","true",mode)
        keys=[f"{scheme}_{scenario}_{case}_{m}" for m in labels]
        if not all((traces/f"{key}.npz").exists() for key in keys):
            continue
        replays=[Replay(traces,key,416,428) for key in keys]
        entered=[i.info["initial"] for i in replays]
        assert entered[0]==entered[1]==entered[2]
        fps=25
        start,stop=crop if crop else (0.,min(r.time[-1] for r in replays))
        clocks=start+np.arange(round((stop-start)*fps))/fps
        indices=[timeline(r,clocks) for r in replays]
        keep=[]
        path=dest/f"{name}.mp4"
        try:
            with iio.get_writer(path,fps=fps,codec="libx264",quality=7,macro_block_size=1,
                                pixelformat="yuv420p",ffmpeg_params=["-preset","superfast"]) as encoder:
                for k,t in enumerate(clocks):
                    image=Image.new("RGB",(1280,720),"#152b40")
                    draw=ImageDraw.Draw(image)
                    head="Matched command" if scheme=="command" else "Matched controller"
                    draw.text((21,14),f"{head}   /   {scenario.replace('_',' ').title()}   /   {t:5.2f} s",
                              font=font(28),fill="#f4f7fb")
                    for i,(label,r,j) in enumerate(zip(labels,replays,indices)):
                        left=12+420*i
                        header=("Ideal","True Synthetic",f"Learned {mode}")[i]
                        draw.text((left+9,57),header,font=font(23),fill="#dcebf4")
                        row=r.log.iloc[j[k]]
                        image.paste(r.render(j[k],"tracking" if scenario=="ground" or case=="3d" else "side",telemetry=False),(left,94))
                        reference=np.mean([row[f"wheel_ref_{w}"] for w in WHEELS])
                        actual=np.mean([row[f"wheel_speed_{w}"] for w in WHEELS])
                        torque=np.mean([row[f"wheel_torque_{w}"] for w in WHEELS])
                        info=[f"u {row.command_linear:+.2f}   yaw {row.command_yaw:+.2f}   vx {row.base_velocity_x:+.2f} m/s",
                              f"Reference {reference:+.2f}  |  Wheel {actual:+.2f} rad/s",
                              f"Pitch {row.pitch_deg:+.1f}°    rate {np.degrees(row.pitch_rate):+.1f}°/s",
                              f"Front {row.front_normal_force:.0f} N   Rear {row.rear_normal_force:.0f} N",
                              f"Mean torque {torque:+.2f} N m    {row.contact_mode.replace('_',' ')}"]
                        for z,line in enumerate(info):
                            draw.text((left+9,538+31*z),line,font=font(17),fill="#e6eff8")
                    encoder.append_data(np.asarray(image))
                    if name in ("dynamic_wheelie_comparison","landing_comparison","quick_comparison") and k%5==0:
                        keep.append(image.resize((640,360)).quantize(128))
                    if k==min(len(clocks)-1,round((3.75 if case=="3d" else 1.05 if scenario=="wheelie" else .25 if scenario=="landing" else 1.)*fps)):
                        image.save(figure/f"{name}_snapshot.png")
            if len(keep)>1:
                keep[0].save(dest/f"{name}.gif",save_all=True,append_images=keep[1:],loop=0,duration=200,disposal=2)
            frame_map=pd.DataFrame({"video_time_s":clocks-start,"simulation_sample_s":clocks})
            for label,r,idx in zip(labels,replays,indices):
                frame_map[f"{label}_index"]=idx
                frame_map[f"{label}_time"]=r.time[idx]
            frame_map.to_csv(dest/f"{name}_frames.csv",index=False)
            with iio.get_reader(path,format="ffmpeg") as reader:
                assert reader.count_frames()==len(clocks)
                assert reader.get_meta_data()["fps"]==fps
            manifest.append(dict(file=path.name,frames=len(clocks),fps=fps,resolution=[1280,720],
                 playback_s=len(clocks)/fps,simulation_interval_s=[start,stop],initial=entered[0],
                 schemes=scheme,panels=labels,checksums=[r.info.get("checkpoint_sha256") for r in replays],
                 csv=[str(r.log_path.resolve()) for r in replays],
                 max_sample_error_s=max(float(abs(clocks-r.time[i]).max()) for r,i in zip(replays,indices))))
        finally:
            for r in replays:
                r.close()
        print(f"{name}: {len(clocks)} decoded frames",flush=True)
    for name in dest.glob("*.gif"):
        with Image.open(name) as g:
            assert g.n_frames>1
    write_json(dest/"manifest.json",manifest)
    return manifest
