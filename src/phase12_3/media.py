"""Research plots and synchronized renders from frozen-policy MuJoCo trials."""
from hashlib import sha256
import json
from shutil import copyfile

import imageio.v2 as iio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw

from ..experiments import write_json
from ..model import ROOT, WHEELS, model_xml
from ..render import Replay, font
from ..phase12_2.media import panel,bars
from .environment import Case, EQ, GROUPS, get_protocol
from .evaluation import paired_cases, policy_path, run_batch
from .robustness import variants

COLORS=("#28678d","#bc5347","#3b9b81","#816da6","#c08a3e")


def protocol_figures(folder):
    """Document the signal path and the sampled time convention."""
    fig, ax = plt.subplots(figsize=(11.5, 4))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.set_title("Where the policy and the actuator use history", loc="left", fontweight="bold")
    nodes = [
        (.10, .69, "IMU + encoders\n+ prior action"), (.34, .69, "Actor input\n7 / 70 / 210"),
        (.59, .69, "Actor · 128 × 128 tanh\nGaussian command"), (.86, .69, "Actuator backend\nIdeal / B / True"),
        (.86, .28, "WheelPD\n4 torques [N m]"), (.59, .28, "MuJoCo\n20 ms / 10 steps"),
        (.34, .28, "Critic · 128 × 128 tanh\nValue estimate"), (.10, .28, "Reward and GAE\nPPO update")
    ]
    for x, y, word in nodes:
        ax.text(x,y,word,ha="center",va="center",fontsize=9,color="#163854",
                bbox=dict(boxstyle="round,pad=.55",facecolor="#eff6fa",edgecolor="#8caebf"))
    for a,b in (((.19,.69),(.26,.69)),((.43,.69),(.48,.69)),((.71,.69),(.76,.69)),
                ((.86,.58),(.86,.40)),((.77,.28),(.68,.28)),((.51,.28),(.45,.28)),
                ((.23,.28),(.20,.28)),((.34,.58),(.34,.40))):
        ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="->",color="#396979",lw=1.6))
    ax.text(.04,.04,"B uses an independent 30-point command/reference buffer. Physics steps run at 2 ms.",
            color="#4d6473",fontsize=9)
    fig.tight_layout()
    fig.savefig(folder/"method_architecture.png",dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.8, 3.5))
    ax.set_title("Causal observation sampling at the 50 Hz policy rate",loc="left",fontweight="bold")
    index = np.arange(-87,1)
    ax.scatter(index,np.zeros(len(index)),color="#b8cbd4",s=14,label="20 ms raw sensing grid")
    ax.scatter(index[::3],np.zeros(30),color=COLORS[0],s=35,label="30 entries with stride 3")
    ax.scatter(index[-28::3],np.ones(10),color=COLORS[2],s=35,label="H10")
    ax.scatter([0],[2],color=COLORS[1],s=50,label="Current")
    ax.set(xlim=(-89,2),ylim=(-.55,2.65),xlabel="Raw sample index relative to current time t",yticks=[])
    ax.set_xticks([-87,-60,-30,-3,0])
    ax.spines[["top","right","left"]].set_visible(False)
    ax.legend(loc="upper left",ncols=2,frameon=False,fontsize=9)
    fig.text(.098,.015,"30 samples span 1.74 s. At each sample, the action field is the preceding executed action.",
             fontsize=9,color="#4d6473")
    fig.tight_layout(rect=(0,.055,1,1))
    fig.savefig(folder/"history_index.png",dpi=170)
    plt.close(fig)


def figure_training(out,root):
    f=out/"figures"
    f.mkdir(parents=True,exist_ok=True)
    runs=sorted((root/"models/phase12_3").glob("*/*/run.json"))
    panels=[]
    summary=[]
    for meta in runs:
        r=json.loads(meta.read_text(encoding="utf-8"))
        v=pd.read_csv(meta.parent/"validation.csv")
        trial=v[v.success>=.9]
        summary.append({"group":r["group"],"seed":r["seed"],"obs_size":r["obs_size"],"steps":r["steps"],
                        "elapsed_wall_s":r["elapsed_wall_s"],"steps_s":r["steps_per_second"],
                        "curriculum_final":r["curriculum_final"],"first_validation_90":trial.steps.iloc[0] if len(trial) else None,
                        "best_validation":v.success.max()})
    if not summary:
        return
    index=pd.DataFrame(summary)
    index.to_csv(out/"training_index.csv",index=False)
    groups=sorted(index.group.unique())
    reaches=index.pivot(index="group",columns="seed",values="first_validation_90").reindex(groups)
    bars(f/"training_to_90.png","Steps to first 90% fixed validation (blank = threshold not reached)",
         reaches.index,{str(seed):reaches[seed]/1000 for seed in reaches},"Environment steps [thousands]")
    for group in sorted(set(r["group"] for r in summary)):
        fits=[p.parent for p in runs if p.parent.parent.name==group]
        k=[]
        for field,name in (("success","Fixed validation success"),("pitch_rmse_deg","Validation pitch RMSE [deg]"),
                           ("next_curriculum","Current curriculum"),("velocity_rms_m_s","Validation body speed RMS [m/s]")):
            data=[(v.steps/1000,v[field],p.name) for p in fits for v in [pd.read_csv(p/"validation.csv")]]
            k.append((name,"Environment steps [thousands]",data))
        for field,source,name in (("reward","episodes.csv","Episode return"),("length","episodes.csv","Episode length [s]"),
                                  ("train/policy_gradient_loss","progress.csv","Policy gradient loss"),
                                  ("train/value_loss","progress.csv","Value loss"),
                                  ("train/entropy_loss","progress.csv","Negative entropy"),
                                  ("train/approx_kl","progress.csv","Approximate KL")):
            data=[]
            for p in fits:
                if not (p/source).exists(): continue
                v=pd.read_csv(p/source)
                if field not in v:continue
                step=v["steps"] if source=="episodes.csv" else v["time/total_timesteps"]
                y=v[field]*.02 if field=="length" else v[field]
                if source=="episodes.csv":
                    y=y.rolling(50,min_periods=1).mean()
                data.append((step/1000,y,p.name))
            if data:k.append((name,"Environment steps [thousands]",data))
        panel(f/f"training_{group}.png",f"{group} pure PPO training and independent validation",k,
              source="Wheelie Robot RL  ·  Phase 12.3  ·  Episode plots use a 50 completed episode trailing mean")
        if group in ("G1","G2","G3","G5","G6","G7","G8"):
            for p in fits:
                v=pd.read_csv(p/"validation.csv")
                panels.append((v.steps/1000,v.success,f"{group}/{p.name}"))
    separate=[]
    for g in ("G1","G2","G3","G5","G7","G8"):
        separate.append((g+" validation success","Steps [thousands]",[(x,y,l) for x,y,l in panels if l.startswith(g+"/")]))
    panel(f/"training_comparison.png","Learning and seed variation at the same budget",separate,
          source="Wheelie Robot RL  ·  Uniform held-out validation cases  ·  10 s horizon")


def figures(out,root):
    figure_training(out,root)
    f=out/"figures"
    protocol_figures(f)
    path=out/"transfer/matrix.csv"
    if path.exists():
        df=pd.read_csv(path).dropna(subset=["testing_actuator"])
        grid=df.pivot(index="group",columns="testing_actuator",values="success_60")
        fig,ax=plt.subplots(figsize=(7.8,4.8))
        image=ax.imshow(grid,aspect="auto",vmin=0,vmax=1,cmap="Blues")
        ax.set_xticks(range(len(grid.columns)),grid.columns,rotation=12)
        ax.set_yticks(range(len(grid.index)),grid.index)
        for i,group in enumerate(grid.index):
            for j,mode in enumerate(grid.columns):
                v=grid.loc[group,mode]
                if np.isfinite(v):
                    row=df[(df.group==group)&(df.testing_actuator==mode)].iloc[0]
                    ax.text(j,i,f"{v:.0%}\n{int(row.success_60_count)}/{int(row.episodes)}",ha="center",va="center",
                            fontsize=9,color="white" if v>.56 else "#1c3850")
        ax.set_title("60 s transfer under fixed paired initial states",loc="left",fontweight="bold")
        ax.set(xlabel="Testing actuator",ylabel="Training group")
        fig.colorbar(image,ax=ax,fraction=.034)
        fig.tight_layout()
        fig.savefig(f/"transfer_heatmap.png",dpi=180,facecolor="white")
        plt.close(fig)
        true=df[df.testing_actuator=="true"]
        bars(f/"transfer_horizons.png","Paired balance rollouts in True Synthetic",true.group,
             {f"{d} s":true[f"success_{d}"] for d in (10,30,60)},"Debounced success fraction")
        seeds=pd.read_csv(out/"transfer/by_seed.csv").query("testing_actuator=='true' and training_seed>=0")
        order=sorted(seeds.group.unique())
        pivot=seeds.pivot(index="group",columns="training_seed",values="success_60").reindex(order)
        bars(f/"seed_dispersion.png","True Synthetic transfer by independent training seed",order,
             {str(n):pivot[n] for n in pivot},"60 s success fraction")
        peers=true[true.group.isin(("G0","G2","G3","G7"))].reset_index(drop=True)
        panel(f/"feedback_performance.png","Classical feedback and PPO in the same True plant",[
            (name,"Training group",[(peers.group,peers[key],"Paired nominal episodes")])
            for key,name in (("pitch_rmse_mean","Pitch RMSE [deg]"),("late_vx_rms_mean","Last 5 s speed RMS [m/s]"),
                             ("torque_saturated_mean","Torque saturation fraction"))],
            source="Phase 12.3 · G0 20 starts · PPO 3 seeds × 20 starts · full available rollouts")
    rob=out/"robustness/summary.csv"
    if rob.exists():
        df=pd.read_csv(rob)
        for fields,name,title in [
            (("delay","deadzone","valve_tau","rise_tau","fall_tau","reverse_tau"),"actuator_robustness","Absolute lag, deadzone and response sensitivity"),
            (("mass","friction","ballast_x_nominal","ballast_z_nominal","force"),"mechanical_robustness","Mechanical and external-force sensitivity"),
            (("ballast_x_nominal","ballast_x_free","ballast_x_oracle"),"goal_diagnostics","Center of mass and goal convention")]:
            p=[]
            for x in fields:
                traces=[(z.value,z.success_10,y) for y,z in df[df.parameter==x].groupby("group")]
                if traces:
                    xaxis={"delay":"Absolute input delay [s]","deadzone":"Deadzone [–]","force":"Force amplitude [N]",
                           "mass":"Mass multiplier [–]","friction":"Sliding friction [–]"}.get(x,
                           x+" [m]" if x.startswith("ballast") else x+" factor [–]")
                    p.append(("10 s success fraction",xaxis,traces))
            if p:panel(f/f"{name}.png",title,p,source="Independent True Synthetic tests · Paired starts · 10 s · 8 trials per setting")
        metrics=["G0","G2","G5","G7","G8"]
        extras=pd.read_csv(out/"robustness/episodes.csv")
        retained=extras.groupby(["group","within_true_dr_range"]).success_10.mean().unstack().reindex(metrics)
        bars(f/"domain_in_out.png","Success under the documented True DR ranges",retained.index,
             {"Within documented range":retained.get(True),"Outside documented range":retained.get(False)},
             "10 s success fraction")
        final=pd.read_csv(out/"robustness/recovery.csv")
        force=final[final.parameter=="force"]
        panel(f/"force_recovery.png","Repeated force pulses and recovery",[
              ("Recovered / specified trials","Horizontal pulse amplitude [N]",[(v.value,v.recovered/v.episodes,g)
                for g,v in force.groupby("group")]),
              ("Mean recovery time [s]","Horizontal pulse amplitude [N]",[(v.value,v.mean_recovery_time_success_s,g)
                for g,v in force.groupby("group")])],
              source="True Synthetic · First pulse at 5 s · 8 starts · ±2° and ±0.20 m/s continuously for 1 s")
    spatial=out/"spatial/summary.csv"
    if spatial.exists():
        df=pd.read_csv(spatial)
        sel=df.pivot(index="group",columns="scenario",values="success_60")
        bars(f/"spatial_summary.png","Spatial balance with unchanged free-joint physics",sel.index,
             {k:sel[k] for k in sel},"60 s debounced success fraction")
        if path.exists():
            comp=df[df.scenario=="spatial_perturbations"].set_index("group").join(
                true.set_index("group").success_60.rename("planar"),how="inner")
            bars(f/"planar_spatial.png","Planar nominal and free-joint 3D perturbed tests",comp.index,
                 {"Planar nominal":comp.planar,"3D perturbed":comp.success_60},"60 s success fraction")
    z=out/"robustness/zero_bias.csv"
    if z.exists():
        x={m:pd.read_csv(z.parent/f"zero_{m}.csv") for m in ("ideal","true","learned_reference")}
        panel(f/"zero_bias.png","Zero-command bias drives a physical response",[
             (u,"Simulation time [s]",[(v.time,v[k],m) for m,v in x.items()]) for k,u in
             (("ref_fl","FL reference [rad/s]"),("vx","Body longitudinal velocity [m/s]"),
              ("pitch_deg","Pitch [deg]"),("f_rr","RR normal force [N]"))],
              source="Phase 12.3 · Nominal plant · Fixed zero command · One paired equilibrium start")
    a=out/"transfer/paired_initial_conditions.json"
    if a.exists():
        cases=json.loads(a.read_text(encoding="utf-8"))["nominal"]
        q=pd.DataFrame(cases)
        fig, axes=plt.subplots(1,2,figsize=(10.2,3.4))
        for ax,(field,ylabel) in zip(axes,(("pitch_rate","Initial pitch rate [rad/s]"),("speed","Initial body speed [m/s]"))):
            ax.scatter(q.pitch_error_deg,q[field],s=30,color=COLORS[0],alpha=.85)
            ax.set(xlabel="Initial pitch offset [deg]",ylabel=ylabel)
            ax.grid(alpha=.22)
        fig.suptitle("Frozen nominal test initial states",x=.09,ha="left",fontweight="bold")
        fig.text(.09,.014,"20 independent states · paired across all seeds and actuators · 60 s physical rollout",fontsize=9)
        fig.tight_layout(rect=(0,.06,1,.95))
        fig.savefig(f/"paired_initial_states.png",dpi=175)
        plt.close(fig)
    bound=out/"spatial/recovery_envelope.csv"
    if bound.exists():
        df=pd.read_csv(bound)
        grouped=df.groupby(["group","pitch_deg","pitch_rate"]).success_10.mean().reset_index()
        for group in sorted(grouped.group.unique()):
            cells=grouped[grouped.group==group].pivot(index="pitch_rate",columns="pitch_deg",values="success_10")
            fig,ax=plt.subplots(figsize=(6.5,4.2))
            im=ax.imshow(cells,origin="lower",aspect="auto",vmin=0,vmax=1,cmap="RdYlGn")
            ax.set_xticks(range(len(cells.columns)),cells.columns)
            ax.set_yticks(range(len(cells.index)),cells.index)
            ax.set(xlabel="Initial pitch offset [deg]",ylabel="Initial pitch rate [rad/s]",
                   title=f"{group} · 10 s recovery under three initial speeds")
            fig.colorbar(im,ax=ax,label="Success fraction")
            fig.tight_layout()
            fig.savefig(f/f"envelope_{group}.png",dpi=170)
            plt.close(fig)


def build_replay(out,name,group,testing,case,checkpoint,*,duration,physics="planar",feedback=False,settings=None):
    _,_,bundle=run_batch(checkpoint,group,testing,[case],duration=duration,physics=physics,
                         feedback=feedback,create_replay=True,settings=settings)
    rows,poses,vels,env=bundle[0]
    log=pd.DataFrame(rows)
    original=env.robot
    out.mkdir(parents=True,exist_ok=True)
    log.to_csv(out/f"{name}.csv",index=False)
    np.savez_compressed(out/f"{name}.npz",time=log.time,qpos=poses,qvel=vels)
    data={"robot_parameters":original.p,"drive":original.drive,"model":original.variant,"fixture":original.fixture,
          "controller":"Feedback" if feedback else "Pure PPO","robot":original.p["version"],"initial":case.__dict__,
          "model_sha256":sha256(model_xml(original.p,original.drive,original.variant,original.fixture).encode()).hexdigest(),
          "checkpoint":str(checkpoint) if checkpoint else None,"checkpoint_sha256":sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else None,
          "testing_actuator":testing,"training_group":group,"simulation_seconds":float(log.time.iloc[-1]),
          "stop_reason":str(log.status.iloc[-1])}
    write_json(out/f"{name}.json",data)
    return name


def spark(draw,x,y,w,h,t,series,c,minmax):
    if len(series)<2:return
    first,last=minmax
    xs=x+np.linspace(0,w,len(series))
    ys=y+h-(np.clip(series,first,last)-first)/(last-first)*h
    draw.line(list(zip(xs.tolist(),ys.tolist())),fill=c,width=1)


def aligned_frame_indices(clocks, log_times):
    indices=np.rint(clocks/.02).astype(int)
    present=clocks<=log_times[-1]+1e-7
    indices[~present]=-1
    indices[present]=np.clip(indices[present],0,len(log_times)-1)
    assert max(abs(clocks[present]-log_times[indices[present]]),default=0)<.010001
    return indices


def video(out,dest,file,title,keys,labels,*,gif=False,fps=25):
    dest.mkdir(parents=True,exist_ok=True)
    layout=out/"figures"
    layout.mkdir(parents=True,exist_ok=True)
    n=len(keys)
    slot=1280//n
    width=slot-14 if n>1 else 975
    render_w=width if n>1 else 950
    replays=[Replay(out/"replays",key,width=render_w,height=395 if n>1 else 525) for key in keys]
    duration=max(r.time[-1] for r in replays)
    frames=max(1,int(np.ceil(duration*fps-1e-7)))
    clocks=np.arange(frames)/fps
    indices=[aligned_frame_indices(clocks,r.time) for r in replays]
    mp=dest/f"{file}.mp4"
    preview=[]
    try:
        with iio.get_writer(mp,fps=fps,codec="libx264",quality=7,macro_block_size=1,
                            pixelformat="yuv420p",ffmpeg_params=["-preset","ultrafast"]) as encoder:
            for k,t in enumerate(clocks):
                image=Image.new("RGB",(1280,720),"#132b42")
                draw=ImageDraw.Draw(image)
                draw.text((18,12),f"{title}  |  {t:5.2f} s",font=font(28),fill="white")
                for i,(r,idx,name) in enumerate(zip(replays,indices,labels)):
                    x=i*slot+7
                    j=idx[k]
                    draw.text((x+8,50),name,font=font(18),fill="#d9ecff")
                    if j<0:
                        draw.rectangle((x,79,x+render_w,473),fill="#1c384f")
                        draw.text((x+16,250),f"Ended at {r.time[-1]:.2f} s",font=font(22),fill="white")
                        draw.text((x+16,282),r.info["stop_reason"].replace("_"," "),font=font(17),fill="#d4e1ec")
                        continue
                    image.paste(r.render(int(j),"oblique" if r.info["model"]=="3d" else "side",telemetry=False),(x,79))
                    row=r.log.iloc[j]
                    ref=np.mean([row[f"wheel_ref_{wheel}"] for wheel in WHEELS])
                    speed=np.mean([row[f"wheel_speed_{wheel}"] for wheel in WHEELS])
                    torque=np.mean([row[f"wheel_torque_{wheel}"] for wheel in WHEELS])
                    lines=[f"Pitch {row.pitch_deg:6.2f}°   rate {np.degrees(row.pitch_rate):+5.1f}°/s",
                           f"Roll {row.roll_deg:+5.2f}°   vx {row.base_velocity_x:+5.2f} m/s",
                           f"Action {row.command_linear:+5.2f}   Force {row.external_x_N:+4.0f}/{row.external_y_N:+4.0f} N",
                           f"Ref {ref:+4.1f}  wheel {speed:+4.1f} rad/s   tau {torque:+4.2f} N m",
                           f"Axle loads {row.front_normal_force:5.0f}/{row.rear_normal_force:4.0f} N",
                           row.contact_mode.replace("_"," ") if row.status=="rolling" else row.status.replace("_"," ")]
                    font_size=14 if n>=3 or n==1 else 17
                    unitx=x+8 if n>1 else 975
                    unity=485 if n>1 else 116
                    for h,line in enumerate(lines):
                        draw.text((unitx,unity+h*(20 if n>1 else 30)),line,font=font(font_size),fill="#edf5fb")
                    px=x+8 if n>1 else 25
                    py=610 if n>1 else 626
                    available=slot-28 if n>1 else 1230
                    tail=r.log.iloc[max(0,j-125):j+1]
                    width_signal=available//4-7
                    for v,(field,key,span) in enumerate((("pitch_deg","Pitch",(10,56)),("command_linear","Action",(-1,1)),
                                 ("base_velocity_x","vx",(-1.,1.)),("front_normal_force","Axles",(0,295)))):
                        xx=px+v*(width_signal+7)
                        draw.text((xx,py),key,font=font(14),fill="#d4e1ec")
                        draw.rectangle((xx,py+21,xx+width_signal,py+66),fill="#223e53")
                        spark(draw,xx,py+21,width_signal,45,tail.time,tail[field],"#6bd4e4",span)
                        if v==3:
                            spark(draw,xx,py+21,width_signal,45,tail.time,tail.rear_normal_force,"#fac784",span)
                encoder.append_data(np.asarray(image))
                if k==min(len(clocks)-1,40):
                    image.save(layout/f"{file}_snapshot.png")
                if gif and k%5==0 and k<250:
                    preview.append(image.resize((640,360)).quantize(128))
        if len(preview)>1:
            preview[0].save(dest/f"{file}.gif",save_all=True,append_images=preview[1:],loop=0,duration=200,disposal=2)
            with Image.open(dest/f"{file}.gif") as g:
                assert g.n_frames>1
        with iio.get_reader(mp,format="ffmpeg") as r:
            assert r.count_frames()==frames and r.get_meta_data()["fps"]==fps
        csvs=[str(r.log_path) for r in replays]
        m={"file":mp.name,"fps":fps,"frames":frames,"dimensions":[1280,720],"playback_s":frames/fps,
           "simulation_s":[r.info["simulation_seconds"] for r in replays],"csv":csvs,"panels":labels,
           "checkpoints":[r.info["checkpoint_sha256"] for r in replays],
           "initial":[r.info["initial"] for r in replays],"stop_reasons":[r.info["stop_reason"] for r in replays]}
        frame_data={"playback_s":clocks}
        for k,(r,idx) in enumerate(zip(replays,indices)):
            frame_data[f"log_index_{k}"]=idx
            frame_data[f"log_time_{k}"]=np.where(idx>=0,r.time[np.maximum(idx,0)],np.nan)
        pd.DataFrame(frame_data).to_csv(dest/f"{file}_frames.csv",index=False)
        print(f"{file}: {frames} verified frames",flush=True)
        return m
    finally:
        for r in replays:r.close()


def trajectory_plots(out,key,group_title):
    f=pd.read_csv(out/"replays"/f"{key}.csv")
    panels=[]
    source=f"MuJoCo · Phase 12.3 · {group_title} · same trace across all panels"
    for field,unit in (("pitch_rate","Pitch rate [rad/s]"),
                       ("base_velocity_x","Body vx [m/s]"),("roll_deg","Roll [deg]"),("yaw_deg","Yaw [deg]"),
                       ("command_linear","Action [–]"),("rear_gap","Rear gap [m]"),
                       ("external_x_N","Applied horizontal force [N]")):
        panels.append((unit,"Simulation time [s]",[(f.time,f[field],field)]))
    panels.insert(0,("Pitch [deg]","Simulation time [s]",[(f.time,f.pitch_deg,"Measured"),
                   (f.time,np.full(len(f),np.degrees(EQ)),"Nominal equilibrium")]))
    panels.append(("Axle normal force [N]","Simulation time [s]",[(f.time,f.front_normal_force,"Front"),
                   (f.time,f.rear_normal_force,"Rear")]))
    for channel,unit in (("wheel_speed","Measured speed [rad/s]"),("wheel_ref","Reference [rad/s]"),
                     ("wheel_torque","Torque [N m]"),("contact_force","Normal force [N]")):
        panels.append((unit,"Simulation time [s]",[(f.time,f[f"{channel}_{n}"],n.upper()) for n in WHEELS]))
    panel(out/"figures"/f"{key}_trajectory.png",group_title,panels,source=source)
    tail=f[f.time>=max(f.time.iloc[-1]-5,0)]
    panel(out/"figures"/f"{key}_last5.png","Final five seconds of the recorded trajectory",[
          (unit,"Simulation time [s]",[(tail.time,tail[field],field)]) for field,unit in
          (("pitch_deg","Pitch [deg]"),("base_velocity_x","Body vx [m/s]"),
           ("command_linear","Action [–]"),("front_normal_force","Front axle load [N]"))],source)


def render_study(out,root,only=None):
    dest=root/"media/videos/phase12_3"
    all_cases,spatial=paired_cases(out/"transfer")
    aggregate_file = out/"transfer/episodes.csv"
    test = (pd.read_csv(aggregate_file) if aggregate_file.exists()
            else pd.concat([pd.read_csv(path) for path in sorted((out/"transfer").glob("G2_*.csv"))]))
    manifest=[]
    if only and (dest/"manifest.json").exists():
        manifest=json.loads((dest/"manifest.json").read_text(encoding="utf-8"))
    def find(group,seed,name="best"):
        file=policy_path(root,group,seed,name)
        return file if file.is_file() else None
    def generate(name,title,cases,clips,duration=10.,gif=False,physics="planar",settings=None):
        if only and name not in only:
            return []
        keys,labels=[],[]
        for i,(label,group,target,path,baseline) in enumerate(clips):
            if path is None and not baseline:
                continue
            key=f"{name}_{i}"
            keys.append(build_replay(out/"replays",key,group,target,cases, path,duration=duration,
                                     physics=physics,feedback=baseline,settings=settings))
            labels.append(label)
        if keys:
            manifest[:] = [entry for entry in manifest if entry["file"] != f"{name}.mp4"]
            manifest.append(video(out,dest,name,title,keys,labels,gif=gif))
        return keys
    best_seed={g:42 for g in GROUPS}
    for g in GROUPS:
        vals=[]
        for seed in get_protocol()["seeds"]:
            p=policy_path(root,g,seed).parent/"best_validation.json"
            if p.exists():
                m=json.loads(p.read_text(encoding="utf-8"))
                vals.append((m["success"],m["seconds"],-m["pitch_rmse_deg"]-8*m["velocity_rms_m_s"],seed))
        if vals:best_seed[g]=max(vals)[-1]
    d=lambda g,m,l=None,s=None:(l or f"{g} -> {m}",g,m,find(g,best_seed[g] if s is None else s),False)
    base=("Phase 12.2 Feedback","G0","true",None,True)
    generate("ppo_learning_progress","Pure PPO learning progression",all_cases[2],
             [(label,"G1","ideal",find("G1",42,key),False) for key,label in
              (("initial","Random init"),("early","Early"),("middle","Middle"),("best","Validation checkpoint"))])
    group = "G2"
    seed = best_seed[group]
    x=test[(test.group==group)&(test.training_seed==seed)&(test.testing_actuator=="true")]
    if len(x):
        available=x[x.success_60]
        if len(available):
            row=available.sort_values("pitch_rmse").iloc[len(available)//2]
            title,name="Learned B trained PPO in True Synthetic","learned_to_true_60s_balance"
        else:
            row=x.sort_values("seconds").iloc[-1]
            title,name="Learned B to True  |  60 s target missed","learned_to_true_60s_target_failed"
        case=all_cases[int(row.case_id)]
        chosen=generate(name,title,case,[d(group,"true",f"{group} / Learned B -> True",seed)],duration=60.,gif=True)
        if chosen:
            trajectory_plots(out,chosen[0],title)
            copyfile(dest/f"{name}.gif",dest/"balance_preview.gif")
    equal=Case(.7,.07,-.025,forces=((2.5,.14,16.,0.),(7.5,.14,-14.,0.)))
    generate("feedback_vs_ppo","Same True Synthetic plant and perturbations",equal,
             [base,d("G2","true"),d("G7","true")])
    failed=generate("actuator_transfer_comparison","Training actuator ablation in True Synthetic",all_cases[4],
             [d("G1","true","G1 / Ideal-trained"),d("G2","true","G2 / Learned B-trained"),d("G3","true","G3 / True-trained")])
    if failed:
        trajectory_plots(out,failed[0],"G1 Ideal-trained PPO transferred into True Synthetic")
    high_delay=next(spec[2] for spec in variants() if spec[:2]==("delay",.10))
    generate("history_ablation","Current vs history at 100 ms lag",all_cases[5],
             [d("G2","true","Current / G2"),d("H10","true","10 points / H10"),d("G5","true","30 points / G5")],
             settings=high_delay)
    ood=next(spec[2] for spec in variants() if spec[0]=="joint_mass_slow")
    generate("domain_randomization_comparison","Weight and response outside nominal training",equal,
             [d("G5","true","Nominal / G5"),d("G7","true","DR / G7"),d("G8","true","True DR / G8")],settings=ood)
    recovery_case=Case(.7,.07,-.025,forces=((2.5,.12,5.,0.),(6.,.10,-5.,0.)))
    generate("disturbance_recovery","Bounded horizontal-force disturbance",recovery_case,
             [d("G2","true","G2 / Learned B"),d("G7","true","G7 / DR Learned B")],gif=True)
    sc=spatial[5]
    spatial_policy = (d("S3","true","Direct 3D PPO") if find("S3",best_seed["S3"])
                      else d("G7","true","Planar G7 -> 3D"))
    spatial_keys=generate("spatial_balance","Free-joint 3D   |   longitudinal PPO",sc,
              [base,d("G2","true","Planar G2 -> 3D"),spatial_policy],physics="3d")
    if spatial_keys:
        trace=[pd.read_csv(out/"replays"/f"{key}.csv") for key in spatial_keys[:2]]
        fields=[("Pitch [deg]",[f.pitch_deg for f in trace]),("Roll [deg]",[f.roll_deg for f in trace]),
                ("Yaw rate [rad/s]",[f.yaw_rate for f in trace]),
                ("FL − FR normal force [N]",[f.contact_force_fl-f.contact_force_fr for f in trace])]
        labels=["G0 Feedback","G2 Planar policy"]
        panel(out/"figures/spatial_trace.png","Free-joint 3D after a lateral pulse",[
              (name,"Simulation time [s]",[(f.time,v,label) for f,v,label in zip(trace,curves,labels)])
              for name,curves in fields],source="True Synthetic · same initial state and forces · independently generated replay")
    write_json(dest/"manifest.json",manifest)
    write_json(out/"replay_selection.json",{"best_seed_by_independent_validation":best_seed,
                 "displayed_60s_case":"median pitch error among successful cases for validation-chosen seed, or longest failed rollout",
                 "models_fixed_throughout":True,"source":"independent paired physical evaluation, no post-evaluation tuning"})


def quick_media(out,group,seed):
    p=out/"pilot"/group/str(seed)/"best.zip"
    settings=json.loads(p.with_name("configuration.json").read_text(encoding="utf-8"))
    key=build_replay(out/"replays","quick_policy",group,settings["actuator"],Case(1.),p,duration=2.5,
                     physics=settings["physics"],settings={"history":settings["history"]})
    m=video(out,out/"videos","quick_ppo","Smoke PPO checkpoint in MuJoCo",[key],[f"Quick / {group}"],gif=True)
    write_json(out/"videos/manifest.json",[m])
