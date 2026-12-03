"""Plots and source-synchronized replays from the Phase 12.4 experiment files."""
import json
from hashlib import sha256

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from ..experiments import write_json
from ..model import ROOT, WHEELS, model_xml
from ..phase12_2.dataset import altered_mechanics
from ..phase12_2.media import bars, panel
from ..phase12_2.simulation import nominal
from ..phase12_3.media import video
from ..render import Replay, font
from .evaluation import play
from .plant import Start, balance, digest, frozen_actor, make_plant


def style(out,title,ax,x,y):
    ax.set(xlabel=x,ylabel=y)
    ax.set_title(title,loc="left",color="#173550",fontweight="bold")
    ax.grid(alpha=.22)
    ax.figure.tight_layout()
    ax.figure.savefig(out,dpi=175,facecolor="white")
    plt.close(ax.figure)


def figures(out,root):
    folder=out/"figures"
    folder.mkdir(parents=True,exist_ok=True)
    a=pd.read_csv(out/"handover/scan.csv")
    z=pd.read_csv(out/"handover/heldout.csv")
    old=pd.read_csv(ROOT/"results/phase12_3/spatial/recovery_envelope.csv")
    k=np.degrees(.5222124827022369)
    shots=a[a.seed==42].copy()
    for name,x,y,lx,ly in (("pitch_rate","pitch_deg","pitch_rate","Pitch [deg]","Pitch rate [rad/s]"),
                            ("pitch_speed","pitch_deg","body_speed","Pitch [deg]","Body speed [m/s]"),
                            ("rate_speed","pitch_rate","body_speed","Pitch rate [rad/s]","Body speed [m/s]")):
        o=old[old.group=="G2"].rename(columns={"speed":"body_speed"}).copy()
        o.pitch_deg+=k
        fig,ax=plt.subplots(figsize=(7.6,4.6))
        ax.scatter(o[x],o[y],s=18,facecolors="none",edgecolors="#8196a2",alpha=.60,label="Phase 12.3 artificial starts")
        for ok,c in ((True,"#238470"),(False,"#c15047")):
            part=shots[shots.success_10==ok]
            ax.scatter(part[x],part[y],s=28,color=c,alpha=.8,label="10 s captured" if ok else "10 s failed")
        ax.legend(frameon=False,loc="best")
        style(folder/f"capture_{name}.png","Actual endpoint scan · True / Planar · Frozen G2 seed 42",ax,lx,ly)
        counts,xs,ys=np.histogram2d(shots[x],shots[y],bins=(9,8))
        good,_,_=np.histogram2d(shots.loc[shots.success_10,x],shots.loc[shots.success_10,y],bins=(xs,ys))
        fractions=np.divide(good,counts,out=np.full_like(counts,np.nan),where=counts>0)
        fig,ax=plt.subplots(figsize=(7.5,4.5))
        plot=ax.pcolormesh(xs,ys,fractions.T,vmin=0,vmax=1,cmap="RdYlGn")
        for i,j in zip(*np.where(counts>0)):
            ax.text((xs[i]+xs[i+1])/2,(ys[j]+ys[j+1])/2,f"{int(good[i,j])}/{int(counts[i,j])}",
                    ha="center",va="center",fontsize=8)
        fig.colorbar(plot,ax=ax,label="10 s success fraction")
        style(folder/f"capture_heatmap_{name}.png","Actual endpoint scan · G2 seed 42 · blank bins untested",ax,lx,ly)
    rates=z.groupby(["split","kind"]).success_10.mean().unstack()
    bars(folder/"history_continuity.png","True / Planar · B1 continuous, diagnostic reset and feedback",
         rates.index,{str(c):rates[c] for c in rates},"Captured for 10 s / all planned trials")
    if (out/"handover/development_region_summary.csv").exists():
        reg=pd.read_csv(out/"handover/development_region_summary.csv")
        bars(folder/"capture_rule_comparison.png","Candidate rules on the same independent development trajectories",
             reg.rule_id,{"Candidates":reg.candidates,"10 s capture":reg.success_10},"Independent trajectories")
    graph,outax=plt.subplots(figsize=(12,3.15))
    outax.axis("off")
    labels=["4-wheel reset","Swing-up PPO","Candidate\n2-sample dwell","Frozen G2","10 / 30 / 60 s"]
    x=np.linspace(.09,.91,len(labels))
    for i,(pos,label) in enumerate(zip(x,labels)):
        outax.text(pos,.62,label,ha="center",va="center",transform=outax.transAxes,fontsize=10,
                   bbox={"boxstyle":"round,pad=.65","facecolor":"#e9f3fa","edgecolor":"#88a5bd"})
        if i:
            outax.annotate("",xy=(pos-.075,.62),xytext=(x[i-1]+.075,.62),xycoords="axes fraction",
                           arrowprops={"arrowstyle":"->","color":"#386282","lw":1.5})
    outax.text(.5,.20,"MuJoCo integration, actuator recurrence and WheelPD stay in the same plant",
               transform=outax.transAxes,ha="center",fontsize=10,color="#386282")
    outax.text(.5,.07,"Any physical failure ends the trial. Balance disturbances use the absolute physical clock.",
               transform=outax.transAxes,ha="center",fontsize=9,color="#386282")
    graph.savefig(folder/"two_skill_fsm.png",dpi=175,facecolor="white",bbox_inches="tight")
    plt.close(graph)
    training_plots(out,root)
    if (out/"full_task/summary.csv").exists():
        t=pd.read_csv(out/"full_task/summary.csv")
        bars(folder/"task_horizons.png","Natural four-wheel starts · True Synthetic · independent seeds",
             t.group,{name:t["rate_"+m] for name,m in (
                 ("Front support","two_wheel"),("Region","eligible"),("10 s","capture_10"),
                 ("30 s","balance_30"),("60 s","balance_60"))},"Success fraction")
        seed=pd.read_csv(out/"full_task/by_seed.csv").query("training_seed >= 0")
        s=seed.pivot(index="group",columns="training_seed",values="rate_balance_60")
        bars(folder/"full_seeds.png","Complete 60 s control by independent training seed",
             s.index,{str(c):s[c] for c in s},"60 s success fraction")
    if (out/"transfer/summary.csv").exists():
        t=pd.read_csv(out/"transfer/summary.csv",dtype={"testing_actuator":str}).query("variant=='nominal'")
        t["testing_actuator"]=t.testing_actuator.str.lower()
        a=t.pivot(index="group",columns="testing_actuator",values="rate_capture_10")
        fig,ax=plt.subplots(figsize=(8,4.8))
        m=ax.imshow(a,vmin=0,vmax=1,cmap="Blues",aspect="auto")
        ax.set_xticks(range(len(a.columns)),a.columns)
        ax.set_yticks(range(len(a.index)),a.index)
        for i,group in enumerate(a.index):
            for j,mode in enumerate(a.columns):
                q=t[(t.group==group)&(t.testing_actuator==mode)]
                if len(q):
                    row=q.iloc[0]
                    ax.text(j,i,f"{row.capture_10}/{row.episodes}",ha="center",va="center",
                            color="white" if row.rate_capture_10>.6 else "#264051",fontsize=9)
        fig.colorbar(m,ax=ax,label="Complete 10 s")
        style(folder/"transfer.png","Closed-loop transfer with frozen G2 · natural four-wheel starts",ax,
              "Testing actuator","Training group")
    if (out/"robustness/summary.csv").exists():
        data=pd.read_csv(out/"robustness/summary.csv")
        for factor in ("delay","deadzone","mass","friction","com","force","joint"):
            z=data[data.variant.str.startswith(factor+"_")]
            if not len(z):
                continue
            a=z.pivot(index="variant",columns="group",values="rate_capture_10")
            bars(folder/f"robustness_{factor}.png",f"True Synthetic · {factor} · six paired starts per setting",
                 a.index,{str(c):a[c] for c in a},"10 s full-task success")
    if (out/"spatial/summary.csv").exists():
        data=pd.read_csv(out/"spatial/summary.csv")
        a=data.pivot(index="group",columns="variant",values="rate_capture_10")
        bars(folder/"spatial_transfer.png","Natural four-wheel starts · unchanged free-joint 3D",
             a.index,{str(c):a[c] for c in a},"10 s full-task success")
    replay=out/"replays/full_task_60s_balance_0.csv"
    if replay.exists():
        f=pd.read_csv(replay)
        z=f[f.time<=2.2]
        replay_meta=json.loads(replay.with_suffix(".json").read_text(encoding="utf-8"))
        selection=out/"video_selection.json"
        displayed=json.loads(selection.read_text(encoding="utf-8")).get("representative_full_case") if selection.exists() else None
        early=displayed and displayed.get("study")=="supplemental early window"
        capture="early G2 capture" if early else "G2 capture"
        title=f"Measured lift and {capture} · {replay_meta['controller']} / seed {replay_meta['balance_seed']}"
        source=("True / Planar · case selected from the independent early-window trials · 50 Hz logs" if early
                else "True / Planar · held-out evaluation case · 50 Hz logs")
        panel(folder/"swingup_dynamics_summary.png",title,[
            ("Pitch [deg]","Elapsed simulation time [s]",[(z.time,z.pitch_deg,"Pitch")]),
            ("Action [–]","Elapsed simulation time [s]",[(z.time,z.command_linear,"Executed command")]),
            ("Axle load [N]","Elapsed simulation time [s]",[(z.time,z.front_normal_force,"Front"),
                                                            (z.time,z.rear_normal_force,"Rear")]),
            ("Energy [J]","Elapsed simulation time [s]",[(z.time,z.motor_work,"Net motor work"),
                          (z.time,z.potential_energy-z.potential_energy.iloc[0],"Potential energy change")])],
            source=source)


def training_plots(out,root):
    folder=out/"figures"
    rows=[]
    training={}
    for f in sorted((root/"models/phase12_4").glob("*/*/run.json")):
        meta=json.loads(f.read_text(encoding="utf-8"))
        g,s=meta["group"],meta["seed"]
        v=pd.read_csv(f.parent/"validation.csv")
        rows.append({"group":g,"seed":s,"obs_size":meta["obs_size"],"steps":meta["executed_steps"],
                     "steps_s":meta["steps_per_second"],"final_stage":meta["final_stage"],"best_ground_support":v.two_wheel.max(),
                     "best_ground_region":v.eligible.max(),"best_ground_capture":v.capture_10.max(),
                     "extra_g2_train_steps":meta["extra_g2_train_control_steps"],
                     "first_90_ground_region_steps":v[v.eligible>=.90].steps.min()})
        training.setdefault(g,[]).append((str(s),f.parent,v))
    if not rows:
        return
    pd.DataFrame(rows).to_csv(out/"training_index.csv",index=False)
    for g,series in training.items():
        specs=[]
        for met,name in (("two_wheel","Ground two-wheel support"),("eligible","Ground entry to capture region"),
                         ("capture_10","Ground 10 s capture"),("next_stage","Curriculum stage")):
            specs.append((name,"PPO steps [thousands]",[(v.steps/1000,v[met],s) for s,_,v in series]))
        for col,name,stem in (("episode_reward","Training reward","episodes"),("episode_ticks","Training length [s]","episodes"),
                              ("train/policy_gradient_loss","Policy gradient loss","progress"),
                              ("train/value_loss","Value loss","progress"),("train/entropy_loss","Negative entropy","progress")):
            curves=[]
            for seed,f,_ in series:
                v=pd.read_csv(f/f"{stem}.csv")
                if col in v:
                    x=v["steps"] if stem=="episodes" else v["time/total_timesteps"]
                    y=v[col]
                    if stem=="episodes":
                        y=y.rolling(80,min_periods=1).mean()
                    if col=="episode_ticks":
                        y*=.02
                    curves.append((x/1000,y,seed))
            if curves:
                specs.append((name,"PPO steps [thousands]",curves))
        panel(folder/f"training_{g}.png",f"{g} · natural-ground model selection and curriculum performance",specs,
              source="Phase 12.4 · eight fixed development starts per checkpoint · independent from official tests")
        if g=="S2":
            panel(folder/"training_S2_summary.png","Learned B · S2 · three independent PPO runs",specs[:4],
                  source="Eight fixed natural four-wheel development starts across checkpoints · independent held-out tests")


def replay_job(out,key,group,target,case,model=None,*,layout="planar",seconds=10.,seed=42,history=None,settings=None):
    info,_,episodes=play(group,target,[case],model=model,layout=layout,history=history,balance_seed=seed,
                         duration=seconds,settings=settings,create_replay=True)
    ep=episodes[0]
    r=ep.env.robot
    return record_replay(out,key,ep.replay,ep.qpos,ep.qvel,r,case,info[0],model,group,target,seed)


def record_replay(out,key,rows,qpos,qvel,r,case,metrics,model,group,target,seed):
    dest=out/"replays"
    dest.mkdir(parents=True,exist_ok=True)
    f=pd.DataFrame(rows)
    if metrics.get("switch_s") is not None:
        j=(f.time-metrics["switch_s"]).abs().idxmin()
        f.loc[j,"status"]="HANDOVER"
    f.loc[f.status=="rolling","status"]=f.loc[f.status=="rolling","skill"]
    f.to_csv(dest/f"{key}.csv",index=False)
    np.savez_compressed(dest/f"{key}.npz",time=f.time,qpos=qpos,qvel=qvel)
    write_json(dest/f"{key}.json",{"robot_parameters":r.p,"drive":r.drive,"model":r.variant,
                "controller":group,"robot":r.p["version"],"fixture":r.fixture,"initial":case.__dict__,
                "model_sha256":sha256(model_xml(r.p,r.drive,r.variant,r.fixture).encode()).hexdigest(),
                "checkpoint":str(model) if model else None,"checkpoint_sha256":digest(model) if model else None,
                "testing_actuator":target,"balance_seed":seed,"simulation_seconds":float(f.time.iloc[-1]),
                "switch_s":metrics.get("switch_s"),"stop_reason":metrics["failure_reason"],
                "success_10":metrics.get("capture_10",False),"success_60":metrics.get("balance_60",False)})
    return key


def transition_clip(out,key,trace,index,kind,seed,seconds=10.):
    case=trace["case"]
    snapshots=trace["snapshots"][:index+1]
    state=snapshots[-1]
    b=make_plant(state["backend"],state["model"],case["start"],seed=4582,
                 mechanics=state["mechanical"],actuator=state["actuator_config"])
    b.robot.set_state(state["robot"])
    rows=[dict(x,status="rolling",skill="swing",external_x_N=0.,external_y_N=0.) for x in trace["rows"][:index+1]]
    xs=[s["qpos"] for s in snapshots]
    vs=[s["qvel"] for s in snapshots]
    if kind=="history_reset":
        b.robot.actuator.reset(b.robot.speeds)
    def record(r):
        rows.append(dict(r.sample(),status="rolling",skill="stabilize",external_x_N=0.,external_y_N=0.))
        xs.append(r.data.qpos.copy())
        vs.append(r.data.qvel.copy())
    res=balance(b,seconds,frozen_actor(seed),record=record)
    rows[-1]["status"]=res["reason"]
    data={"switch_s":float(state["time"]),"failure_reason":res["reason"],"capture_10":res["reason"]=="time_limit"}
    return record_replay(out,key,rows,xs,vs,b.robot,case["start"],data,None,kind,state["backend"],seed)


def trajectory(out,key,title):
    p=pd.read_csv(out/"replays"/f"{key}.csv")
    head=p[p.time<=min(6.,p.time.iloc[-1])]
    spec=[]
    for col,name in (("pitch_deg","Pitch [deg]"),("pitch_rate","Pitch rate [rad/s]"),
                     ("base_velocity_x","Body vx [m/s]"),("rear_gap","Rear gap [m]"),
                     ("command_linear","Command [–]"),("motor_work","Net wheel work [J]"),
                     ("roll_deg","Roll [deg]"),("yaw_rate","Yaw rate [rad/s]")):
        spec.append((name,"Time [s]",[(head.time,head[col],col)]))
    for tag,unit in (("wheel_speed","Actual [rad/s]"),("wheel_ref","Reference [rad/s]"),
                     ("wheel_torque","Torque [N m]"),("contact_force","Contact normal load [N]")):
        spec.append((unit,"Time [s]",[(head.time,head[f"{tag}_{w}"],w.upper()) for w in WHEELS]))
    spec.append(("Energy [J]","Time [s]",[(head.time,head.potential_energy,"Potential"),(head.time,head.kinetic_energy,"Kinetic")]))
    panel(out/"figures"/f"{key}_physical.png",title,spec,
          source="Phase 12.4 · original 50 Hz MuJoCo log · 2 ms solver step · one representative trajectory")
    m=json.loads((out/"replays"/f"{key}.json").read_text(encoding="utf-8"))
    if m["switch_s"] is None:
        return
    t=m["switch_s"]
    q=p[(p.time>=t-.22)&(p.time<=t+.45)]
    local=[]
    for tag,name in (("command_linear","Action [–]"),("pitch_rate","Pitch rate [rad/s]"),
                     ("wheel_ref_fl","FL reference [rad/s]"),("wheel_torque_fl","FL torque [N m]"),
                     ("wheel_speed_fl","FL speed [rad/s]"),("front_normal_force","Front axle load [N]")):
        local.append((name,"Time relative to policy switch [s]",[(q.time-t,q[tag],tag)]))
    panel(out/"figures"/f"{key}_handover.png","At the switch, the next command acts on the current actuator state",
          local,source="Phase 12.4 · t=0 is policy selection · the first G2 action is visible one control tick later")


def keyframes(out,key):
    history=Replay(out/"replays",key,width=380,height=230)
    image=Image.new("RGB",(1196,584),"#132b42")
    d=ImageDraw.Draw(image)
    d.text((12,10),"Four wheels to continuous two-wheel support",fill="white",font=font(24))
    try:
        switch=history.info["switch_s"] or min(.9,history.time[-1])
        times=(0.,.35*switch,.75*switch,switch,switch+.2,switch+1.)
        for n,t in enumerate(times):
            j=int(abs(history.time-min(t,history.time[-1])).argmin())
            x,y=12+(n%3)*395,47+(n//3)*266
            image.paste(history.render(j,"oblique" if history.info["model"]=="3d" else "side",telemetry=False),(x,y))
            info=history.log.iloc[j]
            d.text((x+4,y+233),f"{info.time:.2f} s  |  {info.status}  |  pitch {info.pitch_deg:.1f}°",
                   fill="white",font=font(15))
        image.save(out/"figures"/f"{key}_keyframes.png")
    finally:
        history.close()
