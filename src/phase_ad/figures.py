from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .common import OUT,MODELS,read,write_json
FIG=OUT/"figures"
def data(area):
    return pd.read_csv(OUT/area/"episodes.csv",dtype={"domain":str,"training_domain":str})
def build():
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    def end(fig,name,title,source):
        fig.suptitle(title,color="#183f61",fontweight="bold")
        fig.tight_layout(rect=(0,.015,1,.94));fig.savefig(FIG/(name+".png"),dpi=155);plt.close(fig)
        write_json(FIG/(name+".json"),dict(source=source,registry=str(OUT/"training_budget_ledger.csv"),
                   units="on axes",evaluation_backend="true unless specified",checkpoints="see registry and replay metadata"))
    d=pd.read_csv(OUT/"diagnostics/cross.csv")
    fig,axes=plt.subplots(2,2,figsize=(8,6))
    for ax,(n,b) in zip(axes.flat,d.groupby("policy")):
        a=b.pivot_table(index="start",columns="goal",values="final")
        im=ax.imshow(a,origin="lower",cmap="RdBu_r",vmin=-.25,vmax=.25)
        ax.set(title=n,xticks=range(5),xticklabels=a.columns,yticks=range(5),yticklabels=a.index,xlabel="Command (m/s)",ylabel="Initial speed (m/s)")
    end(fig,"cross","Measured terminal speed on paired initial conditions (m/s)","diagnostics/cross.csv")
    for prefix,names in (("learning",["A-True-Error","A-True-Base","A-True-Compact","A-Main-Error","A-Ideal"]),("landing_learning",["SL-True","SL-NoImpact","SL-Impact","SL-DR","SL-Ideal"])):
        fig,ax=plt.subplots(figsize=(8,3.7))
        for n in names:
            for p in (MODELS/n).glob("*/1701/run.json"):
                r=read(p);v=pd.DataFrame(r["validation"])
                ax.plot(v.step/1000,v.score,marker=".",label=n+"/"+r["backend"])
        ax.set(xlabel="New PPO interactions (thousands)",ylabel="Validation score");ax.legend(fontsize=7,ncol=3)
        end(fig,prefix,"Validation across checkpoints, development seed 1701","models/phase_ad/*/*/1701/run.json")
    for key,area,hue,metric in (("velocity","velocity","policy","final_velocity"),("landing","soft_landing","policy","impulse"),("impact","soft_landing","policy","impact"),("ablation","ablation","policy","rmse")):
        d=data(area);x="goal" if area=="velocity" else "start"
        fig,ax=plt.subplots(figsize=(8,3.7))
        for n,b in d.groupby(hue):
            a=b.groupby(x)[metric].mean();ax.plot(a.index,a,marker="o",label=n)
        ax.set(xlabel=("Command" if x=="goal" else "Initial speed")+" (m/s)",ylabel={"impulse":"Rear impulse over 120 ms (N s)","impact":"Peak rear load (N)","final_velocity":"Final velocity (m/s)","rmse":"Terminal-window RMSE (m/s)"}[metric]);ax.legend(ncol=3,fontsize=8)
        end(fig,key,area.replace("_"," ").title()+" | paired trials",area+"/episodes.csv")
    for key,area in (("held","conditioned_heldout"),("develop","terrain_zero_shot"),("transfer","transfer"),("seeds","formal_validation")):
        d=data(area)
        if key=="transfer":
            d["group"]=d.policy+" / "+d.training_domain
            grid=d.pivot_table(index="group",columns="domain",values="passed",aggfunc="mean")
        elif key=="seeds":grid=d.pivot_table(index="policy",columns="seed",values="passed",aggfunc="mean")
        else:
            d=d.dropna(subset=["strict_crossing"]);grid=d.pivot_table(index="policy",columns="terrain",values="strict_crossing",aggfunc="mean")
        fig,ax=plt.subplots(figsize=(8,4))
        ax.imshow(grid.to_numpy(dtype=float),vmin=0,vmax=1,cmap="Blues",aspect="auto");ax.set(xticks=range(len(grid.columns)),xticklabels=grid.columns,yticks=range(len(grid.index)),yticklabels=grid.index)
        for i,row in enumerate(grid.to_numpy(dtype=float)):
            for j,v in enumerate(row):ax.text(j,i,f"{v:.0%}",ha="center",va="center",color="white" if v>.6 else "#123754")
        end(fig,key,"Joint pass fraction" if key in ("transfer","seeds") else "Strict two-wheel traversal",area+"/episodes.csv")
    for key,ids,cols in (("system",["mission_T5"],["target_velocity","actual_velocity","pitch_deg","rear_normal_force"]),
           ("reverse",["switch_+0.6","switch_-0.6"],["target_velocity","actual_velocity","command_linear"]),
           ("force",["push"],["target_velocity","actual_velocity","pitch_deg"]),
           ("contact",["land_SL-B0_+0.0","land_SL-True_+0.0"],["pitch_deg","rear_normal_force","actual_velocity"]),
           ("terrain",["terrain_T2","terrain_T3","terrain_T5"],["actual_velocity","front_normal_force","rear_normal_force"])):
        fig,axs=plt.subplots(len(cols),1,figsize=(8,6),sharex=True)
        for n in ids:
            b=pd.read_csv(OUT/"replays"/n/"trace.csv.gz")
            for ax,c in zip(axs,cols):
                ax.plot(b.time,b[c],label=n,lw=.8);ax.set_ylabel(c.replace("_"," ")+"\n"+("m/s" if "velocity" in c else "N" if "force" in c else "deg" if "deg" in c else "normalized"))
        axs[0].legend(fontsize=7);axs[-1].set_xlabel("MuJoCo time (s)")
        end(fig,key,"Continuous measured trajectories",["replays/"+n for n in ids])
    fig,axes=plt.subplots(1,3,figsize=(8,3));d=data("dr_diagnostic")
    for ax,(c,u) in zip(axes,[("mass","kg"),("delay","s"),("friction","coefficient")]):ax.hist(d[c],bins=12,color="#327491");ax.set(xlabel=c+" ("+u+")",ylabel="Replayed resets")
    end(fig,"dr","Independent replay of dynamics sampler","dr_diagnostic/episodes.csv")

    # Mechanism, sampling, and contact charts use the archived development conditions.
    fig,ax=plt.subplots(figsize=(10,3));ax.axis("off")
    labels=["P2\nSwing-up","Z-Star\nCapture / stop","Velocity / terrain\nPPO","Landing\nPPO"]
    for i,label in enumerate(labels):
        x=.12+.25*i
        ax.text(x,.72,label,ha="center",va="center",bbox=dict(boxstyle="round,pad=.45",fc="#dbeaf0",ec="#35647a"),transform=ax.transAxes)
        if i<3:ax.annotate("",xy=(x+.165,.72),xytext=(x+.08,.72),xycoords="axes fraction",arrowprops=dict(arrowstyle="->"))
    ax.text(.5,.22,"One active policy action    →    actuator FIFO and drive dynamics    →    WheelPD    →    MuJoCo",ha="center",transform=ax.transAxes)
    end(fig,"architecture","Causal skill selection on a continuous physical plant","system.py, environment.py")
    fig,axes=plt.subplots(1,2,figsize=(8,3.5))
    a=pd.read_csv(OUT/"diagnostics/recreated_r2_sampler.csv");axes[0].scatter(a.initial_speed,a.target,s=6,alpha=.3);axes[0].set(title="Replayed R2 sampler")
    a=pd.read_csv(OUT/"diagnostics/cross.csv").drop_duplicates(["start","goal"]);axes[1].scatter(a.start,a.goal,s=18);axes[1].set(title="Registered cross scan")
    for ax in axes:ax.set(xlabel="Initial speed (m/s)",ylabel="Command (m/s)")
    end(fig,"sampling","Current goal and independent initial speed",["diagnostics/recreated_r2_sampler.csv","diagnostics/cross.csv"])
    d=pd.read_csv(OUT/"replays/mission_T5/trace.csv.gz");codes,names=pd.factorize(d.skill)
    fig,ax=plt.subplots(figsize=(9,3));ax.step(d.time,codes,where="post");ax.set(yticks=range(len(names)),yticklabels=names,xlabel="Simulation time (s)",ylabel="Active actor")
    end(fig,"timeline","Complete rough-terrain skill handover","replays/mission_T5")
    z=pd.read_csv(OUT/"terrain_training/contact_point_traces.csv")
    fig,ax=plt.subplots(figsize=(8,3.8))
    for n,b in z.groupby("kind"):ax.plot(b.t,b.slip_m_s_fl,label=n,lw=.7)
    ax.set(xlabel="Simulation time (s)",ylabel="Contact-point slip speed (m/s)");ax.legend(ncol=3)
    end(fig,"slip","Front left wheel slip on six development terrains","terrain_training/contact_point_traces.csv")
    fig,axes=plt.subplots(2,3,figsize=(11,5))
    for ax,key,label in zip(axes.flat,["Video-07","Video-08","Video-09","Video-10","Video-11","Video-15"],["Slope","Wave","Bump","Rough","Compound","Rough mission"]):
        ax.imshow(plt.imread(FIG/(key+".png"))[:375]);ax.axis("off");ax.set_title(label)
    end(fig,"terrain_frames","Measured simulation frames","Video-07 to Video-11 and Video-15")
