"""Figures derived from named experiment tables and archived trajectories."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .baseline import OUT,MODELS,read

def build():
    dst=OUT/"figures";dst.mkdir(exist_ok=True,parents=True)
    def finish(name,xlabel,ylabel):
        plt.xlabel(xlabel);plt.ylabel(ylabel);plt.grid(alpha=.18)
        plt.tight_layout();plt.savefig(dst/(name+".png"),dpi=145,bbox_inches="tight");plt.close()
    def trace(label):return pd.read_csv(OUT/"replays"/label/"trace.csv.gz")
    def csv(folder):return pd.read_csv(OUT/folder/"episodes.csv")
    for group,names in {"speed_learning":["A1","A2","A-Extended"],"terrain_learning":["T-Ramp","T-Mixed","T-Contact"],"landing_learning":["SL-Decel","SL-Impulse","SL-Extended"]}.items():
        for n in names:
            path=MODELS/n/"true/1271/run.json"
            if path.exists():
                h=pd.DataFrame(read(path)["validation"]);plt.plot(h.step,h.score,".-",label=n)
        plt.legend();finish(group,"New PPO interactions","Development score")
    d=pd.read_csv(OUT/"velocity/nine_segments.csv")
    for n,a in d.groupby("policy"):plt.plot(a.groupby("segment").rmse.mean(),"o-",label=n)
    plt.legend();finish("segment_rmse","Command segment (0 to 8)","Tail RMSE (m/s)")
    for label,cols in {"nine_A2":["actual_velocity","target_velocity"],"speed_0.6_0.0":["actual_velocity","estimated_velocity","target_velocity"],
              "speed_-0.6_0.6":["actual_velocity","target_velocity"],"exit_3d_compound":["actual_velocity","target_velocity"],
              "exit_3d_T1":["roll_deg","yaw_deg"],"full-terrain_D7_compound":["base_position_x"],"exit_planar_compound":["front_normal_force","rear_normal_force"]}.items():
        f=trace(label)
        for c in cols:plt.plot(f.time,f[c],label=c,linewidth=1)
        plt.legend();finish(label,"Simulation time (s)","deg" if "roll_deg" in cols else "N" if "front_normal_force" in cols else "m" if "base_position_x" in cols else "m/s")
    q=trace("exit_3d_compound")
    for col,y in [("pitch_deg","Pitch (deg)"),("wheel_torque_fl","Front left torque (N m)"),("u","Actor command")]:
        plt.plot(q.time,q[col]);finish(col,"Simulation time (s)",y)
    plt.plot(q.base_position_x,q.base_position_z);finish("mission_path","Longitudinal position (m)","Base elevation (m)")
    from .course import elevation
    x=np.linspace(0,5.5,320);plt.plot(x,elevation(x)*1000);finish("geometry","Course coordinate (m)","Surface elevation (mm)")
    plt.step(q.time,pd.Categorical(q.status).codes,where="post");plt.yticks(range(len(pd.Categorical(q.status).categories)),pd.Categorical(q.status).categories);finish("switches","Simulation time (s)","Stage")
    for kind,param in [("T1","angle"),("T2","height"),("T3","height")]:
        k=csv("terrain_diagnostics").query("kind==@kind")
        for n,f in k.groupby("policy"):plt.plot(f.groupby(param).distance.mean(),"o-",label=n)
        plt.legend();finish(kind,param+(" (deg)" if param=="angle" else " (m)"),"Final progress (m)")
    k=csv("new_terrain");k.groupby(["policy","layout"]).strict_crossing.mean().unstack().plot.bar(figsize=(8,3.5));finish("holdout","Policy","Strict pass fraction")
    k=csv("landing")
    k.groupby(["policy","start"]).passed.mean().unstack().plot.bar(figsize=(8,3.5));finish("landing_success","Policy","Success fraction")
    for col,name,unit in [("rear","contact_force","N"),("gap","contact_gap","m"),("vz","approach","m/s"),("action","landing_command","Command")]:
        for n in ["SL-B0","SL-True","SL-Impulse"]:
            f=pd.read_csv(OUT/f"contact_diagnostics/{n}_0.0_0.002.csv.gz");plt.plot(f.t,f[col],label=n,linewidth=1)
        plt.legend();finish(name,"Time (s)",unit)
    k=csv("contact_diagnostics")
    for n,f in k.groupby("policy"):plt.plot(f.groupby("dt").impulse.mean().index*1000,f.groupby("dt").impulse.mean(),"o-",label=n)
    plt.legend();finish("convergence","Integration step (ms)","Mean contact impulse (N s)")
    k=csv("matched_transfer");k.groupby(["training_domain","domain"]).strict_crossing.mean().unstack().plot.bar();finish("transfer","Training backend","Strict pass fraction")
    k=csv("formal_validation");k["criterion"]=np.where(k.policy.isin(["T-Mixed","SP-Terrain"]),k.strict_crossing,k.passed)
    k.groupby(["policy","seed"]).criterion.mean().unstack().plot.bar();finish("seeds","Policy","Pass fraction")
    k=csv("exit_missions");k.groupby(["layout","scenario"]).passed.mean().unstack().rename(columns=lambda x:"Compound" if x.startswith("phase") else "Ramp").plot.bar();finish("exit_success","Physical model","Joint success fraction")
