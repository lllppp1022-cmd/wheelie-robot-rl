"""Physical feasibility, independent actuator scans and observation accuracy."""
from itertools import product
from time import perf_counter

from ..phase12_2.learning import Predictor
from ..phase12_2.prediction import free_run,measures,predict_trace
from ..phase12_3.environment import BalanceEnv
from ..phase12_4.plant import feedback_from,make_plant,swing_step
from ..phase12_4_3 import slow as prior
from .common import *
from .evaluation import LOG,batch,evaluation_job,summarize
from .plant import Velocity,initialize,wheel_velocity,body_speed


def _job(stage,g,d,s,t,split="physical",label="nominal",n=None,duration=60):
    return stage,g,d,s,t,split,label,"planar",n,duration


def history(execute):
    old=pd.read_csv(OLD/"low_speed/episodes.csv")
    orig=old[old.cohort.eq("complete")]
    execute(evaluation_job,[_job("historical_reproduction",g,d,42,"C","history",n=None if d=="true" else 10)
                for g,d in product(("Z0","Z1","Z2","Z3","C2","B0"),("true","V1","V2"))])
    raw=summarize("historical_reproduction")
    primary=raw[(raw.domain=="true")&raw.group.isin(["Z0","Z1","Z2","Z3"])]
    a=primary.groupby("group")[["velocity_rms_pass","pitch_rms_pass","support_pass","joint_low_speed_pass"]].sum()
    a["v_rms_median"]=primary.groupby("group").v_rms.median()
    a["historical_v_rms_median"]=orig.groupby("group").v_rms_at_60.median()
    a.to_csv(OUT/"historical_reproduction/criterion_counts.csv")
    raw.groupby(["group","domain","behavior"]).size().rename("cases").to_csv(OUT/"historical_reproduction/failures.csv")
    report("LOW_SPEED_FAILURE_AUDIT","# 历史低速回合复现\n\n相同历史自然起点和实际积分，复核固定末 250 拍及严格、宽容支撑。True 的每组 30 回合。V1/V2 诊断每组 10 回合。Z2、Z3 保留旧输入重建与单位。逐项门槛计数见 criterion_counts.csv。")


def feasibility(execute):
    dest=folder(OUT/"physics")
    p,d,a=nominal()
    planted=BalanceEnv("true","planar",1,log_details=True)
    initialize(planted,Start(np.degrees(EQ)),123)
    robot=planted.robot
    p0=robot.data.subtree_com[robot.base].copy()
    axle=robot.data.xpos[robot.model.body("wheel_fl").id].copy()
    x=float(p0[0]-axle[0])
    angle_scan=[]
    for delta in (-1.,-.25,-.10,0.,.10,.25,1.):
        initialize(planted,Start(np.degrees(EQ)+delta),123)
        ref=[]
        for tick in range(5):
            f=swing_step(planted,0.)
            ref.append([robot.data.time,f.pitch,f.rate,f.speed,*f.normal])
        angle_scan.append(dict(delta=delta,rate_after=f.rate,speed_after=f.speed,pitch_after=np.degrees(f.pitch)))
    write_json(dest/"equilibrium_analysis.json",dict(theory_deg=np.degrees(EQ),com_lever_m=x,
        gravity_moment_Nm=(p["chassis_mass"]+p["ballast_mass"]+4*p["wheel_mass"])*p["gravity"]*x,
        com_world=p0.copy().tolist(),front_axle_world=axle.copy().tolist(),angle_scan=angle_scan))
    execute(evaluation_job,[_job("physics","Traditional","true",42,"A","test"),_job("physics","Traditional","true",42,"B","test"),
        _job("physics","Traditional","true",42,"A","physical","push10_0.2",4),_job("physics","Traditional","true",42,"A","physical","push-10_0.2",4)])
    execute(evaluation_job,[_job("physics","Traditional","true",42,"B05","test")])
    s=summarize("physics")
    s.to_csv(dest/"braking_episodes.csv",index=False)
    s.groupby(["task","condition","start_speed"])[["brake","success_60","low_60","brake_time","max_pitch","travel"]].agg(
        {"brake":"sum","success_60":"sum","low_60":"sum","brake_time":"median","max_pitch":"median","travel":"median"}).to_csv(dest/"by_velocity.csv")
    t0=perf_counter()
    for count in (1,8):
        plants=[make_plant("true","planar",Start(),seed=i) for i in range(count)]
        now=perf_counter()
        for k in range(150):
            for ph in plants:swing_step(ph,.03*np.sin(k/10))
        angle_scan.append(dict(n_env=count,steps=150*count,seconds=perf_counter()-now))
    pd.DataFrame([r for r in angle_scan if "n_env" in r]).to_csv(dest/"throughput.csv",index=False)
    report("BRAKING_FEASIBILITY",f"# 独立制动与静态可行性\n\n理论静态平衡角 {np.degrees(EQ):.5f}°，前轴与子树质心的水平力臂为 {x:.6g} m。独立传统反馈在同一物理边界上验证正负速度制动与静稳。各工况制动时间和姿态变化保存在物理结果目录。")


def excitation(seed,index,n=240):
    amp=[0,.01,.02,.03,.04,.05,.06,.07,.08,.10,.15,.20]
    u=amp[index%12]*(-1 if index//12%2 else 1)
    rng=np.random.default_rng(seed)
    return np.r_[np.zeros(20),np.full(85,u),np.full(55,-u),np.zeros(n-160)] if index<24 else rng.choice(
        np.r_[amp,-np.array(amp)],n//10).repeat(10)


def signal_job(index):
    seed=SPLITS["physical"]+index
    rng=np.random.default_rng(seed)
    start=Start() if index%4==0 else Start(float(np.degrees(EQ)+rng.uniform(-.45,.45)),0.,
            [0.,-.10,.10,.20][index%4])
    u=excitation(seed,index)
    folder_=folder(OUT/"actuator_audit"/"signals")
    tables={}
    for domain in DOMAINS:
        with backend(DOMAINS[domain]):
            plant=BalanceEnv(mode_for(domain),"planar",1,log_details=True)
            initialize(plant,start,seed)
            est=Velocity();est.update(plant)
            rows=[]
            for k,value in enumerate(u):
                before=plant.robot.reference.copy()
                s=swing_step(plant,value)
                est.update(plant)
                r=plant.robot
                rows.append([r.data.time,value,*before,*r.reference,*r.speeds,float(s.pitch),s.rate,s.speed,*s.normal,
                    abs(r.data.ctrl).max(),*est.values])
            tables[domain]=np.array(rows)
    np.savez_compressed(folder_/f"{index:03d}.npz",**tables)
    return index,len(u),start.speed,start.pitch_deg


def low_signal(execute):
    jobs=execute(signal_job,range(48))
    dest=folder(OUT/"actuator_audit")
    pd.DataFrame(jobs,columns=["id","ticks","initial_speed","initial_pitch"]).to_csv(dest/"signal_index.csv",index=False)
    cols=["time","action",*[f"pre_ref_{i}" for i in range(4)],*[f"ref_{i}" for i in range(4)],
          *[f"wheel_{i}" for i in range(4)],"pitch","rate","speed",*[f"load_{i}" for i in range(4)],
          "torque_max","O1","O2","O3"]
    write_json(dest/"signal_schema.json",dict(columns=cols,dt=.02,source="unseen true small-signal excitation",absolute_command_levels=12))
    refs=[];settle=[]
    models={d:Predictor(w) for d,w in DOMAINS.items() if w}
    horizons=(1,5,25,50,100)
    for index,_,_,_ in jobs:
        with np.load(dest/"signals"/f"{index:03d}.npz") as archive:
            source=archive["true"]
            x=np.stack([np.repeat(source[:,1:2],4,axis=1),source[:,2:6]],axis=-1)
            y=source[:,6:10]
            for domain in DOMAINS:
                z=archive[domain]
                settle.append(dict(id=index,domain=domain,command=float(z[50,1]),ref_hold=float(z[85:105,6].mean()),
                    ref_reversal=float(z[144:160,6].mean()),residual=float(z[-25:,6].mean()),wheel_hold=float(z[85:105,10].mean()),
                    torque_peak=float(z[:,21].max()),state="ground" if index%4==0 else "raised"))
            for domain,model in models.items():
                pred=predict_trace(model,x)
                indices=np.arange(0,len(x),25);_,raw=free_run(model,x,indices,horizons)
                for h in horizons:
                    good=indices+h<=len(x);ii=indices[good]+h-1
                    for kind,q in (("teacher",pred[ii]),("free",raw[good,h-1])):
                        refs.append(dict(id=index,domain=domain,method=kind,ms=h*20,**measures(y[ii],q)))
    pd.DataFrame(refs).to_csv(dest/"prediction.csv",index=False)
    pd.DataFrame(settle).to_csv(dest/"steady_signal.csv",index=False)
    report("ACTUATOR_LOW_SIGNAL_AUDIT","# 执行器小信号专项\n\n48 条物理回放比较 Ideal、True、V1 与 V2，保存同命令的内部参考、编码器与力矩。原模型保持冻结。死区与时滞分别改变，仅用于独立 True 诊断。")


def interventions(execute,include_new=False):
    groups=["Z0","Z1","Z2","Z3"]+["TZ"]*include_new
    labels=["dz0","dz0.03","dz0.06","dz0.09","dz0.12","delay0","delay40","delay60","delay80","delay100","delay120"]
    execute(evaluation_job,[_job("actuator_interventions",g,"true",42,t,"physical",label,n=2)
                for g,label,t in product(groups,labels,("A","B"))])
    summarize("actuator_interventions")


def velocity(execute):
    out=folder(OUT/"velocity_estimation")
    runs=OUT/"physics/runs"
    rows=[]
    paths=list(runs.glob("*.npz"))
    for f in paths:
        with np.load(f) as z:
            for key in z.files:
                if key=="columns":continue
                a=pd.DataFrame(z[key],columns=LOG)
                phase=np.where(abs(a.v)<.06,"near_zero",np.where(abs(a.fx)>0,"push","moving"))
                for ph in set(phase):
                    d=a[phase==ph]
                    for key_,m in (("est_o1","O1"),("est_o2","O2"),("est_o3","O3")):
                        err=d[key_]-d.v
                        rows.append(dict(trace=f.stem+":"+key,phase=ph,model=m,n=len(d),rmse=np.sqrt(np.mean(err**2)),
                          mae=np.mean(abs(err)),bias=np.mean(err),p95=np.quantile(abs(err),.95),
                          false_zero=np.mean((abs(d[key_])<=.05)&(abs(d.v)>.05)),
                          wrong_sign=np.mean((d[key_]*d.v<0)&(abs(d.v)>.05))))
    from ..phase12_4_3.common import DATA as PREVIOUS_DATA
    from ..phase12_4_2.model_audit import COLUMNS
    legacy=pd.read_csv(PREVIOUS_DATA/"test_trajectories.csv")
    for item in legacy[legacy.source_type.isin(["D6","D7","D8","D9","D10","D11"])].itertuples():
        with np.load(PREVIOUS_DATA/"raw"/(item.trajectory_id+".npz")) as source:
            d=pd.DataFrame(source["rows"],columns=COLUMNS)
        d=d[(d.front==1)&(d.rear==0)]
        if d.empty:continue
        vel_actual=d.speed.to_numpy()
        wheel=(d.wheel_0.to_numpy()+d.wheel_1.to_numpy())/2
        corrected=wheel_velocity(wheel,np.radians(d.pitch),d.rate)
        for mode,pred in (("O1",.10*wheel),("O2",corrected)):
            err=pred-vel_actual
            rows.append(dict(trace=item.trajectory_id,phase="dynamic_capture" if item.source_type!="D8" else "sensitive_swing",
                model=mode,n=len(err),rmse=np.sqrt(np.mean(err**2)),mae=np.mean(abs(err)),bias=np.mean(err),
                p95=np.quantile(abs(err),.95),false_zero=np.mean((abs(pred)<=.05)&(abs(vel_actual)>.05)),
                wrong_sign=np.mean((pred*vel_actual<0)&(abs(vel_actual)>.05))))
    pd.DataFrame(rows).to_csv(out/"by_trace.csv",index=False)
    agg=pd.DataFrame(rows).groupby(["phase","model"]).median(numeric_only=True)
    agg.to_csv(out/"summary.csv")
    report("VELOCITY_ESTIMATION_REPORT","# 速度观测核查\n\n统一使用 Base Link 原点速度。平面取世界水平 x，空间沿水平航向投影。关节角速度以 +Y 为正，O2 补偿车体俯仰和前轴相对参考点的平动，O3 增加理想化 IMU 的短时积分并以编码器校准。估计器不读取未来样本或接触真值。O4 单独标记为真值观测。")
