"""Freeze previous studies and measure the old control chain before correction."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import subprocess
from time import perf_counter

import mujoco
import numpy as np
import pandas as pd
import stable_baselines3
import torch

from ..phase12_3.environment import BalanceEnv
from ..phase12_2.simulation import nominal
from ..phase12_5a.common import MODELS as HISTORY_MODELS, protocol as previous_protocol
from .common import (DT, EQ, GOALS, OUT, ROOT, SOURCE, TERRAIN, Z_STAR, atomic_csv, cases,
                     digest, evaluator, load_config, report, write_json)
from .control import VelocityEnv, fixed, full, velocity_reward
from .evaluation import COLUMNS, I, Trial, evaluate, fixed_trials, save, task_trials
from .reference import rolling_reference, rolling_start

HISTORICAL_REPORTS = (
    "PHASE12_4_3_FINAL_REPORT","PHASE12_4_4_FINAL_REPORT","PHASE12_5A_FINAL_REPORT",
    "PHASE12_5A_EQUILIBRIUM_ANALYSIS","PHASE12_5A_ACTOR_RESPONSE_ANALYSIS",
    "PHASE12_5A_ZERO_CONSOLIDATION","PHASE12_5A_GOAL_CONDITIONING","PHASE12_5A_TRUE_TRAINING_REPORT",
    "PHASE12_5A_TRANSFER_REPORT","PHASE12_5A_FULL_TASK_REPORT","PHASE12_5A_NEXT_STAGE_PHASE12_5B_GATE",
    "PHASE12_5A_TERRAIN_MODELING_REPORT","PHASE12_5A_TERRAIN_FEASIBILITY_REPORT",
)


def invoke(args):
    return subprocess.check_output(args,cwd=ROOT).decode("utf8",errors="replace").strip()


def audit_freeze(skip=False):
    target=OUT/"freeze_manifest.json"
    if skip and target.is_file() and (OUT/"terrain_freeze_manifest.json").is_file():
        if digest(Z_STAR)!=load_config(target)["z_star_sha256"]:
            raise ValueError("The frozen Z-Star has changed")
        return
    parent="82b5732"
    files=set(load_config(SOURCE/"freeze_manifest.json")["files"])
    tree=invoke(["git","-c","core.quotepath=false","ls-tree","-r","--name-only",parent]).splitlines()
    files.update(path for path in tree if "phase12_5a" in path.lower() or path.startswith("terrains/") or
                 "零速技能固化与目标速度条件化" in path or "四轮机器人多地形MuJoCo" in path)
    for name in HISTORICAL_REPORTS:
        path=ROOT/"reports"/f"{name}.md"
        path.read_text(encoding="utf8")
        files.add(path.relative_to(ROOT).as_posix())
    dirty=files.intersection(invoke(["git","-c","core.quotepath=false","diff","--name-only",parent,"--"]).splitlines())
    if dirty:
        raise ValueError(f"Frozen files changed: {sorted(dirty)}")
    hashes={path:digest(ROOT/path) for path in sorted(files)}
    prior=load_config(SOURCE/"freeze_manifest.json")
    if any(hashes[path]!=sha for path,sha in prior["files"].items()):
        raise ValueError("A previously frozen file failed SHA-256")
    z_sha=digest(Z_STAR)
    if z_sha!=load_config(SOURCE/"z_star_manifest.json")["checkpoint_sha256"]:
        raise ValueError("Z-Star is not the historical validation winner")
    terrain=load_config(TERRAIN/"terrain_benchmark_manifest.json")
    entries=terrain["terrain"]
    assert len(entries)==252
    for scene in entries:
        assert hashes[scene["mjcf"]]==scene["sha256"]
        assert all(hashes[p]==s for p,s in scene["assets"].items())
    n_held=sum(item["terrain"]["split"]=="heldout" for item in entries)
    assert n_held==42
    write_json(OUT/"terrain_freeze_manifest.json",dict(**terrain,heldout=42,development=210,
               heldout_access="File integrity and hashes only"))
    p,drive,a=nominal()
    throughput=[]
    for n in (1,4):
        envs=[VelocityEnv("true",73+i,target=.2) for i in range(n)]
        for env in envs:
            env.reset()
        started=perf_counter()
        for _ in range(100):
            for env in envs:
                # This is an integration throughput probe using neutral inputs.
                _,_,done,cut,_=env.step([0.])
                if done or cut:
                    env.reset()
        throughput.append(dict(environments=n,ticks_per_second=100*n/(perf_counter()-started)))
    hw=dict(mujoco=mujoco.__version__,sb3=stable_baselines3.__version__,torch=torch.__version__,cuda=torch.cuda.is_available(),
        gpu=invoke(["nvidia-smi","--query-gpu=name,memory.free","--format=csv,noheader"]),
        cpu=invoke(["powershell","-NoProfile","-Command","(Get-CimInstance Win32_Processor).Name"]),
        free_memory=invoke(["powershell","-NoProfile","-Command","(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"]),
        throughput=throughput)
    write_json(target,dict(parent=parent,files=hashes,z_star_sha256=z_sha,robot=p,drive=drive,actuator=a,hardware=hw))
    from .common import protocol
    config={
        "protocol":protocol(),"historical_hash":parent,
        "thresholds":{"nonzero_010_rmse_m_s":.03,"nonzero_020_rmse_m_s":.05,"nonzero_020_bias_m_s":.03,"pitch_deg":3},
        "cases":{split:{key:[asdict(trial) for trial in task_trials(split,key,count)]
                        for key in "ABCDEF"} for split,count in (("development",5),("validation",4),("test",20),("disturbance",4))},
        "program":{"ordinary":asdict(full()),"mirror":asdict(full(-1))}}
    write_json(OUT/"evaluation_protocol.json",config)
    report("BASELINE_FREEZE",f"""# Phase 12.5A-R 历史冻结

从 {parent} 核对 {len(hashes)} 项原始文件摘要。Z-Star SHA-256 为 {z_sha}。20 kg 机械、冻结轮端控制、执行器网络及既有演员从原目录只读加载。

冻结 252 个布局，其中 210 个开发、42 个独立保留场景。本轮保留布局仅核对文件和摘要。测得工作站 {hw['cpu']}，MuJoCo {hw['mujoco']}、PyTorch {hw['torch']}。""")
    print(f"Frozen {len(hashes)} files and {len(entries)} scenes",flush=True)


def history_models():
    groups={
        "Z-Star":(Z_STAR,"Z-Star","VR0"),
        "GT1-best":(HISTORY_MODELS/"GT1/2026/validation_best.zip","OG1","VR0"),
        "GT1-final":(HISTORY_MODELS/"GT1/2026/final.zip","OG1","VR0"),
        "GT2":(HISTORY_MODELS/"GT2/2026/validation_best.zip","OG2","VR0"),
        "GT3-Oracle":(HISTORY_MODELS/"GT3/2026/validation_best.zip","OG3","VR0"),
        "GT2-G":(HISTORY_MODELS/"GT2-G/2026/validation_best.zip","OG2","VR0G"),
        "Traditional-old":(None,False,"VR0")}
    return groups


def replay_job(item):
    stage,group,domain,goal_set,subset,count,skip=item
    torch.set_num_threads(1)
    base=OUT/stage/"runs"/f"{group}_{domain}_{subset}"
    if skip and base.with_suffix(".csv").is_file() and base.with_suffix(".npz").is_file():
        return pd.read_csv(base.with_suffix(".csv"),dtype={"domain":str})
    if stage=="reproduction":
        from ..phase12_5a.evaluation import trial_cases
        historical=trial_cases("test","B")
        starts=[x.start for x in historical if float(x.label)==-.20][:count]
        trial=[Trial(c,fixed(g),60.,"historical",((0.,60.,g),),target=g) for g in goal_set for c in starts]
        source,legacy,reward=history_models()[group]
        values=evaluate(trial,domain,2026,evaluator(source) if source else None,legacy=legacy,source=source,
                        controller="ppo" if source else "historical_feedback",profile=reward,old_rolling=True)
    else:
        if subset in ("ramp","reversal"):
            trial=task_trials("development","B" if subset=="ramp" else "C",count)
        else:
            trial=fixed_trials("development",goal_set,count,subset)
        values=evaluate(trial,domain,2026,controller=group)
    values[0].insert(0,"group",group)
    save(base,values)
    print(stage,group,domain,subset,f"{values[0].passed.sum()}/{len(values[0])}",flush=True)
    return values[0]


def run_replays(stage,workers=3,quick=False,skip=True):
    if stage=="reproduction":
        jobs=[(stage,group,"true",GOALS,"legacy",2 if quick else 10,skip) for group in history_models()]
    else:
        subsets=("rolling","rest","ramp","reversal")
        jobs=[(stage,"reference",domain,GOALS,kind,2 if quick else 5,skip)
              for domain in ("ideal","true") for kind in subsets]
        jobs+=[(stage,"historical_feedback","true",GOALS,"rest",2 if quick else 5,skip)]
    if workers==1:
        rows=[replay_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows=list(pool.map(replay_job,jobs,chunksize=1))
    df=pd.concat(rows,ignore_index=True)
    atomic_csv(df,OUT/stage/"episodes.csv")
    summary=df.groupby(["group","domain","task","target"],dropna=False).agg(
        trials=("case","size"),support=("complete","sum"),strict=("strict","sum"),passed=("passed","sum"),
        rmse=("last_rmse","median"),speed=("last_speed","median"),bias=("last_bias","median")).reset_index()
    atomic_csv(summary,OUT/stage/"summary.csv")
    name="HISTORICAL_FAILURE_REPRODUCTION" if stage=="reproduction" else "NONZERO_VELOCITY_FEASIBILITY"
    report(name,"# "+("历史失败复现" if stage=="reproduction" else "冻结动力学的非零速度物理可行性")+
           "\n\n"+summary.round(5).to_string(index=False))


def interface_audit():
    rows=[]
    for d in ("ideal","true"):
        for direction in (-1,1):
            b=BalanceEnv(d,"planar",1,log_details=True)
            b,h,est=rolling_start(b,cases("diagnostic",1,0.,"sign")[0],42)
            env=VelocityEnv(d,42)
            env.attach(b,h,est,fixed(direction*.20),.5)
            for n in range(25):
                r=b.robot
                obs,reward,done,cut,info=env.step(np.array([direction*.15 if n<15 else 0.]))
                com_jac=np.zeros((3,r.model.nv))
                mujoco.mj_jacSubtreeCom(r.model,r.data,com_jac,r.base)
                from ..phase12_4.plant import base_velocity
                a=r.actuator
                rows.append(dict(domain=d,direction=direction,step=n,time=r.data.time,qvel_x=r.data.qvel[0],
                    base_x=float(base_velocity(b)[0]),com_x=float(com_jac[0]@r.data.qvel),
                    front_axle_x=float(np.mean([r.velocity(k)[3] for k in ("wheel_fl","wheel_fr")])),
                    wheel_joint=float(r.speeds[:2].mean()),wheel_absolute=float(r.speeds[:2].mean()+b._orientation()[1]),
                    estimated=env.estimator.values[1],target=info["command_goal"],input_target=obs[-1],
                    command=float(r.command[0]),delayed=float(getattr(a,"delayed",np.asarray([r.command[0]]))[0]),
                    effective=float(getattr(a,"effective",np.asarray([r.command[0]]))[0]),
                    ref=float(r.reference[0]),torque=float(r.data.ctrl[0]),pitch_rad=b._orientation()[0],
                    terminated=done,truncated=cut))
                if done or cut:
                    break
    atomic_csv(pd.DataFrame(rows),OUT/"interface_audit/sign_and_velocity.csv")
    report("INTERFACE_AUDIT","""# 速度、指令和历史传统控制接口

| 问题 | 证据 | 影响 | 修正与回归 |
| --- | --- | --- | --- |
| AR-01 传统前馈平衡点不一致 | 旧参考用同一个线性归一化值代替内部驱动、参考及 FIFO 的稳态，并对死区作平滑近似 | 传统非零速度验证失败，不能用于推断物理不可行 | 独立参考按轮阻尼、WheelPD 静态误差、非线性映射和死区反算工作点，配对真实滚动测试 |
| AR-02 带速启动 FIFO 不一致 | 历史带速初始化令参考等于轮速且 FIFO 为零，非零带速的首拍会遭遇不一致的驱动历史 | 历史带速初态包含额外启动瞬变 | 在 episode 边界登记一致的滚动命令、FIFO、内部参考及观测 history。闭环期间连续积分 |

平面速度取 Base Link 原点的世界 x，空间速度取 Base Link 原点速度向水平航向投影。质心与轴心速度独立登记。25 拍正负操纵扫描记录首拍反向瞬态和 True 的 FIFO 实际延迟。

动作读取确定性网络的连续原始输出，限幅在冻结物理动作接口执行。PPO 的训练分布和 log probability 仍对应原始采样，截断单独保留 bootstrap。没有 VecNormalize；同一个观测张量含当前目标供 Actor 和 Critic 使用。""")
    report("TRADITIONAL_CONTROLLER_AUDIT","""# 独立传统速度反馈

以车轮滚动角速度 ω=v/r 为起点，静态参考采用 ωref=ω(1+b/Kp)。由 True 的 tanh 静态映射反算内部驱动和平衡 FIFO，采用准确分段死区反算，随后用旧 LQR 的调节增益围绕新工作点反馈。接近饱和或姿态偏离时停止累计积分。该参考只用于独立物理实验。""")


def reward_audit():
    rows=[]
    for reward in ("VR0","VR0G","VR1","VR2"):
        for goal in GOALS:
            for speed in np.linspace(-.4,.4,161):
                for action in (0.,.10,.25):
                    parts=velocity_reward(.003,.01,speed,goal,speed,action,action,True,False,reward)
                    rows.append(dict(profile=reward,goal=goal,speed=speed,action=action,total=sum(parts.values()),**{f"term_{k}":v for k,v in parts.items()}))
    df=pd.DataFrame(rows)
    atomic_csv(df,OUT/"reward_audit/frozen_state_grid.csv")
    returns=[]
    for folder in ("reproduction","feasibility"):
        for path in sorted((OUT/folder/"runs").glob("*.npz")):
            episodes=pd.read_csv(path.with_suffix(".csv"))
            with np.load(path) as data:
                for row in episodes.itertuples():
                    if row.case%5:
                        continue
                    a=data[f"case_{row.case}"]
                    prev_v=float(row.start_speed)
                    prev_u=0.
                    totals={f"{p}_{g:g}":0. for p in ("VR0","VR0G","VR1","VR2") for g in (.99,.995,.997)}
                    for step,v in enumerate(a):
                        for mode in ("VR0","VR0G","VR1","VR2"):
                            out=velocity_reward(np.radians(v[I["pitch_deg"]]),v[I["pitch_rate"]],v[I["speed"]],v[I["goal"]],
                                prev_v,v[I["action"]],prev_u,bool(v[I["strict"]]),step==len(a)-1 and not row.complete,mode)
                            current=sum(out.values())
                            for gamma in (.99,.995,.997):
                                totals[f"{mode}_{gamma:g}"]+=gamma**step*current
                        prev_v,prev_u=v[I["speed"]],v[I["action"]]
                    returns.append(dict(stage=folder,group=row.group,target=row.target,case=row.case,
                                        passed=row.passed,complete=row.complete,**totals))
    if returns:
        atomic_csv(pd.DataFrame(returns),OUT/"reward_audit/discounted_trajectory_returns.csv")
    optimum=df[df.action.eq(0)].loc[df[df.action.eq(0)].groupby(["profile","goal"]).total.idxmax()]
    report("REWARD_AUDIT","# 原奖励与独立速度奖励\n\nVR0 将奖励中心移到目标速度，未发现显式绝对零速项。VR1 使用更直接的速度误差权重并降低动作代价，VR2 加入与误差相关的姿态容许。姿态及动作固定的速度扫描是函数诊断。\n\n"+
           optimum[["profile","goal","speed","total"]].round(6).to_string(index=False)+"\n\n0.99、0.995、0.997 的真实轨迹折扣回报分别落盘。")
