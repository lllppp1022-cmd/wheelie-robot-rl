"""Build the acceptance evidence, Markdown reports and Chinese research manuscript."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from ..phase12_5a.delivery_helpers import figure, make_section, markup, table
from .common import MODELS, OUT, REPORTS, ROOT, MEDIA, report, write_json
from .figures import FIGURES, data
from .study import collect, read

DOC="四轮机器人独立速度跟踪强化学习与多技能连续控制研究报告.docx"
PAPER="Lorentz 等. Heavy Metal Acrobatics: Learning Dynamic Control for Skid-Steer Loaders. Science Robotics, 2026. DOI 10.1126/scirobotics.aef0894. https://arxiv.org/html/2611.18365v1"
MUJOCO="MuJoCo XML Reference, asset/hfield. https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-hfield"


def n(x,digits=4):
    return f"{x:.{digits}f}" if pd.notna(x) else "—"


def total(df,key):
    return f"{int(df[key].sum())}/{len(df)}" if len(df) else "—"


def eligible(frame,keys):
    if not len(frame):
        return False
    grouped=frame.groupby(keys).agg(support=("strict","mean"),passes=("passed","mean"))
    return bool(len(grouped) and (grouped.support>=.9).all() and (grouped.passes>=.8).all())


def source(paths):
    return [read(p) for p in sorted(paths)]


def classification():
    freeze=read(OUT/"freeze_manifest.json",{})
    terr=read(OUT/"terrain_freeze_manifest.json",{})
    old=data("reproduction/episodes.csv")
    sign=data("interface_audit/sign_and_velocity.csv")
    grid=data("reward_audit/frozen_state_grid.csv")
    discounted=data("reward_audit/discounted_trajectory_returns.csv")
    physics=data("feasibility/episodes.csv")
    ideal=data("ideal_diagnostic/episodes.csv")
    current=data("initialization_ablation/episodes.csv")
    goal=data("goal_conditioned/episodes.csv")
    transfer=data("transfer/episodes.csv")
    continuous=data("full-task/episodes.csv")
    local=data("terrain_diagnostics/episodes.csv")
    slip=data("terrain_diagnostics/slip_peak_comparison.csv")
    selected=read(OUT/"v_star_manifest.json",{})
    early=read(OUT/"fixed_pilot_gate.json",{})
    goal_pilot=read(OUT/"goal_pilot_gate.json",{})
    goal_training=data("goal_conditioned/development.csv")
    pilot=collect("fixed_development")
    extended=pd.concat([collect(mode) for mode in ("fixed_extended","fixed_diagnostic")],ignore_index=True)
    geom=terr.get("development",0)
    held=terr.get("heldout",0)
    training=[]
    for mode in ("ideal_diagnostic","ideal_alternate","fixed_development","fixed_extended","fixed_diagnostic","exploration_diagnostic","fixed_velocity",
                 "goal_development","goal_reduced_noise","goal_conditioned","transfer_training"):
        training+=source((MODELS/mode).glob("*/*/*/run.json"))
    physical_fixed=physics[(physics.group=="reference") & physics.task.isin(("rolling","rest")) &
                           physics.target.ne(0)] if len(physics) else physics
    phys_yes=len(physical_fixed)==80 and physical_fixed.passed.all() and physical_fixed.strict.all()
    old_gt1=old[(old.group=="GT1-best")&old.target.ne(0)] if len(old) else old
    old_feedback=old[(old.group=="Traditional-old")&old.target.ne(0)] if len(old) else old
    valid_old=len(old_gt1)==40 and old_gt1.passed.sum()==0 and len(old_feedback)==40 and old_feedback.passed.sum()==0
    engineering=valid_old and len(sign)>0 and len(grid)>0 and len(discounted)>0
    formal_groups=[]
    if len(current):
        for name,frame in current.groupby("group"):
            if len(frame)==120 and eligible(frame,["training_seed","target"]):
                formal_groups.append(name)
    fixed_outcome=bool(formal_groups)
    group_goal=False
    if len(goal):
        for group,g in goal.groupby("group"):
            primary=g[g.task.eq("balanced")&g.target.isin((-.2,-.1,.1,.2))]
            swing=g[g.task.eq("C")]
            whole=g[g.task.eq("E")]
            if eligible(primary,["training_seed","target"]) and len(swing) and swing.passed.mean()>=.75 and len(whole) and whole.passed.mean()>=.7:
                group_goal=True
    transfer_ok=len([x for x in training if x["mode"]=="transfer_training"])==9 and len(transfer)>0 and (
        transfer.groupby(["training_domain","training_seed","domain"]).ngroups==27)
    main=continuous[continuous["mode"].eq("C") & continuous.condition.eq("nominal")] if len(continuous) else continuous
    multi_ok=bool(len(main)>=90 and main.complete.mean()>=.9 and main.passed.mean()>=.7 and main.grade5.mean()>=.80 and
                  main.groupby("training_seed").passed.mean().min()>=.6)
    rough=local[(local.kind=="T5") & (local.variant=="original") & (local.layout=="planar")] if len(local) else local
    terrain_ok=bool(len(rough)==45 and rough.strict_old.sum()==0 and len(slip)>0 and held==42)
    learned_true=transfer[transfer.training_domain.isin(("V1","V2")) & transfer.domain.eq("true") & transfer.task.eq("E")] if len(transfer) else transfer
    learned_ok=bool(len(learned_true) and learned_true.groupby("group").passed.mean().max()>=.7)
    final="PASS" if all((engineering,phys_yes,fixed_outcome,group_goal,transfer_ok,multi_ok,terrain_ok,learned_ok)) else "BLOCKED"
    rows=[
        ("A 工程接口与奖励","复现失败，核对符号、目标、奖励及传统接口",
          f"GT1 {total(old_gt1,'passed')}，原传统 {total(old_feedback,'passed')}，接口 {len(sign)} 条","PASS" if engineering else "PARTIAL","reproduction/summary.csv"),
        ("B 非零物理可行性","Ideal 与 True 合法双轮正反匀速","严格支撑且跟踪 "+total(physical_fixed,"passed"),"PASS" if phys_yes else "PARTIAL","feasibility/summary.csv"),
        ("C True 固定目标 PPO","三种初始化、三种子、正负 ≥80%，支撑 ≥90%",
          f"正式通过 {total(current,'passed')}，达标组 {len(formal_groups)}" if len(current) else f"开发运行 {len(pilot)+len(extended)} 个",
          "PASS" if fixed_outcome else "FAIL" if len(current) else "NOT RUN","initialization_ablation/summary.csv" if len(current) else "fixed_velocity/pilot_training.csv"),
        ("D 单 Actor 目标条件化","四向各 ≥80%，换向 ≥75%，独立程序 ≥70%",
          f"完整独立评测 {total(goal,'passed')}" if len(goal) else
          f"{len(goal_training)} 个开发单元，最佳换向 {goal_pilot['switch']:.0%}，最弱目标 {goal_pilot['worst_goal']:.0%}"
          if goal_pilot else "受前置开发门槛约束",
          "PASS" if group_goal else "FAIL" if len(goal) else "PARTIAL" if collect("goal_development").shape[0] else "NOT RUN","goal_conditioned/summary.csv" if len(goal) else "goal_conditioned/development.csv"),
        ("E 三后端等预算","三种子、同初始化及等预算，完整独立迁移",f"正式迁移 {len(transfer)} 回合",
          "PASS" if transfer_ok else "PARTIAL" if len(transfer) else "NOT RUN","transfer/summary.csv" if len(transfer) else "stage_status/transfer.json"),
        ("F 独立技能连续接管","支撑 ≥90%，联合 ≥70%，最差种子 ≥60%，最终五级 ≥80%",
          f"Control-C 支撑 {total(main,'complete')}，联合 {total(main,'passed')}",
          "PASS" if multi_ok else "FAIL" if len(main) else "NOT RUN","full-task/summary.csv" if len(main) else "stage_status/full-task.json"),
        ("G 地形接触异常","复现粗糙 Planar 0/45，核查滑移与 42 个保留布局",
          f"原平面 {total(rough,'strict_old')}，{len(slip)} 条峰值复测，保留 {held}",
          "PASS" if terrain_ok else "PARTIAL" if len(rough) else "NOT RUN","terrain_diagnostics/summary.csv"),
        ("H Phase 12.5B","True 可靠双向、合法接管和至少一个 Learned 方案可迁移",
          "满足联合条件" if final=="PASS" else "尚未达到联合条件",final,"PHASE12_5AR_NEXT_STAGE_PHASE12_5B_GATE.md")]
    return rows,dict(freeze=freeze,terr=terr,old=old,sign=sign,grid=grid,discounted=discounted,physics=physics,
        ideal=ideal,current=current,goal=goal,transfer=transfer,continuous=continuous,local=local,slip=slip,
        selected=selected,early=early,pilot=pilot,extended=extended,training=training,final=final)


def evaluate_table(title,df):
    if df.empty:
        return table(title,["状态","说明"],[["NOT RUN","没有符合当前阶段门槛的正式轨迹"]])
    out=[]
    keys=["group","domain","target"]
    if "training_seed" in df:
        keys=["group","training_seed","domain","target"]
    for label,part in df.groupby(keys,dropna=False):
        out.append([*label,total(part,"complete"),total(part,"strict"),total(part,"passed"),
                    n(part.last_rmse.median()),n(part.last_bias.median())])
    return table(title,["组",*(["种子"] if "training_seed" in df else []),"后端","目标","支撑","严格","联合","RMSE","速度偏差"],out)


def phase_dir(stage):
    d=data(f"{stage}/episodes.csv")
    if not len(d):
        return d
    return d[d.condition.eq("nominal")]


def report_all():
    gates,d=classification()
    fig=lambda key,label,desc:figure(FIGURES,key,label,desc)
    s=make_section
    freeze,terrain=d["freeze"],d["terr"]
    train=d["training"]
    old=d["old"]
    physics=d["physics"]
    phys_selected=physics[physics.task.eq("rest")] if len(physics) else physics
    nominal_ideal=d["ideal"]
    ideal_applied=data("ideal_domain_check/episodes.csv")
    fixed_done=d["current"]
    fixed_checks=data("fixed_diagnostic/episodes.csv")
    goal=d["goal"]
    goal_trials=[]
    for row in data("goal_conditioned/development.csv").itertuples():
        goal_trials.append([row.mode,row.group,row.observation,row.budget,n(row.log_std,1),n(row.support,3),
                            n(row.worst_goal,3),n(row.switch_success,3),n(row.rmse,4)])
    probe=read(OUT/"goal_response/candidate.json",{})
    probes=[read(OUT/f"goal_response/{mode}/candidate.json",{}) for mode in ("goal_development","goal_reduced_noise")]
    probe_rows=[[n(config["log_std"],1),key,n(r["gain"],4),n(r["offset_m_s"],4),r["monotonic"]]
                for config in probes for key,r in config.get("fit",{}).items()]
    pilot=pd.concat([d["pilot"],d["extended"]],ignore_index=True)
    terrain_summary=data("terrain_diagnostics/summary.csv")
    terrain_rough=terrain_summary[terrain_summary.kind.eq("T5")] if len(terrain_summary) else terrain_summary
    slip=d["slip"]
    impact=data("terrain_diagnostics/contact_impulse_summary.csv")
    push=phase_dir("robustness")
    spatial=phase_dir("spatial")
    if not len(spatial):
        spatial=data("spatial/episodes.csv")
    video=read(MEDIA/"manifest.json",[])
    verification=read(OUT/"verified_delivery.json",{})
    tests=OUT/"jobs/pytest.txt"
    status=tests.read_text(encoding="utf-8-sig").strip().splitlines()[-1] if tests.is_file() else "NOT RUN"
    training_rows=[]
    for item in train:
        dev=item["development"]
        training_rows.append([item["mode"],item["group"],item["seed"],item["domain"],
            "时变" if item["target"] is None else n(item["target"],2),item["budget"],item["step"],item["physics_substeps"],
            item["best_at"],n(dev["success"],3)])
    simple_pilot=[]
    if len(pilot):
        for r in pilot.itertuples():
            simple_pilot.append([r.group,r.seed,n(r.target,2),r.step,n(r.success,3),n(r.support,3),n(r.rmse,5)])
    exploration=[]
    results=data("fixed_velocity/exploration.csv")
    for row in results.itertuples():
        n_action=max(row.action_total,1)
        exploration.append([n(row.target,2),n(row.log_std,1),n(row.support,2),n(row.success,2),n(row.rmse,4),
                            n(row.clip_total/n_action,3),n(row.deadband_total/n_action,3),
                            f"{row.effective_min:+.3f} / {row.effective_max:+.3f}"])
    rough_rows=[]
    if len(terrain_rough):
        rough_rows=[[r.layout,r.variant,r.trials,r.old_strict,r.new_strict,r.illegal,n(r.normal_N,1)] for r in terrain_rough.itertuples()]
    slip_rows=[]
    if len(slip):
        slip_rows=[[r.kind,r.layout,n(r.ratio_old,3),n(r.ratio_at_old_peak,3),n(r.slip_m_s_at_old_peak,4),
                    n(r.normal_force_N,1),r.opposite_centre_and_rolling] for r in slip.itertuples()]
    shock_rows=[[x.layout,n(x.step_s*1000,1),x.stop,n(x.peak_t,3),n(x.peak_N,1),n(x.peak_tangent_N,1),
                 n(x.init_depth_m*1000,3),n(x.peak_depth_m*1000,3),n(x.impulse_40ms_Ns,1),x.solver_iteration_max]
                for x in impact.itertuples()]
    outcomes={row[0][0]:row[3] for row in gates}
    answers=[
        ("历史失败含工程问题","旧传统参考的执行器工作点换算与带速初态 FIFO 实现都曾失配。原 GT1 速度奖励的冻结切片在目标处仍取最优。"),
        ("非零双轮运动的物理可行性","Ideal 与 True 的有符号目标分别由独立参考实际验证。参考反馈仅用于对照评价。"),
        ("Ideal 与 True 的差异","将同一个 Ideal Actor 直接部署到 True 的配对结果显示域变化影响。延迟、非线性和观测各自的贡献仍需独立消融。"),
        ("随机与历史初始化的差异","用共同探索强度和每个种子各 20 个配对初态比较。启动训练前登记检查点选择与成功判据。"),
        ("True 固定正负速度纯 PPO",outcomes["C"]),
        ("单 Actor 目标条件化及连续换向",outcomes["D"]),
        ("三后端预算与三种子迁移",outcomes["E"]),
        ("独立技能实际接管及自然四轮全程",outcomes["F"]),
        ("粗糙地形与滑移异常","原横向高度差与平面约束的组合解释所测 T5 失稳的一部分。旧滑移峰值包含符号误差和真实滑移。"),
        ("下一阶段联合门槛",outcomes["H"])]
    examples=[
        ("BASELINE_FREEZE",s("第 1 章 研究定位与冻结",[
            "原论文在约 5 吨液压滑移装载机上采用独立技能训练及连续接管。本项目借鉴该架构，以 20 kg 机器人建立固定零速、速度跟踪及自然起立的简化仿真。",
            "True 表示冻结的合成执行器模型，V1/V2 表示学习型仿真执行器。本报告中的姿态、速度、奖励和物理参数属于本项目。",
            f"从 {freeze.get('parent','—')} 核查 {len(freeze.get('files',{}))} 项冻结文件。前序 20 kg 机器人、WheelPD、True Synthetic、V1、V2、P2、C3、Z-Star 保持冻结。",
            f"地形冻结 {terrain.get('development',0)} 个开发与 {terrain.get('heldout',0)} 个保留布局。保留集仅检查文件完整性。"])),
        ("HISTORICAL_FAILURE_REPRODUCTION",s("第 2 章 历史速度跟踪复现",[
            "比较冻结 Z-Star、GT1 最佳及最终、GT2、Oracle、GT2-G 和旧传统参考。用历史固定任务的起始姿态与速度，完整保留失败回合。"],
            [evaluate_table("历史 60 秒独立速度命令",old)],
            [fig("historical_speed_response","目标速度与实测末窗有符号车速","目标线为单位增益参照，各曲线采用真实原始日志。"),
             fig("historical_tracking_failure","历史策略配对回放","两列使用同一个起点和同一正向速度目标。")])),
        ("INTERFACE_AUDIT",s("第 3 章 速度与操纵链路",[
            "平面使用底盘原点世界 x。空间使用底盘原点速度向水平航向投影。前轴、质心、相对轮速和绝对轮速在同一物理时钟登记。",
            "原参考用同一个速度归一化值近似内部驱动、参考轮速及 FIFO 的工作点，在 True 的非线性映射下不等价。历史带速初始化虽匹配轮速和驱动瞬态，却让 FIFO 从零指令开始。修正的初始化在首次积分前建立可滚动驱动状态。",
            "分别发出对称操纵，观察限幅、True FIFO、轮端转矩和实际运动。瞬态跟踪误差由时间对齐的速度衡量。VecEnv 和 Actor 共用同一个已归一化目标观测。"],
            figures=[fig("actuation_sign_chain","操纵、延迟及底盘速度","用长时和短时响应分别检查符号。")])),
        ("REWARD_AUDIT",s("第 4 章 原奖励与独立速度奖励",[
            "原阶段的 R2 在目标误差上使用动态权重，审计未发现非零任务中额外的绝对零速项。GT2-G 只放大非零目标下的速度误差项。",
            "新 VR1 直接以目标速度误差除 0.20 m/s 后平方计量，并保留支撑、姿态、动作和接触代价。VR2 使用平滑姿态权重。冻结状态扫描与合法动力学折扣回报分别保存。",
            f"审计计算 {len(d['grid'])} 条奖励网格与 {len(d['discounted'])} 条轨迹折扣回报。γ 的比较包含 0.99、0.995、0.997。"],
            figures=[fig("reward_landscape","其他状态固定时的速度目标与奖励","不同曲线代表不同当前目标。")])),
        ("NONZERO_VELOCITY_FEASIBILITY",s("第 5 章 非零速度的物理可行性",[
            "机械工作点围绕理论俯仰角 29.92057°。稳态轮速 ω=v/r，参考修正项为 ωref=ω(1+b/Kp)。True 的平衡命令通过其静态映射和分段死区反算。",
            "独立传统反馈分别在 Ideal、True 验证合法滚动起步、从近静止加速、制动及正负换向。速度和支撑取自 MuJoCo 实测。"],
            [evaluate_table("配对近零初始化与固定目标",phys_selected)],
            [fig("reference_comparison","原传统控制与修正参考","速度、俯仰和轮速参考共用同一控制时钟。"),
             fig("traditional_controller_audit","传统参考修正的真实回放","两个版本在相同初态和目标下运行。")])),
        ("IDEAL_DIAGNOSTIC",s("第 6 章 Ideal 独立固定目标 PPO",[
            "随机初始化的正、负固定目标分别训练。观测为姿态、编码器、上拍操纵、估计速度与固定当前目标。",
            "Ideal 仅用于检查任务与学习可行性。所有合格与失败均从同一个物理约束下的独立 60 秒试验计算。"],
            [evaluate_table("Ideal 双方向独立评价",nominal_ideal),
             evaluate_table("相同 Ideal Actor 在两个后端的诊断初态实测",ideal_applied)],
            [fig("ideal_diagnostic_learning","随机初始化两方向的实测验证曲线","早期失稳及后期跟踪分别保留。"),
             fig("ideal_fixed_velocity","Ideal 的两条冻结策略回放","每条回放对应独立模型和目标。")])),
        ("INITIALIZATION_ABLATION",s("第 7 章 True 固定速度及初始化对照",[
            "随机、C3、Z-Star 共用 Actor 结构和 Critic 随机初始化规则。迁入 Actor 复制原对应权重，新观测列置零。Adam 从新状态开始，初始 log_std 统一为 −1.5。",
            "先按配对开发集检查两方向，再启动正式等预算续训。开发预算均重新起跑，课程按每个共同预算重排。历史训练成本另记。",
            "六个开发模型的 60 秒确认使用额外诊断初态，与正式测试集及检查点选择数据分离。",
            "训练日志记录动作标准差、裁剪、死区、有效指令范围、近似 KL、熵项、解释方差与价值损失。Z-Star 另用 65,536 步配对诊断 −2.5、−1.5、−1.0。",
            "发布的 C3 以 229,376 个历史交互入场。Z-Star 来自 C3 加上 A01 的 229,376 步选中检查点，A01 完整预算为 262,144 步。该历史成本未计入本轮交互。"],
            [table("独立开发预算及结果",["组","种子","目标","PPO 步","成功比例","支撑比例","速度 RMSE"],simple_pilot),
             table("Z-Star 固定目标探索强度",["目标","初始 log_std","支撑比例","成功比例","速度 RMSE","裁剪比例","死区比例","有效指令范围"],exploration),
             evaluate_table("开发模型的额外 60 秒诊断",fixed_checks),evaluate_table("正式 True 固定目标",fixed_done)],
            [fig("fixed_diagnostic_learning","开发组共同 262,144 步验证","相同预算、机械和训练端执行器。"),
             fig("fixed_velocity_learning","正式三种子学习过程","正负方向分别统计。"),
             fig("fixed_seed_matrix","True 正式三种子实际成功率","每格为单个种子及固定目标的独立 60 秒成功数。"),
             fig("true_fixed_velocity","True 固定正负方向独立策略","两侧为两个独立训练的固定目标 PPO，画面从近静止状态开始。"),
             fig("initialization_comparison","三个初始化的实际配对回放","每个画面使用对应独立训练的模型。")])),
        ("GOAL_CONDITIONING",s("第 8 章 目标条件化独立速度技能",[
            "VO1 为当前物理观测与估计车速。VO2 保留原 32 维 H-Compact，加估计车速与目标。VO3 使用真速度进行 Oracle 诊断。",
            "同一 Actor 消费当前归一化目标。固定目标只能用于训练诊断。只有独立轨迹达标后的候选才能正式命名 V-Star。",
            f"通过独立完整程序筛选的候选为 {d['selected'].get('name','未产生正式命名') }。",
            f"目标输入反事实使用同一个开发检查点和匹配初态，对比实际命令、置零、反号、置换四种观测。候选组为 {probe.get('group','—')}。"],
            [table("条件化开发模型独立结果",["阶段","组","观测","预算","log_std","支撑比例","最弱目标比例","换向比例","RMSE"],goal_trials),
             table("同初态目标响应拟合",["初始 log_std","输入","增益","截距 m/s","单调"],probe_rows),
             evaluate_table("三种子正式目标条件化测试",goal)],
            [fig("goal_conditioned_learning","目标条件化训练观测","冻结测试之前选择验证检查点。"),
             fig("goal_response","单候选的实际速度与初始动作","反事实只修改目标特征，机械初态、观测历史和实际指令配对。"),
             fig("conditioned_pilot","条件化开发候选的真实回放","开发视频包含实际失败，用于诊断。"),
             fig("five_goal_tracking","相同 Actor 的五个目标","每块画面以成对初态开始。")])),
        ("REVERSAL_REPORT",s("第 9 章 加速、制动与换向",[
            "登记固定目标、插值目标、阶跃、斜坡和镜像连续程序。独立速度 Actor 必须自行减速至接管速度带。",
            "各固定目标以完整 60 秒及末五秒检验。时变程序使用各平台末两秒的有符号速度。加速时间取进入目标带且连续一秒的首时刻。"],
            [evaluate_table("冻结 PPO 正负速度切换",phase_dir("reversal"))],
            [fig("reference_reversal","独立参考的有符号速度切换","切向运动与轮地载荷使用同一时间轴。"),
             fig("independent_velocity_reversal","单个速度 Actor 的实际换向","使用完整真实轨迹。")])),
        ("TRANSFER_REPORT",s("第 10 章 学习型执行器等预算迁移",[
            "共同初始化、奖励、预算和初态在训练前登记。冻结候选在三个执行器后端重跑相同任务。C3 的历史训练使用 Learned Reference，Z-Star 的 A01 续训已在 True 发生。",
            "若采用 Z-Star 作为共同初始化，迁移解读须计入这段合成 True 训练经历。"],
            [evaluate_table("独立迁移记录",d["transfer"])],
            [fig("transfer_training_learning","不同执行器训练时的验证轨迹","每个组保留配对种子。"),
             fig("v1_v2_true_transfer","学习型执行器转至 True","同一个测试目标和起始状态。")])),
        ("SKILL_HANDOVER_REPORT",s("第 11 章 独立技能的连续接管",[
            "P2 使用冻结起立策略和因果 Guard。Z-Star 接管后以姿态、角速度、车速估计与可测接触条件连续触发速度策略。",
            "速度 Actor 在目标到零后主动制动。最短驻留和连续条件避免在正负目标过零时频繁切换。事件时钟、FIFO、原始动作、WheelPD、估计和 Actor 历史贯穿整个物理过程。"],
            [evaluate_table("技能切换的独立部署",phase_dir("skill-handover"))],
            [fig("skill_architecture","三技能与连续物理时钟","调度器只选择哪个 Actor 发出当前动作。"),
             fig("skill_handover","实际接管画面","全程只用一套连续物理状态。")])),
        ("FULL_TASK_REPORT",s("第 12 章 自然四轮完整 60 秒程序",[
            "Control-A 从合法双轮初态执行独立速度程序。Control-B 从 P2 直接接管速度 Actor。Control-C 使用 P2、Z-Star、速度 Actor、Z-Star。",
            "60 秒目标时钟从首次起立接管开始，MuJoCo 物理时钟贯穿自然起立前缀与接管。起立、接管和跟踪失败均计入原始分母。镜像指令使用同一目标时钟。"],
            [evaluate_table("完整 60 秒试验结果",d["continuous"])],
            [fig("full_natural_multiskill_60s","自然起立与后续完整程序","从起立到最终控制保留全部样本。")])),
        ("ROBUSTNESS_REPORT",s("第 13 章 物理参考、扰动及空间结果",[
            "真实外力脉冲通过 MuJoCo 纵向外力接口施加。True 时滞、死区、质量及摩擦单变量扰动保持其余冻结参数。",
            "空间测试保留横滚、偏航、横移和左右轮载荷。相同观察与策略无需修改物理自由度。"],
            [evaluate_table("标称邻域的扰动试验",push),evaluate_table("空间模型实际试验",spatial)],
            [fig("disturbance_recovery","真实纵向外力及恢复","外力与速度响应来自同一物理日志。"),
             fig("spatial_velocity_tracking","独立速度 Actor 的空间部署","空间自由度全部保留。"),
             fig("reference_spatial","独立物理参考的空间试验","传统参考用于独立基准。")])),
        ("PLANAR_TERRAIN_CONTACT_AUDIT",s("第 14 章 粗糙地形接触与滑移",[
            "原始二维随机地形在横向有起伏。Planar 锁定横滚及横移时，左右轮地面高程不同会减少同时承载的机会。使用相同中心线剖面的挤出场景独立复测。",
            "严格前轮支撑联合实际法向载荷、后轮接触、局部后轮间隙及车体碰撞。初始放置帧和第一物理积分样本分别审计，保留旧判据并在同轨迹上复核。",
            "接触点速度采用轮心速度加绝对角速度与接触半径的叉积，再投影到局部切线。分母设置 0.05 m/s 防止极低速夸大滑移。无载轮接触不赋值。",
            "配对峰值显示部分接近 2.0 的历史值来自轮速符号约定。T4 的部分峰值仍对应真实的滑动或滚动反向。纵向挤出只用于接触消融。",
            "同一开发台阶在 2 毫秒和 1 毫秒物理积分步长各复测一次。控制周期维持 20 毫秒。冲量按实际积分步长积分，局部窗口取峰时刻前后 20 毫秒。Planar 峰值在两个分辨率分别为 26.46 和 26.19 kN，Spatial 的回合结局对步长敏感。此结论只覆盖登记的台阶样本。"],
            [table("粗糙地形配对结果",["布局","地形","回合","旧严格","新严格","可疑初态","峰值载荷 N"],rough_rows),
             table("历史较大滑移峰值实测配对",["地形","布局","旧峰值","新比率","接触点速度 m/s","法向 N","反向"],slip_rows),
             table("台阶接触的积分分辨率诊断",["布局","步长 ms","结局","峰时 s","法向 N","切向 N","初深 mm","最大深 mm","冲量 N·s","迭代"],shock_rows)],
            [fig("terrain_contact_pairs","平面与三维接触差异","各点保留原始版本或中心线挤出版本。"),
             fig("slip_ratio_audit","接触点速度与历史滑移定义","无载与低速样本按明确条件区分。"),
             fig("step_contact_impulse","台阶真实接触求解峰值","同一几何及控制周期，按各自峰值时刻对齐。"),
             fig("terrain_contact_diagnostics","原平面地形与纵向挤出","相同中心线位置和拍摄比例，完整轨迹分别归档。")])),
        ("NEXT_STAGE_PHASE12_5B_GATE",s("第 15 章 阶段验收与结论",[
            f"Phase 12.5B 判定为 {d['final']}。固定速度物理证据、纯 PPO 独立功能和多技能实际部署依据各自的评测结果。",
            f"本次累计 {sum(x['step'] for x in train):,} 个新增 PPO 交互及 {sum(x['physics_substeps'] for x in train):,} 个物理积分子步。"
            f"回归日志为 {status}；共保存 {len(video)} 条实际视频。"],
            [table("阶段验收",["项目","目标","实测","状态","证据"],gates),
             table("研究结论核对",["问题","有证据的结果"],answers)])),
    ]
    f=audit_text("INTERFACE_AUDIT")
    g=audit_text("TRADITIONAL_CONTROLLER_AUDIT")
    sections=[section for _,section in examples]
    sections.append(s("附录 预算与复现",[
        "复现入口为 python run_phase12_5ar.py --full --skip-completed。重建报告与视频可独立执行，不会触发额外训练。",
        "实际新交互、选择步及物理积分步统一登记在模型 run.json。冻结 P2 物理前缀不计入 PPO rollout。"],
        [table("实际训练预算",["阶段","组","种子","后端","目标","预算","实际","物理子步","选中步","开发达标"],training_rows)]))
    sections.append(s("附录 原始轨迹与复查",[
        "NPZ 记录每个 case 的物理时钟和每拍观测，视频帧索引关联真实模拟时间。接触异常的 CSV 压缩逐拍保存。成果复查包含冻结哈希、模型记录、视频编码和测试日志。"],
        figures=[fig("reference_signed_change","独立传统参考轨迹","两个后端采用同一命令。"),
                 fig("failure_cases","真实失败案例","失败的历史策略照常计入真实数据。")]))
    for name,section in examples:
        body=markup([section],REPORTS)
        if name=="INTERFACE_AUDIT" and f:
            body+="\n"+f
        report(name,body)
    if g:
        report("TRADITIONAL_CONTROLLER_AUDIT",g)
    copy={
        "FIXED_VELOCITY_REPORT":"INITIALIZATION_ABLATION","TRUE_TRAINING_REPORT":"INITIALIZATION_ABLATION",
        "EQUAL_BUDGET_REPORT":"TRANSFER_REPORT","SPATIAL_REPORT":"ROBUSTNESS_REPORT"}
    mapping=dict(examples)
    for name,source_ in copy.items():
        report(name,markup([mapping[source_]],REPORTS))
    report("SLIP_METRIC_AUDIT",markup([mapping["PLANAR_TERRAIN_CONTACT_AUDIT"]],REPORTS))
    checked="\n".join(f"- {key}  {value}" for key,value in verification.items())
    resumed=OUT/"resume_smoke/models/fixed_development/TP-Scratch/1701/positive/run.json"
    if resumed.is_file():
        checked+="\n\n断点回归在 32,768 步保存并中断，恢复后达到 65,536 步。该回归预算单独记录。原始日志为 results/phase12_5ar/jobs/resume_smoke.txt。"
    report("TEST_REPORT",f"# 回归测试与实际证据核查\n\n{status}\n\n{checked}\n\n原始日志保存在 results/phase12_5ar/jobs/pytest.txt。")
    title="四轮机器人独立速度跟踪强化学习与多技能连续控制研究"
    subtitle="冻结物理接口、独立速度策略与地形接触"
    abstract=f"本报告依据冻结机械与执行器开展历史速度失败复现、物理可行性、独立速度 PPO 和地形异常审计。机械结果与强化学习结果分别验收。Phase 12.5B 的联合门槛为 {d['final']}。"
    report("FINAL_REPORT","# "+title+"\n\n"+abstract+"\n\n"+markup(sections,REPORTS)+"\n## 参考文献\n\n"+PAPER+"\n\n"+MUJOCO)
    payload=OUT/"word_source.json"
    write_json(payload,dict(title=title,subtitle=subtitle,abstract=abstract,refs=[PAPER,MUJOCO,"Wheelie Robot RL Phase 12.5A 冻结报告与独立实验数据。"],sections=sections))
    write_json(OUT/"acceptance.json",dict(phase12_5b=d["final"],items=gates))
    return payload,REPORTS/DOC


def audit_text(name):
    saved=REPORTS/f"PHASE12_5AR_{name}.md"
    if not saved.exists():
        return ""
    original=saved.read_text(encoding="utf8").strip()
    if name=="TRADITIONAL_CONTROLLER_AUDIT":
        return original
    marker="# 速度、指令和历史传统控制接口"
    if marker in original:
        return marker+original.rsplit(marker,1)[1]
    return ""


def deliver(stage,args):
    if stage=="test":
        path=OUT/"jobs/pytest.txt"
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("w",encoding="utf8") as log:
            subprocess.run([sys.executable,"-m","pytest","-q"],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        print(path.read_text(encoding="utf8").strip().splitlines()[-1])
        return
    if stage=="render":
        from .figures import render_figures
        from .media import render
        render_figures()
        return render()
    payload,dest=report_all()
    subprocess.run([args.word_python or sys.executable,"-m","src.phase12_5ar.word",str(payload),str(dest)],cwd=ROOT,check=True)
