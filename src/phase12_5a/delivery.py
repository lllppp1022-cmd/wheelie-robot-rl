"""Produce traceable scientific reports and the Phase 12.5B gate from saved evidence."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from .common import MODELS, OUTPUT, REPORTS, ROOT, VIDEOS, report, write_json
from .delivery_helpers import figure, make_section, markup, table
from .figures import FIGURES, make, read

DOC = "四轮机器人零速技能固化与目标速度条件化强化学习研究报告.docx"
PAPER = "Lorentz 等. Heavy Metal Acrobatics: Learning Dynamic Control for Skid-Steer Loaders. Science Robotics (2026). https://arxiv.org/html/2611.18365v1"


def as_json(path, default=None):
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else default


def count(frame, feature):
    return f"{int(frame[feature].sum())}/{len(frame)}" if len(frame) else "—"


def number(value, digits=3):
    return f"{value:.{digits}f}" if pd.notna(value) else "—"


def rows_for(frame, columns, metrics):
    if not len(frame):
        return []
    return [[str(getattr(row,col)) for col in columns] + [str(metric(row)) for metric in metrics]
            for row in frame.itertuples()]


def read_training():
    records = []
    for path in sorted(MODELS.glob("*/*/run.json")):
        run = as_json(path)
        run["model_dir"] = str(path.parent)
        records.append(run)
    return pd.DataFrame(records)


def gates(history, equilibrium, deadzone, local, hist, expansion, pilot, zero, full, formal):
    a = history.query("mode == 'historical' and window_s == 60") if len(history) else history
    reproduced = len(a) == 40 and int(a.high_60.sum()) == 40
    b = all(len(x) for x in (equilibrium,deadzone,local,hist))
    d = zero.query("group == 'GT-True' and domain == 'true' and task == 'A'") if len(zero) else zero
    formal_zero = bool(len(d))
    if len(zero) and not len(d):
        d = zero.query("group == 'K1' and domain == 'true' and task == 'A'")
    final_zero = d if formal_zero or not len(zero) else zero.query("group == 'K1-final' and domain == 'true' and task == 'A'")
    e = read("constant-velocity/episodes.csv")
    f = full[full.condition.eq("nominal") & full.group.eq("GT-True")] if len(full) else full
    practice = pilot.get("advance",False)
    response = read("goal-response/local_actions.csv")
    used = bool(len(response) and (response.action - response.permuted_action).abs().max() > 1e-6)
    levels = final_zero.groupby("seed") if len(final_zero) else []
    d_pass = len(levels) == 3 and all(g.finished.mean() >= .9 and g.low_60.mean() >= .8 and g.high_60.mean() >= .7
                                       and g.v_rms.median() <= .05 for _,g in levels)
    d_partial = len(d)>0 and d.high_60.mean()>=.7
    limited = full[full.condition.eq("nominal") & full.group.str.startswith("GT") & full.group.ne("GT-True")] if len(full) else full
    formal_e = e[e.group.eq("GT-True") & e.task.eq("B")] if len(e) else e
    reversal = read("reversal/episodes.csv")
    rev = reversal[reversal.group.eq("GT-True")] if len(reversal) else reversal
    signs = formal_e.groupby("label").tracked.mean() if len(formal_e) else pd.Series(dtype=float)
    e_pass = len(signs) == 4 and signs.min() >= .8 and len(rev) and rev.tracked.mean() >= .75
    f_pass = bool(len(f)==90 and f.finished.mean()>=.9 and f.tracked.mean()>=.7 and f.groupby("seed").tracked.mean().min()>=.6)
    transfer = read("transfer/episodes.csv")
    main = transfer[transfer.group.isin(("GT-True","GL-V1","GL-V2"))] if len(transfer) else transfer
    g_pass = len(formal)==9 and len(main)>0 and main.groupby(["group","seed","domain"]).ngroups==27
    learned = main[main.group.isin(("GL-V1","GL-V2")) & main.domain.eq("true") & main.task.eq("D")] if len(main) else main
    learning_ok = bool(len(learned) and learned.groupby("group").tracked.mean().max() >= .7)
    gate_h="PASS" if all([reproduced,b,practice,used,d_pass,e_pass,f_pass,g_pass,learning_ok]) else "BLOCKED"
    status=[
        ["A 冻结与复现","历史检查点匹配，平面及三维复现",f"{count(a,'high_60')} 五级", "PASS" if reproduced else "PARTIAL","reproduce-z-star/episodes.csv"],
        ["B 稳态与执行器","长时扫描、动作、时滞、死区及历史",f"{len(equilibrium)} 个时域记录，{len(hist)} 个历史干预","PASS" if b else "PARTIAL","equilibrium-scan、deadzone-diagnostics"],
        ["C 目标条件化","初始化行为一致，有效的正负响应",f"初始输入扩展 {len(expansion)} 种，动作置换{'有变化' if used else '待验证'}","PASS" if practice and used else "PARTIAL" if len(expansion) else "NOT RUN","goal_expansion.json、goal-response"],
        ["D 零速保持","三种子支撑 ≥90%，四级 ≥80%，五级 ≥70%，RMS ≤0.05",f"选中五级 {count(d,'high_60')}，最终五级 {count(final_zero,'high_60')}","PASS" if d_pass else "PARTIAL" if d_partial else "FAIL" if len(d) else "NOT RUN","zero-regression/summary.csv"],
        ["E 小幅速度跟踪","四个固定目标各 ≥80%，切换 ≥75%",
         f"正式固定 {count(formal_e,'tracked')}，切换 {count(rev,'tracked')}" if len(formal_e) else
         f"开发 ±0.10 带符号成功率 {pilot.get('negative_narrow','—')} / {pilot.get('positive_narrow','—')}",
         "PASS" if e_pass else "FAIL" if pilot else "NOT RUN","pilot_gate.json、constant-velocity、reversal"],
        ["F 正式完整连续任务","支撑 ≥90%，联合 ≥70%，最差种子 ≥60%",
         (f"支撑 {count(f,'finished')}，联合 {count(f,'tracked')}" if len(f) else f"正式组无结果，试训组联合 {count(limited,'tracked')}"),"PASS" if f_pass else "FAIL" if len(f) else "NOT RUN","full-task/summary.csv"],
        ["G 等预算科研比较","共用权重，同预算三种子三后端",f"正式训练 {len(formal)}/9，迁移 {len(main)} 回合","PASS" if g_pass else "PARTIAL" if len(formal) else "NOT RUN","transfer/summary.csv"],
        ["H 进入 Phase 12.5B","零速、双向跟踪、迁移与完整任务共同达标",
         "达到本阶段登记门槛" if gate_h=="PASS" else "未达到登记的联合门槛",gate_h,"PHASE12_5A_NEXT_STAGE_PHASE12_5B_GATE.md"],
    ]
    return gate_h, status


def generate():
    history=read("reproduce-z-star/episodes.csv")
    equilibrium=read("equilibrium-scan/episodes.csv")
    local=read("actor-response/local_gradients.csv")
    deadzone=read("deadzone-diagnostics/episodes.csv")
    hist=read("history-sensitivity/summary.csv")
    ablation=read("observation_ablation.csv")
    zero=read("zero-regression/episodes.csv")
    full=read("full-task/episodes.csv")
    transfer=read("transfer/episodes.csv")
    robust=read("robustness/episodes.csv")
    spatial=read("spatial/episodes.csv")
    response=read("goal-response/local_actions.csv")
    constant=read("constant-velocity/episodes.csv")
    reversal=read("reversal/episodes.csv")
    training=read_training()
    formal=training[training.group.isin(["GT-True","GL-V1","GL-V2"])] if len(training) else training
    expansion=as_json(OUTPUT/"goal_expansion.json",[])
    audit=as_json(OUTPUT/"freeze_manifest.json",{})
    star=as_json(OUTPUT/"z_star_manifest.json",{})
    pilot=as_json(OUTPUT/"pilot_gate.json",{})
    test=(OUTPUT/"jobs/pytest.txt")
    test_text=test.read_text(encoding="utf-8-sig",errors="replace").strip().splitlines()[-1] if test.is_file() else "NOT RUN"
    video=as_json(VIDEOS/"manifest.json",[])
    gate, acceptance=gates(history,equilibrium,deadzone,local,hist,expansion,pilot,zero,full,formal)
    write_json(OUTPUT/"acceptance.json",dict(phase12_5b=gate,items=acceptance))
    fig=lambda n,title,explanation: figure(FIGURES,n,title,explanation)
    s=make_section
    near=[]
    if len(equilibrium):
        for (g,rng),d in equilibrium.query("mode == 'grid' and window_s == 120").groupby(["group","seed"]):
            near.append([g,rng,len(d),number(d.tail_speed.min(),4),number(d.tail_speed.max(),4),number(d.tail_speed_rms.median(),4)])
    prior=[]
    if len(history):
        view=history.query("group == 'A01' and seed == 2026").sort_values("window_s",na_position="first")
        view=view.drop_duplicates(["domain","task","mode","layout","case"],keep="last")
        for (domain,task,mode,layout),data in view.groupby(["domain","task","mode","layout"]):
            terminal=data[data.window_s.eq(60)]
            prior.append([domain,task,mode,layout,count(data,"high_60"),number(terminal.v_rms.median(),4)])
    influence=[]
    if len(deadzone):
        d=deadzone.query("group == 'A01' and seed == 2026").sort_values("window_s",na_position="first")
        d=d.drop_duplicates(["condition","task","case"],keep="last")
        for (case,target),p in d.groupby(["condition","task"]):
            terminal=p[p.window_s.eq(60)]
            influence.append([case,target,count(p,"high_60"),number(terminal.v_rms.median(),4),number(terminal.action_le_006.median(),3)])
    train_info=[]
    if len(training):
        for row in training.itertuples():
            train_info.append([row.group,row.seed,row.domain,row.observation,row.step,
                               row.physical_substeps,number(row.actor_goal_column,4)])
    zero_info=[]
    if len(zero):
        for (g, seed), data in zero.query("task == 'A' and domain == 'true'").groupby(["group","seed"]):
            zero_info.append([g,seed,count(data,"finished"),count(data,"low_60"),count(data,"high_60"),number(data.v_rms.median(),5)])
    from .training import score, summarize_validation
    consolidation = []
    for seed in (42,73,2026):
        folder = MODELS / "K1" / str(seed)
        checkpoints = {int(path.stem.rsplit("_", 1)[1]): summarize_validation(pd.read_csv(path), True)
                       for path in folder.glob("validation_*.csv")}
        if checkpoints:
            initial = min(checkpoints)
            final = max(checkpoints)
            selection = max(sorted(checkpoints), key=lambda step: score(checkpoints[step], True))
            consolidation.append([seed,selection,f"{checkpoints[initial]['grade5']:.0%}",
                                  f"{checkpoints[final]['grade5']:.0%}",number(checkpoints[final]["rms"],5)])
    tracking_info=[]
    if len(constant):
        for (g,t,label),d in constant.groupby(["group","task","label"]):
            tracking_info.append([g,t,label,count(d,"finished"),count(d,"tracked"),number(d.terminal_tracking_rmse.median(),4)])
    full_info=[]
    if len(full):
        for (group,label),d in full.groupby(["group","condition"]):
            full_info.append([group,label,count(d,"finished"),count(d,"strict_60"),count(d,"final_zero"),count(d,"tracked"),
                              number(d.v_rms.median(),4)])
    transfer_info=[]
    if len(transfer):
        for (g,domain,task),d in transfer.groupby(["group","domain","task"]):
            transfer_info.append([g,domain,task,count(d,"finished"),count(d,"tracked"),number(d.terminal_tracking_rmse.median(),4)])
    report_mechanism = read("mechanism/summary.csv")
    mechanism_rows = []
    if len(report_mechanism):
        for row in report_mechanism.query("dataset == 'full-task' and condition == 'nominal'").itertuples():
            mechanism_rows.append([row.group,row.phase,number(row.rmse,4),number(row.overshoot,4),
                                   number(row.wrong_direction_s,3),number(row.peak_pitch,3)])
    robustness_info=[]
    if len(robust):
        for (g,condition),d in robust.groupby(["group","condition"]):
            rec=d.get("goal_recovery_s",pd.Series(dtype=float))
            robustness_info.append([g,condition,count(d,"finished"),count(d,"tracked"),int(rec.notna().sum()),number(rec.median(),3)])
    boundaries=read("boundaries/summary.csv")
    boundary_info=[]
    if len(boundaries):
        for (condition,layout),d in boundaries.groupby(["condition","layout"]):
            boundary_info.append([condition,layout,count(d,"handover"),count(d,"finished"),count(d,"tracked")])
    checkpoint_probes=read("checkpoint-regression/summary.csv")
    spatial_info=[]
    if len(spatial):
        for (g,task,condition),d in spatial.groupby(["group","task","condition"]):
            spatial_info.append([g,task,condition,count(d,"finished"),count(d,"tracked")])
    hardware=audit.get("hardware",{})
    reports=[
        ("Z_STAR_REPRODUCTION", s("第 1 章 研究定位与 Z-Star 复现", [
            "原论文分别展示自主起立后平衡与连续速度跟踪。本阶段以 ±0.20 m/s 为目标范围，研究如何保留已取得的零速能力并由单个 Actor 响应纵向目标。",
            f"前序完整工程零速验收仍为 BLOCKED。本轮从 {audit.get('parent','—')} 复核 {len(audit.get('files',{}))} 个冻结文件，Z-Star 匹配历史轨迹记录的胜出检查点。",
            "历史自然初态独立复现后，再测试新的静止、双向移动与自然起立工况。原论文的真实设备与本项目 True 合成仿真属于不同验证对象。",
            f"环境为 {hardware.get('cpu','—')}，MuJoCo {hardware.get('mujoco','—')}，PyTorch {hardware.get('torch','—')}。"],
            [table("Z-Star 同一权重的直接部署",["后端","任务","初态集","布局","五级","速度 RMS"],prior)],
            [fig("successful_and_failed_actors","冻结成功种子与失败种子的相同自然初态","两条回放显示真实支撑、动作与实际速度。")])),
        ("EQUILIBRIUM_ANALYSIS",s("第 2 章 有限时域闭环工作点", [
            "对 −0.60 至 +0.60 m/s 的 13 个诊断初速分别生成合法滚动状态。测量 10、30、60、120 秒的末五秒均值与离散度。",
            "初始状态包含 WheelPD、执行器 FIFO、内部参考、策略历史及速度估计。续行速度签名只支持有限时域的经验性结论。"],
            [table("持续至 120 s 的速度范围",["组","种子","回合","最小 m/s","最大 m/s","RMS 中位"],near)],
            [fig("equilibrium_scan","初始速度与有限时域稳态","同后端轨迹揭示不同 Actor 的正负漂移和零速范围。"),
             fig("equilibrium_scan_end","带速初态的最后实际回放帧","两组均保留冻结动作与时间信息。")])),
        ("ACTOR_RESPONSE_ANALYSIS",s("第 3 章 Actor 输入梯度与执行器历史", [
            f"已记录 {len(local)} 组局部输入梯度样本。每个样本来自合法机械初态。单个输入的数学梯度、配对物理响应和闭环稳态分别解释。",
            f"执行器历史诊断共 {len(hist)} 个回合。正驱动、反驱动、零输入及换向序列由实际后端积分，随后使用同一个冻结 Actor。初始配对速度、俯仰和角速度差均随数据保存。"],
            figures=[fig("actor_response","动作均值及陀螺观测的局部梯度","梯度针对归一化传感输入。制动方向仍需在实际闭环中确认。"),
                     fig("history_sensitivity","真实前序动作对末窗速度的影响","交换之前的动作不会清零执行器历史。")])),
        ("DEADZONE_SENSITIVITY",s("第 4 章 死区与时滞干预", [
            "死区和绝对时滞按登记配置逐项变化。自然起立失败单独记录在接管之前。命令零附近占比与 FIFO 延迟后的有效命令分别计量。"],
            [table("Z-Star 单因素试验及完整回合末窗误差",["参数","任务","五级","速度 RMS","动作 |u|≤0.06 占比"],influence)],
            [fig("deadzone_delay","死区及滞后敏感性","图形展示冻结策略在有限独立条件下的变化。"),
             fig("deadzone_sensitivity","两条配对死区诊断回放","显示实际轮速参考和接触力，保留原物理限幅。")])),
        ("ZERO_CONSOLIDATION",s("第 5 章 零速技能固化与共同初始化", [
            "K0 保留原始 Z-Star。K1、K2、K3 分别在 True、V1、V2 替换后端，在相同公共检查点基础上用独立学习随机过程继续 PPO。",
            "自然起立继续运行同一冻结 P2。正式评测按固定轮地接触现状连续接管，并沿用四级、五级判据。冻结或回退到第 0 步时，成绩归于共同初始化。",
            f"共 {len(checkpoint_probes)} 个保存检查点完成独立 60 秒零目标抽查，覆盖静止、两种带速和两种实际动态前缀。相同策略权重在同一后端、同一续训种子下共享已实际计算的配对轨迹。"],
            [table("K1 三种子检查点选择与最后验证",["种子","选择步","初始五级","最终五级","最终 RMS m/s"],consolidation),
             table("独立自然任务零速回归",["组","种子","60 s","四级","五级","RMS m/s"],zero_info)],
            [fig("zero_regression","原始与固化策略的逐种子成绩","固定时间以完整独立初态为分母。")])),
        ("GOAL_CONDITIONING",s("第 6 章 目标速度条件化", [
            "原 32 维 H-Compact 只附加当前目标速度，可增加编码器和陀螺估计车速或 Oracle 真速度。新输入列全部从零开始，原有网络权重和动作分布复制。",
            "Actor 继续直接产生纵向操纵。任务调度器只改变目标，换向保留原物理时钟、执行器 FIFO、WheelPD 与观测历史。"],
            [table("扩展初始化",["模式","新列","最大动作差"],
                   [[r["mode"],r["new_input_columns"],number(r["max_initial_action_difference"],8)] for r in expansion])],
            [fig("goal_architecture","目标条件化推理与轮端控制","目标只作为观察量进入策略。闭环状态在目标变更时保持连续。"),
             fig("goal_response","同一状态下改变目标输入","动作反应与实际闭环跟踪能力分别度量。")])),
        ("CURRICULUM_REPORT",s("第 7 章 奖励与课程", [
            "奖励沿用 A01 的支撑、俯仰、角速度和动作平滑结构，将速度误差中心移到当前目标。仿真速度真值用于计算奖励。传感 Actor 使用独立的因果编码。",
            "按等预算推进零速、固定小幅速度、正负阶跃、斜坡换向和自然启动连续指令。逐次训练的采样计数与奖励项由 run.json 记录。"],
            [table("训练账本",["组","种子","后端","观测","PPO 步","积分步","目标列范数"],train_info)])),
        ("OBSERVATION_ABLATION",s("第 8 章 True 开发试训与观测对照", [
            "True 开发试训以带符号速度跟踪、零速末窗和支撑共同筛选。训练中最佳权重用独立验证选择，最终初态留作封存测试。若首轮开发试训未达门槛，GT2-G 进行一次有限补测，只将非零目标的速度误差代价加倍，原零目标奖励保持一致。"],
            [table("可测模式、Oracle 与 C3 开发对照",["组","观测","探索","±0.10","±0.20","切换","零速 RMS"],
                   rows_for(ablation, ("group","observation","exploration"),
                            [lambda r:number(r.narrow,2),lambda r:number(r.wide,2),lambda r:number(r.switching,2),lambda r:number(r.zero_rms,4)]))],
            [fig("training_progress","独立验证的训练过程","曲线同时检查小幅跟踪和零速保持。"),
             fig("goal_conditioned_learning","相同目标下的实际学习前后轨迹","采用初始和最后 checkpoint 的原始动力学回放。")])),
        ("TRUE_TRAINING_REPORT",s("第 9 章 固定速度和带符号的跟踪评分", [
            "固定 60 秒目标取末五秒计算 RMSE、偏差、方向和双轮支撑。设 N 为窗口采样数，速度误差的均方根为 RMSEᵥ = √[Σ(vₖ − v*ₖ)² / N]，速度单位为 m/s。换向和完整程序的短保持窗统一取末两秒。",
            "暂未进入正式三后端流程时，开发候选和独立传统控制仍可提供对照。逐组合标注训练组。"],
            [table("固定及插值目标",["组","任务","目标","支撑","跟踪","RMS 中位"],tracking_info)],
            [fig("low_speed_reversal","有符号的低速换向实测","显示相同 Actor 面对异号目标的瞬态与稳态响应。")])),
        ("TRANSFER_REPORT",s("第 10 章 迁移与零速遗忘", [
            "三后端的正式配置使用相同 Z-Star、PPO 预算、课程和测试初态。True 预训练作为这一比较的共同历史。",
            f"独立迁移记录 {len(transfer)} 条，其中正式成组的续训文件 {len(formal)} 份。逐种子报告联合、支撑及零速成绩。"],
            [table("迁移数据汇总",["组","后端","任务","支撑","联合","RMS"],transfer_info)],
            [fig("equal_budget_transfer","配对模型间真实迁移","仅在三个共同预算组均有实际权重时出具。")])),
        ("CONTROL_MECHANISM",s("第 11 章 主动加速、制动与传统对照", [
            f"短时变速评测记录 {len(reversal)} 条。原始轨迹保存目标、底盘速度、前后轮力、轮端力矩与接管时钟。",
            "俯仰瞬态与地面牵引力共同决定纵向加速度。持续有符号速度误差和发生真实换向可在同一时间轴检查。"],
            [table("完整程序按阶段统计的中位数",["组","阶段","RMSE m/s","过冲 m/s","错向 s","俯仰峰值 °"],mechanism_rows)],
            figures=[fig("full_task_mechanism","目标、实测速度、俯仰及切向力时序","正负目标与实际行为逐拍对齐。"),
                     fig("traditional_vs_ppo","同目标下的独立传统反馈与纯 PPO","传统反馈以独立基线运行。")])),
        ("FULL_TASK_REPORT",s("第 12 章 自然四轮 60 秒连续任务", [
            "接管前由冻结 P2 控制，后续目标时钟由同一 Actor 使用。连续 60 秒依次覆盖捕获、正向加速、制动、反向加速、换向和最后停稳，正式集合包括镜像命令。"],
            [table("正式与有限候选任务",["组","接管规则","支撑","严格","四级零速","联合","末窗 RMS"],full_info)],
            [fig("full_task","持续支撑与联合目标","联合成功包含有符号跟踪、真实换向及末窗零速。"),
             fig("full_natural_60s","自然接管与目标程序的实际帧","主要失败仍由冻结阈值判定，视频与同步日志提供具体例证。")])),
        ("ROBUSTNESS_REPORT",s("第 13 章 真实外力与执行器扰动", [
            "在记录时刻施加正负纵向外力。恢复时刻要求连续一秒处于目标速度带且保持双轮接触。时滞、死区与摩擦改变均单独记录。"],
            [table("有限扰动结果",["组","工况","支撑","联合","恢复次数","恢复 s 中位"],robustness_info),
             table("执行器、质量、质心与摩擦单因素边界",["工况","布局","接管","支撑","联合"],boundary_info)],
            [fig("external_disturbance","纵向扰动下的真实轨迹","实际外力在 MuJoCo 接口施加，日志保存真实作用时刻。")])),
        ("SPATIAL_REPORT",s("第 14 章 完整三维诊断", [
            "直接使用同一平面 Actor 处理完整空间模型。实验保留横滚、偏航、横移和左右轮独立接触。接管前后的结果分别记入分母。"],
            [table("三维有限试验",["组","任务","工况","持续支撑","跟踪"],spatial_info)],
            [fig("spatial_continuous","受测空间任务的实际画面","同步显示姿态及前后轴接触力。"),
             fig("recorded_failure","记录在案的失败对照","实测长期运动用于提示支撑判据的局限。")])),
        ("NEXT_STAGE_PHASE12_5B_GATE",s("第 15 章 实验结论与阶段验收", [
            f"Phase 12.5B 判定为 {gate}。冻结 Z-Star 的独立复现、共同初始化和开发候选的表现使用各自证据。",
            f"所有新增正式与开发训练累计 {int(training.step.sum()) if len(training) else 0:,} 个 PPO 交互及 {int(training.physical_substeps.sum()) if len(training) else 0:,} 个物理子步，含实时起立前缀。保存 {len(video)} 条真实回放。回归测试为 {test_text}。"],
            [table("正式验收",["项目","阈值","实际结果","状态","证据"],acceptance)])),
    ]
    budget_rows=[]
    if len(training):
        for row in training.itertuples():
            counts=row.program
            total=max(sum(counts.values()),1)
            budget_rows.append([row.group,row.seed,*[f"{counts.get(key,0)/total:.1%}" for key in ("zero","constant","switching","reversal","natural")]])
    appendix=s("附录 采样比例与复现入口", [
        "平地完整入口为 python run_phase12_5a.py --full --skip-completed。分段入口允许单独生成图表和报告。正式初态与 60 秒指令表保存在独立评测注册文件。",
        "从共用 Actor 继续训练时，每个续训种子独立采样。实时 P2 前缀物理积分计入总成本。对应课程训练时域以包含前缀的物理时间计量。",
        "阶段报告、检查点选取、初始文件摘要、失败轨迹及视频时间帧索引均在项目阶段目录。"],
        [table("实际训练目标回合比例",["组","种子","零速","固定","阶跃","换向","自然"],budget_rows)])
    all_sections=[section for _,section in reports]+[appendix]
    for name,section in reports:
        report(name,markup([section],REPORTS))
    copies = {
        "EQUAL_BUDGET_REPORT": ("TRANSFER_REPORT", "CURRICULUM_REPORT"),
        "ZERO_REGRESSION": ("ZERO_CONSOLIDATION",),
        "GOAL_RESPONSE": ("GOAL_CONDITIONING",),
    }
    contents=dict(reports)
    for name, names in copies.items():
        report(name,markup([contents[n] for n in names],REPORTS))
    report("TEST_REPORT", f"# 自动化回归与交付核查\n\n{test_text}\n\n测试日志为 results/phase12_5a/jobs/pytest.txt。")
    title="四轮机器人零速技能固化与目标速度条件化强化学习研究"
    subtitle="目标范围 ±0.20 m/s 的双轮动态控制"
    abstract=f"本报告给出 Z-Star 冻结复现、长时稳态与执行器诊断，以及带符号目标速度的纯 PPO 继续学习结果。历史检查点共复现 {len([r for r in prior if r[2]=='historical'])} 个布局对照。Phase 12.5B 验收判定为 {gate}。"
    report("FINAL_REPORT",f"# {title}\n\n{abstract}\n\n"+markup(all_sections,REPORTS)+"\n## 参考文献\n\n"+PAPER)
    sources=OUTPUT/"word_source.json"
    write_json(sources,dict(title=title,subtitle=subtitle,abstract=abstract,sections=all_sections,
                            refs=[PAPER,"Wheelie Robot RL Phase 12.4.4 冻结权重、公开评测与 SHA-256 基准。",
                                  "本研究原始轨迹、训练检查点、正式评测协议与地形开发独立数据。"]))
    return sources, REPORTS/DOC


def deliver(stage,args):
    if stage=="test":
        path=OUTPUT/"jobs/pytest.txt"
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("w",encoding="utf8") as log:
            subprocess.run([sys.executable,"-m","pytest","-q"],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        print(path.read_text(encoding="utf8").strip().splitlines()[-1])
        return
    if stage=="render":
        from .media import render
        make()
        render()
        return
    if (OUTPUT/"full-task/summary.csv").is_file():
        from .mechanism import summarize
        summarize()
    source,dest=generate()
    subprocess.run([args.word_python or sys.executable,"-m","src.phase12_5a.word",str(source),str(dest)],cwd=ROOT,check=True)
