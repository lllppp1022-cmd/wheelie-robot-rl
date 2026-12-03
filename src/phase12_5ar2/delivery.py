"""Compile the R2 research record from training manifests and independent evaluations."""
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

from ..phase12_5a.delivery_helpers import make_section as section, markup, table
from .common import BASELINE, GROUPS, MEDIA, MODELS, OUT, REPORTS, ROOT, SEEDS, config, read, record_paths, report, write_json
from .figures import FIG, data, render_figures

DOC = "四轮机器人渐进式目标条件化强化学习与速度技能协调研究报告.docx"
TITLE = "基于学习型执行器的四轮机器人动态平衡控制研究——预训练策略初始化与渐进式目标条件化强化学习"
REFERENCES = [
    "Lorentz P-J, Egli P, Jelavic E, et al. Heavy Metal Acrobatics: Learning Dynamic Control for Skid-Steer Loaders. Science Robotics, 2026. DOI 10.1126/scirobotics.aef0894. https://arxiv.org/html/2611.18365v1",
    "Schulman J, Wolski F, Dhariwal P, et al. Proximal Policy Optimization Algorithms. 2017. https://arxiv.org/abs/1707.06347",
    "Todorov E, Erez T, Tassa Y. MuJoCo: A physics engine for model-based control. IEEE/RSJ International Conference on Intelligent Robots and Systems, 2012. DOI 10.1109/IROS.2012.6386109.",
]
NAMES = ("BASELINE_FREEZE PARENT_REPRODUCTION POLICY_INITIALIZATION GOAL_INPUT_COMPATIBILITY CURRICULUM_DESIGN "
         "LOW_NOISE_PILOT 3X2_ABLATION_REPORT PARENT_RETENTION GOAL_CONDITIONING GOAL_RESPONSE REVERSAL_REPORT "
         "EQUAL_BUDGET_REPORT TRANSFER_REPORT SKILL_HANDOVER_REPORT FULL_TASK_REPORT ROBUSTNESS_REPORT SPATIAL_REPORT "
         "TEST_REPORT NEXT_STAGE_PHASE12_5B_GATE").split()


def number(x, digits=3):
    return f"{float(x):.{digits}f}" if pd.notna(x) else "无有效样本"


def pct(x):
    return f"{100*float(x):.1f}%" if pd.notna(x) else "无有效样本"


def count_rate(frame, metric="passed"):
    return f"{int(frame[metric].sum())}/{len(frame)}" if len(frame) else "未执行"


def fig(key, title, desc):
    return str(FIG/f"{key}.png"), title, desc


def tally(frame, keys, title, cols):
    if frame.empty:
        return table(title, cols, [])
    rows=[]
    for values, group in frame.groupby(keys,dropna=False,sort=True):
        values = values if isinstance(values,tuple) else (values,)
        rows.append([*values,count_rate(group),count_rate(group,"strict"),number(group.last_rmse.median(),4)])
    return table(title,cols,rows)


def stage_text(stage):
    record=read(OUT/"stage_status"/f"{stage}.json",{})
    if record.get("status")=="NOT RUN":
        return "NOT RUN。预登记的 True 单策略与三种子门槛尚未同时通过，后续试验未获放行。"
    if record.get("status")=="BLOCKED":
        return "BLOCKED。上游实验记录尚未满足本阶段的执行条件。"
    return "尚无本阶段独立评价记录。"


def facts():
    freeze=read(OUT/"freeze_manifest.json",{})
    parents=data("parent_reproduction/summary.csv")
    eq=data("goal_expansion/summary.csv")
    ledger=data("training_budget_ledger.csv")
    idx=data("ablation/seed_results.csv")
    scores=data("ablation/qualification.csv")
    retain=data("parent_retention/official.csv")
    fixed=data("constant_velocity/episodes.csv")
    dynamic=data("reversal/episodes.csv")
    independent=data("independent_full_task/episodes.csv")
    transfer=data("transfer/episodes.csv")
    natural=data("full_task/episodes.csv")
    nomination=read(OUT/"validation_nomination.json",{})
    group=nomination.get("group")
    seed=nomination.get("seed")
    current=(scores[scores.group.eq(group)].iloc[0] if len(scores) and group in set(scores.group) else None)
    candidate=idx[idx.group.eq(group)] if len(idx) else idx
    lines=(OUT/"jobs/pytest.txt").read_text(encoding="utf8",errors="replace") if (OUT/"jobs/pytest.txt").exists() else ""
    found=re.findall(r"[^\r\n]*\b\d+ passed\b[^\r\n]*",lines)
    test=found[-1].strip("= ") if found else "尚无完整回归结果"
    video=read(MEDIA/"manifest.json",[])
    if isinstance(video,dict):
        video=video.get("videos",video.get("items",[]))
    return locals()


def acceptance(d):
    f,p,e=d["freeze"],d["parents"],d["eq"]
    l,i,s,r=d["ledger"],d["idx"],d["scores"],d["retain"]
    a,b,c=d["fixed"],d["dynamic"],d["independent"]
    q=d["current"]
    group=d["group"] or "待登记"
    true_count=0 if l.empty else len(l[l["mode"].eq("formal")&l.actual_ppo_steps.eq(config()["training"]["formal"])])
    scope=len(f.get("files",{}))
    parent_ok=(len(p)==14 and p[p.selected].passed.ge(.8*p[p.selected].episodes).all()) if len(p) else False
    equal=len(e)==7 and e.observations.ge(1000).all() and (e.max_abs<1e-6).all() if len(e) else False
    core="PASS" if scope and parent_ok and equal else ("PARTIAL" if scope else "NOT RUN")
    evidence_a=f"{scope:,} 项哈希；7 份父检查点；最大误差 {e.max_abs.max():.2e}" if len(e) else f"{scope:,} 项哈希；兼容性记录待齐"
    panels=(len(a),len(b),len(c))
    complete=true_count==18 and len(r)==18 and len(i)==18 and panels==(2520,1440,540)
    b_status="PASS" if complete else ("PARTIAL" if true_count or any(panels) else "NOT RUN")
    g_c=("PASS" if q.single_actor else "FAIL") if q is not None else "NOT RUN"
    g_d=("PASS" if q.reliable else "FAIL") if q is not None else "NOT RUN"
    trans=d["transfer"]
    nat=d["natural"]
    sf=nat[nat.suite.eq("F")] if len(nat) else nat
    g_e="NOT RUN"
    e_actual=stage_text("transfer").split("。")[1] if not len(trans) else f"已有 {len(trans)} 条跨后端试验"
    if len(trans):
        transfer_gate=read(OUT/"transfer"/"acceptance.json",{})
        g_e=transfer_gate.get("status","PARTIAL")
        if transfer_gate:
            e_actual=transfer_gate.get("reason",e_actual)
    g_f="NOT RUN"
    f_actual=stage_text("full-task").split("。")[1] if not len(sf) else f"严格支撑 {count_rate(sf,'strict')}，联合成功 {count_rate(sf)}，最终五级 {count_rate(sf,'grade5')}"
    if len(sf):
        # Require documented continuity and actual policies as well as the rate thresholds.
        marks=read(OUT/"full_task"/"acceptance.json",{})
        g_f=marks.get("status","PARTIAL")
    g_g="PASS" if all(x=="PASS" for x in (core,b_status,g_c,g_d,g_e,g_f)) else "BLOCKED"
    def gate(letter,title,target,result,status,file):
        return [f"{letter}  {title}",target,result,status,file]
    rows=[
        gate("A","父策略与兼容","历史冻结，原任务复现，动作误差 <10⁻⁶",evidence_a,core,"goal_expansion/summary.csv"),
        gate("B","科研消融","六组 × 三种子，每组同预算，A–E 正式评价",f"{true_count}/18 完成预算，正式回合 {sum(panels):,}，保持记录 {len(r)}/18",b_status,"ablation/seed_results.csv"),
        gate("C","独立条件化","支撑≥90%，四个非零及零速各≥80%，切换与换向≥75%，完整≥70%，遗忘≤10个百分点",
             f"{group} 最弱非零 {pct(q.worst_target)}，换向 {pct(q.reversal)}，完整 {pct(q.full)}" if q is not None else "候选独立测试待齐",g_c,"ablation/qualification.csv"),
        gate("D","三种子可靠性","无种子在任一非零目标全败，最差完整率≥60%",
             f"{group} 最差种子完整率 {pct(q.worst_full)}" if q is not None else "候选独立测试待齐",g_d,"ablation/seed_results.csv"),
        gate("E","执行器迁移","三后端等预算；至少一种 Learned→True 可靠",e_actual,g_e,"transfer/episodes.csv" if len(trans) else "stage_status/transfer.json"),
        gate("F","完整技能协调","自然四轮连续支撑、速度程序、制动与最终高质量停稳",f_actual,g_f,
             "full_task/episodes.csv" if len(sf) else "stage_status/full-task.json"),
        gate("G","进入 12.5B","单策略、种子、迁移和自然接管同时通过","满足联合门槛" if g_g=="PASS" else "联合门槛尚未通过",g_g,"acceptance.json")]
    return rows


def report_all():
    d=facts()
    cfg=config()
    p,e,l,idx,r=[d[x] for x in ("parents","eq","ledger","idx","retain")]
    group,seed,q=d["group"],d["seed"],d["current"]
    freeze=d["freeze"]
    lin=read(OUT/"parent_lineage.json",{})
    candidates=lin.get("candidates",[])
    chosen=lin.get("selected",{})
    if not chosen and len(p):
        chosen={row.parent:next(c for c in candidates if c["parent"]==row.parent and c["parent_seed"]==row.parent_seed)
                for row in p[p.selected & p.split.eq("new")].itertuples()}
    arrays=d["fixed"],d["dynamic"],d["independent"]
    chosen_frames=[v[v.group.eq(group)] if len(v) else v for v in arrays]
    goals,dyn,program=chosen_frames
    nominal=f"{group}，代表性续训种子 {seed}" if group else "正式验证候选尚未登记"
    probe=read(OUT/"goal_response"/"candidate.json",{})
    fits=data("goal_response/fits.csv")
    classic=data("goal_response/classic_reference/summary.csv")
    gates=acceptance(d)
    stage_status={row[0][0]:row[3] for row in gates}
    actual_steps=0 if l.empty else int(l.actual_ppo_steps.sum())
    backends=d["transfer"]
    tech=read(OUT/"resources.json",{})
    nic=tech.get("cpu_info",{})
    device=nic.get("Name","未记录")
    corpus=len(freeze.get("files",{}))
    representative=f"验证集预先提名 {nominal}。独立评价覆盖全部六组，正式测试中各组的对照结果保留原有顺序。"
    sections={}
    evidence={}
    def add(key,title,paragraphs,tables=(),figures=(),sources=()):
        sections[key]=section(title,[p for p in paragraphs if p],tables,figures)
        evidence[key]=list(sources)
    meta=["项目复现近端策略优化（PPO）在两轮平衡状态下的速度跟踪。机器人质量为 20 kg，动作通过同一条非线性执行器与 WheelPD 链路驱动车轮。上阶段的固定速度策略在 ±0.20 m/s 合计成功 115/120 次，严格双轮支撑 120/120 次。目标改变后，同一个 Actor 能否产生合适的加速与制动，仍需单独验证。",
          "Lorentz 等在 5 吨滑移装载机上研究了执行器辨识与多技能控制。本项目沿用独立训练、目标速度跟踪和连续接管的研究思路。机械尺度、动作接口、课程与门槛均按本项目登记。全部结果来自 MuJoCo 仿真，True 指工程中冻结的高保真后端。"]
    intro=section("第 1 章 研究背景与问题",meta)
    add("BASELINE_FREEZE","冻结范围与试验边界",[
        f"以提交 {BASELINE} 为基线，核验 {corpus:,} 个历史文件的 SHA-256。清单继承 {freeze.get('older',0):,} 条既有记录，并与本轮覆盖的 {freeze.get('r_files',0):,} 个上一阶段文件去重。",
        "冻结范围涵盖机械参数、碰撞几何、P2 起立、C3 捕获、Z-Star 零速控制、正负速度父策略、WheelPD 与 V1/V2 学习型执行器。210 个开发地形及 42 个独立保留地形仅核对文件完整性。此次平地试验采用已登记的合法双轮初态。",
        f"本机 CPU 为 {device}，{nic.get('NumberOfCores','—')} 核、{nic.get('NumberOfLogicalProcessors','—')} 线程。训练使用 PyTorch {tech.get('torch','—')}、SB3 {tech.get('sb3','—')}、MuJoCo {tech.get('mujoco','—')}。四环境的吞吐量决定了默认向量环境数。"],
        [table("实测环境吞吐量",["环境数","控制步/s"],[[v['environments'],number(v['ticks_per_second'],1)] for v in tech.get("throughput",[])])],
        sources=["freeze_manifest.json","terrain_freeze_manifest.json","resources.json"])
    paired=[]
    if len(p):
        for (name,sid),z in p.groupby(["parent","parent_seed"],sort=False):
            h=z[z.split.eq("historical")].iloc[0]; n=z[z.split.eq("new")].iloc[0]
            paired.append([name,sid,f"{int(h.passed)}/{h.episodes}",f"{int(n.passed)}/{n.episodes}",f"{n.strict}/{n.episodes}",
                           number(n.rmse,4),number(n.bias,4),"选中" if n.selected else "候选"])
    add("PARENT_REPRODUCTION","三类父策略的能力复现",[
        "每个非零方向保留三个历史种子，按原验证集的严格支撑、联合成功和速度 RMSE 依次排序。选中父策略后才执行回放。每份权重分别在历史的 20 个初态和本阶段的 20 个配对初态上运行 60 秒。",
        "新初态结果是续训后保持量的分母。严格支撑要求从开始到终止持续满足冻结支撑条件。固定非零指令还要求末段误差、平均有符号偏差与姿态达标。"],
        [table("冻结权重在两套评测初态上的表现",["来源","父种子","历史通过","新组通过","新组支撑","RMSE m/s","偏差 m/s","选择"],paired)],
        [fig("r2_01","冻结三类父策略的 MuJoCo 同屏","三幅画面分别对应零速、正向和反向父策略，视频清单保存原始检查点与模拟时间。"),
         fig("parent_reproduction","父策略复现的联合成功率与速度轨迹","右图取每个选中父策略的新初态编号 0。固定目标用同色虚线标出。")],
        ["parent_reproduction/summary.csv","parent_lineage.json"])
    add("POLICY_INITIALIZATION","预训练策略与共同初始化",[
        "Z-Star 来自冻结的零速策略。V-Plus 与 V-Minus 来自上一阶段从 Z-Star 继续训练的固定速度 Actor。因此三种来源的历史成本不同。正式预算只计算本次续训交互，历史继承步数与父策略自己的训练预算另列。",
        "每份子策略复制两层 128 单元 Actor 与动作均值输出层。Critic 和 Adam 优化器重新初始化，各组采用相同初始 log_std。三个续训种子分别决定网络随机状态、目标采样和策略采样，它们共享同一个选中父权重。",
        "父权重的完整 SHA-256、来源路径、网络形状、动作分布、原始 log_std 和验证排序保存在谱系清单。"],
        [table("主实验所用的三个父 Actor",["父策略","历史种子","目标 m/s","父预算","选中步","此前继承步","观测维数"],
        [[v["parent"],v["parent_seed"],number(v["goal"],2),v["historical_budget"],v["selected_steps"],v["historical_inherited_steps"],v["observation_dim"]] for v in chosen.values()])],
        sources=["parent_lineage.json","formal_protocol.json"])
    add("GOAL_INPUT_COMPATIBILITY","第 3 章 目标输入的等价扩展",[
        "VO2 把 32 个 H-Compact 因果历史特征、估计车速 v̂/0.35 和当前目标 g/0.20 依次排列。速度单位均为 m/s。Z-Star 新增两列的权重置零。固定速度 Actor 保留车速估计列，并把原常目标在第一层的贡献加到偏置。",
        "设归一化后的父目标为 g₀，原目标列为 wɡ。令新偏置 b′ = b + wɡg₀，再将新目标列设为零。首轮更新前，各个目标输入下的动作均值等于父策略在原任务上的动作均值。",
        f"对七份父检查点共回放 {int(e.observations.sum() if len(e) else 0):,} 个真实观测。"+(f"最大动作均值差 {e.max_abs.max():.3e}，裁剪后的最大差 {e.clipped_max.max():.3e}。" if len(e) else "兼容性数据尚未齐备。")],
        [table("网络扩展前后的实测误差",["父策略","历史种子","观测数","维数","最大绝对差","平均绝对差"],[[x.parent,x.parent_seed,x.observations,f"{x.input_before}→{x.input_after}",f"{x.max_abs:.2e}",f"{x.mean_abs:.2e}"] for x in e.itertuples()])],
        [fig("equivalence","扩展前后动作的一致性","每列取相同真实观测上的最大绝对误差。虚线是预登记容差。")],
        ["goal_expansion/summary.csv","parent_lineage.json"])
    cur_rows=[]
    for j,(group_id,(parent,course)) in enumerate(GROUPS.items()):
        bounds=cfg["progressive"][parent] if course=="progressive" else [[-.2,.2]]*6
        cur_rows.append([group_id,parent,"渐进" if course=="progressive" else "直接",*[f"{a:+.2f} 至 {b:+.2f}" if a!=b else f"{a:+.2f}" for a,b in bounds[:5]]])
    add("CURRICULUM_DESIGN","第 4 章 直接与渐进目标课程",[
        "直接课程从起始步开放 ±0.20 m/s。渐进课程先保持父速度，再从邻近目标扩大到反方向。前五个阶段的父目标附加抽样概率固定为 25%。正向与反向渐进课程采用镜像边界，末段共享同一采样机制。",
        "各阶段起点依次为 0、32,768、65,536、131,072、196,608 和 262,144 步。第六阶段直到 524,288 步，所有组共同接受 262,144 步全范围训练。实际控制拍下的目标分布由 command_hist 计数，斜坡与阶跃均按真实持续时间计入。"],
        [table("各组前五个阶段的目标范围（m/s）",["组","父策略","课程","S0","S1","S2","S3","S4"],cur_rows)],
        [fig("curriculum","三种初始化对应的渐进范围","灰色虚线标注共同阶段的起点。点线表示直接课程的边界。"),
         fig("actual_curriculum","实际 PPO 交互经历的目标分布","每个子图含三个续训种子，每条曲线按该阶段实际控制步数归一化。")],
        ["formal_protocol.json","training_budget_ledger.csv"])
    def evidence_table(title,frame,columns):
        columns=[c for c in columns if c in frame]
        rows=[[number(v,3) if isinstance(v,float) else v for v in row] for row in frame[columns].itertuples(index=False,name=None)]
        return table(title,columns,rows)
    def refs(*names):
        return [fig(n,n,"图中数据来自本阶段归档的仿真记录。") for n in names if (FIG/(n+".png")).exists()]
    noise=data("training/exploration.csv")
    add("LOW_NOISE_PILOT","低探索强度的开发对照",["在开发种子 1701 上配对比较两种初始 log_std。四组各运行 65,536 个 PPO 交互，正式实验统一采用预登记值 −2.5。"],[evidence_table("开发检查点表现",noise,["group","log_std","step","best_at","support","reversal","rmse"])],refs("ppo_updates"))
    add("3X2_ABLATION_REPORT","三种父策略与两种课程",[representative],[evidence_table("各组实测比例",d["scores"],["group","strict","worst_target","switch","reversal","full","worst_full"])],refs("ablation","validation","gradients"))
    add("PARENT_RETENTION","父任务能力保持",["遗忘量等于父策略与续训策略在配对初态上的成功率之差，单位为百分点。负值代表提高。"],[evidence_table("各续训种子的保持结果",r,["group","seed","target","parent_rate","final_rate","forgetting_pp"])],refs("seed_results"))
    add("GOAL_CONDITIONING","独立固定指令与中间速度",[representative],[tally(goals,["suite","target"],"候选按指令汇总",["任务","目标","通过","支撑","RMSE"])],refs("intermediate"))
    add("GOAL_RESPONSE","目标输入反事实与动作响应",["在相同真实初态上替换 Actor 看到的目标。拟合使用末段实测速度，增益无量纲，截距单位为 m/s。"],[evidence_table("配对输入干预",fits,["intervention","direction","goal_count","gain","intercept","r2","max_abs_residual"])],refs("response"))
    add("REVERSAL_REPORT","主动加速、制动与换向",["每次换向全程使用同一 Actor。阶跃和斜坡分别计数，失败保留在分母。"],[tally(dyn,["suite","target","command_interpolation"],"候选动态程序",["任务","目标","指令","通过","支撑","RMSE"])],refs("mechanism"))
    add("EQUAL_BUDGET_REPORT","续训预算与后端配平",[f"实际归档 PPO 交互 {actual_steps:,} 步。父策略既有训练、冻结前缀和评价单独记账。"],[evidence_table("各阶段新增样本",l.groupby("mode").actual_ppo_steps.agg(["count","sum"]).reset_index() if len(l) else l,["mode","count","sum"])])
    for key,title,stage,frame in (("TRANSFER_REPORT","学习型执行器迁移","transfer",backends),("SKILL_HANDOVER_REPORT","独立技能连续接管","skill-handover",data("skill_handover/episodes.csv")),("ROBUSTNESS_REPORT","有限外力扰动","robustness",data("robustness/episodes.csv")),("SPATIAL_REPORT","空间模型评价","spatial",data("spatial/episodes.csv"))):
        add(key,title,[stage_text(stage) if frame.empty else f"共评价 {len(frame)} 个回合，联合通过 {count_rate(frame)}。"])
    add("FULL_TASK_REPORT","镜像六十秒完整速度程序",["通过须完成整条指令序列；各段连续记录，终段评价主动制动。"],[tally(program,["training_seed"],"候选的三种子结果",["种子","通过","支撑","RMSE"])])
    add("TEST_REPORT","回归验证与独立传统参考",[d["test"]],[evidence_table("配对传统控制实验",classic,list(classic.columns)[:7])])
    add("NEXT_STAGE_PHASE12_5B_GATE","验收结论与进入条件",["六个正式组的全部分母保留。三种续训种子共享对应父权重，结论仅涵盖当前建模条件。"],[table("正式验收",["项目","预定目标","实测结果","状态","证据"],gates)])
    def chapter(title,keys):
        members=[sections[key] for key in keys.split()]
        return section(title,[p for entry in members for p in entry["paragraphs"]],
                       [t for entry in members for t in entry["tables"]],
                       [f for entry in members for f in entry["figures"]])
    if len(fits):
        correct=fits[fits.intervention.eq("correct")].set_index("direction")
        zeros=fits[fits.intervention.eq("zero")&fits.direction.eq("all")].iloc[0]
        if {"all","negative","positive"}.issubset(correct.index):
            sections["GOAL_RESPONSE"]["paragraphs"].append(
                f"真实目标输入下的全范围增益为 {correct.loc['all','gain']:.3f}，截距为 {correct.loc['all','intercept']:+.4f} m/s。"
                f"锁定目标输入为零后增益为 {zeros.gain:.3g}。同一组物理初态上，正向增益为 {correct.loc['positive','gain']:.3f}，"
                f"反向增益为 {correct.loc['negative','gain']:.3f}。这些指标量化了目标输入对速度的作用及方向不对称性。")
    mech=data("goal_response/mechanism/transitions.csv")
    if len(mech):
        sections["REVERSAL_REPORT"]["tables"].append(evidence_table("真实接触与动作变化（前八段）",mech.head(8),
            ["task","goal","peak_pitch_change_deg","peak_command_delay_delta","peak_traction_N","wrong_direction_s","final_mean_speed"]))
    effects=data("ablation/paired_effects.csv")
    if len(effects):
        steps=effects[effects.factor.eq("curriculum")&effects.metric.isin(("full","reversal","fixed_rmse","forgetting_pp"))]
        sections["3X2_ABLATION_REPORT"]["tables"].append(evidence_table("渐进减直接的配对差值",steps,
            ["left","right","metric","seed42","seed73","seed2026","median"]))
        sections["3X2_ABLATION_REPORT"]["paragraphs"].append("每列差值对应同一续训种子。通过率差值为比例，速度误差为 m/s，遗忘差值为百分点。")
    if len(goals):
        for suite,block in goals.groupby("suite"):
            t=block.groupby("target").agg(success=("passed","sum"),count=("passed","size"),bias=("last_bias","median"),
                         rmse=("last_rmse","median"),grade5=("grade5","sum")).reset_index()
            sections["GOAL_CONDITIONING"]["tables"].append(evidence_table(f"{suite} 的末段误差与零速五级",t,list(t.columns)))
    sections["FULL_TASK_REPORT"]["figures"].extend(refs("independent"))
    sections["REVERSAL_REPORT"]["figures"].extend(refs("acceleration","reversal"))
    clips=d["video"]
    if clips:
        sections["NEXT_STAGE_PHASE12_5B_GATE"]["tables"].append(table("仿真回放",["编号","状态","文件"],[
            [v.get("category"),v.get("status"),v.get("file","—")] for v in clips]))
    ordered=[intro]
    for title,keys in (
        ("冻结动力学与父策略谱系","BASELINE_FREEZE PARENT_REPRODUCTION POLICY_INITIALIZATION"),
        ("目标输入的等价扩展","GOAL_INPUT_COMPATIBILITY"),("渐进与直接目标课程","CURRICULUM_DESIGN"),
        ("低探索强度 PPO","LOW_NOISE_PILOT"),("三种初始化的配对消融","3X2_ABLATION_REPORT EQUAL_BUDGET_REPORT"),
        ("父任务能力保持","PARENT_RETENTION"),("单 Actor 对目标的响应","GOAL_CONDITIONING GOAL_RESPONSE"),
        ("主动加速、制动与换向","REVERSAL_REPORT"),("跨执行器评价","TRANSFER_REPORT"),
        ("连续技能接管","SKILL_HANDOVER_REPORT"),("独立与自然起立的完整程序","FULL_TASK_REPORT"),
        ("传统参考、三维与扰动","TEST_REPORT ROBUSTNESS_REPORT SPATIAL_REPORT")):
        ordered.append(chapter(f"第 {len(ordered)+1} 章 {title}",keys))
    failures=(program[~program.passed] if len(program) else program)
    ordered.append(section("第 14 章 失败案例与研究局限",[
        f"正式候选的完整程序共有 {len(program)} 个独立回合，其中 {len(failures)} 个未同时满足所有条件。"
        if len(program) else "独立完整程序的正式结果尚待归档。",
        "姿态保持、速度误差与终段制动分别统计。梯度余弦仅反映对应训练批次；三个续训种子不足以刻画所有父策略之间的差异。"],
        [evidence_table("完整程序的失败样本（最多十个）",failures.head(10),["training_seed","case","reason","strict","independent_brake","last_bias"])],
        refs("independent","reversal")))
    ordered.append(chapter("第 15 章 验收与后续阶段进入条件","NEXT_STAGE_PHASE12_5B_GATE"))
    for k in NAMES:
        report(k,markup([sections[k]],REPORTS))
    report("FINAL_REPORT",markup(ordered,REPORTS))
    write_json(OUT/"acceptance.json",gates)
    write_json(OUT/"word_source.json",dict(title=TITLE,subtitle="渐进式目标条件化速度跟踪与独立技能协调",abstract=f"{representative} 新增 PPO 交互共 {actual_steps:,} 步。"+ "。".join(row[0]+" "+row[3] for row in gates),refs=REFERENCES,sections=ordered))


def deliver(stage,args):
    if stage=="render":
        from .media import render
        return render(args.skip_completed)
    if stage=="test":
        log=OUT/"jobs"/"pytest.txt"
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open("w",encoding="utf8") as out:
            subprocess.run([sys.executable,"-m","pytest","-q"],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,check=True)
        return
    from .common import atomic_csv
    archive=[]
    for path in sorted(OUT.glob("*/runs/*.csv")):
        if path.name.endswith((".windows.csv",".switches.csv")):
            continue
        rows=pd.read_csv(path)
        if "ticks" in rows:
            ticks=int(rows.ticks.sum())
            archive.append(dict(stage=path.parents[1].name,source=path.relative_to(OUT).as_posix(),
                                episodes=len(rows),control_ticks=ticks,balance_physics_substeps=10*ticks))
    if archive:
        atomic_csv(pd.DataFrame(archive),OUT/"independent_evaluation_cost.csv")
    render_figures()
    report_all()
    subprocess.run([args.word_python or sys.executable,"-m","src.phase12_5ar2.word",str(OUT/"word_source.json"),str(REPORTS/DOC)],cwd=ROOT,check=True)
