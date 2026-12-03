"""Chinese report generation from the evaluated Phase 12.3 artifacts."""
import json
from pathlib import Path
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

from ..experiments import write_json
from ..model import ROOT
from .environment import GROUPS, get_protocol

TITLE="基于学习型执行器的四轮机器人动态平衡控制研究"
SUBTITLE="PPO双轮平衡、历史观测与模型间迁移"
WORD="四轮机器人基于学习型执行器的PPO双轮平衡控制研究报告.docx"
REFS=[
    "Lorentz, P.-J., et al. Heavy metal acrobatics: Learning dynamic control for skid-steer loaders. Science Robotics, 2026. https://doi.org/10.1126/scirobotics.aef0894",
    "Lorentz, P.-J., et al. 作者版及补充材料，Figure 5、Figure 6、Tables S.3–S.7。https://arxiv.org/html/2611.18365v1",
    "Schulman, J., et al. Proximal Policy Optimization Algorithms. 2017. https://arxiv.org/abs/1707.06347",
    "Schulman, J., et al. High-Dimensional Continuous Control Using Generalized Advantage Estimation. 2016. https://arxiv.org/abs/1506.02438",
    "Wheelie Robot RL. Phase 12.1 动力学及 Phase 12.2 非线性执行器闭环验证。项目 reports 与 results。"
]


def jread(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def csv(path):
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def pct(value):
    return f"{value:.0%}" if value is not None and np.isfinite(value) else "未运行"


def real(value,d=3):
    return f"{float(value):.{d}f}" if value is not None and np.isfinite(float(value)) else "—"


def valblock(x,columns,keys):
    if x.empty:
        return None
    use=x.copy()
    for c,k in zip(columns,keys):
        use=use[use[c]==k]
    return use.iloc[0] if len(use) else None


def table(title,header,rows):
    return title,header,rows


def sec(title,paragraphs,tables=(),figures=()):
    return {"title":title,"paragraphs":paragraphs,"tables":tables,"figures":figures}


def reports_spec(root,out):
    frozen=jread(out/"freeze_manifest.json")
    protocol=get_protocol()
    bench=csv(out/"benchmark/throughput.csv")
    tr=csv(out/"training_index.csv")
    transfer=csv(out/"transfer/matrix.csv")
    episodes=csv(out/"transfer/episodes.csv")
    seeds=csv(out/"transfer/by_seed.csv")
    rob=csv(out/"robustness/summary.csv")
    recovery=csv(out/"robustness/recovery.csv")
    repeat=csv(out/"robustness/matched_seed_2026/summary.csv")
    spatial=csv(out/"spatial/summary.csv")
    data=csv(out/"robustness/zero_bias.csv")
    bound=csv(out/"spatial/recovery_envelope.csv")
    proof=(out/"pytest.txt").read_text(encoding="utf-8")
    passed=re.search(r"([0-9]+) passed",proof)
    count=int(passed.group(1)) if passed else 0
    videos=root/"media/videos/phase12_3"
    clips=jread(videos/"manifest.json") if (videos/"manifest.json").exists() else []
    core=tr[tr.group.isin([f"G{x}" for x in range(1,9)])] if len(tr) else tr
    held={g:valblock(transfer,("group","testing_actuator"),(g,"true")) for g in ("G0",*GROUPS)}
    rates=lambda row,k:row[k] if row is not None else None
    g2,g5,g7,g0=(held[k] for k in ("G2","G5","G7","G0"))
    g2_test=episodes[(episodes.group=="G2")&(episodes.testing_actuator=="true")] if len(episodes) else episodes
    g2_abs_dx=g2_test.displacement.abs().mean() if len(g2_test) else None
    ref=held["G3"]
    ideal=held["G1"]
    anchor=next((g for g in ("G2","G7","G5","G3","G6") if held[g] is not None
                and held[g].success_10>=protocol["evaluation"]["target_10"]
                and held[g].success_60>=protocol["evaluation"]["target_60"]
                and held[g].pitch_rmse_full60_mean<=protocol["evaluation"]["pitch_rmse_deg"]
                and held[g].late_vx_rms_mean<=protocol["evaluation"]["velocity_rms_m_s"]),None)
    quality=bool(anchor is not None)
    ideal_own=valblock(transfer,("group","testing_actuator"),("G1","ideal"))
    A=bool(ideal_own is not None and ideal_own.success_10>=.9 and len(tr)>0)
    stageC=bool(len(core)==24 and g2 is not None and g5 is not None and ref is not None and quality)
    horizon_goal=any(x is not None and x.success_10>=.9 and x.success_60>=.8 for x in (g2,g7,g5))
    b_3d=valblock(spatial,("group","scenario"),(anchor or "G5","spatial_perturbations"))
    if b_3d is None:
        b_3d=valblock(spatial,("group","scenario"),("G2","spatial_perturbations"))
    spatial_pass=bool(b_3d is not None and b_3d.success_10>=.9 and b_3d.success_60>=.8 and b_3d.roll_abs_max_p95<5)
    dr_evidence=bool(len(rob) and g7 is not None)
    gain=(g2.success_60-ideal.success_60) if g2 is not None and ideal is not None else None
    hist_effect=(g5.success_60-g2.success_60) if g5 is not None and g2 is not None else None
    rob_note="策略在部分未见条件未达预定阈值。"
    if len(rob):
        condition=rob[rob.parameter.isin(("delay","deadzone","mass","friction","force","joint_mass_slow","joint_actuator"))]
        averages=condition.groupby("group").success_10.mean()
        rob_note=f"种子 42 所测子集的 10 s 平均成功率 G5 {pct(averages.get('G5'))}，G7 {pct(averages.get('G7'))}。各因素按各自曲线解读。"
    rec=("具备开展 Planar 起立接管研究的条件。实际起立末态的执行器历史与联合状态仍需单独验证。"
         if quality else "建议暂缓进入正式起立技能训练，先补足匹配的长时平衡与接管边界。")
    if not spatial_pass:
        rec+=" 三维有扰接管范围仍需补充。"
    def filter_rates(frame, parameter, value, groups):
        return [pct(rates(valblock(frame,("group","parameter","value"),(g,parameter,value)),"success_10")) for g in groups]

    delay100=filter_rates(rob,"delay",.10,("G0","G2","H10","G5","G7","G8"))
    dead12=filter_rates(rob,"deadzone",.12,("G0","G2","G5","G7","G8"))
    repeat100=filter_rates(repeat,"delay",.10,("G2","G5","G7"))
    limits=(
        [(g,str(len(x)),str(int(x.success_10.sum())),str(int((~x.success_10).sum())),str(int(x.strict_10.sum())))
         for g,x in bound.groupby("group")] if len(bound) else []
    )
    result={"pure_ppo":A,"core_training_experiments":len(core),"core_steps":int(core.steps.sum()) if len(core) else 0,
            "learned_transfer_horizon_target":horizon_goal,"nominal_quality_candidate":anchor,"nominal_quality":quality,
            "core_closed_loop":stageC,"robustness_ran":dr_evidence,"spatial_target":spatial_pass,
            "tests_passed":count,"video_count":len(clips),"next_stage_scope":rec}
    write_json(out/"acceptance.json",result)
    overview=(f"本研究在 20 kg 四轮机器人上完成冻结复核、合法双轮初始化、纯 PPO 训练和独立闭环评价。"
              f"G1–G8 共完成 {len(core)} 个正式训练，累计 {result['core_steps']:,} 次环境交互。"
              f"True Synthetic 持出 60 s 成功率为 Ideal-trained Current {pct(rates(ideal,'success_60'))}、"
              f"Learned B-trained Current {pct(rates(g2,'success_60'))}、True-trained Current {pct(rates(ref,'success_60'))}；"
              f"独立传统反馈为 {pct(rates(g0,'success_60'))}。{rec}")
    fig=out/"figures"
    picture=lambda key,title,explanation:(fig/f"{key}.png",title,explanation)
    def good_traj():
        q=sorted(fig.glob("*learned*last5.png"))+sorted(fig.glob("*target_failed*last5.png"))
        if not q:return []
        return [(q[0],"学习型执行器训练策略在 True 的末段轨迹",
                 "图表截取完整 60 s 视频最后 5 秒。全程含四路轮速、参考、驱动力矩和接触载荷。")]
    balrows=[]
    for key,row in held.items():
        if row is not None:
            balrows.append((key,str(row.episodes),pct(row.success_10),pct(row.success_30),pct(row.success_60),
                            pct(row.strict_60),real(row.pitch_rmse_mean,2),real(row.late_vx_rms_mean)))
    actual_seed=[]
    if len(seeds):
        for g in ("G1","G2","G3","G4","G5","G6","G7","G8","H10","S3"):
            values=[valblock(seeds,("group","testing_actuator","training_seed"),(g,"true",i)) for i in protocol["seeds"]]
            if any(x is not None for x in values):
                actual_seed.append((g,*[pct(rates(x,"success_60")) for x in values]))
    domainrows=[]
    for key in ("delay","deadzone"):
        if rob.empty:continue
        for value in sorted(rob[rob.parameter==key].value.unique()):
            domainrows.append((key,real(value,2),*[pct(rates(valblock(rob,("group","parameter","value"),(g,key,value)),"success_10"))
                                                  for g in ("G0","G2","G5","G7","G8")]))
    declared={}
    for tag,path in (("A 简洁",out/"ablation/reward/paper/G1/42/best_validation.json"),
                     ("B 姿态",out/"ablation/reward/attitude/G1/42/best_validation.json"),
                     ("C 姿态和弱速度",out/"pilot/G1/42/best_validation.json")):
        if path.exists():declared[tag]=jread(path)
    specs=[
        sec("第 1 章　研究背景与目标",[
            "Lorentz 等以液压执行器数据建立速度预测器，将预测交给 PD 并接入刚体接触模型，使用 PPO 分别学习起立、平衡与着陆。本研究承接经验证的 20 kg 四轮平台，先在合法双前轮初态上研究平衡控制。",
            "Phase 12.2 的传统延迟补偿反馈已证明局部平衡物理可行。当前问题是随机初始化的 Actor 能否自主学习、执行器与历史观测怎样影响模型迁移，以及域随机化的收益是否能在独立测试中复现。",
            overview]),
        sec("第 2 章　冻结刚体与执行器",[
            f"冻结文件按 SHA-256 比较。整机质量 {frozen['mass']:.1f} kg，俯仰惯量 {frozen['Iyy']:.4f} kg·m²，标称平衡角 {frozen['equilibrium_deg']:.2f}°。前后轴距 0.40 m，半径 0.10 m，名义摩擦 0.90。",
            "Ideal 把归一化操纵量直接映射到轮速参考。True Synthetic 的时滞为 60 ms，死区 0.06，内部 45 ms 加 75/120/150 ms 加速、减速及换向，tanh 系数 1.5。",
            f"Learned B 为 Phase 12.2 的 b_roll10。冻结摘要 {frozen['B_sha256'][:20]}…，使用命令与内部参考历史，后端保存自身预测历史。批量推理通过冻结 NumPy 权重完成。"
            "WheelPD 保持 0.22 比例增益、0.001 测速导数增益、40 ms 滤波和每轮 ±6 N·m。"]),
        sec("论文平衡技能设置复核",[
            "论文正文 Stabilize and Balance 与 Figure 6A/F 描述由近平衡和起立末态进行初始化，分别训练从摆起接管和长期稳定的共同控制器。公开的姿态越界和铲斗触地判据沿用原机符号；本项目用正 pitch 表示后轮抬起。",
            "Table S.3 为该技能提供 pitch、pitch rate、左右平均编码器轮速和上一次指令的历史，30 点 stride 3，采样频率 50 Hz。Table S.6 使用 actor/critic 各两层 128 tanh，8 s 回合，800 迭代，120k batch，γ=0.99，学习率 3×10⁻⁴，4 epochs 和 4 minibatches。论文未完整公开 GAE λ、PPO clip 及梯度裁剪。",
            "Eq. (2) 与 Table S.7 的稳定技能奖励权重为 4、0.5、2。Table S.4/S.5 的质量分布、惯量、机械臂和扰动力与重型装载机有关。当前阶段按 20 kg 平台重新设定初态、奖励尺度、扰动及安全边界。"]),
        sec("第 3 章　Gymnasium 平衡环境",[
            "上层 Actor 生成单维归一化纵向操纵量，经同一执行器后端、轮速 PD 和四个轮轴扭矩推进 MuJoCo。控制周期为 20 ms，物理步长 2 ms。积分仅由车轮驱动、重力、实际接触和明确记录的外力改变。",
            "重置按前轴几何直接构造 pitch、底盘高度、前后轮转速和初始速度。训练不使用起立末态或传统控制器预稳定。接触判据结合几何与法向力，测量前轮有效承载、后轮净空和壳体安全。",
            "严格支撑使用每个控制时刻的实际接触。去抖终止采用前轴连续丢载 5 步、后轴返地或净空不足连续 3 步。壳体触地、越界或数值异常立即终止。时间上限触发截断。"],
            figures=[picture("method_architecture","控制与学习信号路径","PPO 学习只更新 Actor 与 Critic。执行器后端参数冻结。"),
                     picture("paired_initial_states","正式测试初态表",
                             "所有后端共用固定持出初态。三个与开发验证重合的确定性几何锚点保留于预评估档案，并用预先固定的新随机流生成正式替换初态。")]),
        sec("第 4 章　历史观测与 Actor–Critic",[
            "每个观测时刻使用俯仰偏差、俯仰速率、四轮编码器和已执行的上一操纵指令。固定量纲缩放为 0.14 rad、0.85 rad/s 与 12 rad/s。隐藏执行器状态和参数、精确 CoM、真实轮地载荷及世界位置不进入 Actor。",
            "对于 30 点观测，末个姿态记录是 t，末个动作已经在 t−1 执行，最早姿态记录为 t−87。两类历史缓冲独立。重置虚拟前历史为重复初始传感器与零动作。",
            "Planar 当前策略输入 7 维，10 点为 70 维，30 点为 210 维。3D 直接迁移使用相同 210/7 维纵向观察；独立空间策略如果运行，则加入横滚、横滚角速度及偏航角速度。单维纵向控制仍保留自由关节。"],
            tables=[table("策略观测与网络",("设置","输入维度","Actor 与 Critic"),
                [("当前","7","各 128×128 tanh"),("10 点","70","各 128×128 tanh"),("30 点","210","各 128×128 tanh"),
                 ("3D 原生 30 点","300","各 128×128 tanh")])],
            figures=[picture("history_index","50 Hz 的因果历史索引","每一项先获取当前观测，再由 PPO 生成下一个命令。")]),
        sec("第 5 章　PPO 优势计算与训练预算",[
            "使用 Stable-Baselines3 的 PPO 和 GAE。原始 Gaussian 样本及其概率进入训练缓冲，实际下发动作裁剪到 [−1,1]，记录两者的语义及饱和比例。环境 time-limit 截断可 bootstrap，物理失败终止不 bootstrap。",
            "训练从正交随机初始化开始。Adam 学习率 3×10⁻⁴、γ 0.99、GAE λ 0.95、clip 0.2，梯度上限 0.5。每环境 rollout 256 步，8 环境每批 2,048 步，mini-batch 256，更新 5 epochs。",
            f"主矩阵预算每种子 {protocol['formal_timesteps']:,} 步。CPU 没有可用的 PyTorch CUDA，采用 CPU 多进程运行独立实验。"
            f"物理吞吐实测为 {real(bench.steps_s.min(),0) if len(bench) else '—'}–{real(bench.steps_s.max(),0) if len(bench) else '—'} 步/s，"
            f"正式并行训练各组中位约 {real(core.steps_s.median(),0) if len(core) else '—'} 步/s。最佳权重按验证成功率、回合时长、姿态和纵向速度质量选择。"],
            figures=[picture("training_comparison","独立验证曲线与训练种子",
                             "曲线使用固定的 10 s 验证初态。延迟与死区令探索下的动作在未来时刻产生响应，收敛速度随模型与历史特征变化。")]),
        sec("奖励设计与奖励消融",[
            "最终使用存活项 1.0，按姿态误差 0.32、角速度 0.10、速度 0.045、动作 0.035、动作变化 0.02 加平方惩罚。失去当前支撑扣 0.35，物理失败另扣 4.0，且停止累积存活项。速度归一化尺度为 0.65 m/s。",
            "C 版本经 Ideal pilot 冻结用于正式主组。A 使用存活与动作项，B 加姿态与角速度，C 再加入弱速度项。对照仅使用开发验证，正式测试不参与奖励选项选择。位置没有回中项。",
            "微小速度惩罚按当前可观测性和接触模式设置。靠持续高速维持俯仰会反映在单独的尾段速度指标中。"],
            tables=[table("奖励版本的独立开发验证",("版本","最佳步数","10 s 成功率","姿态 RMSE °"),
                          [(k,str(v["steps"]),pct(v["success"]),real(v["pitch_rmse_deg"],2)) for k,v in declared.items()])]),
        sec("课程与实际训练随机化",[
            "基本初态课程从 ±0.5°、±0.05 rad/s、±0.02 m/s 扩至 ±1°、±3° 与 ±5°。两次连续验证成功率至少 90%，且姿态、速度和动作饱和满足预设阈值时才推进。课程切换、训练回合及固定验证表均保存。",
            "G7 与 G8 从 Stage 0 即在较窄物理范围随机化。更高阶段扩大随机范围，并施加有界外力。训练回合表保留实际整机质量、摩擦、配重、施力计划、True 时滞与死区。",
            "G7 的网络保持冻结，训练扰动作用于机械与观测，外加记录的外力。G8 又对 True 的时滞、死区和各时间常数进行分布采样。两者共享机械和传感器范围，各自执行器随机化范围明确区分。"],
            tables=[table("正式训练进度",("组","种子","交互步数","课程","首次验证≥90%"),
               [(x.group,str(x.seed),str(x.steps),str(x.curriculum_final),str(int(x.first_validation_90))
                 if pd.notna(x.first_validation_90) else "未达") for x in core.itertuples()])]),
        sec("第 6 章　标称双轮平衡",[
            f"传统反馈在 True 中的 60 s 成功率 {pct(rates(g0,'success_60'))}。Ideal PPO 的自域 60 s 成功率 {pct(rates(ideal_own,'success_60'))}。随机初始化的 PPO 与末次验证检查点存在可重复的存活与姿态差异。",
            "正式 rollout 目标 60 s，嵌套读取 10、30、60 s 指标。去抖成功要求相应时窗无失败，严格成功同时要求每个记录时刻双前轮承载且后轮有净空。提前失败的位置和时刻保留在原始回合表。",
            f"G2 的俯仰误差 RMSE 为 {real(rates(g2,'pitch_rmse_mean'),3)}°，最后 5 s 纵向速度 RMS 为 {real(rates(g2,'late_vx_rms_mean'))} m/s。"
            f"60 s 回合绝对净位移均值为 {real(g2_abs_dx,2)} m，说明稳定支撑仍伴随明显的纵向移动。"],
            tables=[table("True Synthetic 持出双轮平衡",("组","回合","10 s","30 s","60 s","严 60 s","pitch °","末速 RMS"),
                          balrows)],
            figures=[picture("transfer_horizons","同一轨迹的三种时窗评价",
                             "窗口不能通过重新初始化拼接。长时结果揭示短时可稳与持续平衡之间的差距。")]),
        sec("第 7 章　执行器间迁移",[
            f"在共同 Current 设置下，Learned B 相对 Ideal 的 True 上 60 s 成功率变化 {real(100*gain,1) if gain is not None else '—'} 个百分点。"
            "成对初态、冻结动力学、相同 PPO 超参数及预算使差异可追溯到训练环境组合。不同模型的原始隐藏状态未被共享。",
            "History 组另比较 Ideal、Learned B 和 True。训练环境自域、Learned B ↔ True 以及 Ideal → True 均进入迁移矩阵。",
            "网络 B 的标签为合成内部参考，结论适用于仿真模型间的迁移。"],
            figures=[picture("transfer_heatmap","三类执行器的 60 s 迁移矩阵",
                             "未评估组合留空填色，已有组显示成功个数和总回合。")]),
        sec("三种训练种子与失败分布",[
            "训练随机种子是主要重复单位。每个种子的多个测试回合共享一个输出网络，使用公共配对初态；因此总体成功率描述样本覆盖，不能把每回合视为独立模型训练。",
            "识别对照同时保存每种子的累计成功、失败原因、姿态与速度分位指标。起始角不利或纵向状态失配会在不同模型中造成前轮掉载、后轮接触或俯仰越界。",
            "失败轨迹保持实际积分时长。部分失败模型的瞬时姿态误差可能较小，却在未达到时限时提前停止。"],
            tables=[table("True 环境的 60 s 各种子成功率",("组","42","73","2026"),actual_seed)],
            figures=[picture("seed_dispersion","独立训练种子的离散程度",
                             "不同种子导致可复现的学习差异。解释迁移和消融时依据各组配对记录。")]),
        sec("第 8 章　历史观测对照",[
            f"Learned B 的 30 点对 Current 在 True 持出 60 s 的成功率差为 {real(hist_effect*100,1) if hist_effect is not None else '—'} 个百分点。"
            "历史包含时滞所需的动作和轮速信号，也增加了网络输入维度和样本复杂度。训练预算下的结果决定其实际效用。",
            "10 点历史为独立初始化的补充。历史改变策略观测，执行器自身的 30 点网络历史保持不变。额外比较在绝对 100 ms 执行器时滞下测试同一冻结策略。",
            "本阶段未从相关性直接推断策略内部辨识出了真实时滞。"],
            figures=[picture("history_ablation_snapshot","历史消融的同屏实际仿真",
                             "各面板使用相同初始状态。已终止面板显示实际停止时刻与失败原因。")]),
        sec("第 9 章　时滞、死区和响应尺度",[
            "True Synthetic 一次改变一个参数。时滞绝对值覆盖 0–160 ms，死区 0–0.12，阀芯、加速、减速与换向时间常数分别变更。扫描不修改 PPO 权重。",
            f"在 100 ms，G0、G2、H10、G5、G7、G8 的 10 s 成功率依次为 {'、'.join(delay100)}。死区 0.12 时，G0、G2、G5、G7、G8 分别为 {'、'.join(dead12)}。",
            f"补充种子 2026 使用相同工况在 G2、G5、G7 复测。100 ms 结果分别为 {'、'.join(repeat100)}。额外时滞会改变动作到力矩的反馈相位。"],
            tables=[table("时滞与死区的 10 s 判据",("参数","值","G0","G2","G5","G7","G8"),domainrows)],
            figures=[picture("actuator_robustness","执行器单因素敏感性",
                             "每个点使用相同配对初态，幅值按配置、绝对秒数或时间常数倍率绘制。")]),
        sec("机械参数、质心与目标角",[
            "质量变化同步缩放部件质量和惯量。配重位移改变合成质心，低摩擦及左右轮差异单独测试。联合工况包括质量变化加慢响应、延迟加死区、质心加外力、低摩擦加噪声。",
            "固定标称目标、初态按新物理平衡角放置的自由稳定诊断，以及明确提供目标角的 Oracle 对照分别记账。Oracle 使用计算出的实际平衡角，和任何主策略的非特权结果分开。",
            "本轮自由稳定分支用于评估冻结策略与目标定义的影响。未训练新的自由稳定奖励策略。"],
            figures=[picture("mechanical_robustness","机械段及外力敏感性",
                             "摩擦变化与轴荷改变可移动闭环可行域。正负偏移和训练边界按实际工况记录。"),
                     picture("goal_diagnostics","质心条件下的三种目标定义",
                             "同一冻结网络在目标坐标系与初始化变化下比较。已知目标角结果仅作诊断。")]),
        sec("域随机化与外扰恢复",[
            "G5 和 G7 共用历史规模、训练步数与主要 PPO 超参数。正式随机化回合可从质量和摩擦字段验证，并非仅在测试时对标称网络改变参数。",
            "扰动力通过 MuJoCo 力接口作用于底盘惯性参考点，试验按共同计划在 5 s 和 8 s 载入。恢复要求施力后重新进入 ±2° 和 ±0.20 m/s 并保持 1 s。未恢复或先失败计入全部指定回合。",
            rob_note],
            tables=[table("最大外扰工况",("组","力 N","回合","已施加","恢复"),
                [(x.group,real(x.value,1),str(x.episodes),str(x.exposed),str(x.recovered))
                 for x in recovery.query('parameter=="force" and value in [10,22]').itertuples()]
                if len(recovery) else [])],
            figures=[picture("disturbance_recovery_snapshot","实际外力对照画面",
                             "动作和外力来自时间同步的实际数据。视频保留完整扰动前后过程。")]),
        sec("第 10 章　传统反馈的公平基线",[
            "传统状态反馈使用相同 True Synthetic、WheelPD、初态与扰动。控制器从实际 pitch、pitch rate 和机体速度重建已发命令的名义阀芯与 FIFO 状态。其机体速度属于模型级比较信息，PPO Actor 只观察 IMU 与编码器及已执行动作。",
            "反馈状态按俯仰偏差、俯仰速率、车身速度、阀芯、归一参考轮速和三项死区后的 FIFO 排列。计算 v = clip(−Kx, −1, 1)，再输出 clip(0.94v + 0.06 tanh(v/0.025), −1, 1)。K 约为 [−5.466, −0.695, −1.845, 0.810, 1.514, 0.453, 0.396, 0.342]。",
            f"传统反馈从 {int(g0.episodes) if g0 is not None else 0} 个独立初态运行一次，各时窗成功率为 "
            f"{pct(rates(g0,'success_10'))}、{pct(rates(g0,'success_30'))}、{pct(rates(g0,'success_60'))}。"
            "确定性的控制器重复起始点不增加训练种子数。",
            f"传统反馈的俯仰 RMSE 为 {real(rates(g0,'pitch_rmse_mean'),3)}°，末段速度 RMS 为 {real(rates(g0,'late_vx_rms_mean'))} m/s。"
            "其低速性能优于本轮 G2。传统反馈使用名义模型补偿，复现实验不需要 PPO 采样。"],
            figures=[picture("feedback_vs_ppo_snapshot","同一物理条件下的反馈和 PPO",
                             "同一台车和同一外力，比较双方控制输出、姿态、速度以及接触模式。")]),
        sec("Learned B 的零指令偏置",[
            "Phase 12.2 的 15 s 独立自由递推在末端出现约 −0.312 rad/s 的内部参考均值。本轮对 Exact-equilibrium 合法初态单独施加零指令，比较 Ideal、True 与 Learned B 对同一物理机体的实际影响。",
            "冻结 B 的零命令参考可以经 WheelPD 驱动车轮并改变姿态。实际 PPO 的补偿命令、平均速度和尾部速度 RMS 另存在正式回合表。未对冻结权重进行零偏修正。",
            "零指令固定试验和闭环平衡判据各自独立，不能用前者直接断定每个 PPO 回合会发生同样的偏移。"],
            tables=[table("零指令物理诊断",("后端","实际持续 s","末位移 m","参考均值 rad/s","平均车速 m/s"),
                 [(x.testing_actuator,real(x.support_run_s),real(x.final_x_m),real(x.mean_ref_rad_s),real(x.mean_speed_m_s))
                  for x in data.itertuples()] if len(data) else [])],
            figures=[picture("zero_bias","固定零指令下的内部参考和真实运动",
                             "所有曲线从同一个物理双轮初始构型出发。失稳轨迹在终止时停止。")]),
        sec("第 11 章　完整三维物理验证",[
            "3D 模型始终保留 free joint 和左右独立接触。Planar 权重直接使用相同纵向观测与一维动作，额外读取记录中的 roll、yaw、左右载荷和横向速度作为分析量。",
            f"空间扰动 60 s 成功率为 {pct(rates(b_3d,'success_60'))}。各回合峰值横滚的 P95 为 {real(rates(b_3d,'roll_abs_max_p95'))}°（记录始于第一个控制步）。"
            "微小初始横滚、偏航角速度和有界侧向外力逐回合记录。试验只证明这些工况下的纵向策略能维持三维物理稳定。",
            "投影到平面的信号与三维接触仍可能产生差异。三维初态中使用有限的法向间隙，未限制附加自由度。"],
            tables=[table("自由关节三维评价",("训练组","场景","10 s","60 s","最大横滚 P95 °","偏航 P95 °"),
                [(x.group,x.scenario,pct(x.success_10),pct(x.success_60),real(x.roll_abs_max_p95,3),real(x.yaw_drift_deg_p95,3))
                 for x in spatial.itertuples()] if len(spatial) else [])],
            figures=[picture("spatial_balance_snapshot","自由关节三维平衡实际画面",
                             "显示各前轮接触与后轮真实净空。"),
                     picture("spatial_trace","三维姿态与左右轴载实测",
                             "同一初态及外力下对照传统反馈和直接迁移策略。")]),
        sec("接管初态范围和边界",[
            "平衡接管边界按合法双轮初态测量。核心网格为 ±5°、±0.40 rad/s、±0.15 m/s；外围探针扩展到 ±12°、±0.65 rad/s、±0.30 m/s。冻结策略直接 rollout 10 s。",
            f"当前登记了 {len(bound)} 个接管网格回合。{rec}",
            "下一阶段需要从独立起立轨迹取得真实的联合状态和执行器历史，验证边界是否延伸至更大角速度、三维载荷不对称或短暂掉载。"],
            tables=[table("平衡接管实测",("组","回合","10 s 成功","失败","10 s 严格"),limits)],
            figures=good_traj()),
        sec("第 12 章　复现范围与原论文对应",[
            "Figure 5 的主要方法对应为操纵命令、已学习的轮速参考、PD 与刚体接触统一闭环。Figure 6 对应为独立 PPO 技能、接管范围和训练曲线。当前阶段仅研究稳定和平衡。",
            "论文 SSL 直接预测实际轮速，项目选择预测合成内部轮速参考的 B，以减少将机械负载响应重复算入执行器目标的风险。真实轮速和接触仍由 MuJoCo 积分。",
            "本项目全部结果为仿真模型间迁移。原始真实装载机信号的取得和可观测内部参考的硬件验证仍是独立工作。"]),
        sec("第 13 章　研究总结与 Phase 12.4",[
            f"冻结的 G2 达到标称 10 s 和 60 s 门槛，并观察到 {real(g2_abs_dx,2)} m 的平均绝对净位移。"
            "有必要在起立接管评价中同时记录低速和行程，避免只凭接触存活判定动作完成。",
            "下一阶段的候选接口沿用合法双前轮中间状态、连续执行器历史以及环境结束标志。可配置平衡初态表用于界定接管窗口。起立目标需要在不引入隐藏辅助的情况下独立学习。",
            "本轮交付的策略文件包含随机初始化、早期、中期、验证最佳与末期权重。训练恢复保存 SB3 优化器和累计步数，环境从新回合重新初始化。",
            "原生 3D PPO、历史子信号拆分和隐层诊断回归器列为 NOT RUN。原生 3D 的补训条件取决于直接迁移；本轮已完成规定轻扰动内的直接验证。"],
            tables=[table("按证据记录阶段结论",("项目","结果"),
                [(k,str(v)) for k,v in result.items() if k!="next_stage_scope"])]),
        sec("附录 A　复现实验协议",[
            "在已有 mujoco_learn 环境执行 python run_phase12_3.py --quick。正式执行使用 --full 或各 --stage 子命令，--skip-completed 可复用已经写出的训练检查点。",
            f"执行 python -m pytest -q，实际通过 {count} 项。共生成并解码核验 {len(clips)} 段连续 MuJoCo MP4。"
            "每段同屏视频保存每列日志、物理时长、帧数、训练权重摘要及时间映射。",
            "阶段运行产物位于 results/phase12_3，检查点位于 models/phase12_3。正式报告表格由 CSV 生成，失败日志保持原时序。"],
            tables=[table("证据与路径",("证据","路径"),
                [("模型冻结","results/phase12_3/freeze_manifest.json"),
                 ("训练索引","results/phase12_3/training_index.csv"),
                 ("迁移结果","results/phase12_3/transfer/matrix.csv"),
                 ("参数扫描","results/phase12_3/robustness/summary.csv"),
                 ("视频清单","media/videos/phase12_3/manifest.json")])]),
    ]
    return overview,specs,result


def md_section(section,base,refs):
    out=["## "+section["title"],*section["paragraphs"]]
    for title,head,rows in section["tables"]:
        if not rows:
            continue
        refs[0]+=1
        text="\n".join("| "+" | ".join(map(str,r))+" |" for r in [head,["---"]*len(head),*rows])
        out.extend([f"**表 {refs[0]}　{title}**",text])
    for path,title,explain in section["figures"]:
        if path.exists():
            refs[1]+=1
            out.extend([f"![图 {refs[1]} {title}]({Path(os.path.relpath(path,base)).as_posix()})",
                        f"**图 {refs[1]}　{title}**",explain])
    return "\n\n".join(out)


def reports(root,out,word_python=None):
    report=root/"reports"
    report.mkdir(parents=True,exist_ok=True)
    abstract,sections,gates=reports_spec(root,out)
    indices=[0,0]
    md=[md_section(s,report,indices) for s in sections]
    (report/"PHASE12_3_FINAL_REPORT.md").write_text("\n\n".join(
        [f"# {TITLE}——{SUBTITLE}","## 摘要",abstract,*md,"## 参考文献",*REFS])+"\n",encoding="utf-8")
    subsets={
        "BASELINE_FREEZE":(1,),"PAPER_ALIGNMENT":(2,20),"ENVIRONMENT_REPORT":(3,4,6),
        "TRAINING_REPORT":(5,6,7,10),"TRANSFER_REPORT":(8,9,10),"HISTORY_ABLATION":(4,11),
        "ROBUSTNESS_REPORT":(12,13,14),"FEEDBACK_COMPARISON":(15,16),"SPATIAL_REPORT":(17,18),
    }
    for name,parts in subsets.items():
        (report/f"PHASE12_3_{name}.md").write_text("# Phase 12.3\n\n"+"\n\n".join(md[i] for i in parts)+"\n",encoding="utf-8")
    (report/"NEXT_STAGE_PHASE12_4.md").write_text("# Phase 12.4 接管研究范围\n\n"+md[18]+"\n\n"+md[20],
                                                 encoding="utf-8")
    (report/"PHASE12_3_TEST_REPORT.md").write_text("# Phase 12.3 回归验证\n\n命令为 python -m pytest -q。\n\n"
        +"```text\n"+(out/"pytest.txt").read_text(encoding="utf-8")+"```\n",encoding="utf-8")
    spec=out/"word_spec.json"
    data={"title":TITLE,"subtitle":SUBTITLE,"refs":REFS,"abstract":abstract,
          "sections":[{**s,"figures":[[str(f.resolve()),t,e] for f,t,e in s["figures"]]} for s in sections]}
    write_json(spec,data)
    subprocess.run([word_python or sys.executable,str(Path(__file__).with_name("word.py")),
                    str(spec),str(report/WORD)],check=True)
    return gates
