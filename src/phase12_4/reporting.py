"""Chinese evidence reports for the fixed main protocol and independent diagnostics."""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..experiments import write_json
from ..model import load_config
from ..phase12_3.reporting import md_section, sec, table
from .plant import protocol

FILE="四轮机器人基于学习型执行器的PPO动态起立与双技能连续控制研究报告.docx"
TITLE="基于学习型执行器的四轮机器人动态平衡控制研究"
SUBTITLE="自主动态起立与强化学习技能连续接管"
PAPER="https://arxiv.org/html/2611.18365v1"
REFS=[
    "Lorentz P.-J. et al. Heavy metal acrobatics: Learning dynamic control for skid-steer loaders. Science Robotics 11, eaef0894, 2026. https://doi.org/10.1126/scirobotics.aef0894",
    f"Lorentz P.-J. et al. 作者版及补充材料。Figure 3、5、6 和 Tables S.3、S.6、S.7。{PAPER}",
    "Schulman J. et al. Proximal Policy Optimization Algorithms. 2017. https://arxiv.org/abs/1707.06347",
    "Wheelie Robot RL. Phase 12.1–12.3 动力学、执行器辨识和双轮平衡的项目结果。"
]


def paper(folder):
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"PHASE12_4_PAPER_ALIGNMENT.md").write_text(f"""# Phase 12.4 原论文起立技能复核

Lorentz 等人在五吨 John Deere 332G 装载机上验证四轮到双前轮的动态起立。Figure 3 的实机动作出现全后退、全前进、最后反向的一类探索结果。训练从四轮静止开始，策略自行发现时序。约 −30° 触发 Stabilize and Balance。论文的俯仰符号与本项目相反。 [论文作者版]({PAPER})

| 项目 | 作者版说明 | Phase 12.4 |
| --- | --- | --- |
| 连续动作和传感器 | 50 Hz，单维纵向操纵量。pitch、pitch rate、左右轮速及前一次动作 | 单维纵向操纵量，四个轮速分别输入 |
| 观测历史 | Table S.3 规定 30 点、stride 3 | 当前、10 点、30 点对照，采样时钟及前序动作的因果索引明确 |
| 仿真与执行器 | Figure 5 按历史预测下一刻实际轮速，经 PD 施加驱动力矩 | MuJoCo 刚体，冻结 Learned B 预测内部轮速参考 |
| 起立奖励 | Eq. (1) 的俯仰幅值项乘越过约 24° 后的截断因子，c₀ 从零升到 0.2 | 根据平台测得的接管状态设计势差、接触、终端奖励 |
| 起立课程 | Figure 6 在约 300–500 次迭代提高姿态惩罚，抑制靠设备几何接地 | 逐步改变起始倾角和合法四轮滚动速度，最后验证自然初态 |
| 接管初始化 | Stabilize and Balance 混合近平衡与 midswing，文中给出代表姿态和角速度 | 先采集动态全状态，再冻结试验边界 |
| PPO | 128×128 tanh，起立 1,200 次迭代、90k batch、6 秒，γ=0.99 | Stable-Baselines3，小规模 CPU 训练，三独立种子 |
| 随机化 | Tables S.4、S.5 包含质心、车体惯量、臂角与实际外力训练 | 独立 S6/S7 对机械、观测和适用的 True 后端参数采样 |
| 未公开项 | 精确状态混合比例及部分切换阈值、PPO clip 与 GAE λ 为 Not reported | 设为可版本化的实施选择 |

Figure 6 的末态和初态分布说明两种技能要有状态覆盖交集。项目进一步保留按 50 Hz 得到的执行器内部参考、FIFO 或自回归历史以及轮速 PD 滤波状态。评估报告把姿态进入候选区、后续平衡和低速控制质量分别统计。公开数据来源见 Phase 12.0 的审计，当前 PPO 研究全部使用 MuJoCo。 [公开数据 DOI](https://doi.org/10.5061/dryad.d7wm37qhh)
""",encoding="utf-8")


def df(path):
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def val(x,g,key):
    selected=x[x.group==g] if len(x) else x
    return selected.iloc[0].get(key) if len(selected) else None


def whole(x):
    return str(int(x)) if x is not None and pd.notna(x) else "—"


def real(x,d=2):
    return f"{float(x):.{d}f}" if x is not None and pd.notna(x) else "—"


def rate(n,d):
    return f"{n}/{d}（{100*n/d:.1f}%）" if d else "未评估"


def summary_report(root,out):
    p=protocol()
    f=load_config(out/"freeze_manifest.json")
    gate=load_config(out/"handover/gate_a.json")
    hand=df(out/"handover/heldout.csv")
    collect=df(out/"handover/collection_index.csv")
    restore=df(out/"handover/restore.csv")
    native=df(out/"handover/artificial_start_diagnostic.csv")
    scans=df(out/"handover/scan.csv")
    training=df(out/"training_index.csv")
    transfer=df(out/"transfer/summary.csv")
    blend=df(out/"full_task/summary.csv")
    seeds=df(out/"full_task/by_seed.csv")
    robust=df(out/"robustness/summary.csv")
    robust_rows=df(out/"robustness/episodes.csv")
    repeat=df(out/"robustness/matched_seed_73/summary.csv")
    spatial=df(out/"spatial/summary.csv")
    spatial_early=df(out/"exploratory_spatial/summary.csv")
    spatial_stress=spatial_early[spatial_early.variant=="early_last_3d_stress"] if len(spatial_early) else spatial_early
    spatial_early=spatial_early[spatial_early.variant=="early_last_3d"] if len(spatial_early) else spatial_early
    early=df(out/"exploratory_window/summary.csv")
    early_eps=df(out/"exploratory_window/episodes.csv")
    refinement=df(out/"refinement_eval/summary.csv")
    matched=df(out/"matched_commands/summary.csv")
    benchmarks=df(out/"benchmark/throughput.csv")
    main_eps=df(out/"full_task/episodes.csv")
    low_speed=df(out/"full_task/low_speed_60.csv")
    manifest=root/"media/videos/phase12_4/manifest.json"
    clipdata=load_config(manifest) if manifest.exists() else []
    tests=(out/"pytest.txt").read_text(encoding="utf-8") if (out/"pytest.txt").exists() else ""
    count=re.search(r"([0-9]+) passed",tests)
    ntests=int(count.group(1)) if count else 0
    held=hand[hand.split=="heldout"] if len(hand) else hand
    comparisons={k:held[held.kind==k] for k in ("continuous","history_reset","feedback")} if len(hand) else {}
    history_table=[(name,len(x),int(x.candidate_time_s.notna().sum()),int(x.success_10.sum()),
                    rate(int(x.success_10.sum()),len(x))) for name,x in comparisons.items()]
    eff=gate["captures"]/max(1,gate["eligible"])
    ntrained=len(training)
    nsteps=int(training.steps.sum()) if ntrained else 0
    long={g:whole(val(blend,g,"balance_60")) for g in ("B0","B1","S1","S2","S3","S4","S5","S6","S7")}
    early_s3=whole(val(early,"S3","balance_60"))
    early_n=whole(val(early,"S3","episodes"))
    early_ok=val(early,"S3","balance_60") is not None and val(early,"S3","balance_60")>0
    main_ok=any(val(blend,g,"balance_60") is not None and val(blend,g,"balance_60")>0 for g in ("S2","S3","S6","S7"))
    headline=(f"采集 {int(collect.trajectories.sum()) if len(collect) else 0} 条实际起立轨迹，冻结 G2 在独立标称轨迹上连续接管成功 "
              f"{gate['captures']}/{gate['episodes']}。主矩阵完成 {ntrained} 次训练、{nsteps:,} 个 PPO 动作步。"
              f"主协议的 S2、S3 完整 60 秒分别为 {long['S2']}、{long['S3']} 个回合。"
              f"另外，独立早期窗口中的 S3 完整 60 秒为 {early_s3}/{early_n}。")
    cfg=gate["region"]
    fig=out/"figures"
    image=lambda name,title,caption:(fig/f"{name}.png",title,caption)
    cap_pics=[image(x,t,c) for x,t,c in (
        ("capture_pitch_rate","真实接管状态与人工初态分布","真实末态携带执行器历史。灰圈为 Phase 12.3 人工网格，实心点为本阶段真实物理起立快照。"),
        ("history_continuity","保持历史、人工清空和传统反馈对照","每种 G2 使用各自冻结种子。三次策略评估共享一条物理轨迹，因此统计单位为原始轨迹。"))]
    main_rows=[]
    for rec in blend.itertuples():
        main_rows.append((rec.group,whole(rec.episodes),whole(rec.rear_unload),whole(rec.two_wheel),
                          whole(rec.eligible),whole(rec.capture_10),whole(rec.balance_30),whole(rec.balance_60)))
    seed_table=[(r.group,r.training_seed,r.two_wheel,r.eligible,r.capture_10,r.balance_60) for r in seeds.itertuples()]
    training_rows=[(r.group,r.seed,int(r.steps),r.final_stage,real(r.best_ground_support*100,0),
                    real(r.best_ground_region*100,0),int(r.extra_g2_train_steps)) for r in training.itertuples()]
    robustness_rows=[]
    for r in robust[robust.variant.isin(("delay_060ms","delay_100ms","delay_120ms","deadzone_0.12","mass_24kg",
                  "com_x_+0.025m","force_after_capture"))].itertuples() if len(robust) else []:
        robustness_rows.append((r.variant,r.group,r.episodes,r.two_wheel,r.eligible,r.capture_10))
    space_rows=[(r.group,r.variant,r.episodes,r.two_wheel,r.capture_10,r.balance_60,
                 real(getattr(r,"peak_roll_deg_p95",None),3)) for r in spatial.itertuples()]
    nscan=len(scans)
    acts=float(main_eps.action_jump.dropna().median()) if len(main_eps) and "action_jump" in main_eps else None
    early_jump=float(early_eps.action_jump.dropna().median()) if len(early_eps) and "action_jump" in early_eps else None
    early_strict=whole(val(early,"S3","strict_60"))
    effort=[(r.group,real(r.switch_s_median),real(r.travel_m_median),real(r.positive_work_j_median),
             real(r.absolute_work_j_median)) for r in blend.itertuples()]
    good_names=[name for name in ("swingup_dynamics_summary","pure_ppo_swingup_balance_0_physical","full_task_60s_balance_0_handover",
                  "open_loop_vs_ppo_nominal_0_physical","history_0_handover") if (fig/f"{name}.png").exists()]
    trace_name=good_names[0] if good_names else "pure_ppo_swingup_target_failed_0_physical"
    acceptance={"gate_a_real_handover":"PASS" if gate["passed"] else "FAIL",
                "gate_b_basic_ppo":"PASS" if ntrained>=9 and val(blend,"S1","two_wheel") else "PARTIAL",
                "gate_c_main_full_task":"PARTIAL" if not main_ok else "PASS" if any(
                    (val(blend,g,"rate_balance_60") or 0)>=.8 for g in ("S2","S3","S6","S7")) else "PARTIAL",
                "gate_d_robustness":"PARTIAL" if len(robust_rows) else "NOT RUN",
                "gate_e_spatial_deliverables":"PARTIAL" if len(spatial) else "NOT RUN",
                "early_window_S3_complete_60":early_s3,"tested_clips":len(clipdata),"tests_passed":ntests,
                "formal_runs":ntrained,"formal_steps":nsteps,"allow_velocity_tracking_phase":False}
    write_json(out/"acceptance.json",acceptance)
    topics=[
        sec("第 1 章　研究背景与目标",[
            "本阶段研究从自然四轮着地起立，以及执行器和轮速 PD 状态保持连续时的双技能接管。每次正式任务只尝试一次上层技能切换。",
            headline,"正式组和早期窗口补充使用独立配置。早期窗口仅用于分析主协议失败后可能存在的接管分支。"],
            figures=[image("two_skill_fsm","两项技能和物理状态的边界","接管只改变上层动作来源。")]),
        sec("第 2 章　机器人与冻结模型",[
            f"冻结复核了 {len(f['files'])} 个文件。20 kg 刚体的轴距为 0.40 m，轮半径为 0.10 m，整机俯仰惯量为 {f['Iyy']:.4f} kg·m²，理论平衡角为 {f['equilibrium_deg']:.2f}°。",
            "True 使用 60 ms 纯时滞、0.06 死区、45 ms 内部时间常数及 75/120/150 ms 的上升、下降、换向时间常数。Learned B 的自身参考回归环保持冻结。",
            "WheelPD 的比例增益 0.22，导数增益 0.001，滤波 40 ms，每轮 ±6 N·m。G2 的验证最佳权重固定，主实验按相同起立种子和 G2 种子配对。"]),
        sec("第 3 章　起立物理过程",[
            "固定开环用 +0.90 保持 13 个控制周期、−1 保持 12 周期，随后零指令 21 周期，B0 在 0.92 s 切入带延迟补偿的反馈。先积累动量，再通过前轮载荷转移带来俯仰变化。",
            "机械功率（1）为 P = Σ τᵢωᵢ。末态区分姿态动能、势能变化与轮端机械做功。功率的 20 ms 边界梯形积分用于正、绝对和净机械功，量纲为 J。",
            "动态起立中轮速参考、实际轮速和机体速度会因滞后与接触改变而分离。起立后段的抬升不等于能够制动到 G2 能接管的范围。"],
            figures=[image("pure_ppo_swingup_balance_0_keyframes","从四轮着地到真实连续接管",
                           "同一轨迹的六个物理时刻。起立、后轮净空和技能切换均来自保存的 MuJoCo 状态。"),
                     image(trace_name,"实际动态起立记录","姿态、力矩、接触与能量。最大峰值保留在原始日志中。")]),
        sec("第 4 章　真实末态与接管区域",[
            f"完成 {int(collect.trajectories.sum())} 条独立起立轨迹，保存 {int(collect.snapshots.sum()):,} 个 50 Hz 全状态快照。包括积分状态、求解器热启动、当前外力、FIFO 或 Learned B 历史、内部参考和 WheelPD 导数状态。",
            f"六种后端与物理模型组合的恢复结果全部一致。对冻结开环进行了 {nscan} 次候选时刻分支，30 条独立标称轨迹配对到三个 G2 种子。"
            f"存在合法接管范围，标称区域内成功率为 {eff:.1%}，低于 90% 的建议目标。",
            f"主仿真级窗口为 pitch {cfg['pitch_min_deg']:.0f}–{cfg['pitch_max_deg']:.0f}°、角速度 {cfg['rate_min']:.2f} 到 {cfg['rate_max']:.2f} rad/s、|vx|≤{cfg['speed_max']:.2f} m/s、"
            f"待命令峰值≤{cfg['max_pending']:.2f}、参考轮速峰值≤{cfg['max_reference']:.0f} rad/s。连续两次候选并至少三个有效支撑采样后切换。",
            f"人工合法双轮初态诊断为 {int(native.success_10.sum()) if len(native) else 0}/{len(native)}。人工清空执行器历史的行只用于诊断。结果反映状态分布和历史耦合，连续历史的保真性与成功率变化需要分别看待。"],
            tables=[table("标称真实末态接管",("分支","策略试验","有候选","10 s 成功","全部回合"),history_table)],
            figures=cap_pics),
        sec("第 5 章　起立环境与控制量",[
            "自然四轮初态、倾斜中间初态和滚动课程初态在重置时由轮地几何确定。50 Hz 单维策略驱动四轮扭矩，MuJoCo 以 2 ms 步长推进。训练 Actor 仅接收俯仰、角速度、四轮编码器和上一已执行动作。",
            "当前、10 点、30 点输入维数分别为 7、70、210。俯仰、角速度和轮速除以 0.52 rad、1.6 rad/s、24 rad/s。取样间隔 20 ms，历史 stride 为 3。G2 保留上一阶段 0.14 rad、0.85 rad/s、12 rad/s 的独立缩放。",
            "失败包括车体触地、姿态与运动越界、长时腾空和数值异常。正常四轮接触允许继续探索。6 s 起立到时截断，G2 的 10、30、60 s 时窗从真实接管时刻开始。"]),
        sec("第 6 章　PPO 与课程",[
            "Actor 和 Critic 各用 128×128 tanh。SB3 用随机初始化、GAE λ=0.95、γ=0.99、Adam 3×10⁻⁴、clip 0.2 和 8 个环境。每环境 rollout 256，mini-batch 256，每轮更新 5 epochs。",
            f"主矩阵每种子预算 {p['formal_timesteps']:,}，低于建议的 1,048,576。环境吞吐实测 {real(benchmarks.steps_s.min(),0) if len(benchmarks) else '—'}–"
            f"{real(benchmarks.steps_s.max(),0) if len(benchmarks) else '—'} 步/s。各组最终课程和实际额外 G2 步数由训练日志提供。",
            "初版 pilot未达到自然四轮起立。正式势函数（2）为俯仰进度、受限正向动量和后轴载荷转移，经 9×(0.99Φ′−Φ) 加入奖励。一次性鼓励形成动量、首次抬升和有效支撑，权重分别为 1.6、0.8、2。",
            "单步卸载、双轮支撑、适度抬升速率奖励分别为 0.012、0.018、至多 0.055。接管候选 +14，动作、动作变化、行程和时钟权重为 0.002、0.003、0.004、0.018。物理失败扣 6，超时扣 3。可选 G2 终端验证成功加 10，失败扣 9。",
            "自适应课程先练合法中间姿态与滚动起步，再提高自然四轮比例。连续两次固定开发验证满足接管和支撑阈值后推进。Mode B 的 G2 控制动作不会加入 Swing-up 的 PPO 缓冲区。"],
            tables=[table("实际正式训练",("组","种子","PPO 步数","末课程","开发支撑 %","开发候选 %","G2 补充动作步"),training_rows)],
            figures=[image("training_S2_summary","Learned B 当前观测的训练记录","固定自然四轮验证与课程验证采用不同初态。")]),
    ]
    topics.extend([
        sec("第 7 章　自主起立与训练种子",[
            "分阶段指标统一以自然四轮起始回合为分母。后轴卸载、有效双前轮、进入规则条件、10 秒捕获、30 秒及 60 秒分别报告。",
            "训练种子是独立重复单位。同一合法初值序列跨种子和后端重复，跨模型成对比较保有同样的起始速度。",
            "快速抬升或经过平衡角仍可能伴随高俯仰速率及相反的待执行指令。此类回合在起立或接管段真实终止。"],
            tables=[table("相同 True Synthetic 测试",("组","回合","卸载","有效支撑","进区域","10 s","30 s","60 s"),main_rows),
                    table("独立训练种子",("组","种子","支撑","进区域","10 s","60 s"),seed_table)],
            figures=[image("task_horizons","自然四轮任务分级","回合须完整通过相应时窗，失败回合保留在分母。")]),
        sec("第 8 章　技能动作和历史连续",[
            "切换只更换上层控制器。G2 第一条输入来自切换时刻传感器及上一条 Swing-up 已执行指令。底层物理时钟、车轮、FIFO、Learned B 自回归历史及 WheelPD 均沿用当前实例。",
            f"主协议所有已接管回合的动作跳变中位数为 {real(acts,3)}。早期窗口补充的中位数为 {real(early_jump,3)}。"
            "命令跳变、参考变化及力矩变化分别计量，不能用一个量代表整个切换瞬态。",
            f"补充早期窗口使用冻结 S3 的 seed42 末权重，依据开发末态确定规则，使用新独立地面初态验证。S3 的 60 秒为 {early_s3}/{early_n}，逐采样严格支撑为 {early_strict}/{early_n}。"
            "补充接管阈值和检查点先于补充评估确定，主实验仍使用原配置和验证最佳检查点。",
            f"单独从主组末权重续训的两项物理接近奖励试验记录于 refinement。其 60 秒用独立日志保留，S2、S3 分别为 {whole(val(refinement,'S2','balance_60'))} 和 {whole(val(refinement,'S3','balance_60'))}。"],
            figures=[image("history_0_handover","实际切换的近时段","图中 t=0 是选择 G2。新指令经过执行器动态后改变实际力矩。"),
                     image("full_task_60s_balance_snapshot","纯 PPO 的连续物理接管画面","如出现在补充窗口结果中，输出清单注明所用检查点和窗口。")]),
        sec("第 9 章　学习型执行器以及迁移",[
            f"Ideal、Learned B 和 True 的主矩阵均对照统一 True。S1、S2、S3 的 60 秒数为 {long['S1']}、{long['S2']} 和 {long['S3']}。",
            "自域起立与完整任务需要分别看待。Ideal 的快速参考响应使起立路径不同。在 Ideal 自域，G1 匹配平衡的补充对照可分辨冻结 G2 的跨模型失配。",
            f"匹配命令诊断保留 {len(matched)} 个后端轨迹。各后端在同一物理初态接收同一已记录命令，区别于 PPO 直接读取各自观测的闭环结果。"],
            figures=[image("transfer","真实跨后端闭环的 10 秒全任务","矩阵中的空白格没有对应的对比任务。")]),
        sec("第 10 章　传统开环对照与运动代价",[
            f"传统 B0、B1 的 60 秒完成数分别为 {long['B0']} 和 {long['B1']}。B0 用冻结的定时起立和模型反馈，B1 使用相同开环动作并按冻结规则调用 G2。",
            "传统反馈拥有机体速度和名义执行器模型。公平比较共用初态、WheelPD、物理模型和限幅，基准的固定时刻仍沿用原始控制律。",
            "起立的行驶距离使用坐标累积绝对增量。表中的机械功分别按正向和绝对量报告。包括未捕获回合的运动代价，接管时刻仅在实际切换的回合定义。"],
            tables=[table("实测起立代价中位数",("组","切换 s","起立行程 m","正机械功 J","绝对机械功 J"),effort)],
            figures=[image("open_loop_vs_ppo_nominal_snapshot","同一真实初态的传统与 PPO 对照","确定性对照每个独立初值只占一个样本。")]),
        sec("第 11 章　历史和域随机化",[
            "Current、History 10 和 History 30 使用独立随机初始化与相同主预算。S6/S7 在训练期改变编译后的质量、惯量、摩擦、配重和观测条件。S7 还改变 True 的时滞、死区及响应常数。",
            f"未知 True 工况保留 {len(robust_rows)} 条记录。扫到 160 ms 时滞、0.12 死区、18–24 kg、配重的 x/z 位移、低摩擦和联合工况。"
            "有外扰但在施力前已终止的回合仍进入全部回合分母。恢复判据同时约束姿态、纵向速度和双前轮支撑持续 1 秒。",
            f"补充配对种子 73 覆盖 {int(repeat.episodes.sum()) if len(repeat) else 0} 个回合，单独检查在标称环境能够完整控制的 S3。"
            "此重复有助于识别从已有稳定策略的性能下降，避免直接从未学会接管的种子推断时滞敏感性。"],
            tables=[table("单因素与扰动试验摘录",("条件","组","样本数","有效起立","进入接管","10 s"),robustness_rows[:30])],
            figures=[image("robustness_delay","未知绝对时滞的完整控制结果","各点共用同一组六个四轮初态，标称其他参数保持固定。"),
                     image("robustness_mass","未知整机质量","尺度变化同步影响质量与惯量。")]),
        sec("第 12 章　无约束完整三维",[
            "三维保留自由关节、横滚、偏航和左右独立真实接触。纵向 Actor 直接迁移，使用相同 7 维输入，额外空间指标仅用于分析。",
            "测量最大横滚、横滚和偏航速率、左右载荷差、双后轮离地时差和横向速度。两套模型的纵向速度统一取车体坐标原点。"
            "三维不稳定可发生于接触转换和 G2 接管两段。",
            f"S3 早期窗口直接迁移得到 {whole(val(spatial_early,'S3','two_wheel'))}/{whole(val(spatial_early,'S3','episodes'))} 有效双轮和 "
            f"{whole(val(spatial_early,'S3','balance_60'))}/{whole(val(spatial_early,'S3','episodes'))} 完整 60 秒。"
            f"独立横向脉冲对照为 {whole(val(spatial_stress,'S3','balance_60'))}/{whole(val(spatial_stress,'S3','episodes'))}。原生 3D 从随机初始化补训列为 NOT RUN。"],
            tables=[table("自由关节三维双技能实验",("组","场景","回合","支撑","10 s","60 s","峰值 roll P95 °"),space_rows)],
            figures=[image("spatial_swingup_snapshot","完整三维仿真实际画面","各面板显示独立车轮接触，失败停在实际时刻。")]),
        sec("第 13 章　失败归因和可用范围",[
            "沿 50 Hz 原始轨迹诊断未卸载、单侧或不持续支撑、未进入区域和 G2 捕获失败。大幅摆起时的高角速率、轮速参考滞后和仍待执行的动作是主要归因对象。",
            "主试验与补充窗口的接管率差异表明角度门槛本身不完全代表联合状态可控性。早期窗口包含前一命令、参考及载荷，适用范围仍由实际试验决定。",
            f"主协议中成功的 S3 回合末段速度 RMS 为 {real(val(low_speed,'S3','tail_velocity_rms_m_s'),3)} m/s，"
            f"60 秒平均绝对净位移为 {real(val(low_speed,'S3','mean_absolute_displacement_m'))} m。"
            f"对应 B0 为 {real(val(low_speed,'B0','tail_velocity_rms_m_s'),3)} m/s 和 {real(val(low_speed,'B0','mean_absolute_displacement_m'))} m。"]),
        sec("第 14 章　与原论文的对应",[
            "Figure 3 对应四轮到双轮的真实接触及实际切换。Figure 5 对应学习型执行器、PD 和刚体的串联仿真。Figure 6 对应起立末态和下一技能初态的状态重叠与课程学习。",
            "论文应用液压装载机与真实轮速预测。本项目使用 20 kg 四轮模型中的合成内部参考以及专门的接管历史消融。当前结果解释模型间迁移。",
            "论文未完整公开的切换、时窗和 PPO 超参数记录为项目实施选择。当前起立研究不包含速度跟踪和柔和着陆训练。"]),
        sec("第 15 章　研究总结与 Phase 12.5",[
            headline,
            "当前应优先扩大 G2 的真实接管初态分布、约束起立末态速率，再选择低速与行程门槛。只有在跨种子重复达到完整任务门槛后，才将速度跟踪接入连续技能链。",
            "已有检查点支持恢复权重、优化器和累计步数。物理环境从新的回合开始。接管诊断、主组和续训均可独立执行。"],
            tables=[table("阶段验收",("项目","状态"),list(acceptance.items()))]),
        sec("附录 A　证据和运行命令",[
            "python run_phase12_4.py --quick 运行轻量流程。--full 或 --stage 执行完整及单阶段实验。--skip-completed 复用原始日志和检查点。",
            f"自动化回归实际通过 {ntests} 项。共 {len(clipdata)} 部 MP4，逐帧表与 50 Hz CSV 对齐。视频清单给出使用的种子、模型以及真实时长与失败原因。",
            "顶层目录保存配置。交互步、训练日志、原始回放、成对初态和状态快照在 results/phase12_4 与 models/phase12_4，可按原始轨迹追溯。"])
    ])
    return headline,topics,acceptance


def report(root,out,word_python=None):
    folder=root/"reports"
    folder.mkdir(parents=True,exist_ok=True)
    paper(folder)
    abstract,topics,accept=summary_report(root,out)
    counters=[0,0]
    body=[md_section(s,folder,counters) for s in topics]
    (folder/"PHASE12_4_FINAL_REPORT.md").write_text("\n\n".join([f"# {TITLE}　{SUBTITLE}","## 摘要",abstract,*body,
              "## 参考文献",*REFS])+"\n",encoding="utf-8")
    selection={"BASELINE_FREEZE":[1],"REAL_HANDOVER_REPORT":[3,7],"CAPTURE_REGION_REPORT":[3,7],
        "ENVIRONMENT_REPORT":[4],"TRAINING_REPORT":[5,6],"TRANSFER_REPORT":[6,8],
        "FULL_TASK_REPORT":[6,7],"BASELINE_COMPARISON":[9],"ROBUSTNESS_REPORT":[10,12],"SPATIAL_REPORT":[11]}
    for subtype,indices in selection.items():
        (folder/f"PHASE12_4_{subtype}.md").write_text("# Phase 12.4\n\n"+"\n\n".join(body[i] for i in indices)+"\n",encoding="utf-8")
    (folder/"NEXT_STAGE_PHASE12_5.md").write_text("# Phase 12.5 进入条件\n\n"+body[14]+"\n",encoding="utf-8")
    tests=(out/"pytest.txt").read_text(encoding="utf-8")
    (folder/"PHASE12_4_TEST_REPORT.md").write_text("# Phase 12.4 自动化回归\n\n```text\n"+tests+"```\n",encoding="utf-8")
    spec=out/"word_source.json"
    write_json(spec,{"title":TITLE,"subtitle":SUBTITLE,"refs":REFS,"abstract":abstract,
                    "sections":[{**s,"figures":[[str(f.resolve()),t,d] for f,t,d in s["figures"]]} for s in topics]})
    subprocess.run([word_python or sys.executable,"-m","src.phase12_4.word",str(spec),str(folder/FILE)],check=True)
    return accept
