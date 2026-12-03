"""Assemble the Chinese research report from retained experiment records."""
import json
import re
import subprocess
import sys

import pandas as pd

from ..experiments import write_json
from ..model import ROOT, load_config


DOCX_NAME = "四轮机器人真实动态末态捕获与PPO双技能协调优化研究报告.docx"
PAPER = "https://arxiv.org/html/2611.18365v1"


def read(path):
    return pd.read_csv(path, dtype={"train_actuator": str, "test_actuator": str})


def section(number, title, paragraphs, tables=(), figures=()):
    return dict(title=f"第 {number} 章 {title}", paragraphs=paragraphs, tables=tables, figures=figures)


def table(title, heads, rows):
    return title, heads.split("|"), [list(row) for row in rows]


def md(sec):
    lines = [f"## {sec['title']}", ""]
    for paragraph in sec["paragraphs"]:
        lines.extend((paragraph, ""))
    for title, heads, rows in sec["tables"]:
        if not rows:
            continue
        lines.extend((f"**{title}**", "", "| " + " | ".join(heads) + " |",
                      "| " + " | ".join("---" for _ in heads) + " |"))
        lines.extend("| " + " | ".join(str(s).replace("|", "∣") for s in row) + " |" for row in rows)
        lines.append("")
    for path, title, explain in sec["figures"]:
        relative = "../" + "/".join(path.replace("\\", "/").split("/")[-4:])
        lines.extend((f"![{title}]({relative})", "", explain, ""))
    return "\n".join(lines)


def nfmt(value):
    return f"{value:.3f}" if pd.notna(value) else "—"


def reports(root, out, word_python=None):
    hc = out / "handover_diagnostics"
    p = out / "capture_evaluation"
    fd = out / "figures"
    oc = read(hc / "oracle_handover_upper_bound.csv")
    windows = read(hc / "window_ablation.csv")
    bank = read(out / "dataset_audit/split.csv")
    scan = read(hc / "candidate_rollouts.csv")
    confirmations = load_config(out / "capture_confirmation/gate_b_replication.json")["tests"]
    test = read(p / "by_seed.csv")
    csum = read(p / "summary.csv")
    true_capture = csum[(csum.test_actuator.str.lower() == "true") & (csum.subset == "dynamic")]
    true_seeds = test[(test.test_actuator.str.lower() == "true") & (test.subset == "dynamic")]
    coord = read(out / "coordination/summary.csv")
    by_seed = read(out / "coordination/by_seed.csv")
    base = coord[(coord.combo == "B0") & (coord.variant == "common")].iloc[0]
    ce = read(out / "coordination_confirmed_capture/summary.csv")
    ces = read(out / "coordination_confirmed_capture/by_seed.csv")
    t = {r.combo: r for r in coord[(coord.variant == "common") & (coord.test_actuator == "true")].itertuples()}
    runs = read(out / "capture_training_index.csv")
    stats = []
    pilot_checks = []
    for mode, folder, actor in (
        ("learned_reference", "swingup_pilot", "Learned B / C2"),
        ("true", "swingup_pilot", "True / C2"),
        ("learned_reference", "swingup_confirmed_capture_pilot", "Learned B / C3"),
    ):
        run = out / folder / mode / "U3/42"
        z = load_config(run / "run.json")
        v = read(run / "validation.csv")
        stats.append((actor, z["executed_steps"], z["events"], z["rollouts"], z["successes"], z["natural_rollouts"],
                      z["natural_captures"], z["extra_steps"], z["capture_policy_physics_substeps"]))
        pilot_checks.append((actor, f'{v.natural_support.max():.0%}', f'{v.iloc[-1].natural_support:.0%}',
                             f'{v.natural_eligible.max():.0%}', f'{v.natural_capture_10.max():.0%}', z["final_stage"]))
    pytest_log = out / "jobs/pytest.txt"
    if not pytest_log.exists():
        pytest_log.parent.mkdir(parents=True, exist_ok=True)
        with pytest_log.open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    pytest_text = pytest_log.read_text(encoding="utf-8-sig", errors="replace")
    if "\x00" in pytest_text:
        pytest_text = pytest_log.read_text(encoding="utf-16")
    tested = re.search(r"\d+ passed in [\d.]+s", pytest_text)
    if not tested:
        raise RuntimeError("The actual pytest summary is required for the report")
    pytest_result = tested.group(0)
    manifest = load_config(root / "media/videos/phase12_4_1/manifest.json")

    def fig(file, title, desc):
        return str(fd / f"{file}.png"), title, desc

    def by_group(frame, group, mode, column):
        q = frame[(frame.train_actuator == mode) & (frame.group == group)].sort_values("seed")
        return "/".join(str(int(v)) for v in q[column])

    capture_rows = [
        (r.group, "Learned B" if r.train_actuator == "learned_reference" else "True",
         by_group(true_seeds, r.group, r.train_actuator, "success_10"),
         f"{r.success_10}/{r.episodes}", f"{r.success_60}/{r.episodes}", f"{r.low_speed_10}/{r.episodes}")
        for r in true_capture.itertuples()
    ]
    selection_rows = [(r.combo, r.test_actuator, r.variant, f"{r.success_60}/{r.episodes}")
                      for r in coord.itertuples()]
    seed_ground = []
    for (combo, backend), series in by_seed[(by_seed.variant == "common") & (by_seed.combo != "B0")].groupby(
            ["combo", "test_actuator"]):
        values = [f"{r.switch} / {r.success_10} / {r.success_60}" for r in series.sort_values("seed").itertuples()]
        seed_ground.append((combo, backend, *values))
    confirmation_rows = []
    for backend, values in confirmations.items():
        confirmation_rows.append((backend, values["winner"], values["baseline10"], values["capture10"],
                                  values["capture60"], f'{100*values["mean_gain"]:+.1f}', f'{values["static_success"]:.0%}'))
    count_trajectories = int(bank.trajectories.sum())
    count_candidates = int(bank.candidates.sum())
    scanned_tracks = scan.trajectory_id.nunique()
    sections = [
        section(1, "研究背景与原阶段问题", [
            "基于学习型执行器的多技能控制需要连续通过四轮支撑、后轮卸载、双轮支撑和动态捕获。接触条件和姿态进入同一个窗口，只能说明策略可以尝试切换，实际闭环能否维持取决于切换瞬间的速度、角动量和执行器状态。",
            "冻结协议复现 True 测试的 S2 主窗口 0/60、S3 主窗口 12/60 和 S3 种子 42 末检查点早期窗口 16/20。原报告中的动态 50/90 使用上一阶段的初始化定义，本阶段冻结 G2 在独立真实联合状态测试中的参考为 16/90。人工平衡使用另外的配对初态。",
            "C3 在前瞻确认的动态捕获集由 15/90 提高至 36/90，仍低于 90% 目标。从自然四轮状态出发的联合训练未通过 Gate C。因此完整三种子技能矩阵和进一步的工况测试按门槛停止。"
        ]),
        section(2, "冻结模型与控制策略", [
            "沿用标称 20 kg 四轮 MuJoCo 模型、左右独立接触和固定 WheelPD 底层。True Synthetic 是具备延迟、死区、动态响应和限幅的合成真值执行器。Learned B 是前阶段冻结的执行器网络。",
            "沿用 S2 和 S3 的 7 维起立策略与 G2 平衡策略。核对 80 项 SHA-256，覆盖物理模型、冻结执行器、旧策略与相关检查点。每 20 ms 只下发一次 PPO 速度命令，物理子步 2 ms。保留电机内部状态与命令历史。",
            "纯 PPO 训练及闭环评估使用冻结 WheelPD。传统 B0 独立运行固定起立指令与传统平衡反馈，用于可复核的比较。"
        ], [table("历史基线复现", "策略|窗口|检查点|连续 60 秒", [
                ("S2", "W0", "best", "0/60"), ("S3", "W0", "best", "12/60"),
                ("S3 种子 42", "W1", "last", "16/20")])]),
        section(3, "接管窗口与检查点消融", [
            "在每种组合的相同自然四轮初态上交叉 best 和 last 与 W0 和 W1。随后对种子 42 末检查点保持策略及初态固定，在 W0–W7 中一次只改变一个预定规则参数。种子 42 的 S3 只有 last 加 W1 达到 20/30，单改检查点或窗口均为 0/30。",
            "对 S3 种子 73，best 和 last 在 W0 都得到 20/30，W1 得到 0/30。种子 2026 的 last 加 W1 触发 27 次，捕获为 0/30。窗口效应依赖于检查点及种子。S2 在八种窗口下均未完成连续任务。",
            "运行时的因果切换使用当前和已发生的信号。离线候选扫描使用同一冻结策略从候选点分支评价未来，供失效定位和开发集选规则。"
        ], [table("同一末检查点种子 42 的单因素比较", "窗口|S2 60 秒|S3 60 秒",
                [(key, *[int(windows[(windows.window == key) & (windows.group == group)].iloc[0].balance_60)
                          for group in ("S2", "S3")]) for key in sorted(windows.window.unique())])],
        [fig("checkpoint_window", "检查点与窗口的交互", "每个条件 30 条物理初态。图示为不同种子及窗口的连续 60 秒比例。")]),
        section(4, "真实动态末态可恢复性", [
            f"对 {scanned_tracks} 条轨迹的 {len(scan):,} 个合法候选进行了冻结 G2 分支滚动。候选保存 qpos、qvel、时间、接触、求解器热启动、FIFO 和网络历史、轮速引用以及控制历史。各样本在生成它的执行器后端恢复并以 50 Hz 策略接着积分。",
            "True 上的 S2 共 15 条，5 条路过有实测恢复结果的候选，W0 和 W1 均漏掉这些轨迹。其余 10 条在有限搜索内未出现被原 G2 捕获的候选，表明规则漏检和末态分布失配同时存在。0 个触发时，错误率无分母。S3 best 在 W0 下 5 次触发中 1 次错误，并且 5 条可恢复轨迹全程未切换。",
            "经验区域依赖姿态、俯仰速度、世界速度和执行器挂起命令。散点中的成功与失败在二维投影存在重叠。事后统计为扫描覆盖内的机会比例，仅支持有限样本结论。"
        ], [table("原 G2 的离线可恢复机会和旧规则表现", "后端|来源|窗口|轨迹|可恢复|漏检|失配|错切换",
            [(r.backend, r.source, r.window, r.trajectories, r.recoverable, r.missed, r.unmatched,
              f"{r.wrong}/{r.triggered}" if r.triggered else "无触发")
             for r in oc[oc.source.isin(["S2", "S3"]) & (oc.checkpoint == "best")].itertuples()])],
        [fig("recoverability_pitch_rate", "真实候选的俯仰角和俯仰角速度", "每点对应一次实际捕获分支。")]),
        section(5, "真实末态数据集与初始化", [
            f"数据集含 {count_trajectories} 条独立轨迹与 {count_candidates:,} 个合法快照，包含 B0、S2、S3、S6、其他冻结策略和失败片段，456 条新生成，110 条历史轨迹仅用于训练。具备合法候选的轨迹与总轨迹数分别保留。",
            "轨迹先按来源和后端分层，再按完整轨迹划分训练、验证、测试、扰动测试和留一来源集。正式 30 组从固定留出轨迹中每轨取一个候选，各策略、各种子共享初态。True 与 Learned B 分别物理生成；快照拒绝跨后端恢复。",
            "恢复后继续原时间并保留延迟 FIFO、网络历史、前一 PPO 命令和驱动内状态。短历史在起立过程中积累。人工初态使用独立的 15 套配对参数。"
        ], [table("轨迹级划分", "后端|划分|轨迹|候选",
            [(r.backend, r.split, r.trajectories, r.candidates) for r in bank.itertuples()])],
        [fig("data_split", "训练和测试按完整轨迹隔离", "Learned B 和 True 独立生成与恢复，避免重用相邻帧。")]),
        section(6, "真实末态捕获 PPO", [
            "以人工平衡初态和实际轨迹快照混合训练。课程由容易合法状态逐步加大动态样本比重和许可的俯仰误差及俯仰速度，名义动态比例为 20%、40%、60%、70%。奖励含存活、姿态、角速度、平移、命令幅度、命令变化与支撑。",
            "C0 为冻结 G2。C0-Control 从随机初始化且仅用人工初态训练，C1 从随机初始化使用混合初态，C2 从 G2 初始化用较低学习率继续纯 PPO，C3 使用混合初态和短历史并从随机初始化学习。另训练 True 的 C2 作为匹配参考。",
            f"完成 {len(runs)} 个正式采集训练作业，各 {int(runs.steps.min()):,} 条新交互，另有三项各 65,536 步的捕获导引；C2 的 G2 既有成本在索引中单列。CPU 预算小于任务提出的建议长训练预算，因此负面结论限定于已覆盖的训练规模。",
            "C3 当前帧 7 维，加过去 5 帧的俯仰、俯仰角速度、前轮平均速度、后轮平均速度、上一命令，共 32 维。过去帧间隔 20 ms，跨度 100 ms。C1 与 C3 共享真实快照与训练步数，观察到组间差异，仍需独立调参实验估计历史的纯效应。"
        ], figures=[fig("learn_capture_learned_reference_C3", "C3 三种子学习曲线",
            "保留课程推进、动态 10 秒、人工 10 秒和低速表现，验证结果用于选择检查点。")]),
        section(7, "动态捕获范围与持续平衡", [
            "冻结 C2 原始 Gate B 得分 21/90，G2 为 16/90，均为 10 秒及 60 秒。均值 +5.6 个百分点，种子 42 下降 1/30，原方案未通过迁移改善门槛。C3 首个留出集 33/90，C1 为 26/90。C3 人工初态 45/45。",
            "验证集独立选出的 C3 用新生成的前瞻银行确认。True 上同一批 30 个位置物理快照，三个种子各 12/30，冻结 G2 的三个种子为 2/30、6/30、7/30。匹配 True C2 得 9/30、9/30、10/30，冻结 G3 为 2/30、3/30、0/30。确认改善门槛通过，绝对捕获目标仍未达到。",
            "首个留出集的动态低速结果为 C1 3/90，冻结 G2、C2、C3 均为 0/90。C3 达到存活时长的试验可能继续发生平移。长期指标使用成功样本位移和速度 RMS，并保留全部失败的原始分母。"
        ], [table("首次真实留出集", "策略|训练后端|种子 42、73、2026 的 10 秒|10 秒|60 秒|低速 10 秒", capture_rows),
            table("前瞻确认 每组 90 次", "训练后端|策略|基线 10 秒|新 10 秒|新 60 秒|增幅 百分点|人工 10 秒", confirmation_rows)],
        [fig("capture_region_g2_c3", "同一联合状态上的冻结 G2 和 C3", "两图共享轴和初态。各策略种子的重复初态投影可能重叠。")]),
        section(8, "使用实际捕获反馈的起立 PPO", [
            "起立仍需足够的前进动量和有效后轮卸载。候选满足宽因果条件才结算终端奖励。每第六次候选用冻结 Capture 策略在同一物理环境持续滚动 2、5 或 10 秒，奖励取决于实测结果并惩罚异常速度、角速度和切换动作跳变。其余候选只使用当前状态可计算的成形项。",
            "捕获演员的动作不进入起立 PPO 样本。实测积分的额外物理子步单列。三项随机初始化试训均用种子 42。True 训练课程包含五次自然地面候选实际滚动，其中三次通过当时课程时长。独立自然四轮验证的 10 秒捕获始终为零。",
            "在固定的 30 条同源地面测试中，旧种子 42 起立达到 30/30 双轮支撑。两个 C2-U3 试训策略也达到 30/30，但共同规则下可接管及完成均为零。换用确认的 C3 后，课程状态的捕获反馈更常成功，仍未在独立自然地面形成可用切换。末态质量未实现可验收改善。"
        ], [table("实际执行的起立导引", "试训|起立步|候选|滚动|通过|自然滚动|自然通过|额外控制步|额外物理子步", stats),
            table("独立自然地面验证", "试训|最佳双轮支撑|期末支撑|最高可接管比例|最高 10 秒捕获|期末课程", pilot_checks)],
        [fig("swingup_credit_learned_reference", "终端反馈的真实滚动计数", "种子 42 的 C2 导引，未达到自然起立验收。")]),
        section(9, "双技能配对协调实验", [
            "A 和 B 共享原起立，分别使用冻结 G2 和新捕获。正式 C 和 D 需要通过 Gate C 的新起立；两格及 True 体系对应格未执行。单种子 pilot 矩阵保留 A、B、C、D 和 T-A、T-B、T-C、T-D 的冻结对照，每格 30 次，所有起立学习组合为 0/30。",
            f"共同 Guard 下，Learned B 体系 A→B(C2) 的 60 秒贡献为 {100*(t['B'].rate_success_60-t['A'].rate_success_60):+.1f} 个百分点。True T-A→T-B 贡献为 {100*(t['T-B'].rate_success_60-t['T-A'].rate_success_60):+.1f} 个百分点。独立前瞻确认的 C3 额外替换实验由 14/90 提高至 19/90，提升 5.6 个百分点。起立主效应、联合改善和交互作用均缺少通过 Gate C 的正式单元。",
            "正式公共仿真规则 sim_rise 使用俯仰 13–35°、角速度 −0.85 至 2.30 rad/s、速度不超过 0.55 m/s、轮速引用峰值不超过 16 rad/s、挂起命令绝对峰值不超过 1，正常前双轮支撑并连续 1 拍。sim_delayed_rise 原捕获最优规则和新捕获最优 sim_rise 的补充对照包含规则差异。",
            "sensor_rise 只使用可因果估计的信号，俯仰 13–36°、角速度 −0.80 至 2.40 rad/s、轮速推估速度不超过 0.63 m/s、连续 2 拍。所有规则冻结于独立开发集。True 开发轨迹参与阈值筛选，测试初态独立留出。"
        ], [table("因果仿真和传感规则的 60 秒结果", "组合|目标后端|规则|60 秒", selection_rows)]),
        section(10, "学习型执行器到合成真值的迁移", [
            "同一原起立与同一种子捕获策略部署在 Learned B 自域及 True 环境，并共享配对初态。共同仿真 Guard 下，C2 替换组自域 1/90、跨模型 12/90。冻结 G2 的对应两组为 0/90 和 14/90。",
            "C3 的独立补充替换实验为自域 4/90、跨模型 19/90。说明更强的动态末态策略在部分自然起立轨迹上可以连续接管，三种子 80% 的迁移任务仍未成立。True 同域 T-B 52/90，保持为匹配参考。",
            "真实生成的代表性视频保留从地面到接管的完整物理时间。T-B 的 60 秒样例和事后候选分支录像使用不同标题。前者由因果规则触发，后者展示离线找到的机会。"
        ], [table("共同规则 60 秒迁移汇总", "组合|训练后端|测试后端|完成",
            [(r.combo, r.train_actuator, r.test_actuator, f"{r.success_60}/{r.episodes}")
             for r in coord[(coord.variant == "common") & (coord.combo != "B0")].itertuples()]+
            [(f"{r.combo} 确认实验", "Learned B", r.test_actuator, f"{r.success_60}/{r.episodes}")
             for r in ce.itertuples()])],
        [fig("causal_c3_learned_b_to_true_60s_snapshot", "C3 捕获的因果模型间迁移示例", "S2 和 C3 均来自 Learned B，True 后端连续积分。")]),
        section(11, "训练种子与后续工况门槛", [
            "42、73、2026 分开训练且使用同种子技能配对。C2 方案的 Learned B→True 只有种子 73 在共同规则下完成 12/30。True→True T-B 的三个对应值为 0/30、27/30、25/30。多种子故障集中在未进入规则区，且出现一部分错误接管。",
            "按 3×3 组合配对原 S2 和 C3、原 S3 和 True C2，分别复用相同的 30 条自然四轮初态。S2 只有起立种子 73 出现成功，替换捕获种子后完成数为 18–20/30。新起立主试验被 Gate C 阻断。有限未知工况和真 3D 连续任务为 NOT RUN，要求两套完整组合均达到标称三种子 80%。"
        ], [table("各训练种子的切换数、10 秒和 60 秒 每组 30 条", "组合|后端|42|73|2026", seed_ground)],
        [fig("cross_seed_60s", "现有策略的捕获与起立交叉种子诊断", "这 18 个配对条件复用现有策略和初态。")]),
        section(12, "PPO 与传统控制的配对比较", [
            "B0 的固定起立与反馈捕获使用与 PPO 相同的 30 条自然初态。B0 以 12/30 完成 60 秒，12/30 达到低速 10 秒。T-B 在 90 次种子配对上 52/90 完成 60 秒，低速 0/90。从相同初态观察到传统反馈的守位优势。",
            f"在通过 10 秒的样本中，B0 末段速度 RMS 中位数为 {base.tail_velocity_rms_success_median:.3f} m/s，绝对位移中位数 {base.abs_displacement_m_success_median:.3f} m，T-B 分别为 {t['T-B'].tail_velocity_rms_success_median:.3f} m/s 和 {t['T-B'].abs_displacement_m_success_median:.3f} m。",
            "传统法依赖人工起立时序及反馈参数；PPO 法依赖训练环境动态分布、课程和验证。对照共用底层 WheelPD 和锁定的物理参数，本试验保留两类控制的成功与失败记录。"
        ], [table("成功样本运动质量中位数", "组合|起立至切换 s|行程 m|正功 J|俯仰 RMS °|末速 RMS m/s|位移 m",
                [(r.combo, *[nfmt(r[k+"_success_median"] if isinstance(r,pd.Series) else getattr(r,k+"_success_median"))
                             for k in ("switch_s","travel_m","positive_work_j","pitch_rms_deg","tail_velocity_rms","abs_displacement_m")])
                  for r in [base, t["A"], t["B"], t["T-A"], t["T-B"]]])],
        [fig("feedback_vs_new_capture_snapshot", "传统控制与新捕获策略同初态", "保留不同的捕获和失败过程。")]),
        section(13, "与论文图 6 的对应", [
            "论文图 6 讨论技能启动域与上一技能终止分布的重叠。本研究将终止分布测量落到真实积分的联合状态，包含接触和执行器内部记忆；同后端动态快照构成下一技能的一部分训练初态。",
            "独立的起立和捕获 PPO 通过因果条件切换，接管处连续积分。使用冻结捕获策略的实际终端滚动为起立 PPO 提供信用分配，是本项目采用的扩展。论文图示用于研究设计对照，本报告中的数值来自本项目配置与实验。"
        ]),
        section(14, "研究结论与下一阶段门槛", [
            "原失败同时来自可恢复候选漏检与起立末态分布失配。窗口改变能恢复特定检查点和种子的成功，S2 的八组消融仍然为零。真实快照和短历史扩大了捕获范围，独立 C3 确认的绝对成功率为 40%。",
            "实际终端反馈有充分的滚动记录，但有限试训无法使自然地面产生经独立验证的接管。完整任务贡献只估计了原起立上的捕获替换，不能估计三种子起立贡献和交互。守位性能与多种子成功率均低于工程阈值。",
            f"自动化测试 {pytest_result}。交付保留 {len(manifest)} 项视频清单记录及其帧级物理日志、数据、模型、脚本和工况门槛记录。阶段决策为继续 Phase 12.4.1 的捕获与起立协调验证，Phase 12.5 和 Phase 12.6 本轮不启动。"
        ]),
    ]

    evidence = [
        ("冻结审计与复现", "80 项哈希及三个历史协议", "80 项比对一致，0/60、12/60、16/20", "PASS", "freeze_manifest.json"),
        ("候选扫描及窗口归因", "独立轨迹和可复核的配对扫描", f"{scanned_tracks} 条轨迹，{len(scan):,} 分支", "PASS", "handover_diagnostics"),
        ("真实快照 PPO", "三种子对照与独立留出", f"{count_trajectories} 条轨迹，{count_candidates:,} 快照，{len(runs)} 作业", "PASS", "capture_training_index.csv"),
        ("原 C2 Gate B", "≥10 个百分点、无种子下降、人工 ≥95%", "+5.6 个百分点，42 下降 1/30，人工 45/45", "FAIL", "gate_b.json"),
        ("C3 前瞻确认", "相同改善门槛", "36/90 对 15/90，+23.3 个百分点，人工 45/45", "PASS", "capture_confirmation/gate_b_replication.json"),
        ("绝对捕获成功率", "动态 10 秒 ≥90%，60 秒 ≥80%", "C3 前瞻 36/90、36/90", "FAIL", "capture_confirmation/by_seed.csv"),
        ("有效双轮支撑", "≥90%", "原 S2 90/90，C2-U3 导引 30/30", "PASS", "coordination_pilot/summary.csv"),
        ("Learned B 进入接管区", "≥90%", f"原起立+C2 共同规则 {t['B'].eligible}/90，U3 自然验证 0", "FAIL", "coordination/summary.csv"),
        ("实际捕获终端反馈", "实际积分与可追溯信用分配", "196,608 起立步，168 捕获滚动，143,850 额外物理子步", "PASS", "swingup_pilot/"),
        ("Gate C", "从自然四轮得到可验收的起立末态", "三项导引独立自然验证均 0% 捕获", "FAIL", "swingup_confirmed_capture_pilot/"),
        ("三种子正式 2×2", "A–D 及 T-A–T-D、独立技能和交互贡献", "A/B、T-A/T-B 完成，C/D 家族未运行", "PARTIAL", "coordination/contributions.csv"),
        ("Learned B→True 完整任务", "10 秒 ≥85%，60 秒 ≥80%", "C2 12/90，C3 19/90，起立均为原 S2", "FAIL", "coordination_confirmed_capture/summary.csv"),
        ("True→True 完整任务", "60 秒 ≥80%，各种子建议 ≥70%", "T-B 52/90，种子 42、73、2026 分别 0、27、25/30", "FAIL", "coordination/by_seed.csv"),
        ("低速守位", "末段速度 RMS 尽量 ≤0.10 m/s", "正式跨模型 C2 成功样本 0.200 m/s，B0 0.038 m/s", "FAIL", "coordination/summary.csv"),
        ("未知工况与空间任务", "两套标称完整组合通过后执行", "前置门槛未通过", "NOT RUN", "stage_status/robustness.json"),
        ("验证和科研交付", "测试、真实帧、原始数据、中文报告", pytest_result, "PASS", "jobs/pytest.txt"),
        ("进入 Phase 12.5", "Gate A–E 和标称多种子完整任务达标", "自然四轮过渡和守位尚未达标", "BLOCKED", "NEXT_STAGE_PHASE12_5_GATE.md"),
    ]
    sections[-1]["tables"] = [table("阶段验收", "验收项目|预定目标|实际结果|状态|证据文件", evidence)]
    report_dir = root / "reports"
    report_dir.mkdir(exist_ok=True)
    title = "基于学习型执行器的四轮机器人动态平衡控制研究"
    subtitle = "真实动态末态捕获与强化学习技能协调优化"
    abstract = ("本研究采用真实积分得到的动态末态训练独立捕获 PPO，并用冻结捕获演员的实际闭环结果训练起立策略。"
                "窗口与检查点交互以及末态分布失配共同限制原起立成功。验证集选出的 C3 在独立确认中由冻结策略 15/90 "
                "改善到 36/90，三个种子均为 12/30。三项限额起立试训均未通过独立自然四轮验证。"
                "冻结起立下的捕获替换实现了从地面连续 60 秒的因果样例。完整三种子技能协调、低速守位和后续工况仍未达到验收门槛。")
    references = [
        f"原论文 Figure 6 与邻近正文，arXiv:2611.18365v1。{PAPER}",
        "Wheelie Robot RL Phase 12.2 执行器辨识、Phase 12.3 双轮平衡与 Phase 12.4 动态起立冻结记录。",
        "Phase 12.4.1 配置 configs/phase12_4_1/evaluation_protocol.yaml 与 results/phase12_4_1 原始日志。",
    ]
    (report_dir / "PHASE12_4_1_FINAL_REPORT.md").write_text(
        f"# {title}\n\n## {subtitle}\n\n{abstract}\n\n" + "\n\n".join(md(s) for s in sections)
        + "\n\n## 参考文献\n\n" + "\n".join(f"- {s}" for s in references) + "\n", encoding="utf-8")
    appendix = {
        "BASELINE_AUDIT": (1,2), "HANDOVER_DIAGNOSIS": (3,4), "RECOVERABILITY_REPORT": (4,),
        "CAPTURE_DATASET_AUDIT": (5,), "CAPTURE_TRAINING_REPORT": (6,), "CAPTURE_EVALUATION": (7,),
        "GUARD_SELECTION": (9,), "SWINGUP_TRAINING_REPORT": (8,), "COORDINATION_2X2": (9,11),
        "TRANSFER_REPORT": (10,12), "ROBUSTNESS_REPORT": (11,), "SPATIAL_REPORT": (11,), "TEST_REPORT": (),
    }
    extra = {
        "BASELINE_AUDIT":"完整哈希在 `results/phase12_4_1/freeze_manifest.json`。变更前基线提交为 45eff42。",
        "HANDOVER_DIAGNOSIS":"证据见 `handover_diagnostics/window_episodes.csv`、`checkpoint_window_factorial.csv`、`factorial_effects.csv`。",
        "RECOVERABILITY_REPORT":"候选点和每轨标签见 `handover_diagnostics/candidate_rollouts.csv`、`recoverability_by_trajectory.csv`、`failure_taxonomy.csv`。",
        "CAPTURE_DATASET_AUDIT":"实际联合状态档案位于 `data/processed/phase12_4_1/`。归档中的 pickle 限本项目可信归档。分组索引为 `trajectories.csv`。",
        "CAPTURE_TRAINING_REPORT":"逐种子训练步数、先验训练步数、验证表现和耗时位于 `capture_training_index.csv`，各检查点、课程日志和 CSV 在 `models/phase12_4_1/capture/`。",
        "CAPTURE_EVALUATION":"初次 `capture_evaluation/formal_starts.json` 与独立确认 `capture_confirmation/starts.json` 保存测试轨迹和候选索引。",
        "GUARD_SELECTION":"`guard_selection/development_scores.csv` 为验证阶段参数评估。冻结正文与全部备选规则见 `guard_selection/frozen_guards.json`。",
        "SWINGUP_TRAINING_REPORT":"在三个导引中，课程候选包括 302 至 344 次，固定每六次采样一次进入真实冻结捕获。成功、失败和有效时长写入每个目录的 `captured_examples.csv`、`validation.csv` 和 `run.json`。",
        "COORDINATION_2X2":"`coordination_pilot` 是种子 42 限额诊断。正式 `coordination/contributions.csv` 仅保留表头，捕获替换效应见相邻 `capture_replacement_effect.csv`。",
        "TRANSFER_REPORT":"C3 分种子按 `coordination_confirmed_capture/by_seed.csv` 保存。\n\n" +
            md({"title":"C3 附加迁移分种子","paragraphs":[],"figures":[],"tables":[table(
                "C3 附加迁移的 60 秒","组合|后端|种子|切换|60 秒",
                [(r.combo,r.test_actuator,r.seed,r.switch,r.success_60) for r in ces.itertuples()])]}),
        "ROBUSTNESS_REPORT":"**NOT RUN**。绝对延迟 40–120 ms、死区 0.03–0.12、质量 18–24 kg、质心、摩擦和分阶段扰动依赖标称门槛。证据 `stage_status/robustness.json`。",
        "SPATIAL_REPORT":"**NOT RUN**。完整 3D free joint 的标称、轮地不对称、横向初态扰动与外力测试依赖标称门槛。证据 `stage_status/spatial.json`。",
        "TEST_REPORT":f"全量执行 `python -m pytest -q`，实际结果 **{pytest_result}**。新测试覆盖快照恢复、后端隔离、窗口边界、历史时序、真实终端步数及双技能连续切换。CLI 快速链也实际运行，见 `jobs/quick.txt`。"
    }
    for name, chapter in appendix.items():
        parts = [f"# Phase 12.4.1 {name}", extra[name], *(md(sections[i-1]) for i in chapter)]
        (report_dir / f"PHASE12_4_1_{name}.md").write_text("\n\n".join(parts).rstrip()+"\n", encoding="utf-8")
    (report_dir / "NEXT_STAGE_PHASE12_5_GATE.md").write_text(
        "# Phase 12.5 进入门槛\n\n**BLOCKED**\n\n"
        "Phase 12.4.1 的自然四轮起立未形成可验收的接管末态。C3 留出 60 秒为 36/90，"
        "完整的 Learned B→True 正式 D 和 True→True 正式 T-D 均未运行。进入 Phase 12.5 前需要冻结新的"
        "自然起立和捕获策略并复核三种子配对名义结果，完整 60 秒各 ≥80%，跟踪守位与失效类别。"
        "本轮无 Phase 12.5 速度跟踪与 Phase 12.6 着陆实验。\n",encoding="utf-8")
    spec = dict(title=title, subtitle=subtitle, refs=references, abstract=abstract, sections=sections)
    write_json(out / "word_source.json", spec)
    subprocess.run([str(word_python or sys.executable), "-m", "src.phase12_4_1.word",
                    str(out / "word_source.json"), str(report_dir / DOCX_NAME)], cwd=ROOT, check=True)
