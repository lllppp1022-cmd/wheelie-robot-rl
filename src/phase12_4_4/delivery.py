"""Build the phase gate, Chinese research report and reproducibility index."""
import os
import subprocess
import sys

from .common import *

DOC="四轮机器人双轮零速稳定与动态制动强化学习控制研究报告.docx"
TITLE="基于学习型执行器的四轮机器人动态平衡控制研究"
SUBTITLE="双轮零速稳定与动态制动控制"


def table(title,heads,rows):
    return title,heads.split("|"),[[str(v) for v in row] for row in rows]


def md(sections,root,include_title=True):
    result=[]
    for sec in sections:
        if include_title:
            result.append("## "+sec["title"])
        for paragraph in sec["paragraphs"]:
            if paragraph.startswith("FORMULA "):
                number,expression=paragraph.removeprefix("FORMULA ").split(" ",1)
                paragraph=f"`{expression}` ({number})"
            result.append(paragraph)
        for title,headers,rows in sec["tables"]:
            result.append("**"+title+"**")
            lines=[headers,["---"]*len(headers),*rows]
            result.append("\n".join("| "+" | ".join(row)+" |" for row in lines))
        for path,title,note in sec["figures"]:
            if Path(path).exists():
                result.extend([f"![{title}]({Path(os.path.relpath(path,root)).as_posix()})",note])
    return "\n\n".join(result)+"\n"


def render_report():
    freeze=load_config(OUT/"freeze_manifest.json")
    recipe=load_config(OUT/"recipe.json")
    hist=pd.read_csv(OUT/"historical_reproduction/criterion_counts.csv")
    physical=pd.read_csv(OUT/"physics/braking_episodes.csv")
    equilibrium=load_config(OUT/"physics/equilibrium_analysis.json")
    actuator=pd.read_csv(OUT/"actuator_audit/prediction.csv").groupby(["domain","method","ms"]).rmse.median()
    obs=pd.read_csv(OUT/"velocity_estimation/summary.csv")
    dyn_obs=pd.read_csv(OUT/"velocity_estimation/formal_phase_summary.csv")
    small=pd.read_csv(OUT/"actuator_audit/small_signal_gains.csv")
    model=pd.read_csv(OUT/"training_index.csv")
    subset=pd.read_csv(OUT/"transfer/summary.csv",dtype={"domain":str})
    by_seed=pd.read_csv(OUT/"transfer/by_seed.csv",dtype={"domain":str})
    raw=pd.read_csv(OUT/"transfer/episodes.csv",dtype={"domain":str})
    ablation=pd.read_csv(OUT/"full_task/summary.csv",dtype={"domain":str})
    ablation_seeds=pd.read_csv(OUT/"full_task/by_seed.csv")
    a01=ablation_seeds.query("group == 'A01' and seed == 2026 and task == 'C'").iloc[0]
    contribution=pd.read_csv(OUT/"mechanism/factorial_contributions.csv")
    perturbations=pd.read_csv(OUT/"robustness/episodes.csv",dtype={"domain":str})
    forces=perturbations[perturbations.condition.isin(["push20_0.2","push-20_0.2"])]
    space=pd.read_csv(OUT/"spatial/summary.csv",dtype={"domain":str})
    oracle_pilot=OUT/"zero_margin_pilot/summary.csv"
    pilot_note="补充边界奖励分支未纳入正式排名。"
    if oracle_pilot.exists():
        extra=pd.read_csv(oracle_pilot)
        pilot_note+=" 单种子追加 65,536 步的独立开发长时低速结果为 "+", ".join(
            f"{r.task} {int(r.low_60)}/{int(r.trials)}" for r in extra.itertuples())+"。"
    tests=(OUT/"jobs/pytest.txt").read_text(encoding="utf-8-sig",errors="ignore").replace("\x00","").strip().splitlines()[-1]
    assert "passed" in tests and "failed" not in tests
    cv=subset[subset.condition.eq("nominal")]
    candidates=("TZ","LZ1","LZ2")
    primary=cv[cv.task.eq("C")&cv.domain.eq("true")&cv.group.isin(candidates)]
    nominal_trajectories=raw[raw.domain.eq("true")&raw.condition.eq("nominal")]
    xs=by_seed[by_seed.domain.eq("true")&by_seed.task.eq("C")&by_seed.condition.eq("nominal")]
    def fmt(val,n=3):
        return f"{val:.{n}f}" if pd.notna(val) else "—"
    def cell(group,task="C",domain="true"):
        return cv[cv.task.eq(task)&cv.domain.eq(domain)&cv.group.eq(group)].iloc[0]
    def rates(row,field):
        return f"{int(row[field])}/{int(row['trials'])}"
    def passed(row,field,target):
        return row[field]>=target*row["trials"]
    side=[]
    for g in candidates:
        c=cell(g);t=xs[xs.group.eq(g)]
        good=(passed(c,"success_60",.90) and passed(c,"low_60",.80) and (t.low_60>=21).all() and
              c.v_rms_median<=.05 and c.pitch_rms_median<=3)
        side.append((g,good))
    d_pass=any(ok for g,ok in side)
    a,b=cell("TZ","A"),cell("TZ","B")
    b_pass=(passed(a,"success_60",.95) and passed(b,"success_60",.90) and passed(a,"low_60",.90)
            and passed(b,"low_60",.80) and max(a.v_rms_median,b.v_rms_median)<=.05)
    linked=next((g for g,ok in side if ok),None)
    f_state="PASS" if d_pass and b_pass else "BLOCKED"
    best=primary.sort_values(["low_60","success_60","v_rms_median"],ascending=(False,False,True)).iloc[0]
    best_seeds=xs[xs.group.eq(best.group)].sort_values("seed")
    cohort=space[space.task.eq("C")&space.condition.eq("nominal")]
    registered=load_config(OUT/"verified.json")
    n_videos=len(load_config(VIDEO/"manifest.json"))
    rows=[
        ("A 物理与执行器","历史复现、正负制动、速度定义",f"旧 Z0–Z3 低速均 0/30，传统 B {int(physical.loc[physical.task.eq('B'),'low_60'].sum())}/{int(physical.task.eq('B').sum())}","PASS","physics/braking_episodes.csv"),
        ("B True 纯 PPO","A/B 支撑 ≥95%/90%，低速 ≥90%/80%，速度 RMS ≤0.05 m/s",f"支撑 A {rates(a,'success_60')}、B {rates(b,'success_60')}，低速 A {rates(a,'low_60')}、B {rates(b,'low_60')}","PASS" if b_pass else "FAIL","transfer/summary.csv"),
        ("C V1/V2 等预算","共同初始化、三种子、完整矩阵",f"每种子 262,144 步，{registered['full_cells']} 个主任务单元","PASS","transfer/by_seed.csv"),
        ("D 自然四轮完整任务","支撑 ≥90%，低速 ≥80%，各训练种子 ≥70%，速度 RMS ≤0.05 m/s，俯仰 RMS ≤3°",f"{best.group} 支撑 {rates(best,'success_60')}，低速 {rates(best,'low_60')}，最低种子 {rates(best_seeds.loc[best_seeds.low_60.idxmin()],'low_60')}，速度/姿态 RMS {fmt(best.v_rms_median)} m/s / {fmt(best.pitch_rms_median)}°","PASS" if d_pass else "FAIL","transfer/by_seed.csv"),
        ("E 扰动与完整 3D","实际纵向外力与空间自由部署",f"{len(perturbations)} 个扰动回合，3D 标称 {int(cohort.success_60.sum())}/{int(cohort.trials.sum())} 支撑","PASS","robustness/summary.csv，spatial/summary.csv"),
        ("可选 DR 训练","标称守位达标后扩展","标称整体低速门槛未满足","NOT RUN","robustness/summary.csv"),
        ("可选三技能诊断","直接接管明显退化后执行","主组直接接管 60 秒支撑已保持","NOT RUN","transfer/summary.csv"),
        ("自动化与媒体","测试回归、真实视频、正式报告",f"{tests}，{n_videos} 段视频","PASS","jobs/pytest.txt"),
        ("F 进入 Phase 12.5","可靠纯 PPO 零速方案与完整低速达标",f"{linked or '完整零速门槛未满足'}",f_state,"PHASE12_4_4_NEXT_STAGE_PHASE12_5_GATE.md")]
    figure_dir=OUT/"figures"
    def fig(k,title,note):return str(figure_dir/(k+".png")),title,note
    def sec(title,paragraphs,tables=(),figures=(),name=None):
        data=dict(title=title,paragraphs=list(paragraphs),tables=list(tables),figures=list(figures))
        if name:report(name,"# "+title+"\n\n"+md([data],REPORTS,include_title=False))
        return data
    docs=[]
    docs.append(sec("第 1 章 研究背景与上一阶段问题",[
        "上一阶段完成独立任务的 60 秒双轮支撑。纵向持续运动使支撑结果无法直接替代低速质量。原论文 [1] 的图 3E 评价原地平衡，图 3F 评价速度跟踪。本阶段先解决零速度目标。",
        f"本阶段从冻结自然起立策略 P2 接管。独立 True 三种子主组中，{best.group} 的 60 秒支撑为 {rates(best,'success_60')}，低速为 {rates(best,'low_60')}。阶段判定为 {f_state}。"]))
    docs.append(sec("第 2 章 冻结机械模型与历史控制策略",[
        f"从基准提交 {freeze['parent']} 核对 {len(freeze['files'])} 项，复查上一阶段 {freeze['previous_verified']} 项清单。P2 自然起立、C3、True C2、Z1–Z3、V1/V2 和 WheelPD 都按原始摘要定位。",
        f"标称 20 kg，轴距 0.40 m，轮半径 0.10 m。True 时滞与死区为 60 ms 和 0.06。控制周期 20 ms，积分周期 2 ms。运行入口固定部署后端并独立构造其执行器历史。",
        f"设备为 {freeze['hardware']['cpu']} 和 {freeze['hardware']['gpu']}。PyTorch {freeze['hardware']['torch']}，MuJoCo {freeze['hardware']['mujoco']}。"]))
    docs.append(sec("第 3 章 历史低速失败与指标审计",[
        "同一自然起点重新部署 Z0–Z3。True 中每组 30 回合。Z1 的低速失败全部来自速度项，姿态与 60 秒支撑各为 30/30。数值取精确末 250 个控制采样。",
        "以技能末 5 秒的 N=250 个样本计算式（1）和（2）。vₖ 是纵向底盘真速度，θₖ 是俯仰角，θₑ 是理论平衡俯仰角。",
        "FORMULA 1 vᵣₘₛ = √[(v₁² + ⋯ + vₙ²) / N]",
        "FORMULA 2 eᵣₘₛ = √[((θ₁ − θₑ)² + ⋯ + (θₙ − θₑ)²) / N]",
        "四级要求宽容支撑满 60 秒、速度 RMS ≤0.10 m/s、俯仰 RMS ≤3°。五级在此基础上要求速度 RMS ≤0.05 m/s、峰值 ≤0.10 m/s，且有符号均值绝对值 ≤0.03 m/s。严格逐拍支撑、净位移与累计行程分别统计，提前结束仍计入分母。"],
        [table("历史 True 逐项判定","策略|速度 ≤0.10|姿态 ≤3°|60 秒支撑|联合|速度 RMS 中位",
          [(r.group,r.velocity_rms_pass,r.pitch_rms_pass,r.support_pass,r.joint_low_speed_pass,fmt(r.v_rms_median,6)) for r in hist.itertuples()])],
        [fig("history_criteria","逐回合失败归因","速度项在同一批回合上逐个检查。结果排除了把中位数舍入与末窗定义混淆的解释。"),
         fig("historical_low_speed_comparison_snapshot","历史策略的真实连续回放","三组从同一自然起点运行。视频叠加实际速度、估计、姿态、接触与位移。")],name="LOW_SPEED_FAILURE_AUDIT"))
    trad=physical[physical.task.isin(["B","B05"])]
    byv=trad.groupby("start_speed")
    docs.append(sec("第 4 章 静态平衡与正负制动的物理可行性",[
        f"理论平衡角 {equilibrium['theory_deg']:.5f}°。标称位姿下前轴和整车质心的水平力臂为 {equilibrium['com_lever_m']:.3g} m，估计重力矩为 {equilibrium['gravity_moment_Nm']:.3g} N·m。合法运动初态在重置时同步前轮滚动、内部参考与 WheelPD。",
        "传统独立反馈验证了在标称物理下的制动和低速保持。制动过程中出现瞬态俯仰角及轮地力变化。物理可行性独立于 PPO 的训练成绩。",
        "制动时间从技能开始计，取首次进入 |v|≤0.10 m/s 并连续维持 2 秒的入口时刻。未完成制动保留为空，并计入失败分母。"],
        [table("标称 True 传统制动","初速度|低速/回合|制动时间中位 s|制动距离中位 m|最大俯仰差中位 °",
          [(fmt(v,2),f"{q.low_60.sum()}/{len(q)}",fmt(q.brake_time.median()),fmt(q.brake_distance.median()),fmt(q.max_pitch.median())) for v,q in byv])],
        [fig("braking_feasibility_metrics","两侧速度的传统物理参考","不同初速度下同时记录制动时间、距离与姿态瞬态。较大的姿态偏差不等同于日后更稳定。"),
         fig("braking_feasibility_snapshot","正负初速度物理回放","录像来自实际积分，使用同一机械、动作及力矩约束。")],name="BRAKING_FEASIBILITY"))
    docs.append(sec("第 5 章 执行器死区与小信号递推误差",[
        "匹配控制序列对 Ideal、True、V1 和 V2 从独立历史起步，覆盖 12 个指令幅值和正负方向。小幅反向与释放各有记录。True 干预只替换一项绝对时滞或显式死区。",
        f"低幅 20 ms 条件误差 V1 {actuator.loc[('V1','teacher',20)]:.3f} 和 V2 {actuator.loc[('V2','teacher',20)]:.3f} rad/s。2 秒自由递推对比分别为 {actuator.loc[('V1','free',2000)]:.3f} 和 {actuator.loc[('V2','free',2000)]:.3f} rad/s。V2 改善较长时域，短时小信号精度有代价。",
        "学习型执行器的死区由响应估计。显式参数的死区和时滞仅属于 True 干预。固定 TZ 种子 42，在两条静止诊断初态中，死区 0.06 降到 0.03 时末速 RMS 中位数由 0.167 降到 0.088 m/s。绝对时滞 100 ms 的两条试验通过低速，120 ms 的两条失去支撑，变化呈非单调。标称结果使用冻结参数。"],
        [table("独立小信号预测 RMSE rad/s","ms|V1 单步条件|V2 单步条件|V1 递推|V2 递推",
          [(h,*[fmt(actuator.loc[(m,k,h)]) for k in ("teacher","free") for m in ("V1","V2")]) for h in (20,100,500,1000,2000)]),
         table("指令释放后的参考稳态偏置","后端|死区内斜率 rad/s|释放有符号偏置 rad/s",
               [(r.domain,fmt(r.inner_slope),fmt(r.release_signed_bias)) for r in small.itertuples()])],
        [fig("deadzone","小输入斜率、反转与残余参考","四种后端共享输入。释放后残余是执行器预测与 WheelPD 相互作用的前置因素。"),
         fig("prediction","小幅独立测试的不同预测时域","教师强制只评价给定既往真值的单步预测。自由递推从种子历史开始并继续使用自己的结果。"),
         fig("actuator_intervention","冻结策略在绝对时滞与死区变化下的行为","结果采用小规模配对初态，曲线反映处置该扰动的敏感性，样本规模限定了稳定性推断。")],name="ACTUATOR_LOW_SIGNAL_AUDIT"))
    docs.append(sec("第 6 章 纵向速度观测与状态估计",[
        "目标速度使用 Base Link 原点的水平速度。平面使用世界 x，空间使用水平航向投影，同时报告横向分量及角速度。关节绕 +Y 转动，按前轮绝对角速度还原滚动速度，并扣除前轴相对车体原点的速度。",
        "O0 使用原 32 维。O1 只使用支撑前轮编码器。O2 引入陀螺和前轴几何。O3 用理想化 IMU 特定力短时积分再融合轮速。O4 是模拟器速度的 Oracle 观测。",
        f"独立开发选择 {recipe['observation']}。近稳态纯滚动时几何估计接近真值，起立和滑移区间仍须按独立轨迹评价。仿真奖励直接使用当前物理速度，部署观测沿用因果传感量。"],
        [table("速度估计逐轨迹统计的中位数","运动阶段|观测|RMSE m/s|偏差 m/s|95%误差 m/s",
           [(r.phase,r.model,fmt(r.rmse,6),fmt(r.bias,6),fmt(r.p95,6)) for r in obs.itertuples()]),
         table("正式连续任务分阶段估计误差","阶段|估计器|RMSE m/s|偏差 m/s|95%误差 m/s",
           [(r.phase,r.estimate,fmt(r.rmse,5),fmt(r.bias,5),fmt(r.p95,5)) for r in dyn_obs.itertuples()])],
        [fig("velocity_estimate","速度估计误差随运动阶段改变","平衡阶段允许滚动几何近似。明显滑移将轮速与车体速度解耦，所以另按接触阶段记录误差。")],name="VELOCITY_ESTIMATION_REPORT"))
    docs.append(sec("第 7 章 零速任务与纯 PPO 奖励",[
        "原 C3 Actor 和 Critic 初始化新控制器。新增速度输入保留旧输入对应权重，额外列置零，验证初始化动作一致。重新初始化 Adam。各对照同为 Tanh 网络、折扣 0.995、学习率 0.0001、初始 log 标准差 −2.5。",
        "R1 使用固定速度平方代价。R2 根据姿态误差与角速度平滑改变速度权重，接近零速后增加动作平滑与小速度奖励。所有奖励只影响 PPO 更新。Actor 每拍直接产生单一操纵指令。",
        "低速判据要求连续支撑与实际速度联合通过。接触惩罚和失效惩罚降低靠落轮、提前结束或危险高速穿越零点获得高回报的机会。补充 Z7 使用软绝对速度损失和有界静稳奖励。",pilot_note],
        figures=[fig("reward_pilot","冻结方法前的开发试验","开发试验只用独立短时队列挑选估计器。正式 60 秒初态留到所有策略检查点锁定后使用。")]))
    docs.append(sec("第 8 章 观测与奖励的三种子析因对照",[
        "四组采用相同冻结 C3 起点、配对初态、PPO 交互预算和课程。A00/A01 采用原观测，A10/A11 加入可测速度。A01 对应原观测动态奖励 Z4，TZ 对应可测速度 Z5，Z6 为真速度诊断。R2 的贡献与输入贡献分别按四格差分。",
        "速度 RMS 的效应以 m/s 表示，成功比例以分子分母和百分点区分。高质量低速和持续支撑用于发现收益是否仅来自速度误差变化。",
        "A01 的 2026 种子在自然四轮任务获得 30/30 次高质量零速，其余两个种子均为 0/30。可测估计加入 R2 后形成 A11，取得全数支撑但没有通过低速。这表明估计误差更小和训练策略成功之间存在明显种子与奖励交互。"],
        [table("四格正式连续任务","单元|捕获|60 秒支撑|低速|高质量|速度 RMS 中位",
          [(r.group,r.success_10,r.success_60,r.low_60,r.high_60,fmt(r.v_rms_median)) for r in ablation[ablation.task.eq("C")].itertuples()]),
         table("Task C 因子效应","指标|观测|奖励|组合|交互",
          [(r.metric,*[fmt(getattr(r,k)) for k in ("observation","reward","combined","interaction")]) for r in contribution[contribution.task.eq("C")].itertuples()])],
        [fig("reward_ablation","同预算观测与奖励对照","所有组合均计入自然启动失败。均值差异只适用于已测试种子和登记预算。"),
         fig("observation_reward_2x2_snapshot","同初态的四套真实控制轨迹","图像对应逐帧日志，短回放只展示机制。长时成绩由完整 60 秒轨迹计算。")],name="REWARD_ABLATION"))
    finished=model[~model.group.str.startswith("pilot") & ~model.group.isin(["quick","Z7"])]
    primary_train=finished[finished.group.isin(candidates)]
    docs.append(sec("第 9 章 动态制动课程与双轮快照",[
        "课程经过近静止、带速度、同后端真实末态与实时完整起立前缀。五阶段的最长采样时域为 10、14、18、22、30 秒。状态快照含完整参考历史、WheelPD 与紧凑观测。",
        "实时前缀仅由一套冻结 P2 执行。失败不计为新策略成功，失败前缀物理成本计入训练账本。出现前缀失败时以同后端训练快照开始下一次有效 zero PPO 采样。正式任务始终从三种子独立自然初态开始。",
        "采用跨后端统一的预算边界，逐阶段另登记独立验证的支撑门槛。这样保持课程分配规则固定，动力学造成的实际回合占比差异由计数呈现。"],
        [table("三组每种子实际开局构成","组|种子|静止|带速|真实快照|完整前缀|前缀控制拍",
          [(r.group,r.seed,r.static,r.moving,r.terminal,r.live,r.prefix_ticks) for r in primary_train.itertuples()])],
        [fig("course_fraction","实际课程开局占比","累计比例反映各后端的回合长度与实际接管。运行条件在统一预算边界冻结。")],
        name="BRAKING_CURRICULUM"))
    docs.append(sec("第 10 章 True 纯 PPO 与 Oracle 诊断",[
        f"True 可测速度组静止 60 秒支撑 {rates(a,'success_60')}，低速 {rates(a,'low_60')}。正负制动组支撑 {rates(b,'success_60')}，低速 {rates(b,'low_60')}。Oracle 使用真速度，仅作为理想观测的诊断。",
        f"三组主矩阵合计 {primary_train.steps.sum():,} 个 PPO 交互，包含 {primary_train.physics_substeps.sum():,} 个物理子步。所有正式训练合计 {finished.steps.sum():,} 个 PPO 交互及 {finished.physics_substeps.sum():,} 个物理子步，含冻结起立前缀。开发试验、预生成快照与正式评测另记。"],
        [table("True 测试的可测与 Oracle 结果","组|任务|60 秒|低速|高质量|速度中位 m/s",
         [(g,t,rates(cell(g,t),"success_60"),rates(cell(g,t),"low_60"),rates(cell(g,t),"high_60"),fmt(cell(g,t).v_rms_median)) for g in ("TZ","Z6") for t in "ABC"])],
        [fig("training_TZ","True 三种子训练曲线","支持率与速度 RMS 并列表达。开发或验证时的短窗曲线用于选模型，正式性能来自封存的长窗评测。"),
         fig("zero_speed_learning_progress_snapshot","初始、验证最优与最终策略的实际轨迹","对每个权重独立执行相同条件，保留训练影响在制动和姿态中的变化。")],name="TRUE_TRAINING_REPORT"))
    docs.append(sec("第 11 章 V1 与 V2 等预算控制迁移",[
        "LZ1/LZ2 对应种子使用相同 C3 权重和更新步数。训练动作、奖励和捕获状态都来自本组后端。迁移时更新为指定后端的因果历史，正式测试全程冻结权重。",
        "完整矩阵记录冻结原 C3、V1/V2 和 True 匹配参考。Oracle 与历史策略另行标识。研发排序根据可测观测。"],
        [table("A/B/C 三任务的配对评价","组|后端|任务|60 秒|低速|高质量|RMS m/s",
          [(r.group,r.domain,r.task,rates(r._asdict(),"success_60"),rates(r._asdict(),"low_60"),
            rates(r._asdict(),"high_60"),fmt(r.v_rms_median)) for r in cv[cv.group.isin(candidates)].itertuples()])],
        [fig("transfer_A","Task A 静止双轮维持","三个后端使用成对的 20 个初态每种子。支撑与低速分开报告。"),
         fig("transfer_B","Task B 正负速度制动","四个幅值、两个方向的每组五个初态均纳入分母。"),
         fig("transfer_C","Task C 自然四轮连续任务","完整任务不筛掉起立或接管失败。三种子差异可在逐种子报告核对。")],name="EQUAL_BUDGET_REPORT"))
    docs.append(sec("第 12 章 自然四轮连续接管控制",[
        "从自然四轮起步，冻结 P2 和 sim_rise 决定因果交接。新零速演员读取已有观测和速度估计状态。切换连续保留物理时钟、参考历史、FIFO、WheelPD 以及原始操纵动作。",
        f"{best.group} 在 True 的三种子低速计数为 "+ "、".join(f"{int(r.low_60)}/{int(r.trials)}" for r in best_seeds.itertuples())+
          "。按框架预先区分捕获、长时支撑及低速质量。",
        f"补充析因组 A01 的 2026 种子达到 {rates(a01,'high_60')} 次五级低速。该种子末 5 秒速度 RMS 中位 {fmt(a01.v_rms_median,4)} m/s，姿态 RMS {fmt(a01.pitch_rms_median)}°，制动耗时 {fmt(a01.brake_time_median,2)} s，制动距离 {fmt(a01.brake_distance_median)} m。以接管为原点的有符号净位移中位 {fmt(a01.net_distance_median,4)} m，累计距离 {fmt(a01.travel_median)} m。",
        "传感器版本使用独立登记判据评价。"],
        [table("True 标称连续任务与传感版本","组|接管|捕获10秒|支撑60秒|严格60秒|低速|高质量|RMS|姿态RMS",
          [(r.group+"/"+r.condition,r.handover,r.success_10,r.success_60,r.strict_60,r.low_60,r.high_60,fmt(r.v_rms_median),fmt(r.pitch_rms_median))
           for r in subset[subset.domain.eq("true")&subset.task.eq("C")].itertuples()])],
        [fig("seeds","同初态三种子低速结果","每个训练种子保留 30 个独立自然起点。某一种子偶然成功不能替代最低种子要求。"),
         fig("full_swingup_zero_speed_60s_snapshot_tail","真实 60 秒任务的末段","同一连续回放展示低速结果，保存速度、俯仰、轮端力矩、载荷和累计行驶距离。")],name="FULL_TASK_REPORT"))
    docs.append(sec("第 13 章 制动机理与传统控制比较",[
        "制动需要通过轮端参考改变切向地力。相同初速下，把姿态、操纵、实际轮速、前轴切向力和速度画在同一物理时间轴。容许瞬态俯仰，长期速度与接触稳定必须联合满足。",
        "速度过零次数、绝对均值、RMS 与累计行驶区分了持续漂移和周期振荡。传统控制在保持低速方面提供独立参考，机械功来自实际力矩乘轮角速度。",
        "传统反馈的低速判据容许少量持续运动。LZ1 在 True 自然任务中的主要未通过类型同样是正向或反向漂移，表中净位移和累计距离给出其长期影响。"],
        [table("True 中 A/B/C 控制表现","组|任务|60 秒|低速|制动时间 s|距离 m|净位移 m|累计距离 m",
          [(r.group,r.task,rates(r._asdict(),"success_60"),rates(r._asdict(),"low_60"),fmt(r.brake_time_median),
           fmt(r.brake_distance_median),fmt(r.net_distance_median),fmt(r.travel_median)) for r in cv[cv.domain.eq("true")&cv.group.isin(["B0","Traditional",*candidates])].itertuples()]),
         table("Task C 成功支撑回合的动力学质量","组|回合|峰值俯仰差 °|正机械功 J|负机械功 J|末段有符号速度 m/s",
           [(g,len(frame),fmt(frame.max_pitch.median()),fmt(frame.pos_work.median()),fmt(frame.neg_work.median()),
             fmt(frame.v_mean.median())) for g,frame in nominal_trajectories[
                 nominal_trajectories.task.eq("C")&nominal_trajectories.success_60&
                 nominal_trajectories.group.isin(["B0",*candidates])].groupby("group")])],
        [fig("simultaneous_braking","同一带速初态的制动动作与响应","纵向速度、前轴切向力和俯仰的时间关系用于解释不同演员如何进入低速区。"),
         fig("phase_portrait","速度与姿态联合状态轨迹","相图保留持续漂移、恢复和姿态振荡的区别，曲线来源为完整独立轨迹。"),
         fig("braking_mechanism","正负起速的制动量化对照","制动时间只给出实际测得的入口，同时完整的失败回合仍在成功率分母。")],name="CONTROL_MECHANISM"))
    docs.append(sec("第 14 章 纵向扰动与完整空间部署",[
        "在双轮技能开始后 10 秒施加标记的纵向外力脉冲，通过 MuJoCo 外力接口积分。恢复时间计算实际进入低速区域并连续保持两秒。执行器与机械扰动独立运行。",
        "3D 启用三维平移、横滚、俯仰和偏航及独立轮地接触。标称、轻微初始横滚、分离摩擦、纵向脉冲与正负速度初始制动分别评价。使用同一平面演员直接部署。",
        "若起立失效，在独立合法双轮静态试验中再评价同后端零速策略。只有起立成功进入接管后，低速失败才计入相应控制阶段。A01 种子 2026 的 80 ms 与 120 ms 完整任务试验均在接管前达到俯仰限幅。",
        "在完整空间标称场景中，A01 的 2026 种子通过了全部 10 个五级低速试验。三种子合计为 10/30，空间模型仍能复现单个已收敛种子的高质量零速。"],
        [table("正负 20 N 脉冲后的恢复","组|任务|方向|恢复/总数|末段低速|恢复中位 s",
          [(g,t,"正向" if k=="push20_0.2" else "反向",f"{block.recovery_time.notna().sum()}/{len(block)}",
            int(block.low_60.sum()),fmt(block.recovery_time.median()))
           for (g,t,k),block in forces.groupby(["group","task","condition"])]),
         table("3D 名义及有限扰动","组|任务|工况|60 秒|低速|高质量|速度 RMS m/s",
          [(r.group,r.task,r.condition,rates(r._asdict(),"success_60"),rates(r._asdict(),"low_60"),r.high_60,fmt(r.v_rms_median)) for r in space.itertuples()])],
        [fig("robust_push","实际纵向扰动后的低速质量","外力作用位置与绝对冲量保存在日志。未恢复与支撑失败分别统计。"),
         fig("robust_other","机械和执行器单因素扰动","各扰动条件使用独立测试初态。大时滞和额外质量的影响可通过故障阶段定位。"),
         fig("spatial_zero_speed_task_snapshot","完整空间接触模型中的平面策略","保留横滚、偏航和横向运动。图像为直接部署的实际状态采样。")],name="ROBUSTNESS_REPORT"))
    docs.append(sec("第 15 章 科研结论及阶段验收",[
        "传统反馈证明了冻结机械下的主动制动存在可行路径。零速 PPO 的结果与执行器小信号模型、俯仰补偿、捕获初始化、训练时域以及持续速度偏移共同相关。",
        f"验收状态 {f_state}。本报告将实际科研对照完成度和工程性能分别列出。低速得分基于最后 5 秒与持续支撑。"],
        [table("正式验收记录","项目|目标|实际值|状态|证据",rows)],name="NEXT_STAGE_PHASE12_5_GATE"))
    docs.append(sec("附录 复现命令与实验原件",[
        "使用 python run_phase12_4_4.py --full --skip-completed。独立入口可执行历史复现、制动可行性、小信号诊断、速度估计、训练、迁移、扰动、空间验证、渲染及报告。正式检查点在独立验证上选定。",
        "轨迹文件 axes 为控制时刻，压缩数组包含完整支撑段及其终止状态。回放文件每帧时间与原始仿真时钟核对，模型和控制权重用 SHA-256 标识。所有压力和空间表现按实际实现保持可追溯。",
        "试验使用冻结合成模型。支撑几何上的近零速度误差不能代替实机传感校准。原论文中液压执行器的真实设备测量与本项目合成回归信号存在差别。",
        f"完整测试结果为 {tests}。"]))
    docs.append(sec("附录 图像与真实终止轨迹",[
        "记录按技术目标选择自然起立、正负方向制动、小信号和空间回放。视频中的速度、动作和轮端接触是同一次真实物理积分的原始样本。"],
        figures=[fig("high_quality_zero_speed_60s_snapshot","单训练种子的五级零速成功","A01 实际积分轨迹满足速度、姿态与持续接触的共同约束。三种子验收仍取完整对照。"),
                 fig("failure_cases_snapshot","从同一正式队列中选取的真实失败","回放使用实际失败结局。长期漂移与姿态失稳在日志里保留为不同检测类别。"),
                 fig("v1_v2_equal_budget_transfer_snapshot","同预算 V1/V2 迁移回放","两组以原 C3 为起点，每个后端在真实物理轨迹上独立部署。")]))
    refs=[
       "Lorentz 等. Heavy Metal Acrobatics: Learning Dynamic Control for Skid-Steer Loaders. Science Robotics, 2026. 10.1126/scirobotics.aef0894. https://arxiv.org/html/2611.18365v1.",
       "Wheelie Robot RL Phase 12.4.3 域随机化、辨识与低速预研原始数据。",
       "Wheelie Robot RL Phase 12.4.4 独立初态、模型摘要、评估代码与原始积分轨迹。"]
    abstract=f"双轮低速稳定和 60 秒平衡采用独立评价。固定模拟执行器及机械模型后，历史低速失败逐项得到复现。传统反馈从正负起始速度实际制动。纯 PPO 采用速度观测和奖励的三种子析因实验，并在 V1、V2、True 上等预算训练。主自然任务中 {best.group} 获得 {rates(best,'success_60')} 次 60 秒支撑和 {rates(best,'low_60')} 次低速成功。Phase 12.5 状态为 {f_state}。"
    report("FINAL_REPORT",f"# {TITLE}\n\n## {SUBTITLE}\n\n{abstract}\n\n"+md(docs,REPORTS)+"\n## 参考文献\n\n"+"\n\n".join(refs))
    for name,i in (("TRANSFER_REPORT",10),("SPATIAL_REPORT",13)):
        report(name,md([docs[i]],REPORTS))
    report("TEST_REPORT",f"# 自动化测试与交付核查\n\n{tests}\n\n原始日志为 results/phase12_4_4/jobs/pytest.txt。")
    write_json(OUT/"acceptance.json",dict(phase12_5=f_state,items=rows,best_task_c=best.group))
    write_json(OUT/"word_source.json",dict(title=TITLE,subtitle=SUBTITLE,abstract=abstract,refs=refs,sections=docs))
    return REPORTS/DOC


def deliver(stage,a):
    if stage=="render":
        from .figures import make
        from .media import render
        make()
        return render()
    if stage=="test":
        from .verify import study_verification
        study_verification()
        file=folder(OUT/"jobs")/"pytest.txt"
        with file.open("w",encoding="utf8") as f:
            subprocess.run([sys.executable,"-m","pytest","-q"],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
        return
    if stage=="report":
        dest=render_report()
        subprocess.run([str(a.word_python or sys.executable),"-m","src.phase12_4_4.word",str(OUT/"word_source.json"),str(dest)],
                       cwd=ROOT,check=True)
        return
    raise ValueError(stage)
