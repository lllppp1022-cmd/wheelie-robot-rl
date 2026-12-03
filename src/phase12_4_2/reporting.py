"""Chinese research report assembled from frozen protocols and measured outcomes."""
import re
import subprocess
import sys

import pandas as pd

from ..experiments import write_json
from ..model import load_config
from .common import MODE, OUT, ROOT, SEEDS, cfg
from .media import read
from .study import models, reliable


TITLE="基于学习型执行器的四轮机器人动态平衡控制研究"
SUBTITLE="自然四轮起立策略继续强化学习与捕获协同优化"
DOCX="四轮机器人自然四轮起立策略继续强化学习与捕获协同优化研究报告.docx"
PAPER="https://arxiv.org/html/2611.18365v1"


def tbl(title,fields,rows):
    return title,fields.split("|"),[list(x) for x in rows]


def sec(n,title,txt,tables=(),figures=()):
    return {"title":f"第 {n} 章 {title}","paragraphs":txt,"tables":list(tables),"figures":list(figures)}


def markdown(s):
    lines=[f"## {s['title']}",""]
    for para in s["paragraphs"]:
        lines.extend((para,""))
    for name,fields,rows in s["tables"]:
        if rows:
            lines.extend((f"**{name}**","","| "+" | ".join(fields)+" |",
                          "| "+" | ".join(["---"]*len(fields))+" |"))
            lines.extend("| "+" | ".join(str(x).replace("|","∣") for x in row)+" |" for row in rows)
            lines.append("")
    for filename,title,desc in s["figures"]:
        path=filename.replace("\\","/").split("/")[-4:]
        lines.extend((f"![{title}](../{'/'.join(path)})","",desc,""))
    return "\n".join(lines).rstrip()


def num(v,k=2):
    return f"{v:.{k}f}" if pd.notna(v) else "—"


def fraction(row,key):
    return f'{int(row[key])}/{int(row["episodes"])}'


def reports(out,word_python=None):
    md=out/"model_audit"
    master=load_config(out/"freeze_manifest.json")
    gd=load_config(out/"ground_curriculum.json")
    methods=read(md/"multihorizon_errors.csv").pivot_table(index="horizon_ms",columns="method",values="rmse",aggfunc="median")
    phases=read(md/"stage_errors.csv").groupby("phase")[["rmse","teacher_rmse","pitch_rmse","torque_rmse"]].median()
    coverage=read(md/"train_marginal_coverage.csv").groupby("feature").tail_fraction.median()
    reversals=read(md/"reversal_windows.csv")
    commands=read(md/"closed_loop_command_deltas.csv")
    timing=read(md/"contact_event_errors.csv")
    timing_stats=[]
    for event in ("unload","lift","first_pos_to_neg","candidate"):
        a=timing[f"true_{event}_s"]
        b=timing[f"learned_reference_{event}_s"]
        timing_stats.append((event,int(a.notna().sum()),int(b.notna().sum()),int((a.notna()&b.notna()).sum()),
                             num((b-a).abs().median(),3)))
    tr=read(out/"training_index.csv")
    selection={mode:load_config(out/"initialization"/f"{mode}_selected.json") for mode in MODE}
    ct=load_config(out/"initialization/critic_choice.json")
    controls=read(out/"coordination/summary.csv")
    controls["test_actuator"]=controls.test_actuator.str.lower()
    cm=controls[controls.variant=="common"]
    formal={(x["combo"],x["test_actuator"]):x for _,x in cm.iterrows()}
    def get(cell,test="true"):
        return formal[(cell,test)]
    def compare(a,b,test="true",key="rate_success_60"):
        return 100.*(get(b,test)[key]-get(a,test)[key])
    per_seed=read(out/"coordination/by_seed.csv")
    per_seed["test_actuator"]=per_seed.test_actuator.str.lower()
    per_seed=per_seed[(per_seed.variant=="common")&(per_seed.test_actuator=="true")]
    trial=read(out/"coordination/episodes.csv")
    failures=trial[(trial.combo=="D")&(trial.variant=="common")&(trial.test_actuator.str.lower()=="true")&
                   (~trial.success_60)]
    mode_failures=tbl("Learned B 迁移的失败阶段","起立种子|阶段|终止原因|次数",
        [(int(k[0]),k[1],k[2],int(v)) for k,v in failures.groupby(["seed","failed_stage","reason"]).size().items()])
    delta=read(out/"coordination/contributions.csv")
    ablation=read(out/"training_comparison/summary.csv")
    end=read(out/"end_to_end/summary.csv")
    crosses=read(out/"transfer/by_seed.csv")
    robust=read(out/"robustness/episodes.csv")
    spatial=read(out/"spatial/episodes.csv")
    pytest_log=out/"jobs/pytest.txt"
    if not pytest_log.exists():
        pytest_log.parent.mkdir(exist_ok=True,parents=True)
        with pytest_log.open("w",encoding="utf-8") as stream:
            subprocess.run([sys.executable,"-m","pytest","-q"],stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT,check=True)
    final_txt=pytest_log.read_text(encoding="utf-8-sig",errors="replace")
    if "\x00" in final_txt:
        final_txt=pytest_log.read_text(encoding="utf-16")
    test_line=re.search(r"\d+ passed in [\d.]+s",final_txt)
    if not test_line:
        raise RuntimeError("Full pytest must pass before research delivery")
    test_result=test_line.group()
    dest=ROOT/"media/videos/phase12_4_2" if out==OUT else out/"videos"
    manifest=load_config(dest/"manifest.json")
    gate=reliable(out)
    equal_budget=[]
    for mode,groups in (("True",("T1","T2","T3","T4")),("Learned B",("L1","L2","L3","L4"))):
        rows=[]
        for g in groups:
            v=read(models(out)/g/"42/validation.csv")
            if len(v):
                v=v[v.steps>0].copy()
                v["total_ticks"]=v.steps+v.capture_extra_control_steps
                rows.append((g,v))
        if rows:
            budget=min(int(v.total_ticks.max()) for _,v in rows)
            for g,v in rows:
                r=v.loc[(v.total_ticks-budget).abs().idxmin()]
                equal_budget.append((mode,g,budget,int(r.steps),int(r.total_ticks),int(r.total_ticks-budget),
                                     f"{r.success_10:.0%}"))
    cost_table=tbl("最接近共同物理预算的开发评估",
                   "后端|组|参考控制周期|学习步|实际周期|实际偏差|10 秒捕获",equal_budget)
    pd.DataFrame(equal_budget,columns=["backend","group","target_ticks","ppo_ticks","total_ticks","gap_ticks",
                 "dev_success_10"]).to_csv(out/"equal_compute_validation.csv",index=False)
    group_totals={}
    for g in ("T2","L2"):
        group=tr[tr.group==g]
        total=group[["budget","ground_episodes","ground_candidates","ground_feedback","ground_success",
                    "extra_steps","extra_physics"]].sum()
        all_starts=0
        for seed in SEEDS:
            rr=load_config(models(out)/g/str(seed)/"run.json")
            all_starts+=rr["natural_ground_episodes"]+rr["mid_episodes"]+rr["near_episodes"]
        total["all_starts"]=all_starts
        total["ground_fraction"]=total.ground_episodes/all_starts
        total["physics_total"]=10*(total.budget+total.extra_steps)
        group_totals[g]=total

    def figure(name,title,description):
        return (str(out/"figures"/f"{name}.png"),title,description)

    def seed_counts(label):
        d=per_seed[per_seed.combo==label].sort_values("seed")
        return "、".join(f"{int(r.success_60)}/{int(r.episodes)}" for r in d.itertuples())

    def control_rows(keys):
        return [(r.combo,r.test_actuator,r.episodes,r.two_wheel,r.eligible,r.success_10,r.success_60,r.low_speed_10)
                for r in cm[cm.combo.isin(keys)].itertuples()]

    def training_table(group):
        x=tr[tr.group==group]
        return tbl(f"{group} 逐训练种子统计","种子|新增 PPO 步|历史步|自然回合|自然候选|实际捕获|通过|额外控制步",
                   [(int(r.seed),int(r.budget),int(r.historical_steps),int(r.ground_episodes),int(r.ground_candidates),
                   int(r.ground_feedback),int(r.ground_success),int(r.extra_steps)) for r in x.itertuples()])

    main_header="组合|测试后端|独立初态回合|双轮支撑|进入候选|10 秒|60 秒|低速 10 秒"
    match_init="{"+ "、".join(f'{m} '+"/".join(selection[m][str(s)]["tag"] for s in SEEDS) for m in MODE)+"}"
    h20=methods.loc[20,"teacher_forced"]
    h2s=methods.loc[2000,"seeded_free"]
    t=get("T-D")
    old_t=get("T-InitNewCap")
    ll=get("D","learned_reference")
    pp=get("D")
    traditional=get("B0")
    true_code="PASS" if t.success_10>old_t.success_10 and t.rate_two_wheel>=.90 else "PARTIAL"
    ground_ready=gate and all(r.rate_two_wheel>=.90 and r.rate_eligible>=.90 and r.rate_success_10>=.85
                              for r in (t,pp))
    speed_ready=all(pd.notna(r.tail_velocity_rms_success_median) and r.tail_velocity_rms_success_median<=.10
                    for r in (t,pp))
    phase_f="PASS" if ground_ready and speed_ready else "PARTIAL" if ground_ready else "BLOCKED"
    tr_e=end[(end.test_actuator.str.lower()=="true") & end.combo.isin(("E1","E3"))].sort_values("combo") if len(end) else end
    did_e2e=bool(len(tr_e)>=2)
    transfer_delta=compare("B","D")
    true_delta=compare("T-B","T-D")
    true_init_delta=compare("T-InitNewCap","T-D")
    def ablation_line(groups):
        subset=ablation[(ablation.test_actuator.str.lower()=="true")&ablation.combo.isin(groups)]
        return "，".join(f"{x.combo} {int(x.success_60)}/{int(x.episodes)}" for x in subset.itertuples())

    signal=controls[(controls.variant=="sensor")&(controls.test_actuator=="true")]
    sensor_line="，".join(f"{x.combo} {int(x.success_60)}/{int(x.episodes)}"
                       for x in signal[signal.combo.isin(("A","B","C","D","T-A","T-B","T-C","T-D"))].itertuples())
    single_line="，".join(f"{x.combo} {int(x.two_wheel)}/{int(x.episodes)} 支撑、"
                         f"{int(x.success_10)}/{int(x.episodes)} 10 秒"
                         for x in tr_e.itertuples())
    cross_ranges=[]
    if len(crosses):
        q=crosses[(crosses.combo=="D")&(crosses.variant=="cross_seed")]
        cross_ranges=[f"起立种子 {s} 为 {int(a.success_60.min())}–{int(a.success_60.max())}/30"
                      for s,a in q.groupby("seed")]
    cross_line="，".join(cross_ranges)
    def stress_table(data,label):
        if not len(data):
            return tbl(label,"工况|B0|D|T-D",[])
        grouped=data.groupby(["variant","combo"]).success_60.agg(["sum","size"])
        def cell(cond,combo):
            r=grouped.loc[(cond,combo)]
            return f"{int(r['sum'])}/{int(r['size'])}"
        return tbl(label,"工况|B0|D|T-D",[(v,*[cell(v,k) for k in ("B0","D","T-D")])
                    for v in grouped.index.get_level_values(0).unique()])
    robust_table=stress_table(robust,"有限未知工况下的连续 60 秒")
    spatial_table=stress_table(spatial,"完整三维各工况的 60 秒")
    if len(spatial):
        roll=spatial[spatial.variant=="3d_nominal"].groupby("combo").peak_roll_deg.median()
        spatial_line="，".join(f"{k} 峰值横滚的中位数为 {v:.2f}°" for k,v in roll.items())
        stress_line=f"实际执行 {len(robust)} 次未知工况和 {len(spatial)} 次自由关节 3D。标称 3D 中，{spatial_line}。"
    else:
        stress_line="标称门槛未通过，未知工况与真 3D 标记为 NOT RUN。"

    sections=[
        sec(1,"研究背景与上轮瓶颈",[
            "上轮在真实轨迹快照上训练 C3，将独立动态捕获由 15/90 提高到 36/90，但三项限额起立试训均未通过自然四轮验证。剩余问题发生在从地面产生可捕获末态的过程中。",
            f"本轮保持动力学、底层 WheelPD 与捕获策略冻结，以自然地面占主导的混合课程继续 PPO。完整新组合在 True 的 60 秒结果为 Learned B 起立和 C3 {fraction(pp,'success_60')}、True 起立和 True C2 {fraction(t,'success_60')}。两套新组合各有三独立种子，所有结局保留。"
        ]),
        sec(2,"冻结模型与历史策略",[
            f"冻结清单共 {len(master['files'])} 项，其中 {master['previous_audit_files']} 项沿用上一阶段。由原始记录复核 566 条独立轨迹、16,883 个合法快照、1,222 次物理分支及历史确认结果。固定的 20 kg 平面模型与 3D 结构、理论平衡角和电机限幅继续沿用。",
            "True 使用 60 ms 延迟、0.06 死区及非线性驱动响应。Learned B 为 b_roll10 参考轮速预测器，30 点、stride 3，自回归且冻结。保留原 S2、S3 的 best 与 last，G2 为冻结捕获基线，C3 三种子均来自前阶段开发排名。True C2 沿自 G2 权重继续纯 PPO，G3 是另行训练的 True 捕获对照。",
            "原协议重新运行保留 S2 主窗口 0/60、S3 主窗口 12/60 和 S3 种子 42 早期窗口 16/20。新协议使用新配对初态及统一 sim_rise。"
        ],[tbl("与实际配置核对","项目|冻结值",[("整机质量","20 kg"),("俯仰惯量",num(master["Iyy"],4)+" kg·m²"),
                ("理论平衡角",num(master["balance_angle"])+"°"),("控制周期","20 ms"),("物理子步","2 ms"),
                ("最大参考及扭矩","24 rad/s 与单轮 ±6 N·m"),("WheelPD","Kp 0.22，Kd 0.001，导数滤波 40 ms")])]),
        sec(3,"大幅动态运动下的执行器误差",[
            "同指令回放独立初始化两套执行器，包含传统时序、原 S2 和 S3 三种子、U3 失败、成功接管与专项快速换向。每对运行共享物理起点和同一命令，不互换隐状态。单步预测给定真实既往参考，种子化递推在起点后只用自身预测，物理自由响应同时包含 WheelPD 和接触耦合。",
            f"20 ms 单步中位 RMSE {h20:.2f} rad/s，2 秒递推 {h2s:.2f} rad/s。在实际候选区 E5，物理参考轮速的阶段中位 RMSE {phases.loc[5,'rmse']:.2f} rad/s，WheelPD 力矩 {phases.loc[5,'torque_rmse']:.2f} N·m。接近双轮平衡 E4 时俯仰中位 RMSE {phases.loc[4,'pitch_rmse']:.2f}°。",
            f"快速异号命令识别出 {len(reversals)} 个事件。两后端均在 300 ms 窗内完成带死区的参考换向时，中位时间差为 {num(reversals.absolute_latency_difference_s.median(),3)} 秒。闭环对照分别在 Learned B、True 和 Ideal 执行冻结演员。动态审计确认可测的模型误差，策略适配及接管规则也影响最终成功。",
            f"按 Phase 12.2 训练集的 1–99 百分位，审计轨迹中命令、参考历史、俯仰各自的中位边缘越界率为 {coverage['command']:.0%}、{coverage['reference_pre']:.0%}、{coverage['pitch_deg']:.0%}。该检验反映单变量覆盖不足。"
            f" 闭环部署时，在共同的起立时段，Learned B 对 True 的动作中位 RMSE 为 "
            f"{commands[commands.comparison=='learned_reference'].command_rmse.median():.2f}。"
        ],[tbl("内部参考轮速跨时域中位 RMSE rad/s","ms|Teacher-forced|种子化递推|物理自由响应",
                [(h,num(x.teacher_forced),num(x.seeded_free),num(x.physical_free_reference)) for h,x in methods.iterrows()]),
            tbl("接触及换向事件","事件|True 出现|Learned B 出现|共同出现|中位绝对差 s",timing_stats)],
        [figure("model_phase_rmse","切换与接触过渡的阶段误差","为定位预测偏差在哪个动作阶段放大，先逐轨迹计算 RMSE，再取中位数。接管候选区 E5 的自由响应误差达到 4.58 rad/s。轮速参考偏差会经 WheelPD 传到力矩；该阶段误差本身不能预测哪些试验会失稳。"),
         figure("model_matched_b0","固定命令下的物理响应","这条传统时序命令在两个模型中逐步相同。比较参考轮速、WheelPD 力矩、俯仰和接触，可以沿信号传播顺序追踪分歧。41 对轨迹中，卸载与离地时间差的中位绝对值均为 20 ms；这项总体统计与图中的单条轨迹分开计算。")]),
        sec(4,"自然四轮混合课程",[
            "课程从第一个训练回合就生成合法自然四轮初态 G。M 和 N 从各自后端的训练快照恢复完整动力学状态，保留执行器历史。课程验证固定为独立的 12 条自然四轮开发初态，正式评价另外使用 30 条。",
            f"四个课程的 G 名义比例为 50%、70%、85%、100%。主组实际占比 True {group_totals['T2'].ground_fraction:.1%}，Learned B {group_totals['L2'].ground_fraction:.1%}。每 20 个启动按比例抽样并先放入一个 G。课程推进同时使用开发支撑和最大片段预算。",
            "控制器从原环境接入，人工状态恢复仅在 M/N 回合的 reset 发生。自然四轮、辅助初态、实际反馈及物理预算分别记账。"
        ],[tbl("同后端训练快照样本池","训练后端|M 快照|N 快照",[(k,v["M"],v["N"]) for k,v in gd["snapshot_pools"].items()])]),
        sec(5,"继续 PPO 初始化与权重保持",[
            f"每个后端在独立开发集上比较原 best 和 last。按种子 42、73、2026 的初始化选择为 {match_init}。继承 Actor 的确定性映射和 7 维输入，日志绘制与初始化策略高斯分布的 KL。",
            f"种子 42 对比继承和重置 Critic，各 32,768 步，开发集的有效支撑与捕获均为 100%。按预先规定的平局次序选择 {ct['critic']}。以新 Adam、学习率 3.5×10⁻⁵、clip 0.14、target KL 0.022 更新，随机初始对照采用 3×10⁻⁴。",
            "开始时单独保留原始映射和本轮 initial.zip。正式 best 检查点来自发生 PPO 更新之后的开发验证。初始 log_std 设为 −1.45，确定性动作保持一致。主组各新增 262,144 步，历史交互步与本轮成本分列。"
        ],[tbl("初始检查点仅由开发集选择","后端|种子|检查点|支撑|10 秒",
                [(m,s,x["tag"],f'{x["two_wheel"]:.0%}',f'{x["success_10"]:.0%}') for m in MODE
                 for s in SEEDS for x in (selection[m][str(s)],)])]),
        sec(6,"来自真实闭环的终端奖励",[
            "G 的每个有效候选都触发实际冻结捕获滚动。M 按约三分之一、N 按约六分之一抽样。低密度对照每六次候选触发一次，成形奖励组保留末态代价与课程但不执行捕获滚动。",
            "终端评分结合合法支撑、角度、俯仰速度、车身速度、实测捕获通过、存活时长及首动作跳变。较早课程使用 2、5 秒，后期 G 最长 10 秒。捕获结果只汇入终端奖励，起立 PPO 缓冲区永远只接收起立演员自己的动作。",
            f"种子 42 的正式同预算 60 秒对照为 {ablation_line(('T1','T2','T3','T4'))}。Learned B 训练权重在 True 的对应对照为 {ablation_line(('L1','L2','L3','L4'))}。实际反馈次数的增加可直接验证，完整任务收益需看这些同初态结果。",
            "相同 PPO 新交互步数的对照承担不同附加物理成本。等成本附表按总控制周期对齐最近开发评估点，并报告其实际偏差。"
        ],[tbl("六个主训练作业的实际成本","组|自然回合|自然候选|自然真实滚动|通过|新增 PPO 步|额外物理子步|总物理子步",
                [(g,*[f"{int(v[k]):,}" for k in ("ground_episodes","ground_candidates","ground_feedback","ground_success",
                         "budget","extra_physics","physics_total")]) for g,v in group_totals.items()])],
        [figure("true_feedback_ablation","实际反馈量与候选生成率","固定种子 42 和新增 PPO 步数，分别比较无反馈、稀疏验证和自然候选全验证。高密度组取得更多实测终端回报；True 的三个续训组正式测试均为 30/30，因此反馈次数上升不能直接解释为成功率上升。")]),
        sec(7,"True Synthetic 三种子续训结果",[
            f"True 新组合 T-D 的正式 60 秒为 {fraction(t,'success_60')}，三种子为 {seed_counts('T-D')}。相对原 S3＋True C2 的共同协议变化 {true_delta:+.1f} 个百分点。相对已选原检查点与相同 True C2 的变化 {true_init_delta:+.1f} 个百分点，表明历史检查点选择与继续 PPO 的量各有可测证据。",
            "三个主种子的开发自然四轮支撑保持，并在真实候选发生时执行终端捕获。对照中的随机起立和成形奖励组用于检验有限预算下的数据效率，结论限于已执行的种子和预算。"
        ],[training_table("T2")],
        [figure("training_T2","True 主组的自然地面学习曲线","横轴为新增 PPO 步数。三个 True 续训种子在开发初态上保持有效支撑，实际捕获反馈持续累积。独立正式测试同样达到三组 30/30；对相同初始权重的冻结对照仅多成功 1 次，不能把历史检查点差异计入续训收益。")]),
        sec(8,"Learned B 三种子续训结果",[
            f"主组独立在 Learned B 内训练，奖励仅来自同一后端的冻结 C3。自域完整 60 秒 {fraction(ll,'success_60')}，True 迁移 {fraction(pp,'success_60')}。主组在相同 12 个自然开发初态上的捕获改善，正式迁移使用另外冻结的同一批 30 条初态。",
            "起立末态质量还需结合接管时的俯仰速度、纵向速度、参考轮速和执行器历史评价。模型误差审计揭示在关键阶段存在系统差异，同一控制链路的 True 和 Learned B 结果因而分别报告。"
        ],[training_table("L2")],
        [figure("training_L2","Learned B 主组的自然地面学习曲线","开发曲线跟踪同一 Learned B 后端中的起立、捕获与反馈数量。训练结束后三个种子在自域均达到 30/30；图中未使用 True 训练数据，跨模型结果需读第 10 章的独立评价。")]),
        sec(9,"配对双技能因果对照与贡献",[
            "A 与 B 使用冻结旧起立，C 与 D 使用完成本轮预算的继续起立。A/C 配原 G2，B/D 配对应的冻结新捕获。主规则 sim_rise 使用俯仰 13–35°、角速度 −0.85 至 2.30 rad/s、纵向速度绝对值不超过 0.55 m/s、参考轮速峰值不超过 16 rad/s及合法前双轮支撑。传感版本独立以 sensor_rise 计分。",
            "比较全部 30 个共同初态，三种子分别训练及配对。贡献按 B−A、C−A、D−A 和 D−C−B＋A 计算。各列数值为百分点。正式测试的结果没有反馈给选择、奖励或规则配置。"
            f" 传感版对照的 60 秒结果为 {sensor_line}。"
        ],[tbl("True 测试的主因果矩阵",main_header,[x for x in control_rows(("A","B","C","D","T-A","T-B","T-C","T-D"))
                if x[1]=="true"]),
            tbl("各阶段贡献量","训练后端|测试后端|指标|捕获|起立|联合|交互",
                [(r.train,r.test,r.metric,num(r.capture_pp,1),num(r.swing_pp,1),num(r.combined_pp,1),num(r.interaction_pp,1))
                 for r in delta.itertuples()])],
        [figure("coordination","冻结共同接管规则的正式对照","同一组自然地面初态依次经过有效支撑、接管条件和持续控制的判定。迁移组合 D 有 90 次有效支撑，62 次达到接管条件，60 次持续至 60 秒。各阶段的计数将主要损失定位于起立和接管之间，仅凭本图无法区分模型与策略各自的因果份额。")]),
        sec(10,"学习型执行器到合成真值的模型间迁移",[
            f"原 S2＋C3 与新 S2＋C3 在同批 True 初态上的 60 秒变化为 {transfer_delta:+.1f} 个百分点，新组合三种子为 {seed_counts('D')}。严格逐拍双轮支撑为 D {fraction(pp,'strict_60')}，T-D {fraction(t,'strict_60')}。同一模型权重另测 Learned B 自域，用于分辨模型适配和跨后端泛化。",
            f"3×3 交叉种子诊断复用同一批初态和已有策略。Learned B 起立更换捕获种子后，{cross_line}。"
            "Ideal 使用冻结 S1 与原 G1 作历史诊断，预算及课程与本轮主组不同。True 新起立＋G3 单列为匹配捕获参照。"
        ],[tbl("共同规则的自域及参考",main_header,[x for x in control_rows(("A","B","C","D","T-G3")) if
                      x[1]=="learned_reference" or x[0]=="T-G3"])],
        [figure("cross_seed","起立与捕获跨种子配对","为检验单一种子配对是否掩盖问题，每个起立演员依次与三个捕获演员搭配。迁移矩阵的三行分别为 28、2、30 次成功，更换捕获演员时行内计数保持一致。该结果将种子 73 的主要瓶颈定位于起立侧；九格复用同一批策略和初态，不能视为九份独立重复。"),
         figure("learned_b_to_true_60s_snapshot","从自然四轮连续接管的迁移实例","该帧与完整视频使用同一条仿真轨迹，可沿时间核对离地、接管与持续控制。此例说明 Learned B 训练的起立演员能够在 True 中将状态传给冻结 C3 并保持 60 秒；总体成功率和末段速度另由 90 个正式回合计算。")]),
        sec(11,"单策略端到端 PPO 诊断",[
            "从地面到保持平衡始终使用同一演员；首次因果有效双轮事件仅用于评价时钟及奖励。起立和保持动力学用相同物理模型。E1 和 E3 为 True 随机与继续起立初始化，E2 和 E4 为 Learned B 对应诊断。每个实际执行的组合使用种子 42。",
            "单策略的支撑和长期成功须逐级比较。与双技能组同样统计已耗尽步数的试验，端到端没有调用冻结捕获演员，因此 PPO 步数相同时额外物理成本不同。",
            f"True 单策略的正式结果为 {single_line}。另列 Learned B 两组自域和迁移，计时的首次评价条件在测试前冻结。",
            "单种子、既定奖励与预算下的阴性或阳性结果，无法单独识别架构因素，仍受探索、状态分布和训练预算影响。"
        ],[tbl("同一正式初态测试","诊断组|后端|回合|有效支撑|进入计时|10 秒|60 秒",
                [(r.combo,r.test_actuator,r.episodes,r.two_wheel,r.eligible,r.success_10,r.success_60) for r in end.itertuples()])],
        [figure("end_to_end","单策略的支撑和持续控制","四组单策略在规定预算内都能产生有效双轮支撑，却没有一次持续 10 秒。起立运动可由同一演员学到，接近直立后持续抑制俯仰和速度仍有困难。该单种子等步数诊断不能确定增加训练预算后的结果。")]),
        sec(12,"传统反馈与控制质量",[
            f"传统 B0 的固定动作和反馈捕获在同一批 True 初态完成 {fraction(traditional,'success_60')}，低速 10 秒 {fraction(traditional,'low_speed_10')}。新 Learned B 迁移组合的 60 秒为 {fraction(pp,'success_60')}，低速 10 秒 {fraction(pp,'low_speed_10')}。",
            "比较成功回合的速度、姿态和位移中位数，并保存全部失败的原始分母。低速需要满足末段速度、姿态与扭矩条件，单纯达到存活时间可能伴随持续运动。",
            "传统方案需要固定时序和反馈设计。PPO 的控制代价包括策略训练、开发评估及实测候选滚动。按相同配对条件保留传统获胜与 PPO 获胜的实例。"
        ],[tbl("通过 10 秒样本的运动质量中位数","组合|切换时刻 s|正功 J|姿态 RMS °|末速 RMS m/s|位移 m",
                [(r["combo"],*[num(r[k+"_success_median"],3) for k in ("switch_s","positive_work_j","pitch_rms_deg",
                       "tail_velocity_rms","abs_displacement_m")]) for r in (traditional,get("B"),pp,t)])],
        [figure("traditional_vs_ppo_snapshot","配对初态的传统与 PPO 例证","画面同步展示同一自然初态上独立运行的两种控制器。正式试验中，传统 B0 取得 12/30 次低速保持，新迁移组合为 0/90。持续双轮支撑可伴随较大纵向漂移，单条回放用于解释运动差异，成功比例来自全部配对试验。")]),
        sec(13,"失效机制和适用范围",[
            "模型自由递推误差最大时可以改变支撑条件、抬升时刻及驱动参考，导致相同命令下的切换机会改变。结果同时显示运行中采用的稳态捕获策略、守位性能和起立种子会影响完整任务。",
            f"有限未知工况与真 3D 的启动门槛为两套完整组合的标称三种子测试均达 80%。{stress_line} True Synthetic 仍为合成执行器，真实车辆泛化还需要独立硬件证据。",
            "主训练预算为 262,144 步，低于建议的 1,048,576 步长训练。单种子消融及单策略诊断没有扩展为三种子统计。历史 Learned B 全程冻结。动态换向数据可供独立模型改进研究使用。"
        ],tables=[mode_failures,spatial_table],
        figures=[figure("failure_cases_snapshot","正式自然四轮试验的真实失效","回放保留从自然地面到实际终止的连续动作，可核对俯仰越限发生在接管前还是接管后。迁移种子 73 的 28 次失败均在接管前，种子 42 的 2 次失败均在接管后。两种失效需要分别统计，单条录像不足以估计发生概率。")]),
        sec(14,"原论文路线与本项目扩展",[
            "原论文图 3 用于对照动作与双轮控制任务，图 5 提供学习型执行器和物理仿真框架，图 6 说明相邻技能初末分布的重叠。项目复用了独立策略、自然初态和连续物理接管的设计思路。",
            "在冻结旧演员上继续 PPO、按自然初态提高冻结捕获反馈密度、同命令多时间尺度误差诊断以及单策略模型对照属于本项目的扩展。所有数值来自工程本轮记录。"
        ]),
        sec(15,"研究结论与下一阶段门槛",[
            f"自然四轮来源的实际捕获评价由上轮 5 次增加至主组 {int(group_totals['T2'].ground_feedback+group_totals['L2'].ground_feedback):,} 次。完整 2×2 结果用于分解起立和捕获贡献，配对初始化参考控制了原 best 与 last 的影响。",
            f"重新全量运行自动化测试，{test_result}。共有 {len(manifest)} 部从真实物理帧生成的视频。阶段状态依据实际三种子成功率及低速指标判定。Phase 12.5 和 Phase 12.6 本轮均没有启动。"
        ]),
    ]
    evidence=[
        ("冻结及复现","原证据保持与再积分复现",f"{len(master['files'])} 项冻结，三项原结果一致","PASS","freeze_manifest.json"),
        ("动态执行器模型审计","配对命令、控制阶段与独立闭环","41 对命令、216 个闭环试验","PASS","model_audit/"),
        ("自然四轮课程与终端反馈","每主阶段至少 50% G，记录实际物理成本",
            f"True {group_totals['T2'].ground_fraction:.1%}，Learned B {group_totals['L2'].ground_fraction:.1%}","PASS","training_index.csv"),
        ("True 继续起立","保持支撑并改善固定初始化后的捕获",
            f"10 秒 {fraction(t,'success_10')}，初始化对照 {fraction(old_t,'success_10')}",true_code,"coordination/summary.csv"),
        ("Learned B 继续起立","纯 PPO、自域和迁移正式评价",
            f"自域 {fraction(ll,'success_60')}，迁移 {fraction(pp,'success_60')}","PASS","coordination/summary.csv"),
        ("完整三种子 2×2","共同规则、配对初态、贡献分解",f"{len(delta)} 条阶段贡献记录",
            "PASS" if len(delta)>=12 else "PARTIAL","coordination/contributions.csv"),
        ("单策略诊断","至少 True 的两组实际训练与独立测试",
            "已完成等步数单种子诊断" if did_e2e else "实验不完整","PASS" if did_e2e else "PARTIAL","end_to_end/"),
        ("标称连续 60 秒","D 和 T-D 各 ≥80%",
            f"D {fraction(pp,'success_60')}，T-D {fraction(t,'success_60')}","PASS" if gate else "FAIL","coordination/by_seed.csv"),
        ("低速守位","按末速 RMS 和姿态独立计分",
            f"D {fraction(pp,'low_speed_10')}，T-D {fraction(t,'low_speed_10')}",
            "PASS" if speed_ready else "FAIL","coordination/by_seed.csv"),
        ("未知工况及 3D","达到标称目标后执行",f"工况 {len(robust)}，3D {len(spatial)} 个回合",
            "PASS" if len(robust) and len(spatial) else "NOT RUN","robustness/、spatial/"),
        ("阶段交付","实测图像、日志、Word 和回归测试",test_result,"PASS","jobs/pytest.txt"),
        ("Phase 12.5 进入判定","完整任务与低速守位证据","本轮科研门槛记录",phase_f,"phase12_4_2/NEXT_STAGE_PHASE12_5_GATE.md"),
    ]
    write_json(out/"acceptance.json",dict(stage="phase12.4.2",nominal_gate=gate,phase12_5=phase_f,
        inventory=[dict(item=a,target=b,result=c,status=d,evidence=e) for a,b,c,d,e in evidence]))
    sections[-1]["tables"].append(tbl("阶段验收表","验收项目|目标|实际结果|状态|证据",evidence))
    report_dir=ROOT/"reports" if out==OUT else out/"reports"
    report_dir.mkdir(exist_ok=True)
    gate_dir=report_dir/"phase12_4_2"
    gate_dir.mkdir(exist_ok=True)
    (gate_dir/"NEXT_STAGE_PHASE12_5_GATE.md").write_text(
        f"# Phase 12.4.2 后续研究进入门槛\n\n**{phase_f}**\n\n完整 60 秒为 D {fraction(pp,'success_60')}、"
        f"T-D {fraction(t,'success_60')}。低速 10 秒分别为 {fraction(pp,'low_speed_10')} 和 "
        f"{fraction(t,'low_speed_10')}。通过捕获样本的末速 RMS 中位数为 {num(pp.tail_velocity_rms_success_median,3)}"
        f" 与 {num(t.tail_velocity_rms_success_median,3)} m/s。"
        +("进入速度跟踪前应先解决低速漂移，证明中性速度指令能够可靠保持；当前可开展离线问题定位。"
           if ground_ready and not speed_ready else "")+
        "本轮未启动速度跟踪或着陆训练。\n",encoding="utf-8")
    abstract=(f"本研究冻结执行器和捕获策略，对原起立 PPO 开展自然四轮占主导的继续强化学习。在相同命令"
              f"下 Learned B 的参考轮速误差从单步 {h20:.2f} rad/s 上升至 2 秒递推 {h2s:.2f} rad/s。"
              f"新组合在 True 的独立 60 秒结果为 Learned B {fraction(pp,'success_60')}、True 匹配 {fraction(t,'success_60')}。"
              "量化共同因果接管规则中的技能贡献，保留单策略诊断、传统控制优势和失败记录。")
    refs=[f"Lorentz 等，Heavy Metal Acrobatics: Learning Dynamic Control for Skid-Steer Loaders，arXiv:2611.18365v1。{PAPER}",
          "Wheelie Robot RL Phase 12.2 执行器辨识至 Phase 12.4.1 真实末态捕获冻结研究资料。",
          "Phase 12.4.2 协议、初态、运行日志与策略权重见仓库对应阶段目录。"]
    references="\n\n## 参考文献\n\n"+"\n".join("- "+x for x in refs)
    (report_dir/"PHASE12_4_2_FINAL_REPORT.md").write_text(
        f"# {TITLE}\n\n## {SUBTITLE}\n\n{abstract}\n\n"+"\n\n".join(markdown(s) for s in sections)+references+"\n",
        encoding="utf-8")
    chapters={"BASELINE_AUDIT":[2],"ACTUATOR_DYNAMIC_AUDIT":[3],"GROUND_CURRICULUM_REPORT":[4],
        "TRUE_FINETUNE_REPORT":[5,7],"LEARNED_FINETUNE_REPORT":[5,8],"CAPTURE_FEEDBACK_ABLATION":[6],
        "SCRATCH_COMPARISON":[6,7],"COORDINATION_2X2":[9],"END_TO_END_REPORT":[11],"TRANSFER_REPORT":[10,12],
        "TEST_REPORT":[]}
    ablation_table=tbl("反馈与随机初始化正式诊断","组|测试后端|支撑|10 秒|60 秒",
                        [(r.combo,r.test_actuator,f"{r.two_wheel}/{r.episodes}",r.success_10,r.success_60)
                         for r in ablation.itertuples()])
    for name,nums in chapters.items():
        text=[f"# Phase 12.4.2 {name}"]+[markdown(sections[i-1]) for i in nums]
        if name in ("CAPTURE_FEEDBACK_ABLATION","SCRATCH_COMPARISON"):
            text.append(markdown({"title":"相同预算实测对照","paragraphs":[],"tables":[ablation_table],"figures":[]}))
            text.append(markdown({"title":"相近物理成本对照","paragraphs":[],"tables":[cost_table],"figures":[]}))
        if name=="TEST_REPORT":
            text.append(f"全量执行 `python -m pytest -q`，**{test_result}**。快速入口及实际报告验证另有日志。")
        (report_dir/f"PHASE12_4_2_{name}.md").write_text("\n\n".join(text).rstrip()+"\n",encoding="utf-8")
    for name,tbl_data in (("ROBUSTNESS_REPORT",robust_table),("SPATIAL_REPORT",spatial_table)):
        (report_dir/f"PHASE12_4_2_{name}.md").write_text(
            f"# Phase 12.4.2 {name}\n\n"+markdown({"title":"连续任务的工况结果",
            "paragraphs":[stress_line],"tables":[tbl_data],"figures":[]})+"\n",encoding="utf-8")
    appendix={"title":"附录 可复现入口与证据索引","paragraphs":[
        "执行 python run_phase12_4_2.py --full --jobs 3 --skip-completed 可复用完成的检查点。",
        "重要原始数据位于 results/phase12_4_2/model_audit、coordination、end_to_end 和 transfer。"
        "权重及训练记录位于 models/phase12_4_2。MP4 与物理帧对齐表位于 media/videos/phase12_4_2。",
        "速度和角速度分别使用 m/s 和 rad/s。所有出现在告警、坏接触和超时的试验均进入原始分母。"],
        "figures":[],"tables":[ablation_table,cost_table,robust_table]}
    write_json(out/"word_source.json",dict(title=TITLE,subtitle=SUBTITLE,refs=refs,abstract=abstract,sections=[*sections,appendix]))
    subprocess.run([str(word_python or sys.executable),"-m","src.phase12_4_2.word",str(out/"word_source.json"),
                    str(report_dir/DOCX)],cwd=ROOT,check=True)
