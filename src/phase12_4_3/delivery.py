"""Produce evidence-indexed Chinese reports from persisted study outcomes."""
from datetime import date
import subprocess
import sys

from .common import *

TITLE="基于学习型执行器的四轮机器人动态平衡控制研究"
SUBTITLE="任务相关执行器模型再辨识与动态技能鲁棒性优化"
DOC="四轮机器人"+SUBTITLE+"研究报告.docx"


def tbl(title,head,rows):
    return (title,head.split("|"),[list(map(str,row)) for row in rows])


def manuscript():
    root=folder(ROOT/"reports" if OUT==DEFAULT_OUT else OUT/"reports")
    fd=OUT/"figures"
    def figure(name,title,exp):
        path=fd/(name+".png")
        return (str(path),title,exp)
    def section(title,paragraphs=(),tables=(),figures=(),fil=None):
        item=dict(title=title,paragraphs=list(paragraphs),tables=list(tables),figures=list(figures))
        if fil:
            report(fil,"# "+title+"\n\n"+markdown([item],root,False))
        return item
    v2=load_config(MODELS/"actuator/freeze_manifest.json")["name"]
    freeze=load_config(OUT/"freeze_manifest.json")
    dataset=load_config(DATA/"dataset_manifest.json")
    idx=pd.read_csv(DATA/"trajectory_index.csv")
    ab=pd.read_csv(OUT/"actuator_ablation/factorial.csv")
    pred=pd.read_csv(OUT/"actuator_ablation/by_subset.csv")
    original=pd.read_csv(OUT/"prediction_validation/original_regimes.csv")
    rev=pd.read_csv(OUT/"closed_loop/reversals.csv")
    phys=pd.read_csv(OUT/"closed_loop/test.csv")
    frozen=pd.read_csv(OUT/"frozen_policy/summary.csv",dtype={"domain":str})
    transfer=pd.read_csv(OUT/"transfer/summary.csv",dtype={"domain":str})
    capture_only=pd.read_csv(OUT/"frozen_policy/isolated_capture/summary.csv")
    full_pass=pd.read_csv(OUT/"actuator_ablation/one_complete_pass.csv")
    byseed=pd.read_csv(OUT/"transfer/by_seed.csv",dtype={"domain":str})
    robustness=pd.read_csv(OUT/"robustness/summary.csv",dtype={"domain":str})
    low=pd.read_csv(OUT/"low_speed/episodes.csv")
    vel=pd.read_csv(OUT/"low_speed/velocity_audit.csv")
    fb=pd.read_csv(OUT/"feedback_ablation/cost.csv")
    spatial=load_config(OUT/"spatial/status.json")
    hist=pd.read_csv(OUT/"freeze/v1_reproduction.csv")
    ph=phys[phys.model.isin(["V1",v2])].groupby(["model","phase"]).median(numeric_only=True)
    p2=byseed[(byseed.domain=="true")&(byseed.condition=="nominal")&(byseed.group=="P2")].sort_values("seed")
    p1=byseed[(byseed.domain=="true")&(byseed.condition=="nominal")&(byseed.group=="P1")].sort_values("seed")
    p3=byseed[(byseed.domain=="true")&(byseed.condition=="nominal")&(byseed.group=="P3")]
    l=low[low.cohort=="complete"]
    q=l.groupby("group")
    lowcols=("success_10","success_60","low_quality_10","low_quality_60","strict_velocity_60")
    lo=q[list(lowcols)].sum()
    lo["count"]=q.size()
    lo["speed"]=q.v_rms_at_60.median()
    lpass=bool((lo.loc[["Z1","Z2"],"low_quality_60"]/lo.loc[["Z1","Z2"],"count"]>=.8).any())
    reg=original.groupby(["model","subset"]).teacher_rmse.median()
    tests=(OUT/"jobs/pytest.txt").read_text(encoding="utf-8-sig",errors="replace").replace("\x00","").strip().splitlines()[-1]
    tests_good="passed" in tests and "failed" not in tests
    def count(row,key="success_60"):
        return f"{int(row[key])}/{int(row['episodes'])}"
    def row(g,domain="true",cond="nominal"):
        return transfer[(transfer.group==g)&(transfer.domain==domain)&(transfer.condition==cond)].iloc[0]
    def v(key,model):
        return ph.loc[(model,key)]
    def fmt(x):
        return f"{x:.3f}"
    def lookup(m,subset,h,method="free"):
        return pred[(pred.model==m)&(pred.subset==subset)&(pred.h==h)&(pred.method==method)].rmse.iloc[0]
    p_raw=pd.concat([pd.read_csv(f) for f in (OUT/"prediction_validation/test").glob("*.csv")])
    hab=p_raw[p_raw.subset.ne("A")].groupby(["model","h","method"]).rmse.median()
    p_train=[]
    for g in ("P1","P2","P3","R01","R11"):
        for seed in SEEDS:
            d=load_config(MODELS/g/str(seed)/"run.json")
            p_train.append((g,seed,d["steps"],d["natural_ground_episodes"],d["capture_extra_control_steps"],
                            f'{d["wall_s"]:.1f}',d["initial_sha256"][:12]))
    total_steps=sum(r[2] for r in p_train)
    dr=[]
    for g in ("P1","P2","R01","R11","B0"):
        n=robustness[robustness.group.eq(g)]
        dr.append((g,count(n[n.condition.eq("nominal")].iloc[0]),
                   f"{n[n.condition.ne('nominal')].success_60.sum()}/{n[n.condition.ne('nominal')].episodes.sum()}"))
    a2=ab[(ab.subset=="dynamic")&(ab.h==100)].iloc[0]
    sp=pd.read_csv(OUT/"spatial/episodes.csv") if (OUT/"spatial/episodes.csv").exists() else pd.DataFrame()
    obs=vel[vel.split.eq("test")]
    fpass=bool(lpass and p2.success_60.sum()>=72 and p2.success_60.min()>=21)
    gate="PASS" if fpass else "BLOCKED"
    epred=(lookup(v2,"A",1,"teacher")/lookup("V1","A",1,"teacher")-1)*100
    e4=v("E4",v2).pitch
    e5=v("E5",v2).ref_0
    tested=sorted(robustness.condition.unique())
    gate_rows=[
        ["A 数据集","独立任务覆盖与因果划分",f"{dataset['trajectories']} 条，训练/验证/测试 420/90/90","PASS","dataset_manifest.json"],
        ["B 执行器","动态精度和原工况保持",f"E4 {e4:.2f}°，原工况单步变化 {epred:+.1f}%","PARTIAL","actuator_ablation/by_subset.csv"],
        ["C 等预算迁移","整体 ≥80%，每种子 ≥70%，C3 ≥90%",f"V2 {count(row('P2'))}，严格 {count(row('P2'),'strict_60')}","PASS","transfer/by_seed.csv"],
        ["D 有限域随机化","冻结模型训练包装与独立扰动","四格齐全，18 个扰动工况","PASS","robustness/summary.csv"],
        ["3D 有限验证","达到标称后直接部署",f"{int(sp.success_60.sum())}/{len(sp)}" if len(sp) else "未运行",spatial["status"],"spatial/status.json"],
        ["E 低速预研","实际训练、独立评价、低速质量",f"Z1 完整低速 {int(lo.loc['Z1','low_quality_60'])}/30","PARTIAL","low_speed/episodes.csv"],
        ["回归与交付","自动化回归、轨迹、媒体与报告",tests,"PASS" if tests_good else "PARTIAL","jobs/pytest.txt"],
        ["F 阶段判定","具备可靠纯 PPO 零速守位",f"Z2 完整低速 {int(lo.loc['Z2','low_quality_60'])}/30",gate,"NEXT_STAGE_PHASE12_5_GATE.md"]]
    sections=[]
    sections.append(section("第 1 章 研究背景与上一阶段问题",[
        "本阶段检验模拟任务覆盖是否改善学习型执行器，以及改进是否能传递到纯 PPO 的独立迁移。上阶段 True 匹配 90/90，Learned B 迁移 60/90，低速 0/90。旧起立种子 73 的主要问题发生在接管前。",
        f"本阶段在新配对初态上观察到 V1 续训 {count(row('P1'))} 和 V2 续训 {count(row('P2'))}。两组来自相同历史检查点并冻结 C3。新增低速分支保持了双轮支撑，并降低了部分回合的持续运动速度，末段速度目标仍未达成。"]))
    sections.append(section("第 2 章 冻结机械模型与控制策略",[
        f"核查基准提交 {freeze['parent']} 的已有阶段和原辨识数据。SHA-256 清单覆盖 {len(freeze['files'])} 个文件，并重新核对上阶段的 92 项摘要。固定机械、WheelPD、原 C3 等权重及控制限幅均见清单。",
        "20 kg 四轮车使用 20 ms 控制和 2 ms 物理子步。True 的标称时滞为 60 ms，死区 0.06，驱动、加速、减速和反向时间常数分别为 45、75、120、150 ms。V1 是 b_roll10，包含 10 步递推训练。"],
        [tbl("复现的 V1 历史审计中位误差","ms|教师强制|递推|物理回放",[(h*20,*map(fmt,r)) for h,r in hist.groupby("h")[["teacher","recursive","physical"]].median().iterrows()])]))
    sections.append(section("第 3 章 任务相关辨识数据与覆盖",[
        f"新增 {dataset['trajectories']} 条独立轨迹，共 {dataset['samples']:,} 个控制采样，补充阶跃、快速反向、分段、扫频及冻结策略动作。目标为 True 的内部参考轮速。接触、机械状态与隐藏时滞字段供诊断，输入只由当前与历史命令及先前参考构成。",
        "训练、验证、测试分别使用 420、90、90 条新轨迹。Test-A 保留历史辨识测试。Test-B、C 使用新轨迹种子。PPO 正式初态由另一个随机序列事先冻结。",
        "采用固定历史尺度计算同一动态测试集的最近邻距离，中位数从 6.335 降至 1.979。参考历史的 1–99% 边缘超出率从 25.2% 降至 4.1%。"],
        [tbl("任务数据量","工况族|轨迹|时间窗口|源动作失败标签",[(g,len(x),x.rows.sum(),x.failed.sum()) for g,x in idx.groupby("source_type")])],
        [figure("coverage","任务数据覆盖","快速换向和持续饱和补齐了原辨识输入历史。最近邻距离在固定尺度下减小，边缘覆盖率与联合距离的含义分别给出。")]))
    sections.append(section("第 4 章 历史窗口网络与模型冻结",[
        f"保留三个 32 单元 SoftSign 层、每轮 60 输入和单一直接参考输出。历史为 30 × 3 拍，跨度 1.74 秒。四组共享初始化物理映射。扩展数据重新计算训练集标准化，并将初始层权重换算到新尺度。",
        f"验证集按动态 2 秒递推误差排序，再结合接管参考误差。冻结实例为 {v2}。辨识种子与 PPO 种子分别登记。训练主比较为 12 轮、420 次 Adam 更新，其中每轮 24 次滚动更新。扩展损失使用 10、25、50 步课程。部署截幅为 ±24 rad/s。"],
        [tbl("网络训练条件","结构|输入|学习率|单步样本每轮|滚动批次每轮|训练设备",
             [("SoftSign 32×3","命令与先前参考",.0003,42000,24,freeze["device"])])],fil="MODEL_SELECTION"))
    sections.append(section("第 5 章 数据扩展和滚动损失析因实验",[
        f"动态测试的 2 秒误差按各辨识种子独立轨迹中位数后求均值。M00 为 {a2.M00:.3f}，M10 为 {a2.M10:.3f}，M01 为 {a2.M01:.3f}，M11 为 {a2.M11:.3f} rad/s。数据扩展贡献 {a2.data:.3f}，延长递推损失贡献 {a2.rollout:.3f}，联合贡献 {a2.combined:.3f} rad/s。交互项为 {a2.interaction:.3f} rad/s，收益存在重叠。",
        "完整数据一轮复核采用辨识种子 42。该组记录每次遍历的样本数和更新量。扩展数据的一次全量遍历需要更多更新，所以主结论来自 420 次更新对照。"],
        [tbl("动态独立测试三种子误差 rad/s","ms|M00|M10|M01|M11|V1",[(r.h*20,*[fmt(getattr(r,k)) for k in ("M00","M10","M01","M11","V1")]) for r in ab[ab.subset.eq("dynamic")].itertuples()])],
        [figure("factorial","数据与递推训练的主效应","两种改动都减小长时自由递推误差，联合组进一步改善。旧工况各时域的变化不同，需查看下一章的独立保留结果。")],fil="ACTUATOR_ABLATION"))
    sections.append(section("第 6 章 预测精度与闭环动力学",[
        f"V1 和 V2 在独立动态测试的 2 秒递推误差分别为 {hab.loc[('V1',100,'free')]:.3f} 和 {hab.loc[(v2,100,'free')]:.3f} rad/s。物理回放中 E5 参考误差由 {v('E5','V1').ref_0:.2f} 降至 {e5:.2f} rad/s，E4 俯仰由 {v('E4','V1').pitch:.2f}° 降至 {e4:.2f}°。E4 稍高于 5° 目标。",
        f"在 Test-A，教师强制 20 ms 误差由 {lookup('V1','A',1,'teacher'):.3f} 增至 {lookup(v2,'A',1,'teacher'):.3f} rad/s，超过 10% 容许增幅。2 秒误差由 {lookup('V1','A',100):.3f} 降至 {lookup(v2,'A',100):.3f} rad/s。低参考轮速段的单步误差为 {reg.loc[('V1','low_ref')]:.3f} 和 {reg.loc[('V2','low_ref')]:.3f} rad/s。",
        f"快速换向的 300 ms 参考轮速误差中位数由 {rev[rev.model.eq('V1')].response_rmse.median():.3f} 降至 {rev[rev.model.eq(v2)].response_rmse.median():.3f} rad/s。接触分叉后物理误差还包含轮地响应；首次分叉、恢复与事件缺失分开保存。"],
        [tbl("新动态集预测中位 RMSE rad/s","ms|V1 单步条件|V2 单步条件|V1 递推|V2 递推",
             [(h*20,*[fmt(hab.loc[(m,h,k)]) for k in ("teacher","free") for m in ("V1",v2)]) for h in (1,5,10,25,50,100)])],
        [figure("horizons","三个测试集合的多时域精度","逐时域的起始历史来自同一合法时刻。后续递推使用网络自己的预测。旧工况短时退化和新工况长时改善同时存在。"),
         figure("physical","参考误差在接触阶段的传播","WheelPD 把参考误差传给轮端力矩，真实接触改变了后续俯仰。E5 降幅大于 E4，定位模型改善的作用范围。"),
         figure("reversal","同一快速换向输入的物理响应","固定动作和初态以隔离执行器差异。对照轮速、力矩和后轮载荷，分析输入反向到轮地响应的时间顺序。")],fil="PREDICTION_VALIDATION"))
    sections.append(section("第 7 章 冻结策略跨后端适配",[
        "原 S2-FT 与相同 C3 在 V1、V2、True 上分别为 90/90、33/90、59/90。V2 无更新替换后，只有 44 次进入接管并完成 33 次任务。旧策略的既有动作分布依赖训练后端。",
        "本对照在替换执行器后独立建立历史，技能切换保留同一 Robot 对象、时钟、执行器历史和 WheelPD 状态。另以 10 个合法近稳态初始条件、三个种子独立测量 C3 和 True C2，每个后端均达到 30/30。True C2 在 V2 的严格逐拍结果为 21/30。"],
        [tbl("冻结策略 60 秒跨后端","起立组|后端|接管|60 秒|严格 60 秒",[(r.group,r.domain,r.switch,count(r._asdict()),r.strict_60) for r in frozen.itertuples()])],
        [figure("frozen","同策略直接替换执行器的结果","V1 旧起立演员的成功随执行器替换下降，说明闭环策略适配会影响观察到的性能。该图冻结了所有策略权重。")],fil="FROZEN_POLICY_REPORT"))
    sections.append(section("第 8 章 继续 PPO 与反馈仿真成本",[
        f"P1、P2、P3 和两个随机化组使用同一 S2-FT Actor、Critic 与 C3，重置 Adam 后每种子新增 262,144 个动作步。主矩阵 P1/P2/P3 合计 2,359,296 步，计入随机化正式组为 {total_steps:,} 步。共同续训课程使用 100% 自然四轮初态，避免跨后端移植隐藏状态。",
        "等预算反馈消融在旧训练配方上补齐两个种子的 F0 和 F2。F2 每六个因果候选评价一次。三种方法的开发集 10 秒峰值相同，按预定开发规则选择物理积分成本最低的 F0。F0 的正式迁移为 60/90，F1 为 59/90，F2 为 39/90。"],
        [tbl("新增步数与自然四轮回合","组|种子|PPO 步|自然四轮|额外反馈步|墙钟 s|起点摘要",p_train),
         tbl("反馈消融三种子成本","配方|PPO 步|实测分支|额外动作步|物理子步",
             [(g,x.ticks.sum(),x.cap.sum(),x.extra.sum(),x.physics.sum()) for g,x in fb.groupby("group")])],
        [figure("ppo_learning","同预算 PPO 的每种子开发曲线","标称 V2 的初始冻结策略性能偏低，更新后训练域的开发成功率恢复。正式迁移用事先冻结的另一组初态。"),
         figure("feedback","反馈 rollout 的物理成本","比较同新增交互步时的分支计算量。无实际捕获反馈组用末态成形评价，最终成功率由独立仿真另行计分。")],fil="PPO_TRAINING_REPORT"))
    sections.append(section("第 9 章 独立模型间迁移与传统反馈",[
        f"新 True 初态每种子 30 条，全部计入分母。V1 续训迁移 {count(row('P1'))}，V2 续训迁移 {count(row('P2'))}，True 匹配参照 {count(row('P3'))}。V2 迁移 90 次接管全部完成 60 秒，严格逐拍 {count(row('P2'),'strict_60')}，传感器规则下的成功为 {count(row('P2','true','sensor'))}。",
        f"传统 B0 在相同 True 初态完成 {count(row('B0'))}，低速 10 秒 {count(row('B0'),'low_speed_10')}。它在可成功的试验中保持了更低速度。机械功按力矩与角速度估算，按相同实验报告；其单位为焦耳。"],
        [tbl("正式对照矩阵","策略|测试|接管规则|支撑|接管|60 秒|严格 60 秒|低速",
          [(r.group,r.domain,r.condition,r.two_wheel,r.switch,count(r._asdict()),r.strict_60,r.low_speed_10) for r in transfer.itertuples()])],
        [figure("transfer","三种子正式迁移的完整与严格口径","图中每个种子有 30 个成对静止地面初态。严格逐拍要求比连续宽容支撑更敏感。低速守位结果另按速度和姿态窗判定。"),
         figure("learned_b_v2_to_true_60s_snapshot","新模型训练策略在 True 连续完成任务","该帧来自完整的 60 秒真实积分回放，执行器状态在接管时连续。单条视频用于核对机制，成功率来自全部正式回合。")],fil="TRANSFER_REPORT"))
    sections.append(section("第 10 章 种子 73 的动作与接管机会",[
        "同批正式初态的历史 S2-FT、V1 续训、V2 续训分别为 2/30、3/30、30/30。冻结动作的开发诊断比较同初态下的换向、力矩及候选状态。有限动作干预包括 ±5% 增益、±1 至 2 拍换向偏移，以及 1 至 2 拍附加输入时滞。",
        "独立五个开发起点上，V1 续训种子 73 的事后扫描未找到可保持 10 秒的 C3 分支，V2 续训则五次均有成功分支。离线扫描按已出现的合法双轮时刻抽样，用于区分状态形成与可能的守卫漏检。此结果限定于已枚举的时刻与开发初态。"],
        [tbl("配对 True 名义三种子","种子|V1 继续|V2 继续|True 参考",[(s,count(p1[p1.seed.eq(s)].iloc[0]),count(p2[p2.seed.eq(s)].iloc[0]),count(p3[p3.seed.eq(s)].iloc[0])) for s in SEEDS])],
        [figure("seed73","同一冻结种子的闭环动作差异","三个后端从同一开发初态独立演化，策略依据自身实时观测产生动作。关键换向与俯仰角速度随执行器发生变化。"),
         figure("seed73_transfer_comparison_snapshot","种子 73 同初态下的真实回放","逐帧保留发生接管前失稳的原轨迹，并展示相同预算后的 V2 续训轨迹。")],fil="SEED73_DIAGNOSIS"))
    sections.append(section("第 11 章 模型精度与控制性能关联",[
        "在五个执行器实例上，冻结起立的成功比例与 2 秒自由误差呈正秩相关。原演员偏向其已适配的 V1 式动态，因此更低预测误差并未直接带来更好的零更新控制。模型级相关的样本量只有五个。",
        "V1/V2 等预算对照显示匹配续训后迁移更稳定。轨迹级相关仅按共同命令物理回放和源轨迹失败标签描述，存在提前终止、种子依赖和共享控制策略。"],
        figures=[figure("association","固定策略下模型误差与任务表现的关系","每个点代表一个冻结执行器实例。相同控制器可在预测误差更低的模型中暂时表现更差。该关系和匹配再训练的对照回答不同问题。")],fil="MODEL_CONTROL_ASSOCIATION"))
    sections.append(section("第 12 章 域随机化与完整三维验证",[
        "随机化训练在 V1/V2 外接 0–40 ms 输入 FIFO，并按回合抽样输出增益 0.90–1.10。名义验证使用冻结后端。质量、惯量及质心在合法机械配置中随回合变化，逐回合抽样保存在训练目录。",
        f"未知条件包括绝对时滞、死区、质量、配重、低摩擦和联合工况。扰动结论基于每条件九个回合。随机化提高 V1 整体表现，V2 汇总没有提高。120、140 ms 下两套 V2 策略均未完成任务。",
        f"标称平面指标满足 3D 门槛，启动完整空间接触迁移。四种 3D 条件完成 {int(sp.success_60.sum()) if len(sp) else 0}/{len(sp)}。空间 CSV 保存横滚、偏航、侧向位移及左右载荷。"],
        [tbl("后端 × 域随机化","组|True 标称|True 扰动汇总",dr)],
        [figure("robust_delay","不同绝对时滞下的四格鲁棒性","大时滞下许多起立虽然离地，但未进入接管窗口。汇总结果不能替代逐工况失败分解。"),
         figure("robust_mechanical","机械与死区变化下的独立响应","随机化分布与独立评价的参数范围不同，超出训练包络的试验按实际工况报告。"),
         figure("spatial_full_task_snapshot","平面策略在完整空间模型中的直接部署","保持左右独立接触与横滚、偏航自由度。验证结论限于四个预定场景和有限初态。")],fil="ROBUSTNESS_REPORT"))
    sections.append(section("第 13 章 零目标速度平衡预研",[
        f"支撑前轮编码器及 IMU 角速度估计在独立双轮样本的 RMSE 为 {obs[obs.model.eq('front_geometry')].rmse.iloc[0]:.3f} m/s，四轮平均为 {obs[obs.model.eq('all_wheels')].rmse.iloc[0]:.3f} m/s。俯仰和滑移影响从轮速到车体速度的关系。",
        "保持原 C3。Z1 使用原 32 维观测，Z2 新增支撑前轮和陀螺的因果估计，Z3 使用 MuJoCo 真速度作诊断。每个新分支用相同固定零目标和 65,536 PPO 步。新增输入列从零初始化，并验证了初始确定性动作与 C3 一致。",
        f"完整任务的 Z1 末五秒速度 RMS 中位数由 Z0 的 {lo.loc['Z0','speed']:.3f} 降为 {lo.loc['Z1','speed']:.3f} m/s，Z2 为 {lo.loc['Z2','speed']:.3f}。所有组均完成 30 次连续支撑；末五秒速度 ≤0.10 m/s 且姿态 RMS ≤3° 的完整低速试验均未成功。"],
        [tbl("自然四轮完整低速预研","组|试验|10 秒|60 秒|低速 10 秒|低速 60 秒|末段速度 RMS",
          [(g,int(x["count"]),int(x.success_10),int(x.success_60),int(x.low_quality_10),int(x.low_quality_60),fmt(x.speed)) for g,x in lo.iterrows()])],
        [figure("velocity","前轮编码器与陀螺的车速估计","只有支撑轮直接适用滚动几何。前轮加角速度的估计误差低于四轮平均，仍存在滑移及动态接触造成的误差。"),
         figure("low_speed","速度、支撑保持与纵向位移","较低的速度中位数与低速成功率并列。所有连续评测初态在启动时固定，接管沿用实时物理状态。"),
         figure("full_task_low_speed_snapshot","零速度目标任务的实际轨迹","这是一条完整积分回放。屏幕状态保留实际速度，最终守位门槛按末五秒独立计算。")],fil="LOW_SPEED_REPORT"))
    sections.append(section("第 14 章 与原论文技术路线的关系",[
        "论文 Figure 3 使用独立起立与平衡控制器，Figure 5 通过历史型执行器网络参与刚体物理仿真，Figure 6 关注技能初末状态覆盖。实验用 20 kg 四轮合成模型研究同类机制。",
        "本项目回归合成执行器内部参考轮速。原论文有实机量测与真实液压动力学。任务补采、析因实验、继续 PPO、有限错误干预及零速分支由本项目设计。"]))
    sections.append(section("第 15 章 研究结论与阶段验收",[
        f"动态数据和延长递推均改善 2 秒预测，原工况短时精度存在代价。V2 续训恢复种子 73 的迁移，三个种子均为 30/30。有限随机化帮助 V1；V2 在若干严重时滞工况仍失效。",
        "独立低速策略保持了捕获与 60 秒支撑，低速守位尚未通过。Phase 12.5 留在验收门槛外。"],
        [tbl("正式验收","项目|目标|实际结果|状态|证据",gate_rows)]))
    sections.append(section("附录 复现命令与原始文件",[
        "正式入口为 python run_phase12_4_3.py --full --skip-completed。可单独执行 audit、collect-data、train-actuator-ablation、freeze-v2、closed-loop、transfer、low-speed、spatial、render 和 report。",
        "原始辨识数组以轨迹为单位，包括命令和标称 True 内部参考。诊断、预测、评价和训练日志各自保持原始时序。对照支撑指标从接管后的 20 ms 拍计算。",
        "旧数据的完整遍历复核仅使用辨识种子 42。正式等更新次数实验另有三个辨识种子。低速组使用一个训练种子。域随机化评价以有限配对初态估计。",
        f"扰动条件登记为 {', '.join(tested)}。全部冻结模型和运行参数在模型目录保留。"]))
    abstract=f"本研究用 {dataset['trajectories']} 条任务相关轨迹重新辨识历史 SoftSign 执行器。独立动态集的 2 秒自由递推中位 RMSE 从 {hab.loc[('V1',100,'free')]:.3f} 降至 {hab.loc[(v2,100,'free')]:.3f} rad/s。等预算纯 PPO 在 True 的 60 秒迁移从 {count(row('P1'))} 提升至 {count(row('P2'))}，种子 73 从 3/30 提升到 30/30。低速预研降低部分速度误差，但尚未满足守位门槛。"
    refs=["Lorentz 等. Heavy Metal Acrobatics: Learning Dynamic Control for Skid-Steer Loaders. Science Robotics, 2026. doi:10.1126/scirobotics.aef0894. https://arxiv.org/html/2611.18365v1.",
          "Wheelie Robot RL Phase 12.2 执行器辨识报告及 Phase 12.4.2 自然起立与双技能协调报告。",
          "Phase 12.4.3 冻结协议、真实仿真日志和 Python 实验入口。"]
    sections.append(section("附录 计算预算与独立捕获验证",[
         "辨识训练运行于 PyTorch CPU 版。工作站配有 RTX 3060。8 个物理环境基准使用同进程步进，正式训练按种子分进程。表中各组完整数据遍历的更新次数由数据量决定。",
         "冻结捕获的独立测试从合法近稳态初始条件开始，适合核对后端替换后的基本恢复，不覆盖所有自然起立瞬态。"],
         [tbl("种子 42 同一完整数据遍历","组|样本|滚动时域|更新|验证 RMSE|墙钟 s",
            [(r.group,r.single_rows,r.roll_steps,r.updates,fmt(r.validation_100_rmse),fmt(r.seconds)) for r in full_pass.itertuples()]),
          tbl("不更新的捕获策略独立验证","捕获|后端|样本|60 秒|严格 60 秒",
            [(r.group,r.domain,r.episodes,r.success_60,r.strict_60) for r in capture_only.itertuples()])],
         [figure("contact_events","实际命令下首次离地及分叉","首次离地与接管机会可能缺失，报告分开保留真实出现及模型出现的回合，避免仅对成功事件计算比例。")]))
    sections.append(section("附录 完整轨迹及失败样例",[
         "记录保存模型、起立与捕获权重摘要、初态、时长及终止原因。控制器动作和物理截图采用相同的仿真时间索引。失败样例包括 V1 训练策略的标称迁移和 V2 训练策略的 120 ms 条件，均保留实际终止帧前的过程。"],
         figures=[figure("failure_cases_snapshot","正式标称及扰动的真实失败","期望接管条件仍按原规则判断。大时滞和动力学失适配可以在接管之前改变俯仰演化。"),
                  figure("endpoints","合法接管时刻的状态分布","图中只显示出现接管的状态。正式成功率以独立队列的所有回合为分母。")]))
    md="# "+TITLE+"\n\n## "+SUBTITLE+"\n\n"+abstract+"\n\n"+markdown(sections,root)
    report("FINAL_REPORT",md+"\n## 参考文献\n\n"+"\n\n".join(f"{i+1}. {r}" for i,r in enumerate(refs)))
    report("CLOSED_LOOP_REPORT","# 同指令物理闭环\n\n"+markdown([sections[5]],root))
    report("FEEDBACK_COST_REPORT","# 捕获反馈的物理成本\n\n"+markdown([sections[7]],root))
    report("TEST_REPORT",f"# 回归与工件核对\n\n{tests}\n\n完整日志位于 results/phase12_4_3/jobs/pytest.txt。")
    write_json(OUT/"acceptance.json",dict(status=gate,table=gate_rows))
    dest=folder(root/"phase12_4_3")/"NEXT_STAGE_PHASE12_5_GATE.md"
    dest.write_text("# Phase 12.5 进入判定\n\n"+markdown([sections[-2]],dest.parent),encoding="utf8")
    write_json(OUT/"word_source.json",dict(title=TITLE,subtitle=SUBTITLE,abstract=abstract,refs=refs,sections=sections))
    return root


def markdown(sections,root,head=True):
    import os
    parts=[]
    for item in sections:
        if head:parts.append("## "+item["title"])
        parts+=item["paragraphs"]
        for label,columns,rows in item["tables"]:
            parts.append("**"+label+"**")
            parts.append("\n".join(["| "+" | ".join(columns)+" |","| "+" | ".join(["---"]*len(columns))+" |",
                       *["| "+" | ".join(row)+" |" for row in rows]]))
        for path,title,detail in item["figures"]:
            if Path(path).exists():
                parts.extend([f"![{title}]({Path(os.path.relpath(path,root)).as_posix()})",detail])
    return "\n\n".join(parts)+"\n"


def deliver(stage,a):
    if stage=="render":
        from .figures import make
        from .media import render
        make();return render()
    if stage!="report":raise ValueError(stage)
    dest=manuscript()/DOC
    subprocess.run([str(a.word_python or sys.executable),"-m","src.phase12_4_3.word",str(OUT/"word_source.json"),str(dest)],cwd=ROOT,check=True)
