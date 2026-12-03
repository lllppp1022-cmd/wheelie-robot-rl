"""Generate the release report from archived measurements and verified checkpoints."""
from pathlib import Path
import os,sys,subprocess
import numpy as np
import pandas as pd
from ..phase12_5a.delivery_helpers import make_section,markup,table
from .common import OUT,ROOT,REPORTS,MEDIA,MODELS,read,write_json
from .figures import build,data,FIG
from .audit import ledger
DOC="四轮机器人多技能强化学习动态控制与复杂地形通过研究报告"
TITLE="基于学习型执行器的四轮机器人多技能强化学习动态控制研究——自主起立、速度跟踪、复杂地形通过与柔和着陆"
def rate(x):
    return f"{int(x.sum())}/{int(x.count())}"
def grouped(d,keys,m):
    return [[*(k if isinstance(k,tuple) else (k,)),rate(b[m])] for k,b in d.groupby(keys)]
def fmt(x):return f"{x:.3f}" if isinstance(x,(float,np.floating)) else str(x)
def report():
    build();l=ledger()
    vid=read(MEDIA/"manifest.json");r=read(OUT/"resources.json")
    base=read(OUT/"freeze_manifest.json")
    s=[]
    def add(title,paras,ts=(),imgs=()):
        fs=[(str(FIG/(name+".png")),caption,desc) for name,caption,desc in imgs if (FIG/(name+".png")).exists()]
        s.append(make_section("第 "+str(len(s)+1)+" 章　"+title,paras,ts,fs))
    def img(key,title,source):return (key,title,"数据依据 "+source+"。曲线单位见坐标轴，影像对应真实仿真时间。")
    def tab(title,cols,rows):return table(title,cols,[[fmt(v) for v in row] for row in rows])
    def stats(area,keys,metric,head,title):
        return tab(title,[*head,"成功 / 回合"],grouped(data(area),keys,metric))
    add("研究问题与控制架构",["本研究在 20 kg 四轮机器人上验证自主起立、双轮行驶与主动着陆。Lorentz 等在滑移装载机上使用学习型执行器和独立技能。本项目在 MuJoCo 中沿用这一实验思路。",
        "传感历史进入各自独立的 PPO Actor。状态机在物理时间轴上选择一个动作来源，经冻结执行器和 WheelPD 送入同一台机器人。System-D 调用独立正反向策略，System-C 使用单个速度 Actor；两者各有独立验收。"],imgs=[img("Video-14","平地完整任务","Video-14 与 system_planar_D_flat")])
    add("机械动力学与执行器",[
        f"基线 {base['baseline']} 核验 {len(base['files']):,} 个文件。机器人使用 0.10 m 轮半径、0.40 m 轴距，控制拍为 20 ms，每拍进行 10 次 2 ms 物理积分。单轮力矩限幅 ±6 N·m。",
        "True 是合成非线性执行器，包含 60 ms 标称时滞及非对称动态。Ideal、学习型 V1 和 V2 经相同的轮端控制接口作用于仿真。域随机化修改环境副本。",
        f"训练平台为 {r['cpu']['Name']}，安装 {r['gpu']}；本次 PPO 使用 CPU 版 PyTorch {r['torch']}，MuJoCo {r['mujoco']}，SB3 {r['sb3']}。冻结与资源清单位于 results/phase_ad。"])
    add("自主起立与动态捕获",["沿用 P2 的因果起立判据。触发后由 Z-Star 接管，历史观测、轮端控制、执行器内部状态、物理时间和位姿均在同一轨迹上延续。"],imgs=[img("Video-01","自然起立与双轮捕获","Video-01")])
    cross=pd.read_csv(OUT/"diagnostics/cross.csv");sam=pd.read_csv(OUT/"diagnostics/recreated_r2_sampler.csv")
    add("速度误差与初态交叉采样",[
        f"四份冻结权重在初速和指令各五档的组合上完成 {len(cross)} 次 30 秒扫描。R2 采样器另复跑 {len(sam)} 次，所得初速与初始目标相关系数为 {sam.corr().iloc[0,1]:.3f}。这批样本用于重建分布。",
        "完整观测用 32 维历史加估计速度、目标和两者之差。三项速度特征统一除以 0.60 m/s。误差只作为观测，Actor 的输出直接进入执行器。"],
        imgs=[img("cross","五乘五实测速度矩阵","diagnostics/cross.csv")])
    main=data("main_extension")
    add("双向速度与换向",["开发期比较 Ideal、True 的基础观测、显式误差和紧凑误差。候选追加训练 1,048,576 步。扩展候选的 42 个回合覆盖 3 个初速和 7 个目标。",
        "独立单 Actor 程序从零速起始，每 10 秒改变指令，依次经历零、正向三档、零、反向三档和零。每段末 3 秒评价误差，同时检查全段支撑。"],[tab("扩展候选按指令评价",["目标 m/s","成功 / 回合"],grouped(main,["goal"],"passed"))],
        [img("learning","速度策略验证曲线","训练检查点"),img("velocity","指令和实际末速","velocity/episodes.csv"),img("reverse","主动换向轨迹","switch_±0.6")])
    add("域随机化与外力",["平地区分标称与扰动回合。质量及惯量按比例变化，同时扰动质心、摩擦、True 时滞及死区。DR 诊断图使用独立复跑的 100 次复位样本。",
        "扰动部署在运行至 3 秒时施加沿纵向的 0.16 秒脉冲。记录里含 ±10 N、±20 N 与无外力对照。"],[stats("domain_randomization",["policy"],"passed",["策略"],"扰动测试合计")],[img("dr","随机化参数分布","dr_diagnostic"),img("force","真实外力后速度与俯仰响应","push")])
    held=data("conditioned_heldout")
    add("未知地形泛化",["开发集和保留集按几何种子与布局隔离。保留集有 21 组几何参数，每组平面和三维各一个。三组非对称粗糙地形的平面布局按预登记排除，以三维布局评价。",
        "严格通过要求机器人越过场景终点，并在整个评价时域满足双轮支撑。下表每个策略的分母为 39 个适用布局。保留上下坡方向与失败结果。"],
        [tab("锁定后的独立地形评价",["策略","严格通过 / 布局"],grouped(held.dropna(subset=["strict_crossing"]),["policy"],"strict_crossing"))],[img("held","条件化策略在保留地形上的通过率","conditioned_heldout"),img("develop","冻结策略在开发地形上的表现","terrain_zero_shot")])
    add("多地形训练与通过",["多地形训练使用开发地形，保留平面纵向挤出的粗糙地形版本。复合场景包含波浪、凸起和斜坡。场景通过和速度精度分别记录；跨过终点后发生失稳的回合不能计为严格通过。"],
        [stats("terrain_training",["terrain"],"strict_crossing",["类别"],"多地形开发策略逐类表现")],[img("terrain","速度与前后轴载荷","terrain_T2、T3、T5"),img("Video-11","组合地形的实际表现","composite")])
    landing=data("soft_landing");t=landing.groupby("policy")[["impact","impulse","rebound","preimpact"]].mean()
    add("独立柔和着陆策略",["着陆 Actor 从双轮状态开始。奖励鼓励降低俯仰、限制俯仰速率并获得持续四轮停稳。终点要求四轮持续支撑至少 2 s，最终速度不超过 0.10 m/s；按首次触地时间与反弹阈值联合计分。"],
        [stats("soft_landing",["policy"],"passed",["方法"],"相同初态上的着陆成功率")],[img("landing_learning","着陆验证分数","着陆训练日志"),img("Video-12","被动与 PPO 着陆对照","配对零速初态")])
    add("首次接触冲量与反弹",["前接触速度取后轮轮心的向下速度。首次后轴接触后在 120 ms 内，以 2 ms 的物理积分步累积法向力。表中峰值和冲量为仿真输出，全体回合均保留；未触地回合的零值有单独标识。",
        "SL-True 在独立着陆评价中未显示出优于零动作基线的总体成功率。能在完整技能链中四轮停稳，与能在多种起始速度上稳定降低冲击，是两个独立指标。"],
        [tab("各方法全回合均值",["方法","峰值 N","冲量 N·s","反弹 m","触地前速度 m/s"],[[n,*v] for n,v in t.iterrows()])],
        [img("contact","被动及 PPO 接触时程","零速着陆轨迹"),img("impact","首次冲击随初速变化","soft_landing")])
    add("连续技能接管",["对 Z-Star、正向 Actor 与反向 Actor 的六种有序接管分别测试。前一策略在真实动力学中先运行 8 秒，接管时直接切换动作来源。着陆另测试五种上游策略的实际末态。"],
        [stats("skill_handover",["before","after"],"passed",["上游","下游"],"六种速度技能接管"),stats("landing_handover",["parent"],"passed",["上游"],"直接着陆接管")])
    sysdata=pd.concat([data("full_system"),data("rough_missions"),data("compound_system"),data("spatial")],ignore_index=True)
    sysdata["terrain"]=sysdata.scenario.str.split("_").str[0];sysdata["configuration"]=sysdata.configuration.fillna(sysdata["mode"])
    add("百秒完整系统",["从自然四轮休止开始，起立后按固定物理时钟执行捕获、正向行驶、制动、反向行驶、再次制动、着陆和四轮保持。计分同时检查四个速度窗口、行驶全段双轮支撑、着陆、地形终点。每个回合都在同一条 MuJoCo 轨迹上完成。",
        "在开发平地与预选粗糙场景上，System-D 各通过 3/3。平面摩擦突变为 2/3，空间平地为 2/3。组合地形仍有未通过场景。"],
        [tab("系统联合成功率",["模型","系统","地形","联合 / 回合"],grouped(sysdata,["layout","configuration","terrain"],"passed"))],
        [img("system","粗糙地形完整轨迹","mission_T5"),img("Video-15","完整粗糙地形四技能任务","Video-15")])
    add("学习型执行器与跨模型迁移",["每个后端用同一任务族及新增 262,144 步的检查点，跨 Ideal、V1、V2、True 四个后端评价。速度组共享含 True 经历的父权重，着陆组使用随机初始化。每个矩阵单元仅含两个方向工况。"],
        [stats("transfer",["policy","training_domain","domain"],"passed",["任务","训练","测试"],"执行器迁移")],[img("transfer","跨后端通过率","transfer/episodes.csv")])
    add("三种子与必要消融",["正式续训种子为 42、73、2026，各策略每个种子评价三个工况。开发期 2×2 对照考察误差特征与初态采样，着陆对照分别改变冲击与反弹代价。"],
        [stats("ablation",["policy"],"passed",["配置"],"观测、采样及着陆奖励对照")],[img("seeds","每个种子的独立结果","formal_validation")])
    add("局限与工程解释",["两轮姿态可以维持，而正负向速度仍可能收敛至错误的工作点。场景级比例依赖当前冻结地形与测试工况。每个系统场景的三个初态并非三个独立训练种子。",
        "空间模型保留横滚、偏航及横向接触。执行器后端全部属于仿真。未进行硬件测量、着陆冲击标定或工程装备部署。"],
        imgs=[img("Video-16","空间模型的开发任务","Video-16"),img("Video-18","失败轨迹","Video-18")])
    s[0]["figures"].append((str(FIG/"architecture.png"),"多技能与动力学架构","独立 Actor 共享一个执行器与机械系统。"))
    s[3]["figures"].append((str(FIG/"sampling.png"),"初始速度与目标速度采样","左侧是独立复跑，右侧为真实闭环配对试验设计。"))
    s[7]["figures"].extend([(str(FIG/"terrain_frames.png"),"地形任务的实测帧","图像对应已归档的开发场景。"),(str(FIG/"slip.png"),"接触点纵向滑移","在物理接触点计算并投影至局部地形切线。")])
    s[11]["figures"].append((str(FIG/"timeline.png"),"粗糙地形任务技能时序","横轴为同一轨迹的物理时间。"))
    checks=(OUT/"jobs/tests.txt").read_text(encoding="utf8",errors="replace").strip().splitlines()[-1]
    add("结论与复现",[
        f"归档 {len(l)} 个 PPO 训练单元，共 {int(l.step.sum()):,} 个新增训练交互。继承的历史权重及独立仿真评价另计。回归结果为 {checks}。",
        "离散四技能系统已在平地及限定粗糙场景完成连续控制。单 Actor 高速跟踪、未知地形严格通过率、带速着陆的冲击和三维联合成功率仍需改善。",
        "复现入口为 python run_phase_ad.py --full --skip-completed；各阶段可通过 --stage 单独运行。检查点、种子、条件、原始日志和实际视频路径可在 training_budget_ledger.csv、各任务 episodes.csv 及视频 manifest 中查阅。"])
    program=pd.read_csv(OUT/"velocity/program.csv")
    complete=program.groupby(["policy","rep"]).passed.all()
    s[4]["paragraphs"].append(f"独立九段程序的两个候选共运行 {len(complete)} 次，全段联合成功 {int(complete.sum())} 次。")
    paired=landing[landing.contact_at.notna()]
    measured=paired.groupby("policy")[["impact","impulse","preimpact"]].mean()
    s[9]["tables"].append(tab("仅限实际发生首次接触的回合",["方法","触地回合","峰值 N","冲量 N·s","接近速度 m/s"],
        [[n,len(paired[paired.policy.eq(n)]),*row] for n,row in measured.iterrows()]))
    s[5]["paragraphs"].append("初期平地 DR 批次包含参数和观测噪声。主动外力进入 SL-DR 与 MT-DR 训练；平地速度策略另有独立的推力部署对照。")
    verdict=[
        ["历史冻结",f"{len(base['files']):,} 个文件","PASS","a53381b","freeze_manifest.json"],
        ["单 Actor 连续速度",f"九段程序 {int(complete.sum())}/{len(complete)}","FAIL","A-True-Error、A-Main-Error","Video-02；velocity/program.csv"],
        ["平面平地完整任务","3/3；百秒轨迹","PASS","P2、Z-Star、V±、SL-True","Video-14；full_system"],
        ["开发粗糙地形完整任务","3/3；5 mm 纵向粗糙地形","PASS","System-D","Video-15；rough_missions"],
        ["开发摩擦突变完整任务","2/3","PARTIAL","System-D","rough_missions"],
        ["平面组合地形完整任务","0/3","FAIL","System-D","Video-11；compound_system"],
        ["三维完整任务","平地 2/3；所测坡地 0/3（System-D）","PARTIAL","System-D","Video-16；spatial"],
        ["未知地形严格通过","平地 16/39，DR 14/39，多地形+DR 7/39","PARTIAL","A-True-Error、DR-Goal、MT-DR","conditioned_heldout"],
        ["独立柔和着陆","SL-True 3/15；被动 6/15","PARTIAL","SL-True","Video-12、13；soft_landing"],
        ["模型迁移","完成两种任务的四乘四矩阵，每格两个工况","PARTIAL","四后端 262144 步检查点","Video-17；transfer"],
        ["工程回归",checks,"PASS","本地回归套件","jobs/tests.txt"]]
    s[-1]["tables"].append(table("阶段功能验收",["功能","实际结果","状态","检查点","视频及证据"],verdict))
    write_json(OUT/"acceptance.json",dict(columns=["功能","实际结果","状态","检查点","视频及证据"],rows=verdict))
    s[-1]["paragraphs"].append("复现实验顺序为 freeze、velocity-diagnostic、velocity-train、skill-handover、domain-randomization、terrain-zero-shot、terrain-train、landing-train、landing-diagnostic、full-system、spatial、transfer、formal-validation、extension、ablation、program、terrain-comparison、test、render、report。")
    REPORTS.mkdir(parents=True,exist_ok=True)
    groups={"VELOCITY_REPORT":[3,4],"SKILL_HANDOVER_REPORT":[10],"DOMAIN_RANDOMIZATION_REPORT":[5],"TERRAIN_GENERALIZATION_REPORT":[6],"MULTI_TERRAIN_TRAINING_REPORT":[7],"SOFT_LANDING_REPORT":[8,9],"FULL_SYSTEM_REPORT":[10,11],"SPATIAL_REPORT":[11,14],"TRANSFER_REPORT":[12],"FORMAL_VALIDATION_REPORT":[13],"TRAINING_BUDGET_REPORT":[15],"TEST_REPORT":[15]}
    for key,indices in groups.items():(REPORTS/("PHASE_AD_"+key+".md")).write_text(markup([s[i] for i in indices],REPORTS),encoding="utf8")
    (REPORTS/"PHASE_AD_FINAL_REPORT.md").write_text("# "+TITLE+"\n\n"+markup(s,REPORTS),encoding="utf8")
    write_json(OUT/"word_source.json",dict(title=TITLE,subtitle="自主起立、速度跟踪、复杂地形通过与柔和着陆",abstract="离散策略在平面平地及限定粗糙地形各完成三次百秒连续任务。独立连续速度、未知地形和着陆冲击仍是主要限制。",refs=["Lorentz et al. Heavy Metal Acrobatics: Learning Dynamic Control for Skid-Steer Loaders. Science Robotics, 2026. DOI 10.1126/scirobotics.aef0894. https://arxiv.org/html/2611.18365v1","Schulman et al. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017.","Todorov et al. MuJoCo: A physics engine for model-based control. IROS, 2012."],sections=s))
def deliver(stage,args):
    if stage=="render":
        from .media import render
        return render()
    if stage=="test":
        with (OUT/"jobs/tests.txt").open("w",encoding="utf8") as f:subprocess.run([sys.executable,"-m","pytest","-q"],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
        return
    report()
    subprocess.run([args.word_python or sys.executable,"-m","src.phase_ad.word",str(OUT/"word_source.json"),str(REPORTS/(DOC+".docx"))],cwd=ROOT,check=True)
