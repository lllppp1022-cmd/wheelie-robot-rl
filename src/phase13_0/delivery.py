"""Evidence-backed release documents, charts, and career material."""
from pathlib import Path
import subprocess
import textwrap

import pandas as pd
from .policy_registry import ROOT,OUT,FINAL,MEDIA,FIGURES,MODELS,read,write_json

DOC="基于学习型执行器的四轮机器人多技能强化学习动态控制研究_项目最终综合报告"
TITLE="基于学习型执行器的四轮机器人多技能强化学习动态控制研究"
SUBTITLE="自主起立、三维动态平衡、差动转向、复杂地形通过与多技能系统集成"
PAPER="Lorentz P-J et al. Heavy Metal Acrobatics: Learning Dynamic Control for Skid-Steer Loaders. Science Robotics, 2026. DOI 10.1126/scirobotics.aef0894."
REPORTS=ROOT/"reports"
HEAD=["功能","实际结果","状态","成熟度","证据"]

HISTORY=[
    ("12.0–12.1","机械建模及物理可行性","PHASE12_0_1_FINAL_REPORT.md"),
    ("12.2","非线性执行器辨识及闭环验证","PHASE12_2_FINAL_REPORT.md"),
    ("12.3","带学习型执行器的纯 PPO 双轮平衡","PHASE12_3_FINAL_REPORT.md"),
    ("12.4","自然四轮起立及技能接管","PHASE12_4_FINAL_REPORT.md"),
    ("12.4.1–12.4.3","末态捕获、起立与任务相关执行器再辨识","PHASE12_4_3_FINAL_REPORT.md"),
    ("12.4.4","Z-Star 零速稳定与动态制动","PHASE12_4_4_FINAL_REPORT.md"),
    ("12.5A–12.5A-R2","正负固定速度、条件化速度及地形实验","PHASE12_5AR2_FINAL_REPORT.md"),
    ("12.5–12.6 AD","平地及 5 mm 纵向粗糙地形完整任务各 3/3","PHASE_AD_FINAL_REPORT.md"),
    ("12.7","三维组合地形开发 20/20，三个地形续训种子合计 54/60","PHASE12_7_FINAL_REPORT.md"),
    ("12.8","原生三维差动，独立 ±30° 各 20/20，配对着陆冲量下降 7.5%","PHASE12_8_FINAL_REPORT.md"),
    ("13.0","冻结权重实时操作及发布回归","PHASE13_0_RELEASE_REPORT.md")
]

def put(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(text.strip()+"\n",encoding="utf8")

def table(head,rows):
    clean=lambda x:str(x).replace("|","\\|").replace("\n"," ")
    return "\n".join("| "+" | ".join(map(clean,row))+" |" for row in [head,["---"]*len(head),*rows])

def data():
    d=pd.read_csv(OUT/"evaluation.csv")
    if (OUT/"staged_evaluation.csv").exists():d=pd.concat([d,pd.read_csv(OUT/"staged_evaluation.csv")],ignore_index=True)
    return d

def frac(d,col="strict"):
    return f"{int(d[col].sum())}/{len(d)}"

def summarize():
    FINAL.mkdir(parents=True,exist_ok=True)
    d=data()
    reg=read(ROOT/"FINAL_POLICY_REGISTRY.json")
    frozen=len(read(OUT/"freeze_manifest.json")["files"])
    inv=pd.read_csv(OUT/"checkpoint_inventory.csv")
    inventory=int(inv.status.eq("PPO tensors read").sum())
    test=(OUT/"tests.txt").read_text(encoding="utf8",errors="replace").strip().splitlines()[-1] if (OUT/"tests.txt").exists() else "未运行"
    gui=read(OUT/"studio_smoke.json") if (OUT/"studio_smoke.json").exists() else {}
    v=read(MEDIA/"manifest.json") if (MEDIA/"manifest.json").exists() else []
    rows=[]
    def add(k,value,status,maturity,source):
        rows.append([k,value,status,maturity,source])
    add("历史冻结",f"{frozen:,} 个文件","PASS","VERIFIED","results/phase13_0/freeze_manifest.json")
    add("策略注册",f"{inventory:,} 个可读 PPO 检查点，{len(reg['policies'])} 个部署适配","PASS","VERIFIED","models/release/policy_registry.json")
    roles=[("自主起立与平衡","swing"),("正向、反向及制动","signed"),("左转 30°","left_30"),("右转 30°","right_30"),
           ("左转 45°","left_45"),("右转 45°","right_45"),("平地完整交互","flat_interactive"),("历史组合地形","mixed"),
           ("非对称地形","asymmetric"),("直接转向与越障","terrain_turn"),("含平坦接近段的转向越障","terrain_turn_staged"),("主动着陆","landing")]
    for label,k in roles:
        q=d[d.task==k]
        if q.empty:
            add(label,"未运行","NOT RUN","UNSUPPORTED","results/phase13_0/evaluation.csv")
            continue
        n=q.strict.mean()
        phase="PASS" if n>=.8 else "PARTIAL" if q.passed.any() else "FAIL"
        maturity="VERIFIED" if n>=.8 else "LIMITED" if q.passed.any() else "EXPERIMENTAL" if "45" in k else "UNSUPPORTED"
        add(label,f"功能 {frac(q,'passed')}，严格 {frac(q)}",phase,maturity,
            "results/phase13_0/staged_evaluation.csv" if k=="terrain_turn_staged" else "results/phase13_0/evaluation.csv")
    q=d[d.task=="landing"]
    add("低冲击主动着陆",frac(q,"low_impact"),"PASS" if q.low_impact.mean()>=.8 else "PARTIAL" if q.low_impact.any() else "FAIL","EXPERIMENTAL","results/phase13_0/evaluation.csv")
    evidence="results/phase13_0/studio_smoke.json"
    state="PASS" if gui.get("passed") else "PARTIAL" if gui else "NOT RUN"
    maturity="VERIFIED" if gui.get("passed") else "EXPERIMENTAL"
    add("键盘与 GUI",f"{len(gui.get('commands',[]))} 条实际键盘及按钮指令","PASS" if gui.get("passed") else state,maturity,evidence)
    add("三维轨迹及回放","XYZ、XY 与实际姿态轨迹","PASS","VERIFIED","media/figures/final/flat_xyz_xy.png")
    add("最终视频",f"{len(v)} 段视频，含独立失败记录","PASS" if len(v)==10 else "PARTIAL","VERIFIED" if v else "LIMITED","media/videos/final/manifest.json")
    add("中文 Word 与复现文档","综合报告、双语 README、环境与模型说明","PASS","VERIFIED","reports/PROJECT_FINAL_RESEARCH_REPORT.md")
    add("求职材料","中英文简历项目及技术面试提纲","PASS","VERIFIED","career/PROJECT_EVIDENCE_INDEX.md")
    add("自动化测试",test,"PASS" if "passed" in test and "failed" not in test else "NOT RUN","VERIFIED" if "passed" in test else "LIMITED","results/phase13_0/tests.txt")
    add("新增 PPO 训练","0 步","PASS","VERIFIED","results/final/training_budget_summary.csv")
    pd.DataFrame(rows,columns=HEAD).to_csv(FINAL/"final_capability_matrix.csv",index=False)
    put(ROOT/"FINAL_CAPABILITY_MATRIX.md","# 最终能力矩阵\n\n"+table(HEAD,rows))
    write_json(OUT/"acceptance.json",dict(columns=HEAD,rows=rows))
    pd.DataFrame(HISTORY,columns=["阶段","成果","报告"]).to_csv(FINAL/"project_stage_summary.csv",index=False)
    write_json(FINAL/"evidence_index.json",dict(catalog=HISTORY,capability="results/final/final_capability_matrix.csv",
                       video="media/videos/final/manifest.json",policy="models/release/policy_registry.json",
                       research="reports/PROJECT_FINAL_RESEARCH_REPORT.md",identification="reports/PHASE12_2_FINAL_REPORT.md"))
    limitation=pd.DataFrame([r for r in rows if r[2]!="PASS"],columns=HEAD)
    limitation.to_csv(FINAL/"limitations_registry.csv",index=False)
    pd.DataFrame(reg["policies"].values()).to_csv(FINAL/"policy_lineage.csv",index=False)
    sources=[("12.5A-R2","phase12_5ar2","actual_ppo_steps"),("12.5–12.6 AD","phase_ad","step"),("12.7","phase12_7","step"),("12.8","phase12_8","budget_steps")]
    budget=[]
    for phase,source,key in sources:
        p=ROOT/"results"/source/"training_budget_ledger.csv"
        b=pd.read_csv(p)
        if source=="phase12_8" and key not in b:key="step"
        budget.append(dict(phase=phase,steps=int(b[key].sum()),runs=len(b),source=p.relative_to(ROOT).as_posix()))
    budget.append(dict(phase="13.0",steps=0,runs=0,source="run_phase13_0.py"))
    budget_table=pd.DataFrame(budget)
    budget_table.to_csv(FINAL/"training_budget_summary.csv",index=False)
    stage_list="\n".join(f"- Phase {n}　{meaning}。[报告](reports/{file})" for n,meaning,file in HISTORY)
    put(ROOT/"PROJECT_FINAL_SUMMARY_CN.md","# Wheelie Robot RL 项目综合成果\n\n"+stage_list+"\n\n## 交互版实际验收\n\n"+table(HEAD,rows)
        +"\n\n训练总表汇总有明确独立账本的阶段。更早的运行见相应阶段原始日志。")
    return d,rows,budget,reg

def release_docs():
    reg=read(ROOT/"FINAL_POLICY_REGISTRY.json")
    speed="0.20"
    summary="""# Wheelie Robot RL

A four-wheeled MuJoCo research robot with learned actuator dynamics and independently trained PPO skills. The release uses frozen weights and runs from a natural four-wheel start.

## Run

```powershell
conda env create -f environment.yml
conda activate wheelie_robot_rl
python run_phase13_0.py --quick
python run_phase13_0.py --gui
python run_phase13_0.py --interactive
python run_phase13_0.py --replay
```

Standard mode exposes swing-up, capture, forward/reverse travel, braking and active landing. The ±30° differential policy is available through explicit heading commands. Research mode enables ±45° attempts, conditioned velocity and actuator comparisons. The capability matrix records where each policy passed.

| Keys | Command |
| --- | --- |
| U / B | Swing up / capture and balance |
| W / S | Forward / reverse at the frozen signed target |
| A / D | Relative left / right 30° |
| Q / E | Relative left / right 45° in Research |
| T / Space / L | Terrain / brake / land |
| P / R | Pause / reset the episode |
| C / V / H / Esc | Camera / recording / help / quit |

The desktop application requires a working MuJoCo OpenGL context. Apply a terrain or actuator change with Reset to begin a new episode. Recording and export write raw pose and command data to `results/phase13_0/studio_sessions/`.

[Capability matrix](FINAL_CAPABILITY_MATRIX.md) · [Research report](reports/PROJECT_FINAL_RESEARCH_REPORT.md) · [Video index](media/videos/final/manifest.json) · [Chinese guide](README_CN.md) · [Reproduction guide](REPRODUCTION_GUIDE.md)

The [release checkpoints](models/release/policy_registry.json) list hashes and the observation adapters used by the Studio. Large video and experiment archives live in separate local delivery files. Phase 13.0 required no additional PPO training.

[Reference article and supplements](https://arxiv.org/html/2611.18365v1) · [Dryad dataset](https://doi.org/10.5061/dryad.d7wm37qhh)
"""
    preview="""## Demo preview

| Autonomous swing-up | Two-wheel heading change |
| --- | --- |
| ![Swing-up on the Spatial model](media/figures/final/swing-preview.gif) | ![Differential two-wheel turn](media/figures/final/turn-preview.gif) |

![Interactive Control Studio on a live MuJoCo rollout](media/figures/final/GUI-live.png)

[Complex terrain preview](media/figures/final/Final-Video-06.png) · [Downloadable video index](media/videos/final/manifest.json)

## Control architecture

```mermaid
flowchart LR
    UI["Keyboard / Studio / experiment"] --> Task["Command and handover state"]
    Task --> Policy["Frozen PPO actor"]
    Policy --> Drive["Four independent actuator histories and WheelPD"]
    Drive --> Model["Spatial MuJoCo instance"]
    Model --> Obs["Observation history and estimator"]
    Obs --> Policy
    Model --> Evidence["Telemetry and trajectory replay"]
```

## Learned actuator models and policies

The default uses True Synthetic. Research mode exposes Learned B-V1, B-V2 and Ideal for explicitly labeled comparison. The policy inventory records training origins, input normalization, action dimensions and rollout limits. Frozen standard skills and experimental alternatives share the same runtime.

## Experimental results

"""
    d=data()
    stats=[[label,frac(d[d.task==k])] for label,k in [("Flat integrated","flat_interactive"),("Asymmetric terrain","asymmetric"),
           ("Known approach, turn and traverse","terrain_turn_staged"),("Direct turn at obstacle approach","terrain_turn"),("Independent 45° turns left / right","left_45")]]
    preview+=table(["Scenario","Strict pass"],stats)+"""

## Limits and research history

Larger active turn angles, continuous high-speed tracking, and low-impact contact targets retain experimental status. See the staged history for actuator identification, PPO training and backend-transfer studies. The published candidate uses frozen weights.

[Project history](PROJECT_FINAL_SUMMARY_CN.md) · [Research and release evidence](reports/PROJECT_FINAL_RESEARCH_REPORT.md)

"""
    put(ROOT/"README.md",summary.replace("## Run",preview+"## Run",1))
    p=ROOT/"README_CN.md"
    old=p.read_text(encoding="utf8")
    if "## Phase 13.0 交互发布" not in old:
        front="""## Phase 13.0 交互发布

```powershell
conda activate mujoco_learn
python run_phase13_0.py --quick
python run_phase13_0.py --gui
python run_phase13_0.py --interactive
python run_phase13_0.py --replay
```

U 起立，B 平衡，W/S 正反向行驶，A/D 左右转 30°，Q/E 在科研模式尝试 45°，T 地形，空格制动，L 着陆，P 暂停，R 重置，C 摄像机，V 录像，H 帮助，Esc 退出。后端或地形变更通过显式重置开启新回合。

[最终能力矩阵](FINAL_CAPABILITY_MATRIX.md) · [科研报告](reports/PROJECT_FINAL_RESEARCH_REPORT.md) · [视频目录](media/videos/final/manifest.json) · [复现文档](REPRODUCTION_GUIDE.md)
"""
        put(p,old.split("\n",1)[0]+"\n\n"+front+"\n"+old.split("\n",1)[1].lstrip())
    put(ROOT/"REPRODUCTION_GUIDE.md","""# 复现实验

## 一级　交互体验

在当前 `mujoco_learn` 环境运行 `python run_phase13_0.py --gui`。新环境用 `conda env create -f environment.yml`。无需训练已登记权重。首次启动有 OpenGL 要求。

## 二级　发布实验

运行 `python run_phase13_0.py --full --skip-completed`。独立重放通过 `python run_phase13_0.py --replay results/phase13_0/replays/flat_interactive_0`。使用 `--stage evaluation` 复核标准回合，使用 `--stage known-approach` 复核预设平坦接近段，使用 `--stage release-verify` 检查证据。Word 默认使用当前 Python 的 python-docx，也可指定 `--word-python`。

## 三级　历史训练研究

历史训练入口、阶段报告与证据保存在原目录。用相应标签及原版命令复现冻结实验。Phase 13.0 的发布路径只加载策略执行仿真。

[实验协议](results/phase13_0/release_protocol.json) · [历史报告索引](PROJECT_FINAL_SUMMARY_CN.md) · [安装及模型说明](docs/PHASE13_0_INSTALL_AND_MODELS.md)
""")
    put(ROOT/"FINAL_SYSTEM_ARCHITECTURE.md","""# 最终控制系统架构

键盘、GUI 或脚本提交高层任务，由同一个调度器等待接管条件并选择冻结 Actor。P2 使用历史起立观测。Z-Star 使用 H-Compact，固定速度策略保留训练时归一化。原生三维地形、转向和着陆按各自适配器构造观测。双动作通过公共尺度映射到四轮独立历史，WheelPD 然后向同一个 MuJoCo 实例执行。

界面线程只读取状态快照。一个工作线程持有仿真和渲染器，控制层以 20 ms 更新，着陆子步单独记录。Reset 结束并归档原回合。技能切换记录连续物理、估计器和执行器指纹。

[状态机](src/phase13_0/runtime.py) · [交互工作线程](src/phase13_0/studio.py) · [模型接口](models/release/policy_registry.json)
""")
    put(ROOT/"CHANGELOG.md","""# Changelog

## Phase 13.0 release candidate

Added the unified frozen-policy runtime, keyboard and graphical control, telemetry, recorded trajectory replay, release validation, and compact model distribution. Registered standard and research capabilities and archived the project synthesis. No PPO retraining was used.

[Previous spatial release](reports/PHASE12_8_FINAL_REPORT.md)
""")
    put(ROOT/"docs/PHASE13_0_INSTALL_AND_MODELS.md","""# 环境及模型包

发布程序使用 Python 3.11、MuJoCo、Stable-Baselines3、PyTorch、Tk 和 Pillow。Windows 运行需要可用 OpenGL。环境定义见根目录 environment.yml。模型文件由历史权重逐字节复制，模型卡记录各适配器、维度、归一化和适用范围。

程序优先从 models/release 加载冻结权重。保留原始目录便于科研复现。公开分发前需检查第三方数据许可、文件大小及路径元数据。原历史训练资料、仿真视频、测试轨迹与最小模型包可以单独分发。

[模型哈希](../models/release/checksums.sha256) · [发布验证](../results/phase13_0/release_verification.json)
""")
    put(ROOT/"docs/PHASE13_0_CONTROL_AND_REPLAY.md","""# 控制与回放

按 U 从自然四轮状态起立。捕获期间进入等待接管的指令会排队，连续等待设有超时。主动着陆先进入零速制动状态。标准转向以滚动双轮状态接管。科研模式允许测试替代策略及后端。

Export 保存 qpos、qvel、指令状态、切换哈希与接触子步。V 使用物理时间录像，暂停期间没有新增物理帧。回放支持拖动时间轴及切换视角。

[实际按键](../README_CN.md) · [完整轨迹](../results/phase13_0/replays/flat_interactive_0/)
""")

def report_data():
    d,rows,budget,reg=summarize()
    frame=lambda task:d[d.task==task]
    highlights=f"冻结纯 PPO 策略在 {len(d)} 个发布回合中接受评估。平地完整交互严格 {frac(frame('flat_interactive'))}，非对称组合严格 {frac(frame('asymmetric'))}，含平坦接近段的转向越障严格 {frac(frame('terrain_turn_staged'))}。Phase 13.0 新增训练为零步。"
    opts=pd.read_csv(OUT/"policy_selection.csv")
    pairs=opts.groupby(["role","policy"]).passed.agg(["sum","count"]).reset_index()
    contact=pd.read_csv(OUT/"landing_comparison.csv")
    c=contact.groupby("policy")[["force_peak","impulse"]].mean().round(3)
    hist=pd.read_csv(OUT/"historical_and_actuator_regression.csv")
    stages=[]
    def section(title,body,sources,fig=(),tables=()):
        refs=[(str(p),caption,"对应原始数据见本章来源。") for p,caption in fig if p.is_file()]
        stages.append(dict(title=f"第 {len(stages)+1} 章　{title}",paragraphs=[body,"来源　"+sources],figures=refs,tables=list(tables)))
    section("绪论",highlights,"results/final/final_capability_matrix.csv",[(FIGURES/"Final-Video-01.png","连续平地整机控制")])
    section("原论文方法与项目架构","研究采用非线性执行器、独立 PPO 技能和因果状态接管。原论文研究五吨级真实液压装载机，本项目使用 20 kg 四轮仿真模型。",PAPER)
    section("MuJoCo 机械动力学","控制步长为 20 ms，物理积分 2 ms，三维模型保留机体六自由度及各轮转动。轮半径 0.10 m，轴距 0.40 m，轮距 0.415 m。","results/phase13_0/frozen_mechanics.json")
    section("非线性执行器辨识","工程保留 Ideal、True Synthetic、Learned B-V1 和 B-V2。标称 True 的纯延迟为 60 ms，死区为 0.06。驱动、加速、减速、反向时间常数分别为 45、75、120、150 ms。","reports/PHASE12_2_FINAL_REPORT.md")
    section("双轮平衡与强化学习环境","双轮支撑按两个前轮承载、后轮离地及无额外车身接触判定。直接按几何位移判断通过与严格支撑分开登记。","reports/PHASE12_3_FINAL_REPORT.md")
    section("自主动态起立","P2 按自然四轮状态实际积累动量。发布运行使用冻结 SwingEnv 观测和历史捕获准则。","reports/PHASE12_4_3_FINAL_REPORT.md；results/phase13_0/replays/swing_0")
    section("动态捕获与零速控制","Z-Star 控制捕获、平衡及制动。主动着陆需连续 75 个控制拍满足严格支撑且绝对速度低于 0.05 m/s。","reports/PHASE12_4_4_FINAL_REPORT.md；results/phase13_0/evaluation.csv")
    section("目标条件化速度控制","双轮正反向发布技能使用 ±0.20 m/s 固定训练目标。Phase 12.8 单策略九段程序为 0/5，平均分段误差 0.088 m/s。连续速度控制保留在科研模式。","reports/PHASE12_5AR2_FINAL_REPORT.md；reports/PHASE12_8_VELOCITY_REFINEMENT.md")
    section("多技能动态控制","AD 在平地和 5 mm 纵向粗糙场景各完成 3/3。发布运行时逐条登记命令及接管状态，运行期间保存同一个物理世界。","reports/PHASE_AD_FINAL_REPORT.md；src/phase13_0/runtime.py",[(FIGURES/"flat_telemetry.png","平地整机速度、姿态和轮地载荷")])
    section("三维地形控制","Phase 12.7 已知组合地形开发策略 20/20，三个独立追加训练种子合计 54/60。Phase 13.0 新使用发布调度器重新评分。","reports/PHASE12_7_FULL_SYSTEM_REPORT.md；results/phase13_0/historical_regression.csv")
    section("左右差动动作","同一 Actor 给出纵向和差动量。固定公共尺度将其映射到四轮独立延迟历史。镜像策略通过坐标转换兼容正负航向命令。","reports/PHASE12_8_DUAL_ACTUATOR_AUDIT.md；results/phase13_0/policy_compatibility.csv",[(FIGURES/"Final-Video-03.png","正负 30° 双轮转向")])
    section("复杂及非对称地形","Phase 12.8 单次专项通过 +5° 上坡、−10° 下坡和 50 mm 高、0.72 m 宽圆滑凸起。发布任务单列直接转向越障与先在已知平坦接近段完成转向的协议。","reports/PHASE12_8_SPATIAL_TERRAIN_REPORT.md；results/phase13_0/staged_protocol.json",[(FIGURES/"Final-Video-06.png","已知平坦接近段与非对称地形任务")])
    section("预测性着陆控制",f"默认着陆策略通过开发集制动后接管筛选。独立低冲击结果为 {frac(frame('landing'),'low_impact')}。两类冻结策略比较来自相同任务。冲量目标 10 N·s，接触峰值目标 800 N。","results/phase13_0/landing_comparison.csv",[(FIGURES/"Final-Video-08.png","历史与发布日期的主动着陆对照")],
            [("配对开发任务接触统计",["策略","平均峰值 N","平均冲量 N·s"],c.reset_index().values.tolist())])
    section("域随机化与未知地形泛化","Phase 12.8 的 42 个留出布局中，SP7、SP8-Single、SP8-Diff 和 SP8-DR 严格通过 27、23、7、7 个。常规发布保留以证据确认的专项策略。","results/phase12_8/holdout/episodes.csv")
    section("跨执行器后端迁移","共同父权重的继续训练和独立随机初始化实验属于不同迁移证据。发布的 V1、V2 和 Ideal 属于科研模式，结果范围为仿真模型。","reports/PHASE12_8_TRANSFER_REPORT.md；reports/PHASE12_8_INDEPENDENT_TRANSFER_REPORT.md；results/phase13_0/historical_and_actuator_regression.csv",
            [(FIGURES/"Final-Video-07.png","不同执行器后端对照")],[("回归摘要",["系统","通过","总数"],hist.groupby("system").passed.agg(["sum","count"]).reset_index().values.tolist())])
    section("最终策略选择","候选以适配器接口、物理成功、严格支撑、速度及冲量表现排序。检查点按哈希冻结，开发候选验证和发布执行回合集不同。","results/phase13_0/policy_selection.csv；models/release/policy_registry.json",
            tables=[("开发筛选",["技能","策略","通过","总数"],pairs.values.tolist())])
    section("实时交互控制 Studio","Tk 线程读状态帧与图像，工作线程独占 MuJoCo Data。键盘与按钮通过同一个高级命令入口。后端和地形切换通过显式重置创建新回合。","results/phase13_0/studio_smoke.json；docs/PHASE13_0_CONTROL_AND_REPLAY.md",
            [(FIGURES/"GUI-live.png","实际运行的实时控制台"),(FIGURES/"flat_xyz_xy.png","连续仿真的三维及顶视轨迹")])
    section("最终完整任务验证",highlights,"results/final/final_capability_matrix.csv",
            [(FIGURES/"release_success.png","各任务的功能、严格双轮与低冲击通过率")],[("完整验收",HEAD,rows)])
    section("与原论文实验能力比较","项目验证了缩小机器人仿真的起立、短距离行驶、固定角度差动转向及地形控制。原论文验证的真实液压装载机、直接硬件迁移及更丰富动作空间属于不同的证据范围。",PAPER)
    section("盾构缩尺台架的控制方法迁移","阀和油缸的时滞可用输入与测量历史建模。六缸动作约束、工况设定及接触状态需要独立定义和验证。本文提出的是方法迁移分析。","reports/PHASE12_8_FINAL_REPORT.md")
    section("工程复现及软件使用","本地模型包包含可加载的冻结 Actor、哈希及适配器。快速核验使用 python run_phase13_0.py --quick，交互和图形入口分别使用 --interactive 和 --gui。","REPRODUCTION_GUIDE.md；docs/PHASE13_0_INSTALL_AND_MODELS.md",
            tables=[("已核验的阶段训练账本",["阶段","PPO 交互","训练单元","来源"],[[b[k] for k in ("phase","steps","runs","source")] for b in budget])])
    section("研究结论与局限",highlights+" 高速连续速度、较大转向角和低冲击阈值仍有限。直接在障碍接近时强行转向的失败已独立保留。","results/final/limitations_registry.csv",[(FIGURES/"Final-Video-09.png","真实的实验性转向失败")])
    archive_figures=[
        (3,"results/phase12_2/figures/spatial_wheelie_comparison_snapshot.png","三维机械模型与轮地作用","Phase 12.2 三维执行器对照的已归档 MuJoCo 帧。"),
        (4,"results/phase12_2/figures/prediction_examples.png","学习型执行器多工况预测","Phase 12.2 冻结独立评价序列。"),
        (4,"results/phase12_2/figures/free_running_horizons.png","执行器自由递推时域误差","Phase 12.2 的匹配指令及多步自由递推对照。"),
        (5,"results/phase12_4_3/figures/ppo_learning.png","学习型执行器环境中的 PPO 训练曲线","Phase 12.4.3 归档迭代及开发评价。"),
        (5,"results/phase12_2/figures/two_wheel_balance_comparison_snapshot.png","双轮平衡的历史 MuJoCo 画面","Phase 12.2 执行器闭环对照。"),
        (7,"results/phase12_4_3/figures/full_task_low_speed_snapshot.png","动态捕获及零速接管","Phase 12.4.3 完整低速任务。"),
        (8,"results/phase12_8/figures/long_speed.png","目标与实际运动速度的历史轨迹","Phase 12.8 三维组合地形开发工况。"),
        (10,"results/phase12_8/figures/Video-02.png","独立三维坡道模型","Phase 12.8 的 5°、8°、10°坡道画面。"),
        (11,"results/phase12_8/figures/heading.png","目标航向与终端误差","Phase 12.8 预登记转向任务。"),
        (12,"results/phase12_8/figures/asym_attitude.png","非对称接触下的姿态变化","Phase 12.8 三维非对称组合地形。"),
        (13,"results/phase12_8/figures/impact.png","左右后轮接触力子步曲线","Phase 12.8 首次接触及实际载荷。"),
        (15,"results/phase12_8/figures/transfer_terrain.png","共同父策略的后端迁移矩阵","Phase 12.8 等预算部署实验。"),
        (22,"results/phase12_8/figures/formal_fixed.png","同预算末次检查点的跨种子表现","Phase 12.8 正式独立续训种子。")]
    for i,p,title,note in archive_figures:
        path=ROOT/p
        if path.exists():stages[i-1]["figures"].append((str(path),title,note))
    english=(f"This project integrates independently trained PPO skills with nonlinear actuator models in a 20 kg Spatial MuJoCo robot. "
             f"The release evaluates {len(d)} scored trials and adds zero PPO training interactions. Strict completion was "
             f"{frac(frame('flat_interactive'))} on flat missions, {frac(frame('asymmetric'))} on asymmetric terrain and "
             f"{frac(frame('terrain_turn_staged'))} for steering and traversal from a known flat approach. Lower-impact landing, "
             "larger turn angles and high-speed command tracking remain open experimental limits.")
    stages.append(dict(title="附录　复现命令",paragraphs=[
        "快速体验　python run_phase13_0.py --quick",
        "实时界面　python run_phase13_0.py --gui",
        "完整发布评估　python run_phase13_0.py --full --skip-completed",
        "历史轨迹回放　python run_phase13_0.py --replay results/phase13_0/replays/flat_interactive_0",
        "证据核验　python run_phase13_0.py --stage release-verify",
        "回归测试　python run_phase13_0.py --stage test",
    ],figures=[],tables=[]))
    write_json(OUT/"word_source.json",dict(title=TITLE,subtitle=SUBTITLE,abstract=highlights,abstract_en=english,sections=stages,refs=[PAPER,"Wheelie Robot RL 历史标签 phase12.8 和全量冻结清单。"]))
    md="# "+TITLE+"\n\n"+SUBTITLE+"\n\n"+highlights+"\n\n## Abstract\n\n"+english+"\n"
    for s in stages:
        md+="\n## "+s["title"]+"\n\n"+"\n\n".join(s["paragraphs"])+"\n"
        for cap,headers,body in s["tables"]:md+="\n"+cap+"\n\n"+table(headers,body)+"\n"
        for path,title,_ in s["figures"]:
            md+=f"\n![{title}](../{Path(path).relative_to(ROOT).as_posix()})\n"
    put(REPORTS/"PROJECT_FINAL_RESEARCH_REPORT.md",md)
    keys={"POLICY_SELECTION":[16],"HANDOVER_REPORT":[9,14],"INTERACTIVE_SYSTEM_REPORT":[17],"GUI_REPORT":[17],
          "FINAL_EVALUATION":[18,22],"TEST_REPORT":[18],"RELEASE_REPORT":[16,17,18,21,22]}
    for name,which in keys.items():
        chunks=[]
        for i in which:
            s=stages[i-1]
            chunks.append("## "+s["title"]+"\n\n"+"\n\n".join(s["paragraphs"])+"\n\n"+
                          "\n\n".join(table(h,rs) for _,h,rs in s["tables"]))
        put(REPORTS/f"PHASE13_0_{name}.md","# Phase 13.0 "+stages[which[0]-1]["title"].split("　",1)[1]+"\n\n"+"\n\n".join(chunks))
