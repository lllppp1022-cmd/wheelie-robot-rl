"""Prepare role-specific portfolio text from the verified evidence tables."""
from .delivery import data,frac,put,FIGURES
from .policy_registry import ROOT,OUT,write_json

FOLDER=ROOT/"career"
DOC="机器人强化学习控制项目_技术介绍"

def generate():
    d=data()
    flat=frac(d[d.task=="flat_interactive"])
    asym=frac(d[d.task=="asymmetric"])
    turn=frac(d[d.task=="terrain_turn_staged"])
    cn=(f"基于 MuJoCo 和纯 PPO 搭建 20 kg 四轮机器人动态控制系统，集成自主起立、双轮平衡、差动转向、"
        f"制动及主动着陆。实现冻结 Actor 适配层和 50 Hz 实时控制台，平地完整仿真严格通过 {flat}，非对称地形 {asym}。")
    en=(f"Integrated frozen PPO skills for a 20 kg four-wheel MuJoCo robot, including swing-up, two-wheel balance, differential steering, "
        f"braking, and active landing. Built a 50 Hz interactive runtime and telemetry. Strictly completed {flat} flat missions and {asym} asymmetric-terrain missions across independent initial states.")
    intro=(f"项目从非线性执行器辨识入手，建立了两种学习型后端及 True Synthetic 参考模型。为起立、双轮控制、"
           f"转向和主动着陆训练独立 PPO Actor。发布版冻结权重，由一个物理实例运行。已知平坦接近段的转向越障严格结果为 {turn}。"
           "对照保留了 45° 转向和接触冲量未达标的工况。")
    bullets=[
        "为历史 Actor 记录网络输入、归一化、动作映射、训练后端及权重哈希。",
        "用命令生命周期和接管事件分离 UI 与控制，防止技能切换时重置物理状态、轮端时滞和反馈历史。",
        "对称及差动模式共享四轮独立执行器链，冻结 WheelPD 将参考轮速转换为轮端扭矩。",
        "用同一个 MuJoCo 实例保存 qpos、qvel、控制动作、接触子步和 XYZ 轨迹。"
    ]
    qa=[
        ("为什么将起立与双轮运动拆成独立策略","接触集合、奖励和工作点不同。起立由自然四轮状态开始，接管准则基于抬升与支撑。"),
        ("为何冻结底层 WheelPD","它实现已有的速度参考到力矩接口，维持历史策略训练语义。调度器只选 Actor，并传递任务目标。"),
        ("差动动作如何限幅","计算纵向量减差动及加差动，再以两侧绝对值最大值和 1 的较大者统一缩放。单动作等价于差动量为零。"),
        ("怎样证明接管连续","在技能切换前后对同一物理状态、各轮执行器历史、PD、速度估计及观测历史求指纹。精确比对并检查 20 ms 时钟。"),
        ("为什么区分功能和严格通过","到达终点与保持双前轮承载是独立条件。瞬时卸载可以同时出现功能完成和严格失败。"),
        ("如何评价触地冲量","按首次后轴触地后 120 ms 的法向力子步积分。同初态、双方触地的回合用于配对比较。"),
        ("如何比较历史策略","开发和发布初态分离。每个候选实际加载并检查张量结构，选择后冻结检查点。"),
        ("命令能否直接推动轮子","键盘及 GUI 传递高层任务。运动动作来自当前 PPO，静止等待也由明确定义的状态处理。"),
        ("为什么先在平地转向再越障","直接接近障碍时转向会改变实际滚动工作点。已知接近段可在较稳定接触条件下完成受限角度转向。"),
        ("如何解释执行器迁移数据","V1、V2 和 True Synthetic 是仿真模型。等预算继续训练与无 True 父权重的独立试验反映不同初始化和后端条件。"),
        ("如何回放已归档试验","使用实际 MuJoCo 几何、qpos 和原始时间轴逐帧恢复，叠加测量曲线和命令记录。"),
        ("下一轮可改进什么","大角度转向、带速着陆和高速连续跟踪需独立数据与评估，发布版对此保留明确的科研标记。")]
    refs=[("完整控制视频","../media/videos/final/Final-Video-01.mp4"),("GUI 演示","../media/videos/final/Final-Video-02.mp4"),
          ("已知接近段转向越障","../media/videos/final/Final-Video-06.mp4"),("验证矩阵","../FINAL_CAPABILITY_MATRIX.md"),
          ("项目报告","../reports/PROJECT_FINAL_RESEARCH_REPORT.md"),("复现命令","../REPRODUCTION_GUIDE.md")]
    res="# 中文简历项目\n\n## 精简版\n\n"+cn+"\n\n## 详细版\n\n"+"\n".join(f"- {x}" for x in bullets)+"\n\n"+intro
    files={"RESUME_PROJECT_CN.md":res,"RESUME_PROJECT_EN.md":"# Wheelie Robot RL\n\n"+en+"\n\n"+
           "Implemented a shared state machine, explicit policy interfaces, causal actuator-history handling, and reproducible pose replays. Recorded failure cases and scope limits for large-angle steering and low-impact landing.",
           "INTERVIEW_INTRODUCTION_CN.md":"# 面试项目介绍\n\n"+intro+"\n\n## 工程处理\n\n"+"\n".join(f"- {x}" for x in bullets),
           "TECHNICAL_INTERVIEW_QA_CN.md":"# 技术面试题与参考答案\n\n"+"\n\n".join(f"## {q}\n\n{a}" for q,a in qa),
           "PROJECT_HIGHLIGHTS.md":"# 项目展示要点\n\n"+cn+"\n\n"+intro,
           "PROJECT_EVIDENCE_INDEX.md":"# 项目证据索引\n\n"+"\n".join(f"- [{k}]({p})" for k,p in refs)}
    for k,v in files.items():put(FOLDER/k,v)
    def section(title,paragraphs,images=()):
        return dict(title=title,paragraphs=paragraphs,figures=[(str(FIGURES/name),label,"对应发布仿真数据。") for name,label in images if (FIGURES/name).exists()],tables=[])
    sections=[section("项目简介",[cn,intro],[("Final-Video-01.png","完整任务画面")]),
              section("系统架构与工程贡献",bullets,[("GUI-live.png","实时控制台")]),
              section("实验成果与证据",[f"平地 {flat}，非对称 {asym}，带接近段的转向越障 {turn}。发布任务按真实轨迹、功能与严格双轮支撑评价。",
                "正式结果、视频和模型状态可在 PROJECT_EVIDENCE_INDEX.md 中逐项查看。"],[("release_success.png","实测验收统计")]),
              section("结果边界与面试重点",[f"{q}。{a}" for q,a in qa[4:8]], [("Final-Video-09.png","真实失败记录")])]
    write_json(OUT/"career_word_source.json",dict(title="机器人强化学习控制项目",subtitle="技术介绍与实验成果",abstract=intro,
                 sections=sections,refs=["Wheelie Robot RL 项目 Phase 13.0 发布证据。","项目综合报告及各阶段复现文档。"]))
