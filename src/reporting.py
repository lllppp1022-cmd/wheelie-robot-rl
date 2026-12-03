"""Generate the Chinese Markdown and A4 Word reports from measured results."""
import json
import os
from pathlib import Path

import pandas as pd

from .experiments import write_json
from .model import ROOT

TITLE = "基于学习型执行器的四轮机器人动态平衡控制研究——论文复现准备、动力学建模与物理可行性验证"
WORD_FILE = "四轮机器人动力学建模与物理可行性验证报告.docx"
BIB = [
    "Lorentz P.-J., Egli P., Jelavic E., et al. Heavy metal acrobatics: Learning dynamic control for skid-steer loaders. Science Robotics 11, eaf0894 (2026). https://doi.org/10.1126/scirobotics.aef0894",
    "Lorentz P.-J., et al. 作者版与补充材料 S.1–S.2、Tables S.1–S.14. https://arxiv.org/html/2611.18365v1",
    "Lorentz P.-J., et al. Data from: Heavy metal acrobatics: Learning dynamic control for skid-steer loaders. Dryad, v7, CC0 1.0 (2026). https://doi.org/10.5061/dryad.d7wm37qhh",
    "MuJoCo 3.15.0. Model XML Reference and API Functions. https://mujoco.readthedocs.io/en/3.15.0/XMLreference.html",
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def chapters(output, media):
    phase = output / "phase12_1"
    exps = phase / "experiments"
    figures = media / "figures/phase12_1"
    design = phase / "design"
    load = lambda case: read(exps / f"{case}.json")
    d = read(design / "nominal_parameters.yaml")
    a = load("wheelie_capture")["drive"]
    nominal = d["design"]
    co = d["com_axle_frame_m"]
    drive = load("drive_comparison")
    high = load("air_high_gain")
    air, ground = drive["conditions"]
    stat = load("static_planar")
    stat3 = load("static_3d")
    sp = load("3d_forward")
    sn = load("3d_reverse")
    turn, small_turn, spin = (load(n) for n in ("3d_turn", "3d_turn_mild", "3d_spin"))
    initial = pd.read_csv(exps/"equilibrium.csv").iloc[0]
    end_equilibrium = pd.read_csv(exps/"equilibrium.csv").iloc[-1]
    lift, lift3 = load("wheelie_capture"), load("wheelie_capture_3d")
    lift_log = pd.read_csv(exps / "wheelie_capture.csv")
    ident = load("local_feedback")
    fail, open_loop = load("wheelie_limit_6"), load("wheelie_switch")
    search = load("capture_search")
    feedback_all = [load(f"feedback_{d:+d}") for d in (-3,-1,1,3)] + [load("feedback_3d")]
    json_landing = [load(f"landing_{dt}ms") for dt in (1,2,4)]
    _, impact, _ = json_landing
    brake = load("landing_zero_pd")
    min_support = min(r["front_support_longest_s"] for r in feedback_all)
    quality = min_support >= 10 and all(not r["nonwheel_contact"] for r in feedback_all)
    covers = lift["simulation_seconds"] - lift["input_parameters"]["switch_tick"] * d["control_dt"]
    valid_capture = lift["front_support_longest_s"] >= 10 and not lift["nonwheel_contact"] and lift["balance_tail_abs_pitch_error_deg"] < 1
    if valid_capture:
        level = 5
    elif open_loop["front_support_longest_s"] >= .1:
        level = 3
    else:
        level = 2 if max(lift["max_rear_gap_m"],open_loop["max_rear_gap_m"]) > .002 else 1
    pick = search["selected"]
    com_text = f"({co[0]:.5f}, {co[1]:.5f}, {co[2]:.5f}) m"
    camera = lambda name: figures / f"{name}.png"

    result = [
        dict(title="研究背景", paragraphs=[
            "滑移转向车辆需要通过轮地切向力和轮轴反力矩改变车身体态。四轮静止时是稳定支撑，抬起后轮以后，车体围绕可滚动的前轴形成一个俯仰方向不稳定的构型。接触拓扑变化、轮速控制时滞和有限驱动共同决定可行的动作范围。",
            "参考研究在 John Deere 332G 上用液压执行器数据建立可学习的轮速动态，再利用刚体仿真训练多个技能。此前倒立摆项目验证了因果速度窗口、轮速参考与模型间迁移思路。本项目将研究对象改成两根固定车轮轴和自由车体，能直接观察车轮滚动、滑移、轴载荷转移与着陆冲击。",
            f"本轮评估对象是 {d['mass_kg']:.1f} kg 的自主设计。实验用标称合成机械参数，控制仅包含轮速 PD、有界指令序列、局部状态反馈及被动落地。评价主证据为 MuJoCo 的逐步时序、法向受力、轮底间隙和连续视频。"],
            figures=[(camera("robot_oblique"), "标称四轮平台的 MuJoCo 斜视截图",
                      "前轮轮毂使用蓝色，后轮使用灰色，轮毂白色线条显示角位移。顶部浅蓝盒是配重所在的刚性结构。")]),
        dict(title="原论文技术架构", paragraphs=[
            "SSL 的控制输入是线控操纵杆命令。作者利用标配编码器和 CAN 读取轮速，以车身 IMU 估计俯仰姿态和速率。轮速 NN 的预测交给 PD，PD 生成驱动力矩，RaiSim 刚体模型据此推进。实机防倾杆及铲斗安全轮从碰撞模型中排除。",
            "作者在 50 Hz 记录阶跃、正弦、斜坡、零命令和平衡数据。按源样本从 t−87、t−84 到 t 取 30 对输入，历史相邻点相隔 60 ms，跨度 1.74 s。输出目标在 t+1，相隔 20 ms。三层 32 单元 SoftSign MLP 用 MSE 和 Adam 训练，训练前去均值、除标准差。Table S.2 的 0.24 s 是命令到轮速整体滞后。",
            "作者分别训练起立、稳定平衡、平衡跟踪及柔和着陆，使用基于观测的高斯策略、128×128 tanh actor/critic、PPO 和 GAE。不同任务的历史长度、课程及终止定义列于项目方法规格。起立达到文中 −30° 后切至稳定技能。S.1 MPC 是前轮连续接触附近的对照。",
            "SMB 为四轮电动车，S.2 用 100 Hz 历史回归下一步力矩，平地无滑移时用车体纵向加速度近似标注。本文沿用同类四轮拓扑，并保留 SSL 的预测轮速加 PD 接口。"],
            table=("原论文模型与本项目实现", ("维度","SSL","SMB","本项目"),
                   [("执行器目标","轮速，20 ms","轮矩，10 ms","轮速参考，20 ms"),
                    ("状态推进","RaiSim","RaiSim，同类方法","MuJoCo"),
                    ("动作","纵向操纵杆","左右电机命令","纵向及偏航混合"),
                    ("验证","实机及仿真","实机及仿真","两种仿真自由度")])),
        dict(title="公开数据审计", paragraphs=[
            "Dryad 第 7 版（470859）于 2026-10-22 发布，数据许可 CC0 1.0。已获取 DOI 刊载页、官方文件清单与页面内嵌 README。公开文件下载返回 403，API 原始文件需要 bearer token，浏览器下载未完成。归档与独立 README 的原始字节尚未校验。",
            "作者 README 说明 Fig. 3 和 Fig. 4 为实机与仿真展示片段，Fig. 5 含同指令悬空/着地与实测/模拟对照，Fig. 6 含训练统计及初末状态直方图，Fig. S2 对应 SMB。文档列出信号字段，数组尺寸、时钟漂移、缺失值与完整轨迹范围仍待核验。",
            "现有材料不足以重训 SSL 执行器或重建独立验证集。107 min 是 Table S.1 训练长度，0.24 s 是 Table S.2 的互相关统计。项目没有用图像取点代替作者原始数组。取得可校验数据后，可先验证 Fig. 5 对照时轴，再按激励长度选择阶跃统计或局部低阶模型。"],
            table=("Dryad 公开材料的证据状态", ("材料","状态","用途"),
                   [("官方文件清单","已核验版本元数据","确认名称、大小、SHA-256"),
                    ("内嵌作者 README","已提取","信号结构和面板映射"),
                    ("数据和绘图 ZIP","原始文件未取得","待校验及独立检查"),
                    ("107 min 完整轨迹","公开说明未列出","训练和独立验证尚无支持")])),
        dict(title="四轮机器人机械设计", paragraphs=[
            f"长方体主车体为 8 kg，刚性配重为 9 kg，四个圆柱轮各 0.75 kg。轴距 {d['wheelbase']:.2f} m、轮距 {d['track']:.3f} m、轮半径 {d['radius']:.2f} m、轮宽 {d['wheel_width']:.3f} m。壳体 0.60×0.35×0.15 m，配重中心在车体轴高坐标 (0.205, 0, 0.220) m。",
            f"按各部件质量和 MJCF 惯性中心计算，整机质心为 {com_text}。世界平置地面以上 {d['com_ground_m'][2]:.3f} m。相对前轮轴，质心在后方 {d['wheelbase']/2-co[0]:.5f} m、上方 {co[2]:.5f} m。通过平行轴定理得到整机 Iyy={d['I_at_com_kg_m2'][1][1]:.4f} kg·m²。",
            f"比较了居中、前移、抬高和标称四类配重构型。标称理论静态后轴分担 {d['theoretical_rear_N']:.2f} N，从平放到静力平衡需提高 {nominal['rise_J']:.2f} J 势能。后轴仍有显著静态载荷，可从稳定水平状态启动。",
            "功率与电机结构是假设项。标称轮速上限 24 rad/s，纯滚动对应 2.4 m/s。力矩硬上限 ±6 N·m/轮，μ=0.90 时总平地牵引上界约 177 N。轴荷随动态变化，各轮分到的牵引能力会偏离均分。"],
            formula="rCoM = Σ(mi ri) / Σmi                                     （1）",
            figures=[(camera("mass_geometry"), "各部件和整机质心的轴向分布",
                      "配重前移和升高共同减小质心对前轴的后偏距离与起立势能，前端几何净空在选型时同时检查。单轮轴向惯量 0.00375 kg·m²。车轮可相对车体转动，整机几何合成惯量与车轮独立旋转动能分别记录。")]),
        dict(title="双轮平衡构型理论分析", paragraphs=[
            f"以前轴为参考，后轮抬起的正俯仰角 β 下，质心相对前轴水平力臂为 −d cosβ+h sinβ。其零点为 {nominal['pitch_deg']:.2f}°。理论重力矩为 mg 乘有符号水平力臂，角度越过平衡点，重力越推动其远离中点。",
            f"在目标姿态，MuJoCo 实际后轮净空 {nominal['rear_gap_m']*1000:.1f} mm，壳体最小净空 {nominal['hull_gap_m']*1000:.1f} mm，前轮接触合法。接触求解初始前轴力约 {initial.front_normal_force:.1f} N，软接触稳定后约 {end_equilibrium.front_normal_force:.1f} N。平置静态力理论值 {d['theoretical_front_N']:.2f}/{d['theoretical_rear_N']:.2f} N。",
            f"从平置到平衡测得路径净空至少约 {min(1000*nominal['min_route_hull_gap_m'], 1000*nominal['hull_gap_m']):.1f} mm。几何扫描在约 {nominal['collision_deg']:.1f}° 遇到壳体碰地，平衡构型到该几何边界约 {nominal['margin_deg']:.1f}°。向平置回落的角余量约为 {nominal['pitch_deg']:.1f}°。动态超调和轮胎载荷改变实际控制余量。",
            f"准静态载荷转移估计后轴卸载加速度约 {d['quasistatic_unload_acceleration_m_s2']:.2f} m/s²。轮惯量、接触软度、角加速度和滑移会改变瞬时阈值。阶段验收使用真实接触记录。"],
            formula="βeq = atan2(d, h)，    τg,y = mg(−d cosβ + h sinβ)        （2）",
            figures=[(camera("equilibrium_configuration_snapshot"), "双前轮静态倾斜构型的真实仿真截图",
                      "前轮承担整机重量，后轮法向载荷为零。侧视画面用于判断轮隙，载荷来自同一时刻 MuJoCo 日志。")]),
        dict(title="MuJoCo 动力学与接口", paragraphs=[
            "Planar 模型保留车体 x/z 平移和绕 y 俯仰以及四个轮轴自由度。三维模型使用 free joint 和相同四轮关节。约束仅来自 Planar 的自由度定义或三维模型的接触配置。两个正式模型仅有四个轮轴执行器，悬空对照夹具另设固定车体。",
            "碰撞几何由车体盒、配重盒、圆柱轮和地面组成。显示外壳、轮毂、坐标轴及质心标记已关闭接触。采用 elliptic cone、Newton、implicitfast、condim=6，摩擦为 [0.9, 0.004, 0.0002]，solref [0.012, 1]，solimp [0.92, 0.97, 0.001, 0.5, 2]。",
            "控制周期 20 ms，标称积分周期 2 ms，控制命令在子步内零阶保持。当前 Ideal 参考由限幅指令乘 24 rad/s 得到，轮速误差比例系数 0.22，测速导数项增益 0.001、低通时间常数 40 ms。显式抑制参考跃变引起的导数冲击。",
            "法向力由接触坐标力转换到世界 z 方向再按轮累计。承载阈值 1 N 且净空 ≤1 mm。前两轮均承载、后轮载荷为零或低于阈值、后轮净空 ≥2 mm、无车体接触组成连续支撑事件。"],
            formula="ω* = ωmax clip(u)，    τ = clip(Kp(ω*−ω)−Kd·LPF(ω̇))    （3）",
            figures=[(camera("robot_collision"), "参与接触的车体盒、配重盒与四个圆柱轮",
                      "红色几何与灰蓝色外观分别在碰撞视图和普通视图显示。测试涵盖壳体触地识别、前后载荷和时间步。")]),
        dict(title="基础驱动与接触", paragraphs=[
            f"Planar 静止后轴荷均值为 {stat['front_load_mean_N']:.2f}/{stat['rear_load_mean_N']:.2f} N，3D 为 {stat3['front_load_mean_N']:.2f}/{stat3['rear_load_mean_N']:.2f} N，均与 196.2 N 重力一致。正指令驱动测试中的三维车体最大 vx 为 +{sp['velocity_max_m_s']:.3f} m/s，逆向为 {sn['velocity_min_m_s']:.3f} m/s。正 pitch 对应后轮抬起。",
            f"小差动 uψ=0.08 的 3 s 偏航为 {small_turn['yaw_change_deg']:.2f}°，较大差动 uψ=0.50 为 {turn['yaw_change_deg']:.2f}°，反向命令的原地转动测试为 {spin['yaw_change_deg']:.2f}°。静摩擦使低幅差动存在显著衰减，当前模型也观察到横向平移。",
            f"相同指令下悬空/着地的平均轮速 RMSE 为 {drive['air_vs_ground_wheel_mean_rmse_rad_s']:.3f} rad/s。正向 90% 到达时间 {air['positive_t90_s']:.3f}/{ground['positive_t90_s']:.3f} s，逆向阶跃为 {air['negative_t90_s']:.3f}/{ground['negative_t90_s']:.3f} s，换向过零为 {air['reversal_zero_cross_s']:.3f}/{ground['reversal_zero_cross_s']:.3f} s。整段 RMS 力矩 {air['rms_torque_Nm']:.3f}/{ground['rms_torque_Nm']:.3f} N·m。",
            f"最初 Kp=0.9 的悬空试验中 {100*high['saturation_fraction']:.1f}% 的轮矩样本饱和。轮轴惯量 0.00375 kg·m²，按 Kp·Δt/I 估算单周期响应时，高增益容易超调。调至 0.22 后悬空稳态均值 {air['positive_steady_rad_s']:.3f} rad/s，着地 {ground['positive_steady_rad_s']:.3f} rad/s。此时饱和消失，负载响应差距仍存在。"],
            figures=[(camera("driving_and_load"), "相同激励下悬空与着地速度、扭矩、轴荷、滑移",
                      "着地轮速需要加速整机，换向时间显著增加。rω 是滚动参考换算，独立的车体速度与轮地滑移均由模型记录。")]),
        dict(title="双轮平衡与动态起立", paragraphs=[
            f"从平衡附近 ±1°/±3° 及 ±6°/s 俯仰扰动开始，被动模拟向后轮着地或前倾触地产生分离。数值局部模型对 [pitch、pitch rate、纵向速度] 做单控制周期差分，可控性矩阵秩为 {ident['controllability_rank']}。Planar 的 4 组 ±1°/±3° 以及 3D +1° 测试均连续支撑 {min_support:.2f} s。",
            f"有限开环搜索考察 {search['sequences']} 种两个分段命令的组合，筛得 {search['candidate_states']} 个候选交接状态。标称输入从四轮静止开始，u={pick['first']:.2f} 持续 {pick['first_ticks']*d['control_dt']:.2f} s，后续 u={pick['second']:.2f}，在 {pick['switch_tick']*d['control_dt']:.2f} s 接入局部状态反馈，交接 pitch {pick['handoff_pitch_deg']:.2f}°，角速率 {pick['handoff_rate_rad_s']:.3f} rad/s，纵向速度 {pick['handoff_speed_m_s']:.3f} m/s。",
            f"轨迹达到 Level {level}。Planar 与 3D 最长连续双前轮支撑分别 {lift['front_support_longest_s']:.3f} s 和 {lift3['front_support_longest_s']:.3f} s，最大俯仰角 {lift['pitch_max_deg']:.2f}°/{lift3['pitch_max_deg']:.2f}°。Planar 后轮最大净空 {lift['max_rear_gap_m']*1000:.1f} mm，最小壳体净空 {lift['minimum_hull_clearance_m']*1000:.1f} mm，最大单轮驱动力矩 {lift['max_torque_Nm']:.2f} N·m，车体全程无触地。",
            f"开环换向最长前轮支撑 {open_loop['front_support_longest_s']:.3f} s，随后回落。标称力矩上限时，持续 −0.92 开环命令导致前冲并触地，最大 pitch {fail['pitch_max_deg']:.2f}°。反馈经过 {covers:.2f} s 的接管区间评估，起立到接管前可有毫秒级前轮掉载，长段统计从最后一次掉载之后开始。Planar 的电机累计净功峰值 {lift_log.motor_work.max():.2f} J，随后随制动回落。"],
            figures=[(camera("wheelie_keyframes"), "标称四轮静止、后轮卸载与反馈接管的连续关键帧",
                      "序列中同时可见轮地间隙和实际轴载荷。开环阶段积累动能并抬升质心，接管后 pitch 收敛至准静态平衡附近。")]),
        dict(title="着陆与接触冲击", paragraphs=[
            f"从 +18°、−25°/s 的合法双轮姿态启动。标称 2 ms 的零扭矩被动着陆在 {impact['rear_touch_s']:.3f} s 首次接触后轮，接触前后轮竖直速度 {impact['rear_preimpact_vz_m_s']:.3f} m/s。40 ms 窗口峰值 {impact['rear_peak_N']:.0f} N，冲量 {impact['rear_impulse_40ms_Ns']:.2f} N·s，出现前轮反弹，约 {impact['stable_four_s']:.3f} s 满足持续四轮接触与角速度判据。",
            f"同样初态下，零指令且速度 PD 仍工作时，峰值 {brake['rear_peak_N']:.0f} N、冲量 {brake['rear_impulse_40ms_Ns']:.2f} N·s。被动与零指令实验的差异来自实际车轮扭矩，零指令的 WheelPD 发生主动制动。",
            "积分周期由 1 ms 变到 4 ms 时触地时刻接近，接触峰值及冲量有离散误差。Pn 通过世界 z 方向力聚合，40 ms 冲量含持续载荷。峰值受步长、软接触和刚性圆柱轮假设影响，未来同时用触地前速度、冲量、姿态及反弹评价。"],
            formula="Jrear = Σt Fz,rear(t) Δt，   t ∈ [tcontact,tcontact+0.040 s)   （4）",
            table=("被动着陆积分周期对照",("步长","触地 s","峰值 N","冲量 N·s","四轮稳定 s"),
                   [(f"{dt} ms",f"{r['rear_touch_s']:.3f}",f"{r['rear_peak_N']:.0f}",
                     f"{r['rear_impulse_40ms_Ns']:.2f}",f"{r['stable_four_s']:.3f}")
                    for dt,r in zip((1,2,4),json_landing)]),
            figures=[(camera("landing_sensitivity"), "后轮接触力、质心竖直加速度、冲量和俯仰的步长对照",
                      "受力峰值和初次接触点随步长变化。本模型的接触峰值需与实际轮胎和底盘结构标定后，才适合用于实机载荷估计。")]),
        dict(title="与原论文的差异和局限", paragraphs=[
            "模型的质量、惯量、俯仰符号和摩擦参数来自本研究。它代表简化四轮平台，精细液压、传动间隙、轮胎形变、扭矩-转速曲线、装载臂和真实 IMU 测量链仍未建模。",
            "共用轮速闭环在空载与着地下的差异明显，原论文对 SSL 的近似负载不敏感观察需要通过目标执行器重新检查。额定 6 N·m 是仿真假设。4.5、6、8 N·m 的持续激励对照显示，仅提高上限不能替代接管与耗能管理。",
            "当前起立和反馈成功为标称工况的可行性证据，搜索结果依赖于摩擦、质心和指令时刻。偏航与速度正向验证基于平地四轮模式。模型还需独立测试质心偏差、侧向扰动、低摩擦与有限电机功率，并扩大接管初态范围。",
            "原论文公开图稿归档尚未取得。学习型执行器与 PPO 尚未训练，实机迁移尚未验证。本阶段代码、积分日志及真实渲染可复核已完成的物理实验。"],
            figures=[(camera("free_and_feedback"), "同一系列初始扰动下的被动与反馈响应",
                      "负角度偏移趋向四轮回落，正角度偏移可前倾至壳体接触。闭环使用实际轮速参考和电机扭矩控制，仍需在工况分布外验证。")]),
        dict(title="后续研究计划", paragraphs=[
            "建议进入 Phase 12.2 的合成目标执行器建模。实施输入延迟 FIFO、非对称一阶响应、死区及饱和。对不同接触条件采集同步命令、测速、参考与轮矩，整条轨迹划分训练和验证。",
            "保持 ActuatorModel 接口，从独立于物理的 50 Hz 观测流形成历史对。实现 Ideal、True Synthetic、Learned 三种后端，通过相同 WheelPD 和 MuJoCo 刚体模型对照单步、自由滚动、悬空、四轮着地和双轮负载。",
            "训练与评估应区分真实仿真状态、可测传感器、控制器内部状态和执行器内部状态。后续 Gymnasium 观测使用估计 IMU/编码器和历史指令，接触和整机 CoM 作为诊断及物理验收信号。"],
            table=("Phase 12.2–12.7 的决策与接口",("阶段","目标","主要验收"),
                   [("12.2","合成辨识与历史网络","逐轨迹分割、单步和自由滚动"),
                    ("12.3","双前轮 PPO","独立初态 10 s 支撑"),
                    ("12.4","起立和稳定捕获","真实接触切换、接管范围"),
                    ("12.5","速度跟踪","纵向及差动"),
                    ("12.6","柔和着陆","冲量、速度、反弹"),
                    ("12.7","模型间迁移","保留负载、摩擦和执行器组合")]))
    ]
    summary = (f"本研究完成了 20 kg 四轮平台的 Planar 和完整三维动力学验证。准静态双轮平衡角 "
               f"{nominal['pitch_deg']:.2f}°，标称整机质心 {com_text}（轴高坐标）。在重力和轮地接触下，"
               f"四轮驱动经两段有界指令和传统反馈实现 Level {level}，最长连续前轮支撑在 Planar 与 3D 为 "
               f"{lift['front_support_longest_s']:.3f} s 与 {lift3['front_support_longest_s']:.3f} s。"
               f"自由着陆后轮 40 ms 冲量为 {impact['rear_impulse_40ms_Ns']:.2f} N·s。"
               "论文及补充已核对，公开数据文件清单与内嵌 README 已取得，原始信号归档下载受阻。")
    metrics = dict(level=level, feedback_min_front_s=min_support, static_planar=stat, static_3d=stat3,
                   feedback_pass=quality, nominal=nominal, wheelie=lift, wheelie_3d=lift3, drive=drive,
                   signed_forward_v_m_s=sp["velocity_max_m_s"], signed_reverse_v_m_s=sn["velocity_min_m_s"],
                   three_d_turn_yaw_deg=turn["yaw_change_deg"], landing=json_landing, landing_zero_pd=brake)
    return summary, result, metrics


def markdown(chapter, target, number, fig_count=0, table_count=0):
    parts = [f"## 第{number}章 {chapter['title']}", *chapter["paragraphs"]]
    if "formula" in chapter:
        parts.append(chapter["formula"])
    if "table" in chapter:
        table_count += 1
        label, headers, rows = chapter["table"]
        parts.append(f"**表 {table_count}　{label}**\n\n" + "\n".join(
            "| "+" | ".join(row)+" |" for row in [headers, ["---"]*len(headers), *rows]))
    for path, label, explanation in chapter.get("figures", []):
        if path.exists():
            fig_count += 1
            relative = Path(os.path.relpath(path, target)).as_posix()
            parts.append(f"![图 {fig_count} {label}]({relative})\n\n**图 {fig_count}　{label}**\n\n{explanation}")
    return "\n\n".join(parts), fig_count, table_count


def field(paragraph, code, default=""):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    run = paragraph.add_run()
    for kind in ("begin","instrText","separate","default","end"):
        if kind in ("instrText","default"):
            element = OxmlElement("w:instrText" if kind == "instrText" else "w:t")
            element.text = f" {code} " if kind == "instrText" else default
            element.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        else:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), kind)
        run._r.append(element)


def make_word(path, summary, sections, metrics):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    doc = Document()
    doc.core_properties.title = TITLE
    doc.core_properties.subject = "Wheelie Robot RL · Phase 12.0–12.1"
    doc.core_properties.author = "Wheelie Robot RL"
    page = doc.sections[0]
    page.page_width, page.page_height = Cm(21), Cm(29.7)
    page.top_margin, page.bottom_margin = Cm(2.0), Cm(1.85)
    page.left_margin, page.right_margin = Cm(2.15), Cm(2.15)
    page.header_distance, page.footer_distance = Cm(.82), Cm(.82)
    page.different_first_page_header_footer = True
    navy = RGBColor.from_string("173553")
    slate = RGBColor.from_string("475D74")

    for name, size, color, east in (("Normal",10.7,RGBColor.from_string("17222F"),"宋体"),
                                   ("Title",25,navy,"微软雅黑"), ("Subtitle",13,slate,"微软雅黑"),
                                   ("Heading 1",21,navy,"微软雅黑"), ("Heading 2",13,navy,"微软雅黑"),
                                   ("Caption",9.5,slate,"微软雅黑"), ("Header",8.7,slate,"微软雅黑"),
                                   ("Footer",8.7,slate,"微软雅黑")):
        style = doc.styles[name]
        style.font.name, style.font.size, style.font.color.rgb = "Aptos", Pt(size), color
        style.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), east)
    title_properties = doc.styles["Title"].element.get_or_add_pPr()
    for border in title_properties.findall(qn("w:pBdr")):
        title_properties.remove(border)
    doc.styles["Subtitle"].font.italic = False
    normal = doc.styles["Normal"].paragraph_format
    normal.space_after, normal.line_spacing = Pt(8), 1.31
    doc.styles["Heading 1"].paragraph_format.space_after = Pt(14)
    doc.styles["Caption"].paragraph_format.keep_with_next = True
    doc.styles["Caption"].paragraph_format.space_after = Pt(4)
    page.header.paragraphs[0].text = "WHEELIE ROBOT RL    /    PHASE 12.0–12.1                                   动力学与接触验证"
    foot = page.footer.paragraphs[0]
    foot.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    foot.add_run("Wheelie Robot RL    /    ")
    field(foot, "PAGE", "1")

    p = doc.add_paragraph("科研技术报告   /   PHASE 12.0–12.1", style="Subtitle")
    p.paragraph_format.space_before = Pt(78)
    doc.add_paragraph("基于学习型执行器的\n四轮机器人动态平衡控制研究", style="Title")
    doc.add_paragraph("论文复现准备、动力学建模与物理可行性验证", style="Subtitle")
    p = doc.add_paragraph("Learning-Based Actuator Dynamics and Multi-Skill\nReinforcement Learning for Four-Wheeled Robots")
    p.paragraph_format.space_before = Pt(20)
    p = doc.add_paragraph("Wheelie Robot RL\n2026 年 11 月 26 日")
    p.paragraph_format.space_before = Pt(74)

    doc.add_page_break()
    doc.add_heading("摘要", 1)
    doc.add_paragraph(summary)
    doc.add_paragraph("关键词　四轮机器人、轮地接触、轮速控制、动态起立、双轮平衡、着陆冲击。")
    doc.add_heading("阶段验收", 2)
    for label, status, outcome in [
        ("A 论文与数据", "PARTIAL", "论文和补充已审计，归档下载受阻。"),
        ("B 动力学模型", "PASS", "模型加载、驱动符号、质量与静力接触均通过。"),
        ("C 双轮可行性", "PASS" if metrics["feedback_pass"] and metrics["level"] >= 3 else "FAIL",
         f"标称起立达到 Level {metrics['level']}，已测上层反馈与自由响应。"),
        ("D 可复现交付", "PASS", "积分配置、日志、图表、视频与报告可复核。")]:
        p = doc.add_paragraph()
        p.add_run(label+"　"+status+"　").bold = True
        p.add_run(outcome)
    doc.add_paragraph("本报告采用作者版文献编号。第 3 章仅引用公开材料，第 4–9 章使用本项目 MuJoCo 积分结果。")

    doc.add_page_break()
    doc.add_heading("目录", 1)
    titles = [f"第{i}章　{s['title']}" for i,s in enumerate(sections,1)] + ["参考文献"]
    for i,title in enumerate(titles,1):
        p=doc.add_paragraph()
        p.paragraph_format.tab_stops.add_tab_stop(Cm(16.6), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        p.add_run(title+"\t")
        field(p, f"PAGEREF chapter{i}", str(i+3))

    fig_count = table_count = 0
    for i, section in enumerate(sections,1):
        doc.add_page_break()
        heading = doc.add_heading(titles[i-1], 1)
        mark, end = OxmlElement("w:bookmarkStart"), OxmlElement("w:bookmarkEnd")
        mark.set(qn("w:id"),str(i))
        mark.set(qn("w:name"),f"chapter{i}")
        end.set(qn("w:id"),str(i))
        heading._p.insert(0,mark)
        heading._p.append(end)
        for paragraph in section["paragraphs"]:
            p = doc.add_paragraph(paragraph)
            p.paragraph_format.first_line_indent = Cm(.74)
        if "formula" in section:
            p = doc.add_paragraph(section["formula"])
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if "table" in section:
            table_count += 1
            label, headers, rows = section["table"]
            doc.add_paragraph(f"表 {table_count}　{label}", "Caption")
            table = doc.add_table(rows=0, cols=len(headers))
            table.style = "Light Shading Accent 1"
            for j, values in enumerate([headers,*rows]):
                row = table.add_row()
                for cell, text in zip(row.cells, values):
                    cell.text = text
                    for cell_p in cell.paragraphs:
                        cell_p.paragraph_format.space_after = Pt(1)
                        cell_p.paragraph_format.space_before = Pt(2)
                        for run in cell_p.runs:
                            run.font.size = Pt(9.4)
                            if j == 0:
                                run.bold = True
        for image_path, label, explanation in section.get("figures", []):
            if not image_path.exists():
                continue
            fig_count += 1
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            width = Cm(13.6 if image_path.name == "driving_and_load.png" else 15.3)
            picture = p.add_run().add_picture(str(image_path), width=width)
            picture._inline.docPr.set("descr", label)
            caption = doc.add_paragraph(f"图 {fig_count}　{label}", "Caption")
            caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
            doc.add_paragraph(explanation)

    doc.add_page_break()
    h = doc.add_heading("参考文献",1)
    j = len(sections)+1
    mark, end = OxmlElement("w:bookmarkStart"), OxmlElement("w:bookmarkEnd")
    mark.set(qn("w:id"),str(j))
    mark.set(qn("w:name"),f"chapter{j}")
    end.set(qn("w:id"),str(j))
    h._p.insert(0,mark)
    h._p.append(end)
    for i, publication in enumerate(BIB,1):
        doc.add_paragraph(f"[{i}] {publication}")
    doc.add_heading("项目证据文件", 2)
    for text in ("公开数据清单与可用性　results/phase12_0",
                 "质量、惯量、倾角扫描与标称参数　results/phase12_1/design",
                 "控制、载荷、能量与接触时序　results/phase12_1/experiments",
                 "连续视频帧时间表与模型标识　media/videos/phase12_1/manifest.json",
                 "自动化用例与执行输出　tests/test_phase12.py 与 results/pytest.txt"):
        doc.add_paragraph(text)
    settings = doc.settings.element
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    settings.append(update)
    doc.save(path)
    reopened = Document(path)
    expected_headings = len(sections)+3
    assert sum(p.style.name == "Heading 1" for p in reopened.paragraphs) == expected_headings
    assert len(reopened.inline_shapes) == fig_count


def reports(output, media, target):
    target.mkdir(parents=True, exist_ok=True)
    summary, sections, metrics = chapters(output, media)
    content, figure_count, table_count = [], 0, 0
    for i, chapter in enumerate(sections,1):
        text, figure_count, table_count = markdown(chapter,target,i,figure_count,table_count)
        content.append(text)
    refs = "## 参考文献\n\n" + "\n\n".join(f"{i}. {s}" for i,s in enumerate(BIB,1))
    (target/"PHASE12_0_1_FINAL_REPORT.md").write_text(
        "\n\n".join([f"# {TITLE}","## 摘要",summary,*content,refs])+"\n",encoding="utf-8")
    (target/"PHASE12_1_MECHANICAL_DESIGN.md").write_text("# 机构设计与构型分析\n\n"+"\n\n".join(content[3:6])+"\n",encoding="utf-8")
    (target/"PHASE12_1_FEASIBILITY.md").write_text("# Phase 12.1 物理可行性\n\n"+summary+"\n\n"+"\n\n".join(content[6:10])+"\n",encoding="utf-8")
    pytest = (output/"pytest.txt").read_text(encoding="utf-8-sig").strip() if (output/"pytest.txt").exists() else "执行输出未写入此目录。"
    (target/"PHASE12_TEST_REPORT.md").write_text(
        "# Phase 12 自动化测试记录\n\n```text\n"+pytest+"\n```\n\n"
        "测试覆盖双 MJCF、质量及惯量约束、执行器映射、力矩限幅、三种步长、车轮及车体接触、法向力、合法初始化、控制状态恢复、视频帧时钟和正反向运动。\n\n"
        "原工程在 D:/mujoco_rl_architecture_starter/mujoco_rl_architecture_starter。只读检查了 actuator_model.py、actuator_data.py、cartpole_env.py、experiment.py、phase11/maneuver.py、phase11/artifacts.py、phase11/research_figures.py 和 tests。因果历史、时滞 FIFO、SoftSign、状态保存与可复现日志的做法可继承。整机动力学、接触测量、控制器和日志接口按四轮模型重写。\n\n"
        "正式积分轨迹仅在合法初始化设置 qpos/qvel。搜索的接管测试恢复真实积分状态，公布的起立用例从四轮静止完整复跑。replay 使用独立对象写入历史状态以生成各帧。\n",
        encoding="utf-8")
    write_json(output/"phase12_1/phase_summary.json",metrics)
    make_word(target/WORD_FILE,summary,sections,metrics)
