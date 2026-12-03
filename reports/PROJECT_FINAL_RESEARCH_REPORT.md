# 基于学习型执行器的四轮机器人多技能强化学习动态控制研究

自主起立、三维动态平衡、差动转向、复杂地形通过与多技能系统集成

冻结纯 PPO 策略在 190 个发布回合中接受评估。平地完整交互严格 20/20，非对称组合严格 19/20，含平坦接近段的转向越障严格 12/20。Phase 13.0 新增训练为零步。

## Abstract

This project integrates independently trained PPO skills with nonlinear actuator models in a 20 kg Spatial MuJoCo robot. The release evaluates 190 scored trials and adds zero PPO training interactions. Strict completion was 20/20 on flat missions, 19/20 on asymmetric terrain and 12/20 for steering and traversal from a known flat approach. Lower-impact landing, larger turn angles and high-speed command tracking remain open experimental limits.

## 第 1 章　绪论

冻结纯 PPO 策略在 190 个发布回合中接受评估。平地完整交互严格 20/20，非对称组合严格 19/20，含平坦接近段的转向越障严格 12/20。Phase 13.0 新增训练为零步。

来源　results/final/final_capability_matrix.csv

![连续平地整机控制](../media/figures/final/Final-Video-01.png)

## 第 2 章　原论文方法与项目架构

研究采用非线性执行器、独立 PPO 技能和因果状态接管。原论文研究五吨级真实液压装载机，本项目使用 20 kg 四轮仿真模型。

来源　Lorentz P-J et al. Heavy Metal Acrobatics: Learning Dynamic Control for Skid-Steer Loaders. Science Robotics, 2026. DOI 10.1126/scirobotics.aef0894.

## 第 3 章　MuJoCo 机械动力学

控制步长为 20 ms，物理积分 2 ms，三维模型保留机体六自由度及各轮转动。轮半径 0.10 m，轴距 0.40 m，轮距 0.415 m。

来源　results/phase13_0/frozen_mechanics.json

![三维机械模型与轮地作用](../results/phase12_2/figures/spatial_wheelie_comparison_snapshot.png)

## 第 4 章　非线性执行器辨识

工程保留 Ideal、True Synthetic、Learned B-V1 和 B-V2。标称 True 的纯延迟为 60 ms，死区为 0.06。驱动、加速、减速、反向时间常数分别为 45、75、120、150 ms。

来源　reports/PHASE12_2_FINAL_REPORT.md

![学习型执行器多工况预测](../results/phase12_2/figures/prediction_examples.png)

![执行器自由递推时域误差](../results/phase12_2/figures/free_running_horizons.png)

## 第 5 章　双轮平衡与强化学习环境

双轮支撑按两个前轮承载、后轮离地及无额外车身接触判定。直接按几何位移判断通过与严格支撑分开登记。

来源　reports/PHASE12_3_FINAL_REPORT.md

![学习型执行器环境中的 PPO 训练曲线](../results/phase12_4_3/figures/ppo_learning.png)

![双轮平衡的历史 MuJoCo 画面](../results/phase12_2/figures/two_wheel_balance_comparison_snapshot.png)

## 第 6 章　自主动态起立

P2 按自然四轮状态实际积累动量。发布运行使用冻结 SwingEnv 观测和历史捕获准则。

来源　reports/PHASE12_4_3_FINAL_REPORT.md；results/phase13_0/replays/swing_0

## 第 7 章　动态捕获与零速控制

Z-Star 控制捕获、平衡及制动。主动着陆需连续 75 个控制拍满足严格支撑且绝对速度低于 0.05 m/s。

来源　reports/PHASE12_4_4_FINAL_REPORT.md；results/phase13_0/evaluation.csv

![动态捕获及零速接管](../results/phase12_4_3/figures/full_task_low_speed_snapshot.png)

## 第 8 章　目标条件化速度控制

双轮正反向发布技能使用 ±0.20 m/s 固定训练目标。Phase 12.8 单策略九段程序为 0/5，平均分段误差 0.088 m/s。连续速度控制保留在科研模式。

来源　reports/PHASE12_5AR2_FINAL_REPORT.md；reports/PHASE12_8_VELOCITY_REFINEMENT.md

![目标与实际运动速度的历史轨迹](../results/phase12_8/figures/long_speed.png)

## 第 9 章　多技能动态控制

AD 在平地和 5 mm 纵向粗糙场景各完成 3/3。发布运行时逐条登记命令及接管状态，运行期间保存同一个物理世界。

来源　reports/PHASE_AD_FINAL_REPORT.md；src/phase13_0/runtime.py

![平地整机速度、姿态和轮地载荷](../media/figures/final/flat_telemetry.png)

## 第 10 章　三维地形控制

Phase 12.7 已知组合地形开发策略 20/20，三个独立追加训练种子合计 54/60。Phase 13.0 新使用发布调度器重新评分。

来源　reports/PHASE12_7_FULL_SYSTEM_REPORT.md；results/phase13_0/historical_regression.csv

![独立三维坡道模型](../results/phase12_8/figures/Video-02.png)

## 第 11 章　左右差动动作

同一 Actor 给出纵向和差动量。固定公共尺度将其映射到四轮独立延迟历史。镜像策略通过坐标转换兼容正负航向命令。

来源　reports/PHASE12_8_DUAL_ACTUATOR_AUDIT.md；results/phase13_0/policy_compatibility.csv

![正负 30° 双轮转向](../media/figures/final/Final-Video-03.png)

![目标航向与终端误差](../results/phase12_8/figures/heading.png)

## 第 12 章　复杂及非对称地形

Phase 12.8 单次专项通过 +5° 上坡、−10° 下坡和 50 mm 高、0.72 m 宽圆滑凸起。发布任务单列直接转向越障与先在已知平坦接近段完成转向的协议。

来源　reports/PHASE12_8_SPATIAL_TERRAIN_REPORT.md；results/phase13_0/staged_protocol.json

![已知平坦接近段与非对称地形任务](../media/figures/final/Final-Video-06.png)

![非对称接触下的姿态变化](../results/phase12_8/figures/asym_attitude.png)

## 第 13 章　预测性着陆控制

默认着陆策略通过开发集制动后接管筛选。独立低冲击结果为 0/20。两类冻结策略比较来自相同任务。冲量目标 10 N·s，接触峰值目标 800 N。

来源　results/phase13_0/landing_comparison.csv

配对开发任务接触统计

| 策略 | 平均峰值 N | 平均冲量 N·s |
| --- | --- | --- |
| SL-P5 | 901.909 | 10.431 |
| SP-Landing | 968.012 | 11.305 |

![历史与发布日期的主动着陆对照](../media/figures/final/Final-Video-08.png)

![左右后轮接触力子步曲线](../results/phase12_8/figures/impact.png)

## 第 14 章　域随机化与未知地形泛化

Phase 12.8 的 42 个留出布局中，SP7、SP8-Single、SP8-Diff 和 SP8-DR 严格通过 27、23、7、7 个。常规发布保留以证据确认的专项策略。

来源　results/phase12_8/holdout/episodes.csv

## 第 15 章　跨执行器后端迁移

共同父权重的继续训练和独立随机初始化实验属于不同迁移证据。发布的 V1、V2 和 Ideal 属于科研模式，结果范围为仿真模型。

来源　reports/PHASE12_8_TRANSFER_REPORT.md；reports/PHASE12_8_INDEPENDENT_TRANSFER_REPORT.md；results/phase13_0/historical_and_actuator_regression.csv

回归摘要

| 系统 | 通过 | 总数 |
| --- | --- | --- |
| AD System-D | 3 | 3 |
| Phase 12.7 SP7 | 3 | 3 |
| Release V1 | 0 | 3 |
| Release V2 | 0 | 3 |
| Release ideal | 0 | 3 |
| Release true | 3 | 3 |

![不同执行器后端对照](../media/figures/final/Final-Video-07.png)

![共同父策略的后端迁移矩阵](../results/phase12_8/figures/transfer_terrain.png)

## 第 16 章　最终策略选择

候选以适配器接口、物理成功、严格支撑、速度及冲量表现排序。检查点按哈希冻结，开发候选验证和发布执行回合集不同。

来源　results/phase13_0/policy_selection.csv；models/release/policy_registry.json

开发筛选

| 技能 | 策略 | 通过 | 总数 |
| --- | --- | --- | --- |
| landing | SL-P3 | 5 | 5 |
| landing | SL-P4 | 5 | 5 |
| landing | SL-P5 | 5 | 5 |
| landing | SP-Landing | 5 | 5 |
| terrain | SP-Terrain | 13 | 20 |
| terrain | SP8-Single | 13 | 20 |
| turn | Turn-Mirrored | 10 | 10 |
| turn | Turn-Symmetric | 0 | 10 |

## 第 17 章　实时交互控制 Studio

Tk 线程读状态帧与图像，工作线程独占 MuJoCo Data。键盘与按钮通过同一个高级命令入口。后端和地形切换通过显式重置创建新回合。

来源　results/phase13_0/studio_smoke.json；docs/PHASE13_0_CONTROL_AND_REPLAY.md

![实际运行的实时控制台](../media/figures/final/GUI-live.png)

![连续仿真的三维及顶视轨迹](../media/figures/final/flat_xyz_xy.png)

## 第 18 章　最终完整任务验证

冻结纯 PPO 策略在 190 个发布回合中接受评估。平地完整交互严格 20/20，非对称组合严格 19/20，含平坦接近段的转向越障严格 12/20。Phase 13.0 新增训练为零步。

来源　results/final/final_capability_matrix.csv

完整验收

| 功能 | 实际结果 | 状态 | 成熟度 | 证据 |
| --- | --- | --- | --- | --- |
| 历史冻结 | 18,727 个文件 | PASS | VERIFIED | results/phase13_0/freeze_manifest.json |
| 策略注册 | 1,972 个可读 PPO 检查点，18 个部署适配 | PASS | VERIFIED | models/release/policy_registry.json |
| 自主起立与平衡 | 功能 20/20，严格 20/20 | PASS | VERIFIED | results/phase13_0/evaluation.csv |
| 正向、反向及制动 | 功能 20/20，严格 20/20 | PASS | VERIFIED | results/phase13_0/evaluation.csv |
| 左转 30° | 功能 10/10，严格 10/10 | PASS | VERIFIED | results/phase13_0/evaluation.csv |
| 右转 30° | 功能 10/10，严格 10/10 | PASS | VERIFIED | results/phase13_0/evaluation.csv |
| 左转 45° | 功能 0/5，严格 0/5 | FAIL | EXPERIMENTAL | results/phase13_0/evaluation.csv |
| 右转 45° | 功能 0/5，严格 0/5 | FAIL | EXPERIMENTAL | results/phase13_0/evaluation.csv |
| 平地完整交互 | 功能 20/20，严格 20/20 | PASS | VERIFIED | results/phase13_0/evaluation.csv |
| 历史组合地形 | 功能 20/20，严格 9/20 | PARTIAL | LIMITED | results/phase13_0/evaluation.csv |
| 非对称地形 | 功能 20/20，严格 19/20 | PASS | VERIFIED | results/phase13_0/evaluation.csv |
| 直接转向与越障 | 功能 0/20，严格 0/20 | FAIL | UNSUPPORTED | results/phase13_0/evaluation.csv |
| 含平坦接近段的转向越障 | 功能 20/20，严格 12/20 | PARTIAL | LIMITED | results/phase13_0/staged_evaluation.csv |
| 主动着陆 | 功能 20/20，严格 20/20 | PASS | VERIFIED | results/phase13_0/evaluation.csv |
| 低冲击主动着陆 | 0/20 | FAIL | EXPERIMENTAL | results/phase13_0/evaluation.csv |
| 键盘与 GUI | 8 条实际键盘及按钮指令 | PASS | VERIFIED | results/phase13_0/studio_smoke.json |
| 三维轨迹及回放 | XYZ、XY 与实际姿态轨迹 | PASS | VERIFIED | media/figures/final/flat_xyz_xy.png |
| 最终视频 | 10 段视频，含独立失败记录 | PASS | VERIFIED | media/videos/final/manifest.json |
| 中文 Word 与复现文档 | 综合报告、双语 README、环境与模型说明 | PASS | VERIFIED | reports/PROJECT_FINAL_RESEARCH_REPORT.md |
| 求职材料 | 中英文简历项目及技术面试提纲 | PASS | VERIFIED | career/PROJECT_EVIDENCE_INDEX.md |
| 自动化测试 | 486 passed in 22.96s | PASS | VERIFIED | results/phase13_0/tests.txt |
| 新增 PPO 训练 | 0 步 | PASS | VERIFIED | results/final/training_budget_summary.csv |

![各任务的功能、严格双轮与低冲击通过率](../media/figures/final/release_success.png)

## 第 19 章　与原论文实验能力比较

项目验证了缩小机器人仿真的起立、短距离行驶、固定角度差动转向及地形控制。原论文验证的真实液压装载机、直接硬件迁移及更丰富动作空间属于不同的证据范围。

来源　Lorentz P-J et al. Heavy Metal Acrobatics: Learning Dynamic Control for Skid-Steer Loaders. Science Robotics, 2026. DOI 10.1126/scirobotics.aef0894.

## 第 20 章　盾构缩尺台架的控制方法迁移

阀和油缸的时滞可用输入与测量历史建模。六缸动作约束、工况设定及接触状态需要独立定义和验证。本文提出的是方法迁移分析。

来源　reports/PHASE12_8_FINAL_REPORT.md

## 第 21 章　工程复现及软件使用

本地模型包包含可加载的冻结 Actor、哈希及适配器。快速核验使用 python run_phase13_0.py --quick，交互和图形入口分别使用 --interactive 和 --gui。

来源　REPRODUCTION_GUIDE.md；docs/PHASE13_0_INSTALL_AND_MODELS.md

已核验的阶段训练账本

| 阶段 | PPO 交互 | 训练单元 | 来源 |
| --- | --- | --- | --- |
| 12.5A-R2 | 10510336 | 34 | results/phase12_5ar2/training_budget_ledger.csv |
| 12.5–12.6 AD | 10485760 | 37 | results/phase_ad/training_budget_ledger.csv |
| 12.7 | 2588672 | 30 | results/phase12_7/training_budget_ledger.csv |
| 12.8 | 4980736 | 34 | results/phase12_8/training_budget_ledger.csv |
| 13.0 | 0 | 0 | run_phase13_0.py |

## 第 22 章　研究结论与局限

冻结纯 PPO 策略在 190 个发布回合中接受评估。平地完整交互严格 20/20，非对称组合严格 19/20，含平坦接近段的转向越障严格 12/20。Phase 13.0 新增训练为零步。 高速连续速度、较大转向角和低冲击阈值仍有限。直接在障碍接近时强行转向的失败已独立保留。

来源　results/final/limitations_registry.csv

![真实的实验性转向失败](../media/figures/final/Final-Video-09.png)

![同预算末次检查点的跨种子表现](../results/phase12_8/figures/formal_fixed.png)

## 附录　复现命令

快速体验　python run_phase13_0.py --quick

实时界面　python run_phase13_0.py --gui

完整发布评估　python run_phase13_0.py --full --skip-completed

历史轨迹回放　python run_phase13_0.py --replay results/phase13_0/replays/flat_interactive_0

证据核验　python run_phase13_0.py --stage release-verify

回归测试　python run_phase13_0.py --stage test

## v1.0 方法及权重附录

### 附录　Spatial 模型与执行器实际参数

附表逐项保存当前项目的冻结标称参数。控制器以 50 Hz 执行，MuJoCo 物理子步为 2 ms。四轮通过独立的执行器历史与速度 PD 作用于接触模型。

每轮将限幅指令写入 FIFO。分数时延由相邻两个样本线性插值，死区按照有效幅值缩放。阀态更新为 z ← z + (1 − exp(−Δt/τvalve))(u_eff − z)。饱和目标为 ωmax tanh(shape·z)/tanh(shape)。参考转速更新为 ω ← ω + (1 − exp(−Δt/τ))(ωtarget − ω)，τ 按反转、上升与下降分别选择。

B-V1 与 B-V2 使用 60 维输入、三个 32 单元 SoftSign 隐层和线性输出。每轮输入交错排列指令与参考转速，从种子历史取 30 个样本，步长为 3 个控制周期，索引为 0、3、…、87。数据由训练集统计量标准化。单步训练对标准化标签计算 MSE，多步训练在种子之后回填模型自身的递推输出，再对归一化预测误差求平方均值。

Phase 12.4.3 新增 600 条动态辨识轨迹和 132,419 个控制样本，训练、验证、测试按轨迹分为 420、90、90。滚动训练比较 10、25、50 步。2 秒自由递推 RMSE 由 V1 的 1.691 降至 V2 的 0.754 rad/s，下降约 55.4%。

共同父策略与冻结 C3 的等追加预算对照中，P1（V1 续训）在 V1、V2、True 上通过 90/90、33/90、40/90，P2（V2 续训）均为 90/90，P2 在 True 的严格 60 秒任务为 88/90。实验后端和几何均为合成仿真。来源为 configs/phase12_4_3/experiment.yaml、src/phase12_4_3/ident.py 和 results/phase12_4_3/transfer/summary.csv。

| 模块 | 属性 | 冻结值 |
|---|---|---|
| Spatial | version | "wr20-v1" |
| Spatial | gravity | 9.81 |
| Spatial | dt | 0.002 |
| Spatial | control_dt | 0.02 |
| Spatial | wheelbase | 0.4 |
| Spatial | track | 0.415 |
| Spatial | radius | 0.1 |
| Spatial | wheel_width | 0.065 |
| Spatial | wheel_mass | 0.75 |
| Spatial | chassis_mass | 8.0 |
| Spatial | chassis_com | [0.055, 0.0, 0.125] |
| Spatial | chassis_inertia | [0.1, 0.22, 0.3] |
| Spatial | chassis_box_center | [0.0, 0.0, 0.127] |
| Spatial | chassis_size | [0.6, 0.35, 0.15] |
| Spatial | ballast_mass | 9.0 |
| Spatial | ballast | [0.205, 0.0, 0.22] |
| Spatial | ballast_size | [0.13, 0.23, 0.14] |
| Spatial | friction | [0.9, 0.004, 0.0002] |
| Spatial | solref | [0.012, 1.0] |
| Spatial | solimp | [0.92, 0.97, 0.001, 0.5, 2.0] |
| WheelPD | mode | "ideal" |
| WheelPD | omega_max | 24.0 |
| WheelPD | torque_max | 6.0 |
| WheelPD | kp | 0.22 |
| WheelPD | kd | 0.001 |
| WheelPD | derivative_tau | 0.04 |
| WheelPD | wheel_damping | 0.008 |
| WheelPD | history_points | 30 |
| WheelPD | history_stride | 3 |
| True Synthetic | version | "true-v1" |
| True Synthetic | delay | 0.06 |
| True Synthetic | deadzone | 0.06 |
| True Synthetic | valve_tau | 0.045 |
| True Synthetic | rise_tau | 0.075 |
| True Synthetic | fall_tau | 0.12 |
| True Synthetic | reverse_tau | 0.15 |
| True Synthetic | shape | 1.5 |
| True Synthetic | omega_max | 24.0 |
| True Synthetic | random_ranges | {} |

### 附录　发布权重及控制接口

表中策略结构、维数和 PPO 超参数直接读取发布 ZIP 的 Stable-Baselines3 元数据。表内策略的训练条件各异。P2 自然四轮初始化与失效界限见 configs/phase12_4/experiment.yaml，零速、签名速度、三维转向与着陆的参数分别见 configs/phase12_4_4、configs/phase12_5ar、configs/phase12_8 及相应环境实现。

冻结接管使用 guard_selection/frozen_guards.json 中的 common 规则。结构包括俯仰、角速度、参考幅度、待执行指令、速度和接触 dwell 阈值。主动着陆经零速制动并检查四轮支撑、速度和姿态稳定。

交互模式允许四轮手动驾驶、落地后再次起立以及双轮前行的连续手动转向。手动转向由冻结纵向策略和差速反馈共同执行。历史定角任务试验采用原有 PPO 控制接口。

P2 · Phase 12.4.3 · P2 SwingEnv observation (frozen simulator) · SHA-256 19a3d9c70974d7dc46b81cb3e3d5437dc088e85fb1b67fb4041f9266a71bfda4

Z-Star · Phase 12.4.4 · H-Compact 32 · SHA-256 be23017db5ac055afe70118c28be653df3a859fb4292415f34f47e4db3967799

V-Plus · Phase 12.5A-R · H-Compact + signed estimated speed / 0.35 + trained target / 0.20 · SHA-256 7dab064973b8ad891087c0206e913d928eb8fa5544cd85eb09a40f3ca1599324

V-Minus · Phase 12.5A-R · H-Compact + signed estimated speed / 0.35 + trained target / 0.20 · SHA-256 f77c7f4238446bd5bc751fdbdc8682a1b1ed8ac8b4eaa9ac0245a80450af7207

SP-Terrain · Phase 12.7 · H-Compact + estimated speed, target, and error / 0.60; Spatial variant Single · SHA-256 ca8698b74a39d2e6b6fea8efa2d81776e89866fe762d84b3fd5503cecb7bd108

Turn-Mirrored · Phase 12.8 · H-Compact + estimated speed, target, and error / 0.60; Spatial variant Turn-Symmetric · SHA-256 817aa45d29acd42c7a34270ac56ffb9871e9e29a8daf1ea1f46114855cdcdb89

SL-P5 · Phase 12.8 · H-Compact + estimated speed, target, and error / 0.60; Spatial variant SL-P5 · SHA-256 972822770feb02549282044f795efca0984b370e2b3b11f60873d73c8d6127da

A-Extended · Phase 12.7 · H-Compact + estimated speed, target, and error / 0.60; Spatial variant Single · SHA-256 f0b3b37fbbc285c4b4c4e2747b2407f3d0af6e7fb9b79a480595e560fea7c397

SP8-Single · Phase 12.8 · H-Compact + estimated speed, target, and error / 0.60; Spatial variant Single · SHA-256 ad083e17cdcde4335dd0923f32b430b1aaa5dca9827ac56c7acaeea1290f150f

| 职责 | 检查点 | 观测 → 动作 | Actor 隐层 |
|---|---|---|---|
| swing | P2 | 7 → 1 | [128, 128] |
| balance | Z-Star | 32 → 1 | [128, 128] |
| forward | V-Plus | 34 → 1 | [128, 128] |
| reverse | V-Minus | 34 → 1 | [128, 128] |
| terrain | SP-Terrain | 35 → 1 | [128, 128] |
| turn | Turn-Mirrored | 47 → 2 | [128, 128] |
| landing | SL-P5 | 59 → 2 | [128, 128] |
| velocity | A-Extended | 35 → 1 | [128, 128] |
| high_obstacle | SP8-Single | 35 → 1 | [128, 128] |

| 检查点 | 学习率 | 采样步 | 批大小 | 轮次 | 梯度上限 |
|---|---|---|---|---|---|
| P2 | 3.5e-05 | 256 | 256 | 5 | 0.5 |
| Z-Star | 0.0001 | 256 | 256 | 5 | 0.5 |
| V-Plus | 0.0002 | 512 | 256 | 5 | 0.5 |
| V-Minus | 0.0002 | 512 | 256 | 5 | 0.5 |
| SP-Terrain | 5e-05 | 512 | 256 | 5 | 0.5 |
| Turn-Mirrored | 6e-05 | 512 | 256 | 5 | 0.5 |
| SL-P5 | 6e-05 | 512 | 256 | 5 | 0.5 |
| A-Extended | 5e-05 | 512 | 256 | 5 | 0.5 |
| SP8-Single | 6e-05 | 512 | 256 | 5 | 0.5 |

| 检查点 | γ | GAE λ | 熵权重 | 价值权重 |
|---|---|---|---|---|
| P2 | 0.99 | 0.95 | 0.0 | 0.5 |
| Z-Star | 0.995 | 0.95 | 0.0 | 0.5 |
| V-Plus | 0.995 | 0.95 | 0.0 | 0.5 |
| V-Minus | 0.995 | 0.95 | 0.0 | 0.5 |
| SP-Terrain | 0.995 | 0.95 | 0.0 | 0.5 |
| Turn-Mirrored | 0.995 | 0.95 | 0.0 | 0.5 |
| SL-P5 | 0.995 | 0.95 | 0.0 | 0.5 |
| A-Extended | 0.995 | 0.95 | 0.0 | 0.5 |
| SP8-Single | 0.995 | 0.95 | 0.0 | 0.5 |
