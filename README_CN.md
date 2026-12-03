# Wheelie Robot RL

**MuJoCo 三维轮式机器人的学习型多技能动态控制**

在 20 kg 合成仿真平台上集成非线性执行器辨识、独立 PPO 技能、差动转向和事件触发接管。通过键盘和 GUI 实时操作冻结策略。[English README](README.md)

| 自主起立 | 差动转向 |
| --- | --- |
| ![自主起立](media/previews/swing_up.gif) | ![差动转向](media/previews/differential_turning.gif) |

## 核心能力

三维动力学、历史条件执行器、自主起立和动态捕获、双轮平衡、正反向行驶、差动转向、登记地形通过、制动与主动着陆、实时遥测和轨迹回放。

```mermaid
flowchart LR
  A[键盘与 GUI] --> B[事件触发调度]
  B --> C[冻结 PPO 技能与手动闭环]
  C --> D[四轮执行器与速度 PD]
  D --> E[三维 MuJoCo]
  E --> F[观测历史]
  F --> C
  E --> G[遥测与回放]
```

![实时控制台](media/figures/final/GUI-v1.png)

## 快速启动

```bash
python -m pip install -r requirements.txt
python run_phase13_0.py --quick
python run_phase13_0.py --gui
```

使用 Python 3.11 和 Tk 8.6。通过 CPU 加载随发行版提供的权重。按住 WASD 手动驾驶，U 起立，L 先制动后着陆。面板上的 30° 按钮执行定角转向。全屏画面会随窗口调整。[安装](docs/INSTALLATION.md) · [键盘与回放](docs/PHASE13_0_CONTROL_AND_REPLAY.md) · [复现](docs/REPRODUCTION_GUIDE.md)

## 实验结果

| Phase 13.0 冻结协议 | 严格通过 |
| --- | ---: |
| 平地完整流程 | 20/20 |
| 非对称地形 | 19/20 |
| 左右 30° 转向 | 合计 20/20 |
| 已知接近段转向越障 | 12/20 |
| 制动后主动着陆 | 20/20 |

历史发布评价共 190 回合。v1 科研目录回归 488 项，轻量发布目录回归 11 项。v1 新增 PPO 训练 0 步。

Phase 12.4.3 的独立辨识实验将 2 秒递推 RMSE 从 1.691 降至 0.754 rad/s。该阶段 V2 起立组合迁移至 True Synthetic 后，功能通过 90/90，严格通过 88/90。

[完整能力矩阵](FINAL_CAPABILITY_MATRIX.md) · [中文科研报告](reports/Wheelie_Robot_RL_Final_Research_Report_CN.pdf) · [模型校验](models/release/checksums.sha256) · [预览索引](media/previews/manifest.json)

## 局限

连续宽范围速度跟踪、超过 30° 的定角转向和学习型执行器的整机迁移属于实验功能。障碍旁直接转向和低冲击着陆联合指标均为 0/20。平台暂无真实硬件部署结果。[完整研究边界](docs/KNOWN_LIMITATIONS.md)

## 参考论文

Lorentz 等，*Heavy metal acrobatics: Learning dynamic control for skid-steer loaders*，Science Robotics。[论文 DOI](https://doi.org/10.1126/scirobotics.aef0894) · [Dryad 数据](https://doi.org/10.5061/dryad.d7wm37qhh)

模型、完整交互视频和项目集锦见 [GitHub Releases](https://github.com/lllppp1022-cmd/wheelie-robot-rl/releases)。
