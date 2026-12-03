# 复现实验

## 一级　交互体验

在当前 `mujoco_learn` 环境运行 `python run_phase13_0.py --gui`。新环境用 `conda env create -f environment.yml`。无需训练已登记权重。首次启动有 OpenGL 要求。

## 二级　发布实验

运行 `python run_phase13_0.py --full --skip-completed`。独立重放通过 `python run_phase13_0.py --replay results/phase13_0/replays/flat_interactive_0`。使用 `--stage evaluation` 复核标准回合，使用 `--stage known-approach` 复核预设平坦接近段，使用 `--stage release-verify` 检查证据。Word 默认使用当前 Python 的 python-docx，也可指定 `--word-python`。

## 三级　历史训练研究

历史训练入口、阶段报告与证据保存在原目录。用相应标签及原版命令复现冻结实验。Phase 13.0 的发布路径只加载策略执行仿真。

[实验协议](results/phase13_0/release_protocol.json) · [历史报告索引](PROJECT_FINAL_SUMMARY_CN.md) · [安装及模型说明](docs/PHASE13_0_INSTALL_AND_MODELS.md)
