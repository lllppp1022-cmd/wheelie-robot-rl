# Wheelie Robot RL v1.0 发布核验

GitHub 仓库采用私有可见性。历史研究归档留在本地，由 phase13.0-rc1 及 Phase 12 系列标签保留。发布快照采用明确的文件白名单，见 configs/release/snapshot.json。

| 项目 | 实测结果 | 状态 | 证据 |
| --- | --- | --- | --- |
| 历史冻结 | 核验 18,727 个文件和 2,006 个 ZIP；既有库存记录 1,972 个可读 PPO 检查点 | PASS | 本地 Phase 13 归档 |
| GUI 问题定位 | 旧录屏在 41.40 秒后重复画面。右转日志实际在 51.00 秒完成，着陆在 55.40 秒完成。旧截屏回填会重复输入像素，无法从存档确认 Windows 为何返回旧画面 | PASS | Final-Video-02 清单和 FFmpeg 冻结检测 |
| 完整交互 | 9 条实际 Tk 键盘事件和按钮调用全部完成。真实窗口末帧显示 FOUR_WHEEL_STOP 49.84 s | PASS | [命令清单](../media/videos/final/Final-Interactive-Complete.json) |
| 人工操作验收 | 已完成自动驱动真实桌面控件的端到端测试 | PARTIAL | 发布交互录像 |
| 综合科研报告 | 未发现用户指定的修订版文件，基于冻结综合报告追加真实参数、模型元数据和证据。Word 展开目录导出 21 页 | PASS | [Word](Wheelie_Robot_RL_Final_Research_Report_CN.docx) · [PDF](Wheelie_Robot_RL_Final_Research_Report_CN.pdf) |
| README | 英文和中文入口、启动命令、测量结果与局限 | PASS | [中文版](../README_CN.md) |
| GIF 与视频 | 8 段真实预览，72 秒跨回合集锦，50.4 秒真实交互 | PASS | [媒体清单](../media/previews/manifest.json) |
| 最终模型包 | 18 个 PPO 检查点、2 个执行器模型及观测配置。ZIP SHA-256 为 1ae2cb4e903fb7ea56dac5f1ff1d3ceccb33cdf7597e961b55794501aeacd7e1 | PASS | [模型清单](../models/release/checksums.sha256) |
| 环境配置与干净环境 | Windows Python 3.11.17、Tk 8.6，独立 venv 从 requirements.txt 安装，干净快照运行 CPU 起立与着陆 | PASS | [复现说明](../docs/REPRODUCTION_GUIDE.md) |
| 大文件审计 | 检查 17,186 个历史 Git blob，无达到 100 MiB 的单一对象。发布仓库不继承大体积研究历史 | PASS | 本地历史审计 |
| 敏感信息审计 | 9,258 个历史文本 blob 的已知凭据格式扫描未命中，发现 1 个含本地用户路径的历史文件。轻量快照独立检查 | PASS | 本地历史审计 |
| 第三方许可 | 已记录依赖及来源。项目自有资产公开授权待确认，仓库为私有 | PARTIAL | [许可说明](../docs/THIRD_PARTY_NOTICES.md) |
| 自动化回归 | 本地研究 488 项，干净发布目录 11 项 | PASS | 本地测试日志 |
| GitHub 仓库 | 已通过认证账号创建私有仓库 | PASS | [仓库](https://github.com/lllppp1022-cmd/wheelie-robot-rl) |
| GitHub Release 和下载 | 正式发布 v1.0.0，五个附件重新下载并逐个匹配 SHA-256 | PASS | [GitHub Release](https://github.com/lllppp1022-cmd/wheelie-robot-rl/releases/tag/v1.0.0) |
| 远程克隆复现 | 独立克隆通过快速任务和 11 项测试。通过真实窗口验证键盘、暂停恢复、地形及后端切换。下载的模型包通过安装校验和 CPU 起立着陆 | PASS | 干净 Windows venv |
| 求职材料 | 已填写私有仓库链接、历史定量结果和仿真边界 | PASS | [证据索引](../career/PROJECT_EVIDENCE_INDEX.md) |
| 新增 PPO 步数 | 0 | PASS | 模型清单 |

## 发布版本和附件

- 标签为 `v1.0.0`，发布提交为 `529adc7e0da5f426e1df4af03fe9a6920b3a3217`。
- 发布快照包括 366 个白名单源文件，共 34,954,133 字节，另含生成的快照清单。
- 发布仓库为私有。等待项目权利人确认公开许可。

| 附件 | 字节 | SHA-256 |
| --- | ---: | --- |
| [wheelie-robot-rl-models-v1.0.zip](https://github.com/lllppp1022-cmd/wheelie-robot-rl/releases/download/untagged-71c8f288fdc4c0d43ed7/wheelie-robot-rl-models-v1.0.zip) | 8646295 | `1ae2cb4e903fb7ea56dac5f1ff1d3ceccb33cdf7597e961b55794501aeacd7e1` |
| [Wheelie_Robot_RL_Final_Research_Report_CN.pdf](https://github.com/lllppp1022-cmd/wheelie-robot-rl/releases/download/untagged-71c8f288fdc4c0d43ed7/Wheelie_Robot_RL_Final_Research_Report_CN.pdf) | 2357824 | `68b711734b230b6a05f2171d37d0ab2ff82b9ceaeab49093f8f3e7b1c13ec5b3` |
| [Wheelie_Robot_RL_Final_Showcase.mp4](https://github.com/lllppp1022-cmd/wheelie-robot-rl/releases/download/untagged-71c8f288fdc4c0d43ed7/Wheelie_Robot_RL_Final_Showcase.mp4) | 2437457 | `4ab6405779a3c920800aef2f561b3589e27af5a84e502cddc9c8f021acdf5175` |
| [Final-Interactive-Complete.mp4](https://github.com/lllppp1022-cmd/wheelie-robot-rl/releases/download/untagged-71c8f288fdc4c0d43ed7/Final-Interactive-Complete.mp4) | 25048324 | `0b5865c562d031bdd5c61af3a525e85731a199e9ac00425113268c8afb3e4952` |
| [checksums.sha256](https://github.com/lllppp1022-cmd/wheelie-robot-rl/releases/download/untagged-71c8f288fdc4c0d43ed7/checksums.sha256) | 414 | `7ebdf69ba08ec193859b3cbe067327942398195c85a657cbca5e9ce2e348ca9a` |
