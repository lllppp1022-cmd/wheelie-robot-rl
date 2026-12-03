# 最终能力矩阵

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
