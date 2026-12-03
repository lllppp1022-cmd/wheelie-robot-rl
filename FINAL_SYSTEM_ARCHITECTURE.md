# 最终控制系统架构

键盘、GUI 或脚本提交高层任务，由同一个调度器等待接管条件并选择冻结 Actor。P2 使用历史起立观测。Z-Star 使用 H-Compact，固定速度策略保留训练时归一化。原生三维地形、转向和着陆按各自适配器构造观测。双动作通过公共尺度映射到四轮独立历史，WheelPD 然后向同一个 MuJoCo 实例执行。

界面线程只读取状态快照。一个工作线程持有仿真和渲染器，控制层以 20 ms 更新，着陆子步单独记录。Reset 结束并归档原回合。技能切换记录连续物理、估计器和执行器指纹。

[状态机](src/phase13_0/runtime.py) · [交互工作线程](src/phase13_0/studio.py) · [模型接口](models/release/policy_registry.json)
