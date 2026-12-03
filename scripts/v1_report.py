"""Add the v1 method appendix to the frozen research report source."""
import json
from pathlib import Path
from zipfile import ZipFile

from v1_release import ROOT


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def main():
    out = ROOT / "results/phase13_0"
    data = read("results/phase13_0/word_source.json")
    registry = read("models/release/policy_registry.json")
    mechanics = read("results/phase13_0/frozen_mechanics.json")
    motors = []
    skills = []
    optimizer = []
    coefficients = []
    policy_lines = []
    for role, name in registry["default"].items():
        row = registry["policies"][name]
        with ZipFile(ROOT / row["release_path"]) as z:
            metadata = json.loads(z.read("data"))
        settings = {key: metadata[key] for key in ("learning_rate", "n_steps", "batch_size", "n_epochs",
                    "gamma", "gae_lambda", "ent_coef", "vf_coef", "max_grad_norm") if isinstance(metadata.get(key), (int,float))}
        layers = row["network_architecture"]
        skills.append([role, name, f'{row["observation_dimension"]} → {row["action_dimension"]}', str(layers)])
        optimizer.append([name,*(settings.get(k,"—") for k in ("learning_rate","n_steps","batch_size","n_epochs","max_grad_norm"))])
        coefficients.append([name,*(settings.get(k,"—") for k in ("gamma","gae_lambda","ent_coef","vf_coef"))])
        policy_lines.append(f'{name} · Phase {row["source_phase"]} · {row["observation_schema"]} · SHA-256 {row["checkpoint_sha256"]}')
    for family, key in (("Spatial", "robot"), ("WheelPD", "wheel_pd"), ("True Synthetic", "true")):
        for name,value in mechanics[key].items():
            motors.append([family,name,json.dumps(value,ensure_ascii=False)])
    sections = [
      dict(title="附录　Spatial 模型与执行器实际参数",paragraphs=[
        "附表逐项保存当前项目的冻结标称参数。控制器以 50 Hz 执行，MuJoCo 物理子步为 2 ms。四轮通过独立的执行器历史与速度 PD 作用于接触模型。",
        "每轮将限幅指令写入 FIFO。分数时延由相邻两个样本线性插值，死区按照有效幅值缩放。阀态更新为 z ← z + (1 − exp(−Δt/τvalve))(u_eff − z)。饱和目标为 ωmax tanh(shape·z)/tanh(shape)。参考转速更新为 ω ← ω + (1 − exp(−Δt/τ))(ωtarget − ω)，τ 按反转、上升与下降分别选择。",
        "B-V1 与 B-V2 使用 60 维输入、三个 32 单元 SoftSign 隐层和线性输出。每轮输入交错排列指令与参考转速，从种子历史取 30 个样本，步长为 3 个控制周期，索引为 0、3、…、87。数据由训练集统计量标准化。单步训练对标准化标签计算 MSE，多步训练在种子之后回填模型自身的递推输出，再对归一化预测误差求平方均值。",
        "Phase 12.4.3 新增 600 条动态辨识轨迹和 132,419 个控制样本，训练、验证、测试按轨迹分为 420、90、90。滚动训练比较 10、25、50 步。2 秒自由递推 RMSE 由 V1 的 1.691 降至 V2 的 0.754 rad/s，下降约 55.4%。",
        "共同父策略与冻结 C3 的等追加预算对照中，P1（V1 续训）在 V1、V2、True 上通过 90/90、33/90、40/90，P2（V2 续训）均为 90/90，P2 在 True 的严格 60 秒任务为 88/90。实验后端和几何均为合成仿真。来源为 configs/phase12_4_3/experiment.yaml、src/phase12_4_3/ident.py 和 results/phase12_4_3/transfer/summary.csv。"],
        tables=[("标称物理及驱动参数",["模块","属性","冻结值"],motors)],figures=[]),
      dict(title="附录　发布权重及控制接口",paragraphs=[
        "表中策略结构、维数和 PPO 超参数直接读取发布 ZIP 的 Stable-Baselines3 元数据。表内策略的训练条件各异。P2 自然四轮初始化与失效界限见 configs/phase12_4/experiment.yaml，零速、签名速度、三维转向与着陆的参数分别见 configs/phase12_4_4、configs/phase12_5ar、configs/phase12_8 及相应环境实现。",
        "冻结接管使用 guard_selection/frozen_guards.json 中的 common 规则。结构包括俯仰、角速度、参考幅度、待执行指令、速度和接触 dwell 阈值。主动着陆经零速制动并检查四轮支撑、速度和姿态稳定。",
        "交互模式允许四轮手动驾驶、落地后再次起立以及双轮前行的连续手动转向。手动转向由冻结纵向策略和差速反馈共同执行。历史定角任务试验采用原有 PPO 控制接口。"]+policy_lines,
        tables=[("发布策略配置",["职责","检查点","观测 → 动作","Actor 隐层"],skills),
                ("PPO 更新参数",["检查点","学习率","采样步","批大小","轮次","梯度上限"],optimizer),
                ("PPO 损失参数",["检查点","γ","GAE λ","熵权重","价值权重"],coefficients)],figures=[]),
    ]
    if (ROOT/"media/figures/final/GUI-v1.png").is_file():
        sections[-1]["figures"].append((str(ROOT/"media/figures/final/GUI-v1.png"),"v1.0 控制台",
                                       "同一 MuJoCo 回合的真实应用画面。"))
    data["sections"].extend(sections)
    (out / "v1_word_source.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    appendix=["## v1.0 方法及权重附录"]
    for section in sections:
        appendix.extend((f'### {section["title"]}',*section["paragraphs"]))
        for _,headers,rows in section["tables"]:
            appendix.append("| "+" | ".join(headers)+" |\n|"+"|".join(["---"]*len(headers))+"|\n"+
                            "\n".join("| "+" | ".join(map(str,row))+" |" for row in rows))
    report=ROOT/"reports/PROJECT_FINAL_RESEARCH_REPORT.md"
    original=report.read_text(encoding="utf-8").split("\n## v1.0 方法及权重附录",1)[0]
    report.write_text(original.rstrip()+"\n\n"+"\n\n".join(appendix)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
