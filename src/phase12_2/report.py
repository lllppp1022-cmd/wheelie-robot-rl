"""Assemble the Phase 12.2 report from frozen configurations and measured evidence."""
import json
from pathlib import Path
import os
import re

import numpy as np
import pandas as pd

from ..experiments import write_json
from ..model import ROOT, load_config
from ..reporting import field
from .actuator import DEFAULT
from .closed_loop import FROZEN
from .simulation import PROTOCOL

TITLE="基于学习型执行器的四轮机器人动态平衡控制研究"
SUBTITLE="非线性执行器系统辨识与闭环动力学验证"
WORD="四轮机器人非线性执行器系统辨识与闭环动力学验证报告.docx"
REFERENCES=[
    "Lorentz P.-J., Egli P., Jelavic E., et al. Heavy metal acrobatics: Learning dynamic control for skid-steer loaders. Science Robotics 11, eaf0894, 2026. https://doi.org/10.1126/scirobotics.aef0894",
    "Lorentz P.-J., et al. 作者版 Figure 5、Actuator Model、S.1/S.2. https://arxiv.org/html/2611.18365v1",
    "Lorentz P.-J., et al. Dryad v7, CC0 1.0. https://doi.org/10.5061/dryad.d7wm37qhh",
    "Wheelie Robot RL. Phase 12.0–12.1 研究报告与物理实验，2026。项目 reports 与 results/phase12_1。"
]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def fmt(value,places=3):
    if value is None or not np.isfinite(float(value)):
        return "—"
    return f"{float(value):.{places}f}"


def section(title,text,*,tables=(),figs=(),equation=None):
    return dict(title=title,text=text,tables=list(tables),figs=list(figs),equation=equation)


def experiment_summary(root,out):
    d=read(out/"data_audit/audit.json")
    pilot=read(out/"pilot_audit/audit.json")
    frozen=read(out/"selection/freeze_manifest.json")
    nom=read(out/"baseline_freeze.json")
    load=read(out/"load_dependency/paired_load_summary.json")
    cl=pd.read_csv(out/"closed_loop/paired_metrics.csv")
    bs=pd.read_csv(out/"closed_loop/balance_initial_conditions.csv")
    bs3=pd.read_csv(out/"closed_loop/balance_initial_conditions_3d.csv")
    predict=pd.read_csv(out/"prediction/one_step.csv")
    free=pd.read_csv(out/"prediction/free_running.csv")
    inference=pd.read_csv(out/"selection/cpu_inference.csv")
    axle=pd.read_csv(out/"load_dependency/two_wheel_axle_load.csv").groupby("axle").mean(numeric_only=True)
    oc=pd.read_csv(out/"sensitivity/sensitivity.csv")
    ab=pd.read_csv(out/"identification/feature_history_ablation.csv")
    traditional=pd.read_csv(out/"prediction/traditional_free_running.csv")
    constant=pd.read_csv(out/"prediction/constant_15s.csv")
    testlog=(out/"pytest.txt").read_text(encoding="utf-8")
    tmatch=re.search(r"([0-9]+) passed",testlog)
    passed=int(tmatch.group(1)) if tmatch else 0
    video_manifest=read(root/"media/videos/phase12_2/manifest.json")
    selection_set={k:Path(v).stem for k,v in frozen["checkpoints"].items()}
    kind="A" if frozen["recommended_mode"] in ("A1","A2") else frozen["recommended_mode"]
    choice=frozen["recommended_mode"]
    limits=load_config(PROTOCOL)["thresholds"]

    def one_row(k,group="global",condition="all",split="test",model=None):
        rows=predict[(predict.kind==k)&(predict.model==(model or selection_set[k]))&
                     (predict.split==split)&(predict.group==group)&(predict.condition==condition)]
        return rows.iloc[0] if len(rows) else {"rmse":np.nan,"mae":np.nan,"p95":np.nan}

    def free_row(k,horizon,split="test",limit="clipped"):
        rows=free[(free.kind==k)&(free.model==selection_set[k])&(free.split==split)&(free.scenario=="all")&
                  (free.horizon==horizon)&(free.limit==limit)]
        return rows.iloc[0] if len(rows) else {"rmse":np.nan}

    def physical(scenario,mode,scheme="controller",case="nominal"):
        found=cl[(cl.scenario==scenario)&(cl["mode"]==mode)&(cl.scheme==scheme)&(cl.case==case)]
        return found.iloc[0] if len(found) else None

    selected_test=one_row(kind)["rmse"]
    nominal_persist=one_row(kind,model="persistence")["rmse"]
    zero=constant[(constant.model==selection_set[kind])&(constant.command==0)].iloc[0]
    selected_1s=free_row(kind,50)["rmse"]
    q=physical("ground",choice,"command")
    ideal_drive=physical("ground","ideal","command")
    landing=physical("landing",choice)
    landing_true=physical("landing","true")
    w=physical("wheelie",choice)
    wtrue=physical("wheelie","true")
    spatial=physical("wheelie",choice,case="3d")
    spatial_true=physical("wheelie","true",case="3d")
    spatial_balance=bs3.groupby("mode").success_10s.mean()
    spatial_balance_ok=spatial_balance[choice]>=spatial_balance["true"]-limits["balance_success_gap"]
    spatial_wheelie_ok=(abs(spatial.support_s-spatial_true.support_s)<limits["wheelie_support_s"] and
                       spatial.nonwheel==spatial_true.nonwheel)
    actual_bal=bs[bs["mode"]=="frozen_"+choice].success_10s.mean()
    target_bal=bs[bs["mode"]=="true"].success_10s.mean()
    balance_observed=bool(target_bal>0 and actual_bal>=target_bal-limits["balance_success_gap"])
    landing_ok=(np.isfinite(landing.rear_touch_s) and abs(landing.rear_touch_s-landing_true.rear_touch_s)<=limits["landing_contact_s"]
                and abs(landing.rear_impulse_40ms_Ns/landing_true.rear_impulse_40ms_Ns-1)<=limits["landing_impulse_fraction"])
    wheelie_ok=bool(abs(w.support_s-wtrue.support_s)<limits["wheelie_support_s"] and w.nonwheel==wtrue.nonwheel)
    driving_ok=q.wheel_speed_rmse<ideal_drive.wheel_speed_rmse and q.base_speed_rmse<ideal_drive.base_speed_rmse
    predict_ok=selected_test<min(nominal_persist,limits["one_step_rmse"]) and selected_1s<limits["rollout_50_rmse"]
    ready=bool(frozen["validation_ready"] and driving_ok and balance_observed and spatial_balance_ok and landing_ok and wheelie_ok and predict_ok)
    freeze_label="PPO 环境候选" if ready else "供研究比较的冻结候选"
    notes=[]
    if not frozen["validation_ready"]:notes.append("验证门槛未全部通过")
    if not predict_ok:notes.append("正式持出的单步或 1 s 递推门槛未通过")
    if not driving_ok:notes.append("四轮速度相对 Ideal 的失配未同时下降")
    if not balance_observed:notes.append("配对平衡成功率差超过阈值")
    if not wheelie_ok:notes.append("Planar 动态起立的接触或支撑时间超出公差")
    if not spatial_balance_ok:notes.append("三维初态配对平衡未达到成功率门槛")
    if not spatial_wheelie_ok:notes.append("三维起立支撑时间超出公差")
    if not landing_ok:notes.append("着陆时序或冲量超出公差")
    gate=dict(ready=ready,selected_mode=choice,selected_checkpoint=frozen["checkpoints"][kind],selected_kind=kind,
              selected_test_rmse=float(selected_test),selected_rollout_1s_rmse=float(selected_1s),
              nominal_persistence=float(nominal_persist),validation_ready=frozen["validation_ready"],
              paired_balance_success=float(actual_bal),target_balance_success=float(target_bal),
              driving_ok=bool(driving_ok),wheelie_ok=wheelie_ok,landing_ok=bool(landing_ok),
              prediction_ok=bool(predict_ok),spatial_balance_success=float(spatial_balance[choice]),
              spatial_target_balance_success=float(spatial_balance["true"]),spatial_balance_ok=bool(spatial_balance_ok),
              spatial_wheelie_ok=bool(spatial_wheelie_ok),spatial_wheelie_target_s=float(spatial_true.support_s),
              spatial_wheelie_prediction_s=float(spatial.support_s),reasons=notes,tests_passed=passed,media_count=len(video_manifest))
    write_json(out/"selection/phase12_3_readiness.json",gate)
    conclusion=("正式测试支持从合法双轮初态进入 Phase 12.3 的受限平衡对照。三维起立接管失配仍需单独解决。" if ready else
                "现阶段暂缓进入 Phase 12.3 的正式 PPO 训练。"+("、".join(notes) or "需要补充验收")+"。")
    overview=(f"冻结轮地模型和 WheelPD 后，完成了 True Synthetic 非线性执行器、六类工况采集和 A/B/C 三组历史 SoftSign MLP 辨识。"
              f"正式数据累计 {d['seconds']/60:.2f} min，含 {d['episodes']} 条独立初始化轨迹与 {d['windows']:,} 个四轮时间窗口。"
              f"按验证集冻结 {choice} 为{freeze_label}，其持出单步/1 s 递推 RMSE 为 {selected_test:.3f}/{selected_1s:.3f} rad/s，"
              f"Planar 的 10 s 配对双前轮支撑成功率为 {target_bal:.0%} / {actual_bal:.0%}，三维为 {spatial_balance['true']:.0%} / {spatial_balance[choice]:.0%}。{conclusion}")
    fig=out/"figures"
    def picture(name,caption,reason):
        return fig/f"{name}.png",caption,reason
    table=lambda title,head,rows:(title,head,rows)
    suite=("ideal","true","A1","A2","B","C")
    traditional_1s=traditional[(traditional.scenario=="all")&(traditional.horizon==50)]
    specs=[
        section("第 1 章　研究背景与目标",[
            "Lorentz 等在 Fig. 5A 将历史轮速网络与刚体动力学串联，Fig. 5B 用同一操纵输入比较悬空和落地轮速，Fig. 5C 展示与真实装载机记录的对照。前一阶段的简化四轮平台在相同指令下测得 2.714 rad/s 的悬空与落地轮速 RMSE，提示机械负载会改变可测响应。",
            "本阶段使用合成参考动态和冻结 MuJoCo 模型，测量轮速预测误差与接触、姿态、制动和载荷的一致性。三种学习模型共享下游轮速 PD 与刚体接触。训练标签为执行器时序，传统控制律只生成采集和闭环试验命令。",
            overview],
            figs=[picture("actuator_architecture_history","执行器链路、预测器和控制时钟",
                          "框图给出相同的力矩接口。控制命令与测量转速使用同一控制时刻的采样，物理接触和惯量只在 MuJoCo 引入。")]),
        section("第 2 章　标称机械系统与控制接口",[
            f"实际 MJCF 总质量 {nom['mass']:.1f} kg，整机质心轴高坐标 ({', '.join(f'{v:.5f}' for v in nom['com'])}) m，合成俯仰惯量 {nom['Iyy']:.4f} kg·m²，单轮轴向惯量 {nom['wheel_Iyy']:.5f} kg·m²。平衡倾角 {nom['balance_deg']:.2f}°，车体长 0.60 m、宽 0.35 m，轴距 0.40 m，轮距 0.415 m，轮半径 0.10 m。",
            "轮速上限 24 rad/s，扭矩 ±6 N·m，轮速 PD 为 Kp=0.22、Kd=0.001、测速导数低通 40 ms。控制步 20 ms，每步积分 10 次，名义 2 ms。自动化测试核对了原始 Phase 12.1 MJCF、配置、Robot 和 WheelPD 的字节摘要。",
            "同一跟踪控制律可以生成不同操纵序列。比较保留两种协议，Matched-Command 对每步输入校验散列，Matched-Controller 使用冻结参数从各自状态计算命令。所有轮速只由 MuJoCo 积分得到。"],
            tables=[table("Phase 12.1 基线复核",("项目","已验证值"),
                [("Planar / 3D 连续前轮支撑",f"{nom['previous_results']['front_only_planar_s']:.3f} / {nom['previous_results']['front_only_3d_s']:.3f} s"),
                 ("悬空 / 着地正阶跃 90%",f"{nom['previous_results']['fixture_t90_s']:.3f} / {nom['previous_results']['ground_t90_s']:.3f} s"),
                 ("零力矩 / 零指令冲量",f"{nom['previous_results']['passive_impulse']:.2f} / {nom['previous_results']['zero_command_impulse']:.2f} N·s")])]),
        section("第 3 章　True Synthetic 非线性执行器",[
            "每轮裁剪输入至 [−1,1]，标称 FIFO 延迟 60 ms，独立采用三控制步。分数延迟在相邻样本间做线性插值。死区阈值 0.06，边界连续且保留符号。阀芯等效状态采用 45 ms 一阶零阶保持更新，再经形状系数 1.5 的归一化 tanh。",
            "驱动目标和当前参考符号相反时选 150 ms 换向时间常数。同向增幅采用 75 ms，其余采用 120 ms。零输入通过动态自然回零。运行时四轮参数可分别配置，随机参数在重置时采样并随 FIFO、内部状态和随机数状态保存。",
            "独立响应中验证了延迟三步、饱和上界与三个动态分支。下游轮地负载不进入参考状态方程。此结构用于合成目标辨识，真实液压执行器的可观测性及负载路径需另行标定。"],
            equation="z[k+1]=z[k]+(1−exp(−Δt/Tv))(D(u[k−L])−z[k])                     (1)",
            figs=[picture("synthetic_actuator_response","标称时滞、死区及非对称参考动态",
                          "FIFO 附图记录输入的平移，目标切换和参考过零表现出不同时间尺度。静态映射平滑地限制在 ±24 rad/s。")]),
        section("第 4 章　数据集覆盖与来源",[
            f"独立 pilot 数据 {pilot['core_seconds']/60:.2f} min，共 {pilot['core_episodes']} 条轨迹，用于采样时序及小样本测试。正式归档 {d['core_seconds']/60:.2f} min 的标称数据与 {(d['seconds']-d['core_seconds'])/60:.2f} min 的额外持出工况。",
            "在轨迹层按 70/15/15 的标称时长目标分别采集独立训练、验证和测试集。每条记录有轨迹 ID、split seed、仿真参数、激励、初始状态、终止原因和可训练标志。起立命令的各段幅值和时长在模板附近有限变化，接管控制继续根据各轨迹的物理状态运行。",
            "激励包含阶跃、正弦、斜坡、chirp、PRBS、随机保持、零输入、换向与有界闭环扰动。被动着陆用于冲量诊断，在索引中保留并排除在训练标签之外。"],
            tables=[table("标称数据时长占比",("采集场景","占比"),
                          [(k,f"{v:.1%}") for k,v in d["scenario_shares"].items()])],
            figs=[picture("dataset_coverage","训练、验证与持出轨迹的工况覆盖",
                          "各数据分组按整条轨迹采集，比例为已记录时长。未见激励和参数变体在额外归档中。")]),
        section("数据时序与接触事件",[
            "在 t 读取真实轮速和模拟传感器，输入 u[t] 更新执行器内部参考并用于当前 WheelPD，随后积分到 t+1。50 Hz 记录同时包含轮速 w[t]、下一物理样本 w[t+1]、参考更新前/后值。B 将 t 时刻已知参考和当前命令映射到本步更新参考。",
            "历史索引为 t−87 到 t，每隔三个控制样本提取，跨度 1.74 s。初始化采用零命令历史和重复的初始测量，C 同样重复初始 IMU 值。短时起立的早期样本进入训练，历史从各自 episode 的初始化生成。",
            "模拟 IMU 使用体轴角速度和后向差分比力，包含重力投影。载荷、真实接触、隐藏参考和机械参数分别记录。接触冲击使用 500 Hz 子步力及几何接触事件，神经网络训练样本保持 50 Hz。"],
            figs=[picture("data_distribution","训练样本的幅值、低速和姿态分布",
                          "死区附近和零指令覆盖避免了只以大幅输入拟合。坐标纵轴为计数，使用对数刻度显示低频样本。"),
                  picture("data_contact_events","按采集工况统计后轴接触切换",
                          "接触边沿来自法向承载记录。每条轨迹可出现多个事件，事件数量与独立轨迹数量分别统计。")]),
        section("第 5 章　共享参数 SoftSign MLP",[
            "A 用操纵指令与当前及历史实际轮速，预测下一实际轮速。B 的目标为合成内部速度参考，部署时使用自身历史输出。C 在 A 基础上加入历史俯仰、俯仰速率和纵向模拟比力，采用可测负载代理，运行时不读取真实力或隐藏目标。",
            "四个车轮共享网络权重，独立提供各轮指令及轮速。A、B 每轮 60 输入，C 每轮 150 输入，各自三层 32 单元 SoftSign 隐层并线性输出一个速度。标准化均值、方差从训练集计算并随权重保存。",
            "三组网络种子为 42、73、2026。训练使用 Adam、单步 MSE、0.001 初始学习率，分层比较 5 步/10 步递推微调、1/10/30 点窗口和负载观测组合。每个 epoch 随机抽取约 10.8 万轮级样本，记录训练 episode 哈希及已更新轮数。"],
            tables=[table("冻结模型属性",("族","历史输入","输出","冻结版本"),
                [("A","60 维命令和实测速度","实测速度",selection_set["A"]),
                 ("B","60 维命令和内部参考","内部参考",selection_set["B"]),
                 ("C","150 维含模拟 IMU","实测速度",selection_set["C"])])],
            figs=[picture("training_seed_curves","训练与验证曲线",
                          "验证在独立轨迹上进行。曲线只在各自目标和标准化口径下解释，不以 A 与 B 的监督误差直接排名。")]),
        section("第 6 章　单步与自由滚动预测",[
            "单步从真实历史预测下一样本。自由滚动只用初始合法历史，从第一步后用预测值替换目标历史。C 的独立预测日志中 IMU 沿用持出记录，属于条件自由滚动。MuJoCo 闭环测试用各自真实状态产生模拟 IMU。",
            "固定分母 24 rad/s 计算 NRMSE。持出评估包含 20 ms、100 ms、200 ms、500 ms、1 s、5 s、10 s。候选使用独立验证集选择，世界状态误差直接以相同的轮速、车体速度、姿态和轮地力测量。",
            "对照包括常值延续、理想映射及用同目标同训练数据拟合的 FOPDT。自由滚动保留原始预测和限幅后的两条时序，恒定指令 15 s 检查零漂和末段偏差。长时预测只使用能覆盖对应时长的轨迹，样本组成随预测时域变化。"],
            tables=[table("三个冻结网络的标称持出结果，rad/s",("模型","MAE","RMSE","P95","Persistence","1 s R","10 s R"),
                [(k,fmt(one_row(k)["mae"]),fmt(one_row(k)["rmse"]),fmt(one_row(k)["p95"]),
                  fmt(one_row(k,model="persistence")["rmse"]),fmt(free_row(k,50)["rmse"]),fmt(free_row(k,500)["rmse"]))
                 for k in selection_set]),
                table("传统预测基线 1 s 自由递推",("目标","方法","RMSE rad/s"),
                      [(x.kind,x.method,fmt(x.rmse)) for x in traditional_1s.itertuples()])],
            figs=[picture("free_running_horizons","不同预测时域的 RMSE",
                          "短时单步误差和长时累积误差衡量不同性质。含和不含限幅的结果均保留，解读时同时核对恒定指令偏置。")]),
        section("低速、换向与接触条件误差",[
            "低速以标签绝对值小于 1 rad/s 定义。死区附近以指令绝对值 0.045 至 0.075 定义。换向在命令符号穿零后的六个控制点计入，载荷前后变化以接触边沿附近窗口统计。",
            "机械摩擦与软接触导致加载和悬空车轮的后续速度不同，尤其在起立掉载和着陆附近。B 的标签为模型内部参考，在相同命令下不受接触载荷直接驱动。"],
            tables=[table("按条件划分的单步 RMSE，rad/s",("条件","A","B","C"),
                [(label,*[fmt(one_row(k,group,condition)["rmse"]) for k in selection_set])
                 for label,group,condition in (("低速","speed","low"),("换向","event","reversal"),
                   ("死区附近","event","near_deadzone"),("接触变化","event","contact_change"),
                   ("承载轮","contact","loaded"),("未承载轮","contact","unloaded"),
                   ("前 1.74 s","time","first_1.74s"))])],
            figs=[picture("prediction_examples","实际轨迹的教师强制与自由递推",
                          "曲线用完整时钟画出低速、翻转和周期响应。分布总体误差见 CSV，示例不用于模型选择。")]),
        section("第 7 章　轮速的负载相关性",[
            f"匹配输入下，True Synthetic 悬空与着地的内部参考 RMSE 为 {load['true']['wheel_ref_rmse']:.6f} rad/s，实际轮速 RMSE 为 {load['true']['wheel_speed_rmse']:.3f} rad/s。内部参考相同由结构决定。实际轮速仍经过轮速 PD 并受车体惯量和轮地力影响。",
            f"双轮持续支撑期间，持出前轮的平均法向载荷约 {axle.loc['front_loaded','normal_N']:.1f} N/轮，后轮约 {axle.loc['rear_air','normal_N']:.1f} N/轮。参考与后续实测速 RMSE 分别为 {axle.loc['front_loaded','reference_speed_rmse']:.3f} / {axle.loc['rear_air','reference_speed_rmse']:.3f} rad/s。",
            "已开展仅悬空、仅四轮、悬空加四轮及全工况训练的跨接触对照。对实际轮速残差按实际法向力分箱，并计算其与滚动扭矩及 IMU 代理的相关性。相关性用于形成误差假设，机械负载因果效应主要由等输入对照来检验。"],
            figs=[picture("load_matched_command","相同输入下的参考、实际速度、力矩和姿态",
                          "参考重合而实际响应分叉，验证了该合成模型内部动力链和真实负载之间的可分离结构。")]),
        section("负载代理与历史消融",[
            "有界增量控制和触地变化可同时改变俯仰、纵向加速度和扭矩，所以用统一训练、验证划分比较 IMU 特征，而把法向力只用于诊断。单轮网络的共享权重在每轮相同的归一化下评估，模型预测能否改善闭环通过各自真实 IMU 的对照另行判断。",
            "消融统一 22 epoch、相同采样预算。实际采集的多工况窗口直接配对，避免把网络容量或增加训练数据解释成特征效应。跨工况对照按来源控制采样预算，使用同一验证规则。"],
            tables=[table("历史与负载特征消融",("族","历史点","附加观测","实测轮速 RMSE rad/s"),
               [(x.kind,str(x.history),str(x.features) if pd.notna(x.features) else "—",fmt(x.rmse))
                for x in ab[ab.split=="test"].itertuples()])],
            figs=[picture("residual_load_proxies","A 模型残差与载荷诊断变量",
                         "图中每个点来自同一控制步的预测残差及实际诊断量。真实法向力未作为任何部署候选的输入。")]),
        section("第 8 章　物理闭环与四轮行驶",[
            "闭环以相同初始状态、积分步和 WheelPD 比较 Ideal、True、A1、A2、B、C。A1 从自身预测更新速度历史，A2 使用已积分产生的当前速度，C 同时更新可测 IMU。",
            "左/右差动在三维模型执行，纵向双轮平衡与着陆用 Planar 主矩阵。三维动态起立另有对照。局部反馈在开发阶段根据上一阶段线性化和加扩展的名义阀芯、参考、FIFO 估计状态推导，并在验证前冻结。",
            f"标称同指令四轮匹配，所选 {choice} 的轮速/车速 RMSE 为 {q.wheel_speed_rmse:.3f} rad/s 和 {q.base_speed_rmse:.3f} m/s。Ideal 对同一 True Synthetic 参考轨迹的误差为 {ideal_drive.wheel_speed_rmse:.3f} rad/s 和 {ideal_drive.base_speed_rmse:.3f} m/s。"],
            tables=[table("同指令四轮行驶与 True Synthetic 的失配",("后端","轮速 RMSE rad/s","车速 RMSE m/s","俯仰 RMSE °"),
                [(mode,*[fmt(physical("ground",mode,"command")[k]) for k in
                          ("wheel_speed_rmse","base_speed_rmse","pitch_rmse_against_true")]) for mode in suite])],
            figs=[picture("closed_loop_ground","四轮行驶的速度、力矩、姿态与轴荷",
                          "相同驱动命令经过不同后端形成不同内部参考。轮速映射同时影响车体速度和轮地反力。")]),
        section("双前轮支撑与配对初始条件",[
            "每个网络种子使用 20 组共同初始条件，包含标称姿态、±1°、±3°、初始角速度、纵向速度及末三组明确记录的短暂外力扰动。判据为连续双前轮支撑至少 10 s 且无车体触地。原始 λ、PD、驱动力限幅在各后端一致。",
            f"标称目标的配对 10 s 成功率为 {target_bal:.0%}，冻结 {choice} 为 {actual_bal:.0%}。三维共同初态成功率为 {spatial_balance['true']:.0%}/{spatial_balance[choice]:.0%}。另从 Planar +1° 初态做 30 s 延长试验。发生失稳时日志记录触地或支撑丢失的时刻，保留该结果参与成功率计算。",
            "上层延迟补偿反馈用实际姿态和速度重建命令历史的名义驱动动态，对所有驱动后端使用相同参数。它向执行器发出归一化操纵量。"],
            tables=[table("配对 10 s 平衡验收及 30 s 扩展",("后端","10 s 成功率","配对次数","30 s 支撑 s"),
                   [(m,f"{g.success_10s.mean():.0%}",str(len(g)),
                     fmt(pd.read_csv(out/"closed_loop/balance_30s.csv").set_index("mode").support_s.get(
                         m.removeprefix("frozen_"),np.nan))) for m,g in bs.groupby("mode")])],
            figs=[picture("two_wheel_balance_comparison_snapshot","双前轮平衡仿真同步截图",
                         "三列使用重放的真实积分状态。图内速度、姿态、参考和轴荷从同一日志时刻读取。")]),
        section("动态起立与稳定接管",[
            "保持原始力矩与机械约束。开发时先测试了上一阶段的两段时序，再在有界幅值内搜索三段命令。冻结参考在 +0.90 持续 13 个控制步、−1.00 持续 12 步、0.00 持续 21 步后接管，所有后端执行同一时序与反馈参数。",
            f"True Synthetic/冻结 {choice} 在标称 Planar matched-controller 的最长支撑为 {wtrue.support_s:.3f}/{w.support_s:.3f} s，"
            f"最大 pitch 为 {wtrue.pitch_max_deg:.2f}°/{w.pitch_max_deg:.2f}°，单轮峰值力矩 {wtrue.peak_torque_Nm:.2f}/{w.peak_torque_Nm:.2f} N·m。"
            f"后轮首次净空时刻为 {fmt(wtrue.first_rear_clear_s)}/{fmt(w.first_rear_clear_s)} s。",
            f"三维 True Synthetic 和冻结 {choice} 最长前轮支撑为 {spatial_true.support_s:.2f}/{spatial.support_s:.2f} s。"
            "该次分歧以俯仰回落和后轮净空丢失为主，日志中的横滚和偏航变化很小。三维起立接管仍需研究，在接近静止平衡点的三维试验中另行测量了成功率。"],
            tables=[table("标称起立的接触和能量",("后端","最长支撑 s","最大 pitch °","接管 pitch °","车体接触"),
              [(m,fmt(r.support_s),fmt(r.pitch_max_deg,2),fmt(r.switch_pitch_deg,2),("是" if r.nonwheel else "否"))
               for m in suite for r in [physical("wheelie",m)]])],
            figs=[picture("dynamic_wheelie_comparison_snapshot","起立环节同步 MuJoCo 截图",
                          "同轴时钟让初始动作后各后端的俯仰和后轮净空可直接比较，失败轨迹也提供完整视频。")]),
        section("着陆接触与冲击测量",[
            "所有后端从 +18°、−25°/s 的合法双轮构型出发，比较零指令与有界主动制动。零力矩被动落地另作物理诊断。接触力来自 500 Hz 的非下采样 MuJoCo 子步日志，40 ms 冲量含接触后轴荷。",
            f"True Synthetic 的零指令后轮触地时间 {fmt(landing_true.rear_touch_s)} s，冲量 {fmt(landing_true.rear_impulse_40ms_Ns,2)} N·s。"
            f"冻结 {choice} 对应为 {fmt(landing.rear_touch_s)} s、{fmt(landing.rear_impulse_40ms_Ns,2)} N·s。接触峰值差与前轮反弹、车体竖向加速度一同评价。",
            "额外使用 1、2、4 ms 积分步比较峰值敏感性。所有接触冲量用对应步长求和。后轮触地前速度与积分冲量评估比只保留单一峰值更充分。"],
            equation="Jrear = Σ Fz,rear(t) Δt，评估区间为首次触地后的 40 ms。                   (2)",
            tables=[table("零指令着陆，500 Hz 接触采样",("后端","触地 s","峰值 N","40 ms 冲量 N·s","前轮反弹"),
                [(m,fmt(r.rear_touch_s),fmt(r.rear_peak_N,0),fmt(r.rear_impulse_40ms_Ns,2),"是" if r.front_rebound else "否")
                 for m in suite for r in [physical("landing",m)]])],
            figs=[picture("closed_loop_landing","后轮作用力、前轮反弹与车体加速度",
                          "接触力时序采用积分频率，保留峰值与窄冲击。不同执行器即使输入同为零，也会产生不同主动制动。")]),
        section("第 9 章　分布外测试与参数扰动",[
            f"额外测试包含未见高频 chirp、随机保持和阶跃幅值，含负载、配重、摩擦变化的机械集，左右轮延迟及死区变化的执行器集，以及独立接触转换集。物理扫参产生 {len(oc)} 组配对结果。",
            "参数扫描逐一改变延迟、死区、阀芯/升速/降速时间常数及机械负载。质量改变同步缩放惯量；配重改变重新计算刚体合成性质。联合组评估较长时滞加死区、质量增加加慢响应、左右不对称与低摩擦时延。",
            "扫描输出量为已冻结模型相对变更目标的失配。由于固定网络没有隐藏参数输入，标称拟合可行性与参数分布外性能分别记录。"],
            tables=[table("独立持出条件单步 RMSE，rad/s",("工况","A","B","C"),
                         [(key,*[fmt(one_row(k,split=key)["rmse"]) for k in selection_set])
                          for key in ("test","excitation","mechanical","actuator","transition")])],
            figs=[picture("sensitivity_sweep","代表性连续参数扫描",
                         "比较变更目标与冻结模型，有助于确定下一阶段可以纳入对照的变化范围。测试结果只用于揭示敏感性。")]),
        section("第 10 章　与原论文 Figure 5 的关系",[
            "复现采用 Figure 5A 的命令历史、速度预测、PD 与刚体链路。A 是最接近 SSL 方法的对照，A1 和 A2 的历史更新为本项目实现。作者版公开了 30 个点、stride 3、50 Hz、三层 SoftSign、MSE 与 Adam，历史递推部署细节仍需独立核验。",
            "B 解耦合成参考与机械负载，依赖训练时的内部参考标签。C 使用模拟可测信号。SMB 在原论文补充直接估计扭矩，与本项目速度参考控制路径不同。",
            "本轮重试 Dryad。DOI 资料和官方元数据可读，归档下载仍受访问控制或传输限制，具体 HTTP 状态见下载日志。作者的 107 min 与约 0.24 s 整体滞后是论文报告量，未用于本项目联合拟合及真实数据重绘。"],
            figs=[picture("actuator_architecture_history","原论文方法与项目扩展",
                          "时间索引将 60 ms 历史采样间距和 20 ms 预测周期分别标出。模拟装置与真实装载机的结构和量级各自独立。")]),
        section("第 11 章　模型冻结与共同物理比较",[
            f"依据独立验证数据与开发工况物理试验，冻结 {choice}（{selection_set[kind]}）作为{freeze_label}。选择考察各自目标下的低速、单步、递推和常值漂移，再在共同实测轮速、车速、姿态和接触量下比较。",
            f"验收时使用单步 0.48 rad/s、1 s 1.20 rad/s、10 s 配对成功率差 15 个百分点、起立支撑差 0.5 s、着陆时差 35 ms、冲量差 20% 等门槛。{conclusion}",
            f"零指令 15 s 自由递推的末 1 s 平均参考为 {zero.final_mean:+.3f} rad/s，末两秒的均值变化 {zero.tail_change:+.5f} rad/s。"
            "稳态偏置在本轮门槛内，仍可能驱动低速闭环进行小幅纠偏。",
            "权重文件、标准化、阵列排列、训练随机种子、训练/验证数据内容摘要和初始化协议已写入冻结包。可通过联合保存和恢复接口重放参考与物理轨迹。"],
            tables=[table("验证阶段的候选状态",("后端","预测","行驶","平衡","起立","着陆","共同物理得分"),
                [(x["mode"],*["通过" if x[k] else "未过" for k in
                  ("prediction_ok","drive_ok","balance_ok","wheelie_ok","impact_ok")],fmt(x["common_physics_score"],3))
                 for x in frozen["ranking"]])]),
        section("第 12 章　Phase 12.3 接口与计划",[
            "现有 Robot 仍使用 reset/step/get_state/set_state 执行器接口。模式支持 ideal、true、learned_measured、learned_measured_predicted、learned_reference 和 learned_load_aware。位置、实际接触力、CoM 和隐藏执行器参数保留在诊断层。",
            "策略候选观测包括俯仰、横滚和角速度、编码器轮速、模拟 IMU、上一动作、因果命令历史和高层速度/方向目标。动作沿用归一化左右差动。初始化需从合法双轮姿态提取独立初态和有记录的历史填充。",
            "建议使用 True 与冻结 Learned 配对对照，Ideal 用于机械基准。初始训练场景限定在已验证的合法双前轮姿态和有界扰动范围，评价角速度、横滚、轮速、接触保持和力矩饱和。三维起立状态分布暂不作为训练初始分布。",
            conclusion],
            tables=[table("四轮批量 CPU 前向时间，ms",("模型","1 环境","8 环境","16 环境","32 环境"),
                [(k,*[fmt(f.set_index("environments").median_ms.loc[n],4) for n in (1,8,16,32)])
                 for k,f in inference.groupby("kind")])]),
        section("附录 A　数据与复现实验指引",[
            "conda activate mujoco_learn。运行 python run_phase12_2.py --quick 验证短流程，python run_phase12_2.py --full --skip-data 执行包括训练、配对实验、渲染和报告的完整流程。",
            "各 stage 可单独运行。--case 指定独立物理实验，保留正式矩阵；--data-seed 指定采集种子偏移；--resume 指定同构检查点；--workspace 创建单独产物根目录。网络学习参数与阶段时间规格见 configs/phase12_2/evaluation_protocol.yaml。",
            f"自动化测试命令 python -m pytest -q，共 {passed} 项通过。生成 {len(video_manifest)} 段核验帧数的同屏 MP4。每个视频保存仿真时钟、画面比、初态、权重摘要和对应日志。"],
            tables=[table("主要运行证据",("证据","项目内路径"),
                [("数据覆盖","results/phase12_2/data_audit/coverage.csv"),
                ("单步与递推","results/phase12_2/prediction"),
                ("验证冻结包","results/phase12_2/selection/freeze_manifest.json"),
                ("配对矩阵","results/phase12_2/closed_loop/paired_metrics.csv"),
                ("同屏视频","media/videos/phase12_2/manifest.json")])]),
        section("附录 B　数据局限与阶段边界",[
            "固定轮胎圆柱和软接触限制了峰值力对实机的解释。物理随机化只在诊断和配对测试使用。当前合成时滞和常数的数值量级来自研究设计，其相位滞后需在目标设备重新测量。",
            "A 和 C 的实测轮速目标已经包含刚体负载效应，再作为内部参考闭环可能重复体现该动态。B 能更自然地拟合合成参考，但真实设备是否可获得此信号未知。条件 IMU 滚动误差只在所记录的外部传感器序列下有效。",
            "当前未训练 PPO、行为克隆或残差策略。之后的任何技能训练应在已通过相应闭环验收的配置上进行，并保留独立物理验证。"],
            figs=[picture("actuator_suspended_comparison_snapshot","悬空同屏测试的初期瞬态",
                         "该画面仅用相同条件展示轮速动态差异，着地和双轮结论依赖对应接触日志。"),
                  picture("spatial_wheelie_comparison_snapshot","三维起立接管后同屏截图",
                        "标称 True Synthetic 保持明显后轮净空。右侧 B 模型后轮已接近地面，姿态失配揭示了接管边界。")]),
    ]
    return overview,specs,gate


def md_section(entry,out,counts):
    m=["## "+entry["title"],*entry["text"]]
    if entry["equation"]:
        m.append(entry["equation"])
    for title,header,rows in entry["tables"]:
        counts[0]+=1
        m.append(f"**表 {counts[0]}　{title}**\n\n"+"\n".join("| "+" | ".join(map(str,r))+" |"
                 for r in [header,["---"]*len(header),*rows]))
    for path,title,reason in entry["figs"]:
        if not path.exists():
            continue
        counts[1]+=1
        relative=Path(os.path.relpath(path,out)).as_posix()
        m.extend([f"![图 {counts[1]} {title}]({relative})",f"**图 {counts[1]}　{title}**",reason])
    return "\n\n".join(m)


def word(path,summary,sections):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm,Pt,RGBColor

    d=Document()
    d.core_properties.title=TITLE+"——"+SUBTITLE
    d.core_properties.author="Wheelie Robot RL"
    page=d.sections[0]
    page.page_width,page.page_height=Cm(21),Cm(29.7)
    page.top_margin,page.bottom_margin=Cm(2.0),Cm(1.8)
    page.left_margin,page.right_margin=Cm(2.05),Cm(2.05)
    page.different_first_page_header_footer=True
    for key,size,color,font_name in (("Normal",10.25,"202E3A","宋体"),("Title",24,"173450","微软雅黑"),
        ("Subtitle",13,"475E73","微软雅黑"),("Heading 1",19,"173450","微软雅黑"),
        ("Heading 2",13,"173450","微软雅黑"),("Caption",9.15,"465E73","微软雅黑"),
        ("Header",8.5,"526D83","微软雅黑"),("Footer",8.5,"526D83","微软雅黑")):
        st=d.styles[key]
        st.font.name="Aptos"
        st.font.size=Pt(size)
        st.font.color.rgb=RGBColor.from_string(color)
        st.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"),font_name)
    title_properties=d.styles["Title"].element.get_or_add_pPr()
    for border in title_properties.findall(qn("w:pBdr")):
        title_properties.remove(border)
    d.styles["Subtitle"].font.italic=False
    d.styles["Normal"].paragraph_format.line_spacing=1.25
    d.styles["Normal"].paragraph_format.space_after=Pt(7)
    d.styles["Caption"].paragraph_format.keep_with_next=True
    d.styles["Heading 1"].paragraph_format.space_after=Pt(14)
    page.header.paragraphs[0].text="WHEELIE ROBOT RL      /      PHASE 12.2                               非线性执行器辨识"
    footer=page.footer.paragraphs[0]
    footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("Wheelie Robot RL   /   ")
    field(footer,"PAGE","1")
    d.add_paragraph("科研技术报告  /  PHASE 12.2",style="Subtitle").paragraph_format.space_before=Pt(90)
    d.add_paragraph("基于学习型执行器的\n四轮机器人动态平衡控制研究",style="Title")
    d.add_paragraph(SUBTITLE,style="Subtitle")
    d.add_paragraph("Wheelie Robot RL\n2026 年 11 月 26 日").paragraph_format.space_before=Pt(85)
    d.add_page_break()
    d.add_heading("摘要",1)
    d.add_paragraph(summary)
    d.add_paragraph("关键词　非线性执行器、四轮机器人、系统辨识、SoftSign、自由滚动、轮地接触。")
    d.add_heading("研究范围",2)
    d.add_paragraph("目标系统是冻结四轮 MuJoCo 模型加三段非线性参考动态，训练对象为监督式速度预测器。研究覆盖对照驱动、双前轮平衡、动态起立、着陆接触与参数扰动。")
    d.add_page_break()
    d.add_heading("目录",1)
    names=[entry["title"] for entry in sections]+["参考文献"]
    for i,name in enumerate(names,1):
        pp=d.add_paragraph()
        pp.paragraph_format.space_after=Pt(4)
        pp.paragraph_format.tab_stops.add_tab_stop(Cm(16.72),WD_TAB_ALIGNMENT.RIGHT,WD_TAB_LEADER.DOTS)
        pp.add_run(name+"\t")
        field(pp,f"PAGEREF sec{i}",str(i+3))
    nt=nf=0
    for i,entry in enumerate([*sections,{"title":"参考文献","text":[f"[{k}] {r}" for k,r in enumerate(REFERENCES,1)],"tables":[],"figs":[]}],1):
        d.add_page_break()
        heading=d.add_heading(entry["title"],1)
        mark,end=OxmlElement("w:bookmarkStart"),OxmlElement("w:bookmarkEnd")
        mark.set(qn("w:id"),str(i))
        mark.set(qn("w:name"),f"sec{i}")
        end.set(qn("w:id"),str(i))
        heading._p.insert(0,mark)
        heading._p.append(end)
        for text in entry["text"]:
            p=d.add_paragraph(text)
            p.paragraph_format.first_line_indent=Cm(.68) if i<=len(sections) else Cm(0)
        if entry.get("equation"):
            p=d.add_paragraph(entry["equation"])
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        for title,head,rows in entry["tables"]:
            nt+=1
            d.add_paragraph(f"表 {nt}　{title}","Caption")
            t=d.add_table(rows=0,cols=len(head))
            t.style="Light Shading Accent 1"
            for j,values in enumerate([head,*rows]):
                row=t.add_row()
                for cell,val in zip(row.cells,values):
                    cell.text=str(val)
                    p=cell.paragraphs[0]
                    p.paragraph_format.space_after=Pt(1)
                    p.paragraph_format.space_before=Pt(2)
                    for run in p.runs:
                        run.font.size=Pt(8.8)
                        run.bold=j==0
        for path_f,title,reason in entry["figs"]:
            if not path_f.exists():
                continue
            nf+=1
            p=d.add_paragraph()
            p.paragraph_format.keep_with_next=True
            p.paragraph_format.space_before=Pt(6)
            p.paragraph_format.space_after=Pt(1)
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            from PIL import Image
            with Image.open(path_f) as im:
                width=min(15.9,(10.25 if len(entry["figs"])==1 else 6.5)*im.width/im.height)
            pic=p.add_run().add_picture(str(path_f),width=Cm(width))
            pic._inline.docPr.set("descr",title)
            cap=d.add_paragraph(f"图 {nf}　{title}","Caption")
            cap.alignment=WD_ALIGN_PARAGRAPH.CENTER
            d.add_paragraph(reason)
    settings=d.settings.element
    update=OxmlElement("w:updateFields")
    update.set(qn("w:val"),"true")
    settings.append(update)
    d.save(path)
    reopened=Document(path)
    assert len(reopened.inline_shapes)==nf
    return nf


def reports(root,out):
    report=root/"reports"
    report.mkdir(parents=True,exist_ok=True)
    overview,sections,gate=experiment_summary(root,out)
    counts=[0,0]
    md=[md_section(s,report,counts) for s in sections]
    final="\n\n".join([f"# {TITLE}——{SUBTITLE}","## 摘要",overview,*md,
                       "## 参考文献\n\n"+"\n\n".join(f"{i}. {x}" for i,x in enumerate(REFERENCES,1))])
    (report/"PHASE12_2_FINAL_REPORT.md").write_text(final+"\n",encoding="utf-8")
    docs={
        "BASELINE_AUDIT":("机械及控制基线", [1]),
        "TRUE_ACTUATOR_VALIDATION":("合成执行器验证", [2]),
        "DATASET_AUDIT":("辨识数据集审计", [3,4]),
        "IDENTIFICATION_REPORT":("执行器预测与辨识", [5,6,7]),
        "LOAD_DEPENDENCY_REPORT":("载荷相关性分析", [8,9]),
        "CLOSED_LOOP_REPORT":("执行器闭环验证", [10,11,12,13,14]),
        "MODEL_SELECTION":("执行器冻结与准备度", [16,17]),
    }
    for suffix,(title,section_ids) in docs.items():
        target=report/f"PHASE12_2_{suffix}.md"
        target.write_text(f"# Phase 12.2 {title}\n\n"+"\n\n".join(md[z] for z in section_ids)+"\n",encoding="utf-8")
    (report/"NEXT_STAGE_PHASE12_3.md").write_text("# Phase 12.3 双前轮平衡计划\n\n"+md[17]+"\n",encoding="utf-8")
    (report/"PHASE12_2_TEST_REPORT.md").write_text("# Phase 12.2 测试记录\n\n"
        +"运行 python -m pytest -q。Phase 12.1 的测试与本阶段执行器、时序、分割、闭环和视频时基用例共同执行。\n\n"
        +" ```text\n"+(out/"pytest.txt").read_text(encoding="utf-8")+"```\n",encoding="utf-8")
    pictures=word(report/WORD,overview,sections)
    print(f"Phase 12.2 Word document: {pictures} embedded research figures",flush=True)
    return gate
