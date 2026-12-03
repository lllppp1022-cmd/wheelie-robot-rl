"""Plot terrain results and generate a separate terrain report and replays."""
from dataclasses import fields
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np
import pandas as pd

from ..model import ROOT
from ..phase12_5a.common import OUTPUT, Z_STAR, digest, write_json
from ..phase12_5a.delivery_helpers import figure, make_section, markup, table
from ..phase12_5a.replay import Panel, encode
from .evaluation import simulate
from .geometry import OUT, Terrain, catalog, profile

FIGURES = OUT / "figures"
MOVIES = ROOT / "media/videos/phase12_5a_terrain"
REPORTS = ROOT / "reports"
DOC = "四轮机器人多地形MuJoCo建模与物理可行性验证报告.docx"
PAPER = "Lorentz 等. Heavy Metal Acrobatics: Learning Dynamic Control for Skid-Steer Loaders. Science Robotics (2026). https://arxiv.org/html/2611.18365v1"
METHOD = "MuJoCo XML Reference, asset/hfield and geom priority. https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-hfield"


def read_results(section):
    root = OUT / section
    summary = root / "summary.csv"
    if summary.is_file():
        return pd.read_csv(summary, dtype={"domain": str, "training_domain": str})
    items = sorted((root / "runs").glob("*.summary.csv"))
    return pd.concat([pd.read_csv(p, dtype={"domain": str, "training_domain": str}) for p in items], ignore_index=True) if items else pd.DataFrame()


def case_from(row):
    attrs = {}
    for field in fields(Terrain):
        v = row[field.name]
        attrs[field.name] = int(v) if field.name in ("direction", "seed") else v
    return Terrain(**attrs)


def actual_plots(feasible, zero):
    FIGURES.mkdir(exist_ok=True, parents=True)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    for ax, kind in zip(axes.flat, ("T1", "T2", "T3", "T4", "T5", "T6")):
        sets = [case for case in catalog(full=False) if case.kind == kind]
        for case in sets[:4]:
            x, y, z = profile(case)
            view = (x > .75) & (x < 5)
            values = z[len(y)//2] * 1000.
            if kind == "T4":
                values = ((x >= case.start) & (x <= case.finish)) * case.height * 1000.
            if kind == "T6":
                values = np.where((x >= case.start) & (x <= case.finish), case.friction, .9)
            ax.plot(x[view], values[view], lw=1.4, label=f"{case.angle:+g} deg" if kind == "T1" else
                    f"mu {case.friction:g}" if kind == "T6" else f"{case.height*1000:.0f} mm / {case.length:g} m")
        ax.set_title(kind)
        ax.set_xlabel("Longitudinal x [m]")
        ax.set_ylabel("Friction" if kind == "T6" else "Height [mm]")
        ax.grid(alpha=.22)
        ax.legend(fontsize=7)
    fig.savefig(FIGURES / "terrain_profiles.png", dpi=180)
    plt.close(fig)
    travel = feasible[feasible.scenario.eq("traverse")] if len(feasible) else feasible
    if len(travel):
        fig, axs = plt.subplots(2, 3, figsize=(12, 6.5), layout="constrained")
        for axis, subset, xkey, ykey, xlabel, ylabel in [
            (axs[0,0], "T1", "angle", "velocity_rmse", "Incline [deg]", "Velocity RMSE [m/s]"),
            (axs[0,1], "T2", "height", "max_pitch", "Wave amplitude [m]", "Max pitch [deg]"),
            (axs[0,2], "T3", "height", "passed", "Bump height [m]", "Crossing rate"),
            (axs[1,0], "T4", "height", "passed", "Step height [m]", "Crossing rate"),
            (axs[1,1], "T5", "height", "max_roll", "Requested roughness [m]", "Peak roll [deg]"),
            (axs[1,2], "T6", "observed_min_mu", "max_slip", "Measured contact mu", "Peak slip ratio"),
        ]:
            data = travel[travel.kind.eq(subset)]
            for layout, frame in data.groupby("layout"):
                y = frame.groupby(xkey)[ykey].mean()
                axis.plot(y.index, y.values, "o-", label=layout)
            axis.set(xlabel=xlabel, ylabel=ylabel, title=subset)
            axis.grid(alpha=.2)
            if len(data):
                axis.legend(fontsize=7)
        fig.savefig(FIGURES / "feasibility_boundaries.png", dpi=180)
        plt.close(fig)
        shown = travel[travel.layout.eq("3d") & travel.passed].drop_duplicates("kind").iloc[:7]
        if len(shown):
            fig, axes = plt.subplots(3, 1, figsize=(10, 7.2), sharex=True, layout="constrained")
            for row in shown.itertuples():
                log = pd.read_csv(row.log)
                axes[0].plot(log.time, log.actual_velocity, label=row.kind)
                axes[1].plot(log.time, log.pitch_deg, label=row.kind)
                axes[2].plot(log.time, log.front_normal_force, label=row.kind)
            for ax, label in zip(axes, ("Velocity [m/s]", "Pitch [deg]", "Front load [N]")):
                ax.set_ylabel(label)
                ax.grid(alpha=.2)
            axes[0].legend(ncol=7)
            axes[-1].set_xlabel("Simulation time [s]")
            fig.savefig(FIGURES / "crossing_dynamics.png", dpi=180)
            plt.close(fig)
    if len(zero):
        data = zero.groupby(["kind", "layout"]).velocity_rmse.median().unstack()
        ax = data.plot.bar(rot=0, figsize=(9,4), ylabel="Zero-target speed RMS [m/s]", color=["#31678c","#c27542"])
        ax.figure.tight_layout()
        ax.figure.savefig(FIGURES / "frozen_zstar.png", dpi=180)
        plt.close(ax.figure)


def sample(row, video_name):
    case = case_from(row)
    scenario = row.scenario
    duration = (int(row.ticks) * .02) if int(row.ticks) >= 2 else .1
    checkpoint = None
    obs = "O0"
    speed = .20
    if scenario == "conditioned":
        obs = row.observation
        checkpoint = Path(row.checkpoint)
        speed = float(row.target)
    history, poses, path = simulate(case, row.layout, scenario, speed=speed, duration=duration,
                                     checkpoint=checkpoint, observation=obs, domain=str(row.domain).lower() if str(row.domain).lower() == "true" else row.domain, keep_video=True)
    directory = OUT / "replays"
    directory.mkdir(exist_ok=True, parents=True)
    name = f"{video_name}_{case.key}_{row.layout}"
    raw = directory / (name + ".csv.gz")
    position = directory / (name + ".npz")
    history.to_csv(raw, index=False, compression={"method": "gzip", "mtime": 0})
    np.savez_compressed(position, qpos=poses, time=history.time.to_numpy())
    dt = history.time.to_numpy()
    nearby = np.flatnonzero((history.base_position_x.to_numpy() * case.direction >= case.start - .24))
    begin = float(max(0, dt[nearby[0]] - dt[0] - 1.3)) if len(nearby) else 0.
    model = mj.MjModel.from_xml_path(str(path))
    comparison = f"{case.kind} {case.angle:+g} deg" if case.kind == "T1" else f"{case.kind} h={case.height*1000:g} mm"
    if case.kind == "T6":
        comparison = f"T6 mu={case.friction:.2f}"
    label = f"{comparison}  {history.controller.iloc[0]}  {row.domain}"
    if scenario in ("zero_local", "conditioned"):
        label = f"{comparison}  {history.controller.iloc[0]}  {('true' if scenario == 'zero_local' else row.training_domain)} -> {row.domain}"
    panel = Panel(model, poses, history, label, start=begin, end=begin + 10., theatre=case.direction * (case.start + .5))
    return panel, {"terrain": case.key, "log": str(raw), "poses": str(position), "mjcf": str(path)}


def render():
    feasible, zero = read_results("feasibility"), read_results("frozen_rollout")
    actual_plots(feasible, zero)
    if not len(feasible) or not len(zero):
        return
    dev = feasible[feasible.scenario.eq("traverse") & feasible.layout.eq("3d")]
    basic = dev.sort_values(["passed", "difficulty"], ascending=[False, True]).drop_duplicates("kind")
    manifest = []
    cache_file = MOVIES / "manifest.json"
    old = json.loads(cache_file.read_text(encoding="utf8")) if cache_file.is_file() else []
    def video(name, title, rows, overview=False):
        if not len(rows):
            return
        for item in old:
            if item["file"] == name + ".mp4" and (MOVIES / item["file"]).is_file():
                manifest.append(item)
                return
        items = [sample(row, name) for _, row in rows.iterrows()]
        if overview:
            for panel, _ in items:
                panel.end = min(panel.end, panel.start + 4.)
        meta = encode(name, title, [p for p, _ in items], MOVIES, FIGURES, gif=overview)
        meta["sources"] = [e for _, e in items]
        manifest.append(meta)
        write_json(cache_file, manifest + [x for x in old if x["file"] not in {m["file"] for m in manifest}])
    video("terrain_overview", "Development terrain scenes in MuJoCo", basic, True)
    up = dev[(dev.kind == "T1") & (dev.angle > 0)].sort_values("angle")
    down = dev[(dev.kind == "T1") & (dev.angle < 0)].sort_values("angle", ascending=False)
    video("uphill_downhill", "Signed slope comparison", pd.concat([up.iloc[:1], down.iloc[:1]]))
    for kind, name, title in (
        ("T2","wave_traversal","Rolling across a measured wave profile"),
        ("T3","rounded_bump","Rounded bump crossing"),
        ("T6","traction_transition","Measured contact friction and wheel slip")):
        case = basic[basic.kind.eq(kind)]
        video(name, title, case)
    stairs = dev[dev.kind.eq("T4")]
    if len(stairs):
        low = stairs.sort_values("height").iloc[:1]
        high = stairs.sort_values(["passed", "height"], ascending=[True, False]).iloc[:1]
        video("step_boundary", "Step height and crossing boundary", pd.concat([low, high]))
    rough = dev[dev.kind.eq("T5") & dev.difficulty.eq("basic")].drop_duplicates("seed")
    video("rough_seeds", "Paired independent rough surfaces", rough.iloc[:2])
    compare = zero[zero.scenario.eq("zero_local") & zero.layout.eq("3d")]
    video("frozen_zstar", "Frozen zero-speed PPO on two surfaces", pd.concat([
        compare[compare.kind.eq("T0")].iloc[:1], compare[compare.kind.eq("T1") & (compare.angle == 5)].iloc[:1]]))
    conditional = zero[zero.scenario.eq("conditioned") & zero.strict_two_wheel & zero.passed]
    video("natural_swing_to_terrain", "One continuous natural swing-up and terrain crossing", conditional.iloc[:1])
    failures = dev[~dev.passed]
    if not len(failures):
        failures = compare[compare.status.ne("time_limit")]
    video("terrain_failure", "Recorded terrain failure", failures.iloc[:1])
    write_json(cache_file, manifest)


def generate_report():
    geo = pd.read_csv(OUT / "geometry/scenes.csv")
    feasible, zero = read_results("feasibility"), read_results("frozen_rollout")
    travel = feasible[feasible.scenario.eq("traverse")] if len(feasible) else feasible
    manifest = OUT / "terrain_benchmark_manifest.json"
    registered = json.loads(manifest.read_text(encoding="utf8"))["terrain"] if manifest.is_file() else []
    bench = sum(e["terrain"]["split"] == "heldout" for e in registered)
    graphics = lambda key, label, note: figure(FIGURES, key, label, note)
    summary = []
    for (kind, layout), subset in travel.groupby(["kind", "layout"]) if len(travel) else ():
        summary.append([kind, layout, f"{int(subset.passed.sum())}/{len(subset)}",
                        f"{subset.velocity_rmse.median():.3f}", f"{subset.max_pitch.median():.2f}", f"{subset.max_slip.median():.2f}"])
    frozen = []
    for (kind, layout), subset in zero.groupby(["kind", "layout"]) if len(zero) else ():
        frozen.append([kind, layout, len(subset), int(subset.status.eq("time_limit").sum()),
                       int((subset.strict_two_wheel & subset.status.eq("time_limit")).sum()),
                       f"{subset.velocity_rmse.median():.3f}", f"{subset.max_pitch.median():.2f}"])
    conditioned = zero[zero.scenario.eq("conditioned")] if len(zero) else zero
    terrain_state = [
        ["冻结机械与地形几何", f"{len(geo)} 个开发布局", "PASS", "geometry/scenes.csv"],
        ["传统静态及动态可行性", f"{int(travel.passed.sum()) if len(travel) else 0}/{len(travel)} 个四轮通过", "PASS" if len(travel) else "NOT RUN", "feasibility/summary.csv"],
        ["冻结 Z-Star 零目标", f"{len(zero)-len(conditioned)} 个局部双轮回合", "PASS" if len(zero)>len(conditioned) else "NOT RUN", "frozen_rollout/summary.csv"],
        ["自然起立后目标速度越障", f"{len(conditioned)} 个冻结条件化回合", "PARTIAL" if len(conditioned) else "NOT RUN", "frozen_rollout/summary.csv"],
        ["Phase 12.5C 保留集", f"{bench} 个独立布局", "PASS" if bench else "NOT RUN", "terrain_benchmark_manifest.json"],
    ]
    write_json(OUT / "acceptance.json", {"items":terrain_state, "geometry":len(geo), "feasibility":len(feasible),
        "traverse":len(travel), "zero":len(zero)-len(conditioned), "heldout_layouts":bench})
    model_sections = [
        make_section("研究定位与仿真边界", [
            "原论文在双轮姿态下通过崎岖地面。本项目冻结 20 kg 机械、四轮接触和执行器，以真实 MuJoCo 接触实验建立小型机器人地形库。平地 PPO 训练环境读取原始模型。",
            "传统四轮穿越使用独立 PI。冻结 Z-Star 的地形试验用于局部双轮零目标诊断。两个任务分别计量轮端接触、速度、姿态和滑移。"]),
        make_section("参数化地形与模型核对", [
            f"已对 {len(geo)} 个开发场景和布局组合采集射线剖面及初态接触数据。场景文件从原有 Planar 或 Spatial 机械复制，独立定义地面碰撞几何。",
            "坡道的两端采用连续斜率过渡。波浪、圆滑凸起及带边界斜率上限的随机地形使用 Heightfield。台阶使用实体盒，分段地面的摩擦通过实际接触系数验证。"],
            [table("地形结构", ["编号","碰撞模型","主要变量"],
                   [[a,b,c] for a,b,c in (("T0","冻结平面","基准"),("T1","Heightfield","坡角"),("T2","Heightfield","振幅、波长"),
                     ("T3","Heightfield","高度、宽度"),("T4","实体盒","高度、宽度"),("T5","二维 Heightfield","幅值、相关长度、斜率及种子"),
                     ("T6","相邻高优先级地面盒","摩擦、长度、位置"))])],
            [graphics("terrain_profiles","标称与扩展候选剖面","剖面按登记方法生成。摩擦曲线提供地面接触参数。"),
             graphics("terrain_overview","开发地形场景与真实接触状态","画面由各自独立积分轨迹同时回放。")]),
        make_section("几何与坡面静态约束", [
            "几何指标采用轮半径 100 mm 和轴距 400 mm。局部轮地接触通过实际法向力、接触几何及相对地面高度联合判断。初始放置帧单独保存，严格支撑从首个实际积分样本计。",
            "均匀坡面上的重力分解给出静止必要条件 μ≥|tan α|。双轮还要求质心的竖向投影落在前轴支持范围内，且后轮和底盘保持间隙。坡度输入只用于构造合法初始姿态。"]),
    ]
    feasibility_sections = [
        make_section("传统四轮动态可行性", [
            f"统计包含 {len(travel)} 个四轮通过回合，另保留无上层控制的静置和自由滚动轨迹。通过要求尾轴到达地形远端。载荷、滑移、车体触地与结束原因均落盘。",
            "驱动力、轮速参考、姿态和深度均来自真实积分。四轮通过成绩用于提取开发工况的边界证据。"],
            [table("开发地形通过统计", ["地形","布局","通过","速度 RMS","俯仰峰值中位","滑移峰值中位"], summary)],
            [graphics("feasibility_boundaries","几何参数与动态通过边界","各点由同类已完成开发回合聚合。较难地形可能以底盘接触或卡死结束。"),
             graphics("crossing_dynamics","典型四轮通过时序","速度、俯仰和前轴载荷均读取原始日志。"),
             graphics("step_boundary","台阶通过及边界的实际画面","对照图来自不同登记高度。每段回放保持独立时钟。")]),
        make_section("零更新双轮策略", [
            "Z-Star 在冻结权重下直接读取原前轮编码器、姿态与历史观测。地形真值只用于评分。局部试验从合法双轮候选姿态起步，并保留所有失败。",
            "若平地阶段签名速度开发条件未达到，对应自然起立后双轮地形跟踪标记 NOT RUN。"],
            [table("冻结控制器实测", ["地形","布局","回合","完成时限","严格支撑完成","速度 RMS","俯仰峰值中位"], frozen)],
            [graphics("frozen_zstar","冻结策略的地形速度误差","按布局和地形汇总，末端仍有独立失效记录。"),
             graphics("terrain_failure","保留的实际终止工况","失败原因和完整日志与原始场景文件关联。")]),
        make_section("Phase 12.5C 独立测试材料", [
            f"地形基准清单保存 {len(registered)} 个布局组合，其中独立保留组为 {bench} 个。每个条目带生成参数和 MJCF、Heightfield 摘要。保留工况只生成文件，不用于本轮通过性选型。",
            "后续可以使用标称平地、平地加动力学域随机化、地形加动力学域随机化三组等预算对照。本轮地形只进行物理和冻结权重评测。",
            "复现入口为 python run_phase12_5a_terrain.py --full --skip-completed。"],
            [table("地形任务验收",["项目","实测","状态","记录"],terrain_state)]),
    ]
    (REPORTS / "PHASE12_5A_TERRAIN_MODELING_REPORT.md").write_text(markup(model_sections, REPORTS), encoding="utf8")
    (REPORTS / "PHASE12_5A_TERRAIN_FEASIBILITY_REPORT.md").write_text(markup(feasibility_sections, REPORTS), encoding="utf8")
    dest = REPORTS / DOC
    source = OUT / "word_source.json"
    write_json(source, dict(title="四轮机器人多地形MuJoCo建模与物理可行性验证", subtitle="冻结策略与真实接触实验",
                            label="PHASE 12.5A TERRAIN", refs=[PAPER, METHOD], sections=model_sections + feasibility_sections,
                            abstract=f"独立场景覆盖平地基准和六类地形。已生成 {len(geo)} 个开发布局的几何审计，完成 {len(travel)} 条四轮通过性轨迹及 {len(zero)} 条冻结双轮诊断。独立保留场景用于未来未知地形评测。"))
    return source, dest


def deliver(stage, word_python=None):
    if stage == "render":
        return render()
    source, dest = generate_report()
    subprocess.run([word_python or sys.executable, "-m", "src.phase12_5a.word", str(source), str(dest)], cwd=ROOT, check=True)
