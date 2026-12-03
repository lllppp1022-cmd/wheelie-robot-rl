"""Aggregate measured experiments and typeset the project research findings."""
from pathlib import Path
import numpy as np
import pandas as pd
from ..phase12_5ar.common import atomic_csv
from .core import MODELS,OUT,ROOT,REPORTS,VIDEOS,read,write_json

TITLE="基于学习型执行器的四轮机器人三维鲁棒动态控制研究"
SUBTITLE="差动强化学习、非对称地形通过、预测性柔和着陆与多技能系统集成"
DOC="基于学习型执行器的四轮机器人三维鲁棒动态控制与多技能系统最终研究报告"
PAPER="Lorentz P-J 等. Heavy Metal Acrobatics: Learning Dynamic Control for Skid-Steer Loaders. Science Robotics, 2026. DOI 10.1126/scirobotics.aef0894."

def prop(frame,feature):
    if frame.empty:return "未开展"
    return f"{int(frame[feature].fillna(False).sum())}/{len(frame)}"

def figures(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dst=OUT/"figures";dst.mkdir(parents=True,exist_ok=True)
    def finish(key,y,x):
        plt.ylabel(y);plt.xlabel(x);plt.grid(alpha=.18);plt.tight_layout()
        plt.savefig(dst/(key+".png"),dpi=150);plt.close()
    contact_csv=OUT/"terrain/contact_diagnostics.csv"
    if contact_csv.exists():
        samples=pd.read_csv(contact_csv).query("kind=='T-A6'")
        for n,a in samples.groupby("policy"):
            plt.plot(a.time,a.slip_m_s_fl,label=n,linewidth=1)
        plt.legend();finish("tangent_slip","Left front tangential slip (m/s)","Simulation time (s)")
    for n in ("terrain","holdout"):
        f=data[n]
        if not f.empty:
            f.groupby(["label","terrain"]).strict_cross.mean().unstack().plot.bar(figsize=(8,4))
            finish(n,"Strict traversal fraction","Actor")
    f=data["turn"]
    if not f.empty:
        f["terminal_error_deg"]=abs(np.rad2deg(f.final_yaw-f.target_heading))
        f.groupby(["policy","heading_deg"]).terminal_error_deg.mean().unstack().T.plot(marker="o",figsize=(7.5,4))
        finish("heading","Terminal heading deviation (deg)","Heading target (deg)")
    f=data["systems"]
    if not f.empty:
        f.groupby(["version","task"]).strict_pass.mean().unstack().plot.bar(figsize=(8,4))
        finish("system_success","Strict integrated success fraction","System")
    formal_fixed=OUT/"formal_integrated_fixed/episodes.csv"
    if formal_fixed.exists():
        q=pd.read_csv(formal_fixed)
        q.groupby(["seed","task"]).strict_pass.mean().unstack().plot.bar(figsize=(8,4))
        finish("formal_fixed","Strict mission pass fraction","Independent continuation seed")
    f=data["landing"]
    if not f.empty:
        f=f[(f.dt==.002)&(f.seed<128370)]
        f.groupby(["label","initial"]).passed.mean().unstack().plot.bar(figsize=(8,4))
        finish("landing_success","Landing pass fraction","Policy")
    for name,key,y in [("step_SL-P3_0.0_0.002","impact","Rear normal force (N)"),("step_SL-P3_0.0_0.002","ttc","Time to contact (s)")]:
        f=OUT/"contact"/(name+".csv.gz")
        if f.exists():
            d=pd.read_csv(f);cols=["left","right"] if key=="impact" else ["ttc_left","ttc_right"]
            for c in cols:plt.plot(d.t,d[c],label=c)
            plt.legend();finish(key,y,"Simulation time (s)")
    f=data["transfer_matched"]
    if not f.empty:
        for task,d in f.groupby("task"):
            k="strict_cross" if task=="terrain" else "passed"
            d.groupby(["training_backend","domain"])[k].mean().unstack().plot.bar()
            finish("transfer_"+task,"Pass fraction","Training actuator")
    for name in ("long","asym","terrain_turn"):
        f=OUT/"replays"/("mission_SP8-Final_"+name)/"trace.csv.gz"
        if not f.exists():continue
        d=pd.read_csv(f)
        for k,cols,unit in [("differential",["command_left","command_right","u_differential"],"Command"),
            ("support",["contact_force_fl","contact_force_fr","rear_normal_force"],"Force (N)"),
            ("attitude",["pitch_deg","roll_deg","yaw_deg"],"Angle (deg)"),
            ("speed",["actual_velocity","estimated_velocity","target_velocity"],"Velocity (m/s)")]:
            for c in cols:plt.plot(d.time,d[c],label=c,linewidth=1)
            plt.legend();finish(name+"_"+k,unit,"Simulation time (s)")

def generate():
    REPORTS.mkdir(exist_ok=True,parents=True)
    labels=["actuator","terrain","holdout","turn","path","landing","velocity","transfer_zero","transfer_matched","transfer_independent","systems","formal"]
    files={n:OUT/n/"episodes.csv" for n in labels}
    data={n:pd.read_csv(p) if p.exists() else pd.DataFrame() for n,p in files.items()}
    landing_extra=OUT/"landing_extension"/"episodes.csv"
    if landing_extra.exists():data["landing"]=pd.concat([data["landing"],pd.read_csv(landing_extra)],ignore_index=True)
    from .metrics import ttc_metrics
    ttc_metrics()
    figures(data)
    release=read(OUT/"release_verification.json")
    test=(OUT/"tests.txt").read_text(encoding="utf8").strip().splitlines()[-1]
    sections=[];notes={}
    def chapter(title,body,source="",code=None,images=(),table=None):
        paragraphs=[body]
        if source:paragraphs.append("数据来源　"+source)
        if table is not None and not table.empty:
            head=table.columns.tolist();rows=table.round(3).fillna("缺测").astype(str).values.tolist()
            tables=[(title,head,rows)]
            md="\n"+"\n".join("| "+" | ".join(r)+" |" for r in [list(map(str,head)),["---"]*len(head),*rows])+"\n"
        else:tables=[];md=""
        plots=[(str(OUT/"figures"/(x+".png")),y,"与本章源数据一致。")
               for x,y in images if (OUT/"figures"/(x+".png")).exists()]
        sections.append(dict(title=f"第 {len(sections)+1} 章　{title}",paragraphs=paragraphs,figures=plots,tables=tables))
        if code:notes[code]="# "+title+"\n\n"+"\n\n".join(paragraphs)+md+"\n"
    def group(d,cols,value):
        if d.empty:return d
        return d.groupby(cols,dropna=False)[value].agg(["sum","count","mean"]).reset_index().rename(columns={"sum":"通过","count":"回合","mean":"比例"})
    missions=data["systems"];h=data["holdout"];vel=data["velocity"];turn=data["turn"];formal=data["formal"]
    land=data["landing"]
    nominal=land[(land.dt==.002)&(land.seed<128370)].copy() if not land.empty else land
    if not nominal.empty:
        nominal["stable_005"]=nominal.passed & (abs(nominal.final_speed)<=.05)
        nominal["low_impact_joint"]=nominal.stable_005 & nominal.contact & (nominal.impulse<=10.) & (nominal.peak<=800.) & (nominal.approach<=.8)
        summary=nominal.groupby("label")[["passed","contact","stable_005","low_impact_joint"]].agg(["sum","count"])
        atomic_csv(summary.reset_index(),OUT/"landing"/"acceptance_summary.csv")
    references=["SL-P0","passive"]
    pairs=[]
    if not nominal.empty:
        for b in references:
            old=nominal[(nominal.label==b)&nominal.contact].set_index(["initial","seed"])
            for n in ("SL-P2","SL-P3","SL-P4","SL-P5"):
                new=nominal[(nominal.label==n)&nominal.contact].set_index(["initial","seed"])
                ids=new.index.intersection(old.index)
                if not len(ids):continue
                prior=old.loc[ids].impulse.mean();later=new.loc[ids].impulse.mean()
                pairs.append(dict(历史=b,候选=n,配对=len(ids),历史冲量=prior,候选冲量=later,降幅百分比=100*(1-later/prior) if prior else np.nan,
                                  接近速度=new.loc[ids].approach.mean(),历史峰值=old.loc[ids].peak.mean(),候选峰值=new.loc[ids].peak.mean()))
    paired=pd.DataFrame(pairs)
    if pairs:atomic_csv(paired,OUT/"landing"/"paired_contacts.csv")
    strict={}; functional={}
    for task in ("long","asym","flat_turn","terrain_turn","push"):
        selected_missions=missions.query("version=='SP8-Final' and task==@task") if not missions.empty else missions
        strict[task]=prop(selected_missions,"strict_pass");functional[task]=prop(selected_missions,"passed")
    vpass=vel.groupby(["policy","rep"]).passed.all().reset_index() if not vel.empty else vel
    freeze=read(OUT/"freeze_manifest.json")
    abstract=(f"本阶段冻结 {len(freeze['files']):,} 个历史文件，在保留空间自由度的 20 kg 机器人模型中引入双动作 PPO、"
              f"非对称三维地形和预计接触时间观测。SP8-Final 在纵向组合地形严格通过 {strict['long']}，非对称组合地形 {strict['asym']}，"
              f"转向越障联合任务 {strict['terrain_turn']}。对应纵向组合任务的功能完成数为 {functional['long']}。完成 {release['models']} 个新增 PPO 训练单元，共 {release['steps']:,} 个交互。")
    chapter("研究背景与原论文控制架构","研究采用原论文提出的分技能纯强化学习思路。论文在五吨级真实液压装载机上验证双轮行驶、机身转向及柔和着陆。本项目的研究对象是冻结的 20 kg 机器人仿真模型。",PAPER)
    chapter("机械动力学与接触建模","仿真保留六个机体自由度及四个车轮转动自由度。物理积分标称 2 ms，控制周期 20 ms，轮半径 0.10 m，轴距 0.40 m，轮距 0.415 m。地形只替换轮地接触表面。","configs/robot_nominal.yaml；assets/mjcf/wheelie_robot_3d.xml")
    chapter("学习型执行器及独立历史","True 执行器以 60 ms 标称迟滞、0.06 死区及分工况时间常数驱动。V1 和 V2 使用各轮的独立样本历史执行相同模型。对称输入兼容测试覆盖 True、Ideal、V1、V2。","actuator/episodes.csv","DUAL_ACTUATOR_AUDIT",table=data["actuator"].groupby("domain")[["common_error","left_ref","right_ref"]].max().reset_index() if not data["actuator"].empty else None)
    chapter("自主起立与双轮捕获","Phase 12.4 的 P2 在自然四轮初态上起立，Z-Star 在同一仿真中接管。历史 AD System-D 和 SP7 的检查点、地形模型、视频及轨迹随冻结清单保留。","sp7_baseline.json；policy_registry.json")
    chapter("固定速度与目标条件化策略","速度专项延用 35 维 H-Compact 结构。A-Extended 继续纯 PPO，九段指令在同一物理轨迹中评估，固定、换向和制动工况另行记录。","velocity/episodes.csv；velocity_fixed_Velocity/episodes.csv","VELOCITY_REFINEMENT",table=group(vpass,["policy"],"passed"))
    chapter("原生三维双轮控制","原生策略使用自由三维模型。训练使用对称坡道、波浪、圆滑凸起及不对称模型，法向载荷和漂移作为诊断。","terrain/episodes.csv","SPATIAL_TERRAIN_REPORT",[("terrain","分地形严格通过率"),("Video-02","实际坡道仿真")],group(data["terrain"],["label","terrain"],"strict_cross"))
    chapter("左右差动双动作 PPO","纵向和差动动作由同一 Actor 输出，以公共比例限制左右命令。新增观测连接零初始化，旧纵向输出在 64 个探针输入上逐值核验。探索噪声保留独立的差动分量。","src/phase12_8/control.py；training_budget_ledger.csv","DIFFERENTIAL_CONTROL_REPORT",[("asym_differential","左右指令与差动输出"),("Video-13","非对称地形部署")])
    chapter("航向稳定、主动转向与路径","航向误差使用正弦及余弦编码。终端误差阈值为 10°，严格转向还要求全时域双轮支撑。S 形路线使用理想定位条件，在当前坐标处计算目标方向。Turn-Symmetric 在训练和部署中采用统一左右镜像坐标。Turn-Mirrored 使用 Turn 的 131072 步 PPO 检查点，在机器人坐标与策略坐标之间按目标朝向交换左右通道及差动方向。该映射不产生独立转向操纵。","turn/episodes.csv；path/episodes.csv；systems/navigation_selection.json","TURNING_REPORT",[("heading","终端航向误差"),("Video-10","相反方向的转向轨迹")],group(turn,["policy","heading_deg"],"heading_pass"))
    chapter("纵向高难度地形","完整开发组合地形包括约 5° 过渡坡、纵向波浪和 26 mm 圆滑凸起。单类实验扫描 5°、8°、10°坡道及 20–50 mm 圆滑凸起。几何通过与全程双轮承载分别统计。","src/phase12_8/terrain.py；terrain/episodes.csv",None,[("Video-04","不同高度圆滑凸起"),("long_support","高难度组合任务的轮地法向力")])
    chapter("非对称三维地形","左右单侧凸起、错位波浪、横向斜坡、二维随机粗糙、差异摩擦及组合地形构成独立比较。评价保持 Phase 12.7 的严格支撑检测。","terrain/episodes.csv；holdout/episodes.csv；terrain/contact_diagnostics.csv","ASYMMETRIC_TERRAIN_REPORT",[("Video-22","非对称组合地形"),("asym_attitude","俯仰、横滚及偏航"),("tangent_slip","前左轮切向滑移")])
    td=data["terrain"]
    if not td.empty:
        from .terrain import development
        details={c.key:c for c in development()}
        measure=[]
        for k,column in (("T1","angle"),("T3","height")):
            q=td[td.terrain==k].copy()
            q[column]=q.scenario.map(lambda key:getattr(details[key],column))
            for n,r in q.groupby("label"):
                subset=r.loc[r.strict_cross,column]
                if k=="T1":
                    up=subset[subset>0].max();down=subset[subset<0].min()
                    value=f"上坡 {up:.0f}° / 下坡 {abs(down):.0f}°" if np.isfinite(up) and np.isfinite(down) else "未同时证实上坡及下坡"
                else:
                    value=f"{subset.max()*1000:.0f} mm" if len(subset) else "无严格通过"
                measure.append([k,n,value,int(r.strict_cross.sum()),len(r)])
        sections[-2]["tables"].append(("严格通过的最大已测几何",["地形","策略","坡度°或高度m","通过","总数"],measure))
    chapter("域随机化及未知地形","预登记 42 个独立三维评估几何。每个候选检查点在评价前锁定，盲地形策略在相同外部速度目标下完成比较。","protocol.json；holdout/registration.json；holdout/episodes.csv",None,[("holdout","锁定布局的通过率")],group(h,["label"],"strict_cross"))
    chapter("考虑执行器时滞的预测性着陆","左右后轮分别估计法向接近速度及离地间隙。有效 TTC 等于间隙除以接近速度，远离接触时无效。TTC 和延迟信号用于 PPO 观测与训练奖励。复杂地面法向由当前仿真表面估计。仿真可直接读取当前地面与真实机体姿态，接近速度和地面法向属于理想感知条件。","contact/*.csv.gz；landing/episodes.csv；landing/ttc_calibration.csv","PREDICTIVE_LANDING_REPORT",[("ttc","可用 TTC 轨迹"),("landing_success","不同初速独立着陆成功率")],group(nominal,["label"],"passed"))
    chapter("冲量比较及接触收敛","接触采样频率对应 2、1、0.5 ms 物理积分步长。120 ms 冲量在相同初速与随机种子的双方均触地回合上配对，未触地与窗口不足保留缺测。","landing/paired_contacts.csv；contact/*.csv.gz","IMPACT_REPORT",[("impact","左右后轮子步接触力"),("Video-15","提前减速着陆试验")],paired)
    if not land.empty:
        q=land[land.seed==128370].assign(step_ms=lambda d:d.dt*1000)
        summary=q.groupby(["label","step_ms"]).impulse.agg(["count","mean"]).reset_index()
        sections[-1]["tables"].append(("积分步长收敛组实际接触样本",summary.columns.tolist(),summary.round(4).fillna("缺测").values.tolist()))
    disturbed=OUT/"landing_asymmetric/episodes.csv"
    if disturbed.exists():
        ld=pd.read_csv(disturbed)
        ld["contact_gap_ms"]=abs(ld.first_left-ld.first_right)*1000
        pulse=ld.groupby(["policy","lateral_force"])[["passed","contact_gap_ms","roll_max"]].mean().reset_index().round(4)
        sections[-1]["tables"].append(("左右轮接触时差的横向力诊断",pulse.columns.tolist(),pulse.fillna("缺测").values.tolist()))
    chapter("连续多技能状态机","状态机选择起立、捕获、行驶、转向、制动或着陆 Actor。物理时钟、独立执行器历史及控制历史跨阶段保留。已知出口任务使用当前位置，转向任务结合航向目标、位移和路径长度。纵向和非对称整机任务在障碍结束后使用独立平坦停车面。全段高程网格和独立停车面下的初步接触诊断分别归档。","src/phase12_8/mission.py；snapshots；early_systems/episodes.csv；stopping_diagnostic/episodes.csv")
    chapter("完整三维任务",abstract+" 功能成功要求完成推进、制动及四轮停稳。严格成功额外要求行驶全程双轮支撑，低冲击成功还需满足10 N·s 冲量及 800 N 峰值。","systems/episodes.csv","FULL_SYSTEM_REPORT",[("system_success","各系统严格通过率"),("Video-21","纵向组合任务"),("Video-23","转向及越障")],missions.groupby(["version","task"]).agg(功能通过=("passed","sum"),严格通过=("strict_pass","sum"),低冲击通过=("low_impact","sum"),总数=("passed","size")).reset_index() if not missions.empty else missions)
    chapter("共同父策略等预算迁移","共同父策略带有 True 训练历史。迁移使用相同预算的固定末次检查点，部署覆盖历史 V1、V2、True 与 Ideal。数据反映仿真后端差异。","transfer_matched/episodes.csv；transfer_zero/episodes.csv","TRANSFER_REPORT",[("transfer_terrain","地形执行器迁移矩阵"),("transfer_landing","着陆执行器迁移矩阵")])
    independent=data["transfer_independent"]
    chapter("独立迁移及多种子研究","独立迁移从相同随机初始化开始，分别在 V1、V2、True 内采集 PPO 数据。正式三种子 42、73、2026 分别继续训练核心策略，并在配对条件下评估。","transfer_independent/episodes.csv；formal/episodes.csv","INDEPENDENT_TRANSFER_REPORT",table=group(independent,["training_backend","domain"],"strict_cross"))
    chapter("三种子证据及与原论文比较","系统回合由固定起立和制动策略及独立续训的候选构成。多回合在同一正式种子上共享 PPO 权重。论文的真实平台还涉及液压、传感噪声和硬件转移，本项目的结论适用于本仿真设置。","formal/registration.json；formal/episodes.csv；formal_integrated/episodes.csv；formal_integrated_fixed/episodes.csv","FORMAL_VALIDATION",table=group(formal[formal.strict_pass.notna()] if "strict_pass" in formal else formal.iloc[:0],["seed","task"],"strict_pass"))
    fi=OUT/"formal_integrated/episodes.csv"
    if fi.exists():
        fd=pd.read_csv(fi)
        test_summary=group(fd,["seed","task"],"strict_pass")
        sections[-1]["tables"].append(("最终整机单动作行驶策略三种子",test_summary.columns.tolist(),test_summary.round(3).values.tolist()))
        registry=[]
        for seed in (42,73,2026):
            meta=read(MODELS/"Single/true"/str(seed)/"run.json")
            point=max(meta["validation"],key=lambda x:x["score"])
            registry.append(f"{seed} → {point['step']:,} 步")
        sections[-1]["paragraphs"].append("正式整机回合独立续训前进技能，转向和着陆策略保持同一归档权重。每个种子和地形组合使用 20 个独立初态。开发验证所选追加步数为 "+"、".join(registry)+"。追加步数为 0 的回合仍使用相同父策略。")
    fixed=OUT/"formal_integrated_fixed/episodes.csv"
    if fixed.exists():
        fd=pd.read_csv(fixed)
        fs=group(fd,["seed","task"],"strict_pass")
        sections[-1]["tables"].append(("各续训种子固定 131072 步检查点",fs.columns.tolist(),fs.round(3).values.tolist()))
        sections[-1]["figures"].append((str(OUT/"figures/formal_fixed.png"),"固定预算末次检查点的整机成功率","formal_integrated_fixed/episodes.csv"))
        notes["FORMAL_VALIDATION"]+="\n## 末次检查点检验\n\n"+fs.to_csv(index=False,lineterminator="\n")
    chapter("盾构缩尺液压台架的方法迁移","本阶段的时滞历史观测可用于研究比例减压阀及推进液压缸动态。六缸连续压力会引入不同约束与耦合，需要独立辨识、压力与位移测量，再以台架限定工况建立验证。此章为方法分析。","项目 Phase 12.2 执行器辨识及 Phase 12.8 观测设计")
    chapter("研究结论及复现",abstract+f" 回归结果为 {test}。全部成功及失败按独立任务登记。","run_phase12_8.py；release_verification.json")
    accept=[]
    def row(k,historical,actual,status,actor,evidence):
        accept.append([k,historical,actual,status,actor,evidence])
    for task,label in [("long","三维纵向组合"),("asym","三维非对称"),("flat_turn","平地整机转向"),("terrain_turn","转向越障整机"),("push","扰动恢复")]:
        v=strict[task]
        status="NOT RUN" if v=="未开展" else "PASS" if int(v.split("/")[0])/int(v.split("/")[1])>=.7 else "FAIL" if v.startswith("0/") else "PARTIAL"
        row(label,"SP7 历史组合 20/20" if task=="long" else "独立新任务",f"严格 {v}，功能 {functional[task]}",status,"SP8-Final","systems/episodes.csv")
    for label,d,field,checkpoint_name in [("新留出地形",h.query("label=='DR'") if not h.empty else h,"strict_cross","DR"),
        ("单 Actor 九段速度",vpass.query("policy=='Velocity'") if not vpass.empty else vpass,"passed","Velocity"),
        ("主动转向",turn.query("policy=='Turn-Mirrored'") if not turn.empty else turn,"heading_pass","Turn-Mirrored"),
        ("独立预测着陆",nominal.query("label=='SL-P3'") if not nominal.empty else nominal,"passed","SL-P3")]:
        r=prop(d,field)
        status="NOT RUN" if d.empty else "PASS" if d[field].mean()>=.8 else "PARTIAL" if d[field].any() else "FAIL"
        row(label,"见 Phase 12.7",r,status,checkpoint_name,"对应 episodes.csv")
    if not nominal.empty:
        r=nominal.query("label=='SL-P5'") if "SL-P5" in set(nominal.label) else nominal.query("label=='SL-P3'")
        row("低冲击联合着陆","历史候选触地冲量 13.418 N·s",prop(r,"low_impact_joint"),
            "PASS" if r.low_impact_joint.mean()>=.8 else "PARTIAL" if r.low_impact_joint.any() else "FAIL",
            str(r.label.iloc[0]),"landing/acceptance_summary.csv")
    if not paired.empty:
        pair=paired[(paired["历史"]=="SL-P0") & (paired["候选"]=="SL-P5")]
        if len(pair):
            q=pair.iloc[0]
            row("双方触地配对冲量","SL-P0 基线",f"{q.历史冲量:.2f} 至 {q.候选冲量:.2f} N·s，{int(q.配对)} 对",
                "PASS" if q.候选冲量<=10. else "PARTIAL" if q.降幅百分比>0 else "FAIL","SL-P5","landing/paired_contacts.csv")
    if fixed.exists():
        g=pd.read_csv(fixed).query("task=='terrain_turn'")
        row("三独立续训种子固定预算转向越障","未开展",prop(g,"strict_pass"),
            "PASS" if g.strict_pass.mean()>=.7 else "PARTIAL" if g.strict_pass.any() else "FAIL",
            "Single 末次 131072 步","formal_integrated_fixed/episodes.csv")
    row("回归测试","461 项",test,"PASS" if "passed" in test and "failed" not in test else "FAIL","全库","tests.txt")
    headings=["功能","历史结果","本轮实际结果","状态","检查点","视频及证据"]
    write_json(OUT/"acceptance.json",dict(columns=headings,rows=accept))
    def mdtable(head,rows):return "\n".join("| "+" | ".join(map(str,r))+" |" for r in [head,["---"]*len(head),*rows])
    notes["TRAINING_BUDGET"]="# PPO 预算\n\n"+f"{release['steps']:,} 个交互，{release['models']} 个训练单元。仅统计已归档检查点对应的训练交互。一次重复恢复启动在完成新的检查点前结束，过程步数未纳入统计。\n"
    notes["TEST_REPORT"]="# 自动化回归\n\n"+test+"\n"
    notes["FINAL_REPORT"]="# "+TITLE+"\n\n"+SUBTITLE+"\n\n"+abstract+"\n\n"+mdtable(headings,accept)+"\n\n"+"\n\n".join(notes.values())
    for code,value in notes.items():(REPORTS/f"PHASE12_8_{code}.md").write_text(value.rstrip()+"\n",encoding="utf8")
    sections[-1]["tables"].append(("完整验收",headings,accept))
    write_json(OUT/"word_source.json",dict(title=TITLE,subtitle=SUBTITLE,abstract=abstract,sections=sections,refs=[PAPER,"项目 Phase 12.7 发布标签 phase12.7。"]))
    base=ROOT if OUT==ROOT/"results/phase12_8" else OUT
    history=[
        ("12.0–12.2","机械动力学、轮端低层控制及非线性执行器辨识","PHASE12_2_FINAL_REPORT.md"),
        ("12.3","学习型执行器上的纯 PPO 双轮平衡","PHASE12_3_FINAL_REPORT.md"),
        ("12.4–12.4.4","自然起立、动态捕获、执行器再辨识与 Z-Star 制动","PHASE12_4_4_FINAL_REPORT.md"),
        ("12.5A–R2","离散正负速度控制与渐进目标条件化课程","PHASE12_5AR2_FINAL_REPORT.md"),
        ("12.5–12.6 AD","连续百秒任务与低幅纵向粗糙地形","PHASE_AD_FINAL_REPORT.md"),
        ("12.7","已知组合地形的三维出口触发系统，三个种子合计 54/60","PHASE12_7_FINAL_REPORT.md"),
        ("12.8","双动作差动控制、非对称地形与预测性着陆","PHASE12_8_FINAL_REPORT.md")]
    retrospective="\n".join(f"- Phase {n} {claim}。[报告](reports/{doc})" for n,claim,doc in history)
    (base/"PROJECT_FINAL_SUMMARY_CN.md").write_text("# 项目最终总览\n\n"+abstract+"\n\n## 阶段演进\n\n"+retrospective+"\n\n## 最终验收\n\n"+mdtable(headings,accept)+"\n",encoding="utf8")
    (base/"REPRODUCTION_GUIDE.md").write_text("# 实验复现\n\n使用 mujoco_learn 环境运行 `python run_phase12_8.py --quick` 检查冻结及执行器。运行 `python run_phase12_8.py --full --skip-completed` 续跑整套实验。\n\n逐阶段入口及预算见 `python run_phase12_8.py --help`。报告可用 `--stage report --word-python <bundled-python>` 单独生成。\n",encoding="utf8")
    (base/"FINAL_SYSTEM_ARCHITECTURE.md").write_text("# 三维多技能控制架构\n\n状态机依次调用 P2、Z-Star、单动作地形推进、按需启用的双动作转向、Z-Star 制动及 SL-P4 着陆。动作经过公共比例限幅、冻结的四轮独立执行器历史及 WheelPD 后进入 MuJoCo。跨技能保持连续物理状态、速度估计及控制历史。\n\n已知地图轨迹及盲地形评价使用各自登记条件。\n",encoding="utf8")
    ledger=pd.read_csv(OUT/"training_budget_ledger.csv")
    final_navigation=OUT/"systems"/"navigation_selection.json"
    from .core import selected
    final=dict(translation=str(selected("Single")),landing=str(selected("SL-P4")),
               navigation=read(final_navigation) if final_navigation.exists() else None)
    write_json(base/"FINAL_POLICY_REGISTRY.json",dict(history=read(OUT/"policy_registry.json"),final_system=final,
               policies=ledger.astype(object).where(ledger.notna(),None).to_dict("records")))
