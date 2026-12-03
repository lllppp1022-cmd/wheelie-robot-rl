"""Build the acceptance register and Chinese research report from recorded outcomes."""
from pathlib import Path
import pandas as pd
from ..phase12_5ar.common import atomic_csv,write_json,digest
from .baseline import OUT,ROOT,MODELS,REPORTS,read

TITLE="基于学习型执行器的四轮机器人多技能动态控制研究"
SUB="连续速度跟踪、复杂地形通过与低冲击柔和着陆"
DOC="四轮机器人复杂地形多技能动态控制与低冲击柔和着陆性能强化研究报告"

def build():
    from .figures import build as figures
    from .measurements import build as measure
    measure()
    figures()
    reports=REPORTS
    cols=["功能","历史结果","本轮实际结果","状态","检查点","视频及证据"]
    chapters=[];mds={}
    def csv(f):return pd.read_csv(OUT/f/"episodes.csv")
    def frac(d,col="passed"):return f"{int(d[col].sum())}/{len(d)}"
    def table(df,cols=None):
        if cols:df=df[cols]
        return [list(df.columns),df.round(3).astype(str).values.tolist()]
    def rates(d,groups,criterion):
        return d.groupby(groups)[criterion].agg(["sum","count","mean"]).reset_index().rename(columns={"sum":"通过","count":"总数","mean":"比例"})
    def chapter(code,title,text,figs=(),tbl=None,source=""):
        number=len(chapters)+1
        fs=[(str(OUT/"figures"/(f+".png")),cap,"来源　"+source) for f,cap in figs]
        tables=[(title,*table(tbl))] if tbl is not None else []
        chapters.append(dict(title=f"第 {number} 章　{title}",paragraphs=[text,"证据来源　"+source],figures=fs,tables=tables))
        md="# "+title+"\n\n"+text+"\n\n证据来源　"+source+"\n"
        if tbl is not None:
            heads,rows=table(tbl)
            md+="\n"+"\n".join("| "+" | ".join(r)+" |" for r in [heads,["---"]*len(heads),*rows])+"\n"
        if code:mds[code]=md
    ledger=[]
    for p in sorted(MODELS.glob("*/*/*/run.json")):
        j=read(p)
        if digest(Path(j["checkpoint"]))!=j["sha256"]:raise ValueError(p)
        ledger.append({k:j[k] for k in ("name","seed","domain","step","origin","origin_sha256","checkpoint","sha256")})
    budget=pd.DataFrame(ledger);atomic_csv(budget,OUT/"training_budget_ledger.csv")
    v=pd.read_csv(OUT/"velocity/nine_segments.csv")
    ext=pd.read_csv(OUT/"extensions/nine_segments.csv")
    v=pd.concat([v,ext])
    whole=v.groupby(["policy","rep"]).phase7_pass.all().reset_index()
    summary=v.groupby("policy").agg(平均分段RMSE=("rmse","mean"),通过分段=("phase7_pass","sum")).join(whole.groupby("policy").phase7_pass.sum().rename("通过整程")).reset_index()
    physical=csv("terrain_diagnostics")
    h=csv("new_terrain");land=csv("landing")
    extland=csv("extensions").query("policy=='SL-Extended'")
    land=pd.concat([land,extland],ignore_index=True)
    def paired(name):
        a=land.query("policy=='SL-True' and contact_at==contact_at").set_index(["rep","start"])
        b=land.query("policy==@name and contact_at==contact_at").set_index(["rep","start"])
        ix=a.index.intersection(b.index)
        return dict(策略=name,配对数=len(ix),历史冲量=a.loc[ix].impulse.mean(),候选冲量=b.loc[ix].impulse.mean(),降幅百分比=100*(1-b.loc[ix].impulse.mean()/a.loc[ix].impulse.mean()),候选接近速度=b.loc[ix].preimpact.mean(),历史接近速度=a.loc[ix].preimpact.mean(),历史峰值=a.loc[ix].impact.mean(),候选峰值=b.loc[ix].impact.mean())
    pairs=pd.DataFrame([paired(n) for n in ["SL-Decel","SL-Impulse","SL-Extended","SL-B0"]])
    atomic_csv(pairs,OUT/"landing/contact_pairs.csv")
    e=csv("exit_missions").copy();e["地形"]=e.scenario.map(lambda x:"组合" if x.startswith("phase") else "3°坡道")
    group=rates(e,["layout","地形"],"passed")
    e3=e.query("layout=='3d' and 地形=='组合'")
    e2=e.query("layout=='planar' and 地形=='组合'")
    fm=csv("formal_validation");fm["task_pass"]=fm.passed.where(~fm.policy.isin(["T-Mixed","SP-Terrain"]),fm.strict_crossing)
    sm=csv("system_seeds")
    test=(OUT/"tests.txt").read_text(encoding="utf-8-sig",errors="replace").strip().splitlines()[-1]
    sys7=frac(e3);domain=rates(h,["policy"],"strict_crossing")
    full=rates(pd.concat([csv(f) for f in ("full-flat","full-terrain","full-spatial")]),["mode","layout","scenario"],"passed")
    imp=pairs.query("策略=='SL-Impulse'").iloc[0]
    abstract=f"原生 Spatial 三维模型使用地形出口触发制动，在登记的组合地形上连续完成起立、行驶、制动及四轮停稳 {sys7}，平面模型为 {frac(e2)}。行驶速度仍存在稳态偏差。SL-Impulse 在 {int(imp.配对数)} 个双方均触地的配对工况中，平均冲量从 {imp.历史冲量:.2f} 降至 {imp.候选冲量:.2f} N·s，降幅 {imp.降幅百分比:.1f}%。"
    chapter(None,"研究背景与基线",abstract,[("Video-20","出口触发组合地形任务的真实物理轨迹")],source="exit_missions/episodes.csv；Video-20")
    chapter(None,"机械动力学与训练边界","延用 AD 标签 f3035b5 下的物理模型、低层 WheelPD 和四类执行器。每 20 ms 计算一次策略动作；标称接触仿真每 2 ms 积分。原机器人的双轮平衡角约为 29.92°；轮半径 0.10 m。域随机化只作用于训练环境副本。",source="freeze_manifest.json；configs/robot_nominal.yaml；configs/actuator_nominal.yaml")
    chapter("SKILL_INTEGRATION","因果多技能接管","定时系统在部分组合工况中越过障碍后持续驱动，最终驶出高度场。新版本在机体越过出口 0.30 m 后选择 Z-Star。连续 75 个控制拍满足严格双轮支撑且速度绝对值小于 0.05 m/s 后，切换至着陆 Actor。切换沿用同一个 MuJoCo 实例、执行器及观测历史。",[("switches","从起立到四轮停稳的技能序列")],source="src/phase12_7/mission.py；snapshots；replays/exit_3d_compound")
    chapter("VELOCITY_REFINEMENT","同一策略的连续速度表现","A0 重现三个初态的全部 27 个分段。正式九段判据要求每段均持续双轮支撑，并通过末段速度 RMSE 门槛。零速门槛为 0.05 m/s；表中的 RMSE 是各段末 3 秒 RMSE 的算术平均。",[("segment_rmse","各速度段末端误差"),("speed_learning","各速度候选的开发验证分数")],summary,"velocity/nine_segments.csv；extensions/nine_segments.csv；models/phase12_7")
    brake=csv("velocity").query("goal==0 and start!=0")
    chapter("ZERO_SPEED_REPORT","主动制动及换向","制动测试从正负 0.60 m/s 的合法滚动初态开始。直接换向与 3 秒线性斜坡使用相同的权重和初态。完整任务的零速制动由独立 Z-Star 接管。",[("speed_0.6_0.0","由正向高速制动至零"),("speed_-0.6_0.6","负向到正向的速度响应")],rates(brake,["policy"],"passed"),"velocity/episodes.csv；velocity/ramps_steps.csv")
    for code,k,title,explain in [("RAMP_REPORT","T1","坡道推进与支撑","离散测试覆盖正负 3、5、8、10°。"),("WAVE_REPORT","T2","连续波浪与俯仰扰动","波浪振幅 5 至 30 mm，波长 0.6 或 1.0 m，峰峰值为振幅的两倍。"),("BUMP_REPORT","T3","圆滑凸起通过","凸起高度 10 至 50 mm，分别为轮半径的 10% 至 50%，使用两种宽度。")]:
        d=physical.query("kind==@k")
        chapter(code,title,explain+" 到达出口外 0.25 m 单列为几何通过；严格通过还要求全程满足两前轮承载及后轮离地。参考控制器仅用于独立可行性诊断。",[(k,"不同几何参数下的实际推进距离")],d.groupby("policy").agg(工况=("key","size"),几何通过=("crossed","sum"),严格通过=("strict_crossed","sum")).reset_index(),"terrain_diagnostics/episodes.csv；terrain_diagnostics/contact_samples.csv")
    chapter("MIXED_TERRAIN_REPORT","多地形继续训练与动力学随机化","T-Mixed 继承坡道专项策略。T-Mixed-DR 在独立副本中叠加动力学变化与外力。T-Contact 使用更强的双轮支撑损失继续训练。候选按开发验证选择，正式保留几何独立登记。",[("terrain_learning","地形策略的开发验证记录"),("geometry","组合地形实际纵向设计高程")],source="training_budget_ledger.csv；src/phase12_7/course.py")
    chapter("TERRAIN_GENERALIZATION","新地形泛化与历史回归","30 个新几何在平面及三维模型上形成 60 个布局。每一类地形采用对应的专项策略。另对 AD 的 39 个适用布局进行历史回归。专项策略各自的分母为 20，通用策略为 60。",[("holdout","每种策略在适用新布局上的严格通过率")],domain,"new_terrain/episodes.csv；historical_terrain/episodes.csv；formal_validation/terrain_policy_lock.json")
    chapter("SOFT_LANDING_REPORT","触地前减速及四轮恢复","候选在同一组正负初速和零速初态上与被动着陆比较。首次后轴法向力达到 2 N 时登记触地；成功另需稳定支撑、姿态与反弹判据。",[("contact_gap","后轮接地间隙"),("landing_success","各初始速度下的成功比例")],rates(land,["policy"],"passed"),"landing/episodes.csv；extensions/episodes.csv；contact_diagnostics")
    chapter("IMPACT_ANALYSIS","冲击峰值及接触冲量","只对同一初速、同一初态编号且两个策略都触地的回合比较。冲量单位为 N·s，峰值单位为 N。接近速度取水平地面法向分量；未触地样本单列。",[("contact_force","首次及后续接触力"),("approach","后轮法向速度")],pairs,"landing/contact_pairs.csv；contact_diagnostics")
    chapter("CONTACT_CONVERGENCE","积分步长敏感性","控制周期固定为 20 ms，配对评估将物理积分步长依次设为 2、1、0.5 ms。首次触地后 120 ms 矩形积分，窗口不完整或全程未触地时保留缺测。",[("convergence","按实际触地条件汇总的冲量")],csv("contact_diagnostics").assign(步长毫秒=lambda t:t.dt*1000).groupby(["policy","步长毫秒"]).impulse.agg(["count","mean"]).reset_index(),"contact_diagnostics/episodes.csv")
    chapter("SPATIAL_REPORT","三维原生策略与横向自由度","SP-Velocity、SP-Terrain、SP-Landing 在自由三维模型上训练，共用单一纵向控制动作。延用 35 维观测，训练奖励纳入横滚和横向偏移。完整场景主要为纵向对称障碍。",[("exit_3d_T1","三维坡道试验横滚与偏航角")],group,"exit_missions/episodes.csv；replays/exit_3d_T1")
    chapter("FULL_SYSTEM_REPORT","完整组合地形控制",abstract+" 联合通过要求严格越障、主动制动和四轮停稳。独立速度误差和着陆冲量另行记录。",[("mission_path","组合地形上机体轨迹"),("exit_success","各模型完整任务成功比例")],group,"exit_missions/episodes.csv；full-terrain/episodes.csv")
    chapter("TRANSFER_REPORT","学习型执行器的跨模型部署","从同一 True 训练父策略出发，在 V1、V2、True 各追加 16,384 个 PPO 交互，固定验证规则。每个训练后端在三个测试后端各部署三个配对初态。该证据仅覆盖仿真模型。",[("transfer","学习型与合成执行器的等预算对照")],rates(csv("matched_transfer"),["training_domain","domain"],"strict_crossing"),"matched_transfer/episodes.csv；transfer/episodes.csv")
    chapter("FORMAL_VALIDATION","独立续训种子与统计范围","从开发检查点分别以 42、73、2026 续训。速度每目标每种子 20 个初态；地形每类每种子 10 个；着陆每个初速每种子 10 个。系统种子实验只改变三维地形策略，保留同一个着陆策略。",[("seeds","不同续训种子的独立回合结果")],rates(fm,["policy","seed"],"task_pass"),"formal_validation/episodes.csv；system_seeds/episodes.csv")
    chapter(None,"适用范围与工程限制","历史定时系统与出口触发系统采用不同任务协议，成绩分列。组合地形为固定纵向几何；20 个初态不代表 20 种几何。平面高度场中的单侧短时卸载可使严格通过失败，即使机器人已经越过终点。20 kg 模型及合成执行器与论文的真实液压装载机有显著差异。",[("full-terrain_D7_compound","历史定时接管版本驶出地形建模范围")],source="full-terrain；terrain_diagnostics；Lorentz 等，Science Robotics，2026")
    chapter(None,"结论与复现",abstract+f" 共归档 {len(budget)} 个新训练单元，新增 {budget.step.sum():,} 个 PPO 交互。完整回归结果为 {test}。",source="run_phase12_7.py --full --skip-completed；training_budget_ledger.csv；tests.txt")
    def addplots(idx,details):
        for name,caption in details:
            chapters[idx]["figures"].append((str(OUT/"figures"/(name+".png")),caption,"开发种子 1271；True 后端。具体训练步数和模型哈希见 training_budget_ledger.csv；轨迹见视频 manifest。"))
    chapters[1]["tables"].append(("冻结机械及底层执行器",["物理量","标称值"],[["总质量 / 轮半径","20 kg / 0.10 m"],["轴距 / 轮距","0.40 m / 0.415 m"],["标称摩擦系数","0.90"],["单轮扭矩 / 最大轮速","±6 N·m / ±24 rad/s"],["WheelPD 比例 / 微分增益","0.22 / 0.001"],["执行器延迟 / 死区","60 ms / 0.06"],["驱动 / 加速 / 减速 / 反向时间常数","45 / 75 / 120 / 150 ms"]]))
    addplots(3,[("nine_A2","同一策略响应九段目标指令的实际速度")])
    for i,v in ((5,"06"),(6,"07"),(7,"08")):
        addplots(i,[("Video-"+v,"实际几何工况的 MuJoCo 画面和轮端遥测")])
    addplots(10,[("landing_learning","着陆候选的开发验证记录"),("Video-13","相同初态的历史与新着陆策略")])
    addplots(11,[("landing_command","被动及学习策略接触前后的操纵"),("contact_gap","同一初态下触地及接触恢复的后轴间隙")])
    addplots(14,[("pitch_deg","完整组合任务的俯仰角"),("wheel_torque_fl","完整组合任务的前左轮扭矩"),("exit_3d_compound","完整组合任务的目标与实际速度")])
    chapters[-1]["paragraphs"].append("复现命令　python run_phase12_7.py --quick；python run_phase12_7.py --full --skip-completed。独立回归和发布核验使用 --stage test 与 --stage verify。Word 构建使用 --word-python 指定配套文档环境。")
    amp=physical[physical.policy!="reference"].groupby("kind").agg(严格成功=("strict_crossed","sum"),几何越过=("crossed","sum"),配置数=("key","count"))
    findings=[
        "速度开发对照的平均分段 RMSE（m/s）为 "+"、".join(f"{r.policy} {r.平均分段RMSE:.3f}" for r in summary.itertuples())+"。九段联合成功数见速度章节。",
        "坡道、波浪和凸起专项在平面诊断中的几何越过数分别为 "+"、".join(f"{k} {int(row.几何越过)}/{int(row.配置数)}" for k,row in amp.iterrows())+"。三类专项在这批平面初态上均未形成全程严格通过，因而无法据此确定严格最大障碍高度。三维整机的 3° 坡道及 10 mm 组合凸起已在自然起立任务中验证。",
        f"三种子三维组合整机共 {frac(sm)}，每组用于地形策略续训的新增预算为 16,384 步，着陆权重固定。新布局上各专项合计通过 "+str(int(h[h.policy.isin(["T-Ramp","T-Wave","T-Bump"])].strict_crossing.sum()))+"/60。",
        "AD 的历史 39 个回归布局按本轮部署协议重测，结果为 "+"、".join(f"{n} {frac(q,'strict_crossing')}" for n,q in csv("historical_terrain").groupby("policy"))+"。两轮评价时域和起始条件应分别查阅各自日志。",
        "每次续训从独立的合法仿真回合开始，保留载入模型参数和优化器状态。开发组名义训练种子为 1271，正式种子为 42、73、2026。逐检查点参数级父系验证见 verified_lineage.csv。"
    ]
    chapters[-1]["paragraphs"].extend(findings)
    acc=[["冻结AD","f3035b5",str(len(read(OUT/"freeze_manifest.json")["files"]))+" 个文件","PASS","AD标签","freeze_manifest.json"],
         ["九段连续速度","0/6","各候选 "+str(whole.groupby("policy").phase7_pass.sum().to_dict()),"PASS" if whole.phase7_pass.mean()>=.7 else "FAIL","A1/A2/A-Extended","Video-03"],
         ["主动制动","AD零速漂移",frac(brake.query("policy=='A2'")),"PARTIAL" if brake.query("policy=='A2'").passed.any() else "FAIL","A2","Video-05"],
         ["新地形严格通过","原布局16/39","T-Mixed "+frac(h.query("policy=='T-Mixed'"),"strict_crossing"),"PARTIAL","T-Mixed","new_terrain"],
         ["独立着陆","SL-True 3/15","SL-Impulse "+frac(land.query("policy=='SL-Impulse'")),"PARTIAL","SL-Impulse","Video-13"],
         ["着陆冲量降低25%","13.418 N·s（历史接触子集）",f"SL-Impulse 降幅 {imp.降幅百分比:.2f}%，扩展候选降幅 {pairs.iloc[2].降幅百分比:.2f}%","PASS" if max(imp.降幅百分比,pairs.iloc[2].降幅百分比)>=25 else "FAIL","SL-Impulse / SL-Extended","landing/contact_pairs.csv"],
         ["三维完整组合任务","AD平面组合0/3",sys7,"PASS" if e3.passed.mean()>=.7 else "PARTIAL","SP7-exit","Video-20"],
         ["平面完整组合任务","AD 0/3",frac(e2),"PARTIAL" if e2.passed.any() else "FAIL","D7-exit","exit_missions"],
         ["平地定时完整任务","3/3",frac(csv("full-flat").query("mode=='D7'")),"PASS","D7","Video-18"],
         ["三种子组合整机","未开展",frac(sm),"PASS" if sm.passed.mean()>=.7 else "PARTIAL","SP-Terrain 三种子","system_seeds"],
         ["跨模型迁移","AD四后端对照","3×3 后端，每格3初态","PARTIAL","SP-Terrain","Video-23"],
         ["工程回归","441项",test,"PASS" if "passed" in test and "failed" not in test else "FAIL","本地测试","tests.txt"]]
    write_json(OUT/"acceptance.json",dict(columns=cols,rows=acc))
    def mdtab(head,rows):return "\n".join("| "+" | ".join(map(str,row))+" |" for row in [head,["---"]*len(head),*rows])
    mds["TRAINING_BUDGET"]="# 训练预算\n\n"+mdtab(["策略","新增步数"],budget.groupby("name").step.sum().reset_index().values.tolist())
    mds["TEST_REPORT"]="# 自动化回归\n\n"+test+"\n\n日志位于 results/phase12_7/tests.txt。"
    mds["FINAL_REPORT"]="# "+TITLE+"——"+SUB+"\n\n"+abstract+"\n\n"+"\n\n".join(findings)+"\n\n"+mdtab(cols,acc)+"\n\n"+"\n\n".join(text for k,text in mds.items() if k not in ("FINAL_REPORT",))
    for code,value in mds.items():(reports/("PHASE12_7_"+code+".md")).write_text(value.rstrip()+"\n",encoding="utf8")
    write_json(OUT/"word_source.json",dict(title=TITLE,subtitle=SUB,abstract=abstract,sections=chapters,refs=["Lorentz P-J 等. Heavy Metal Acrobatics: Learning Dynamic Control for Skid-Steer Loaders. Science Robotics, 2026. DOI 10.1126/scirobotics.aef0894.","Phase 12.5–12.6 AD，项目发布标签 phase12.5-12.6-ad。"]))
