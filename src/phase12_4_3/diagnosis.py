"""Same-start interventions, offline branch scans and conditional spatial evaluation."""
from dataclasses import replace
from itertools import product

from ..phase12_4.plant import Start
from ..phase12_4_2.model_audit import matched
from ..phase12_4_1 import capture as cp
from ..phase12_4_1.coordination import play
from ..phase12_4_1.guards import get_guard
from .data import COLUMNS
from .common import *
from .evaluation import policy
from .ppo import backend


def scan(job):
    from .slow import snapshot_pool
    group,seed=job
    path=policy(group,seed)
    actor=evaluator(capture("learned_reference",seed))
    cohort=12437681
    snapshots=snapshot_pool("true",path,seed,cohort,5,scan=True)
    starts=[Start(speed=float(v)) for v in np.random.default_rng(cohort).uniform(-.064,.064,5)]
    main,traces,_=play("true",starts,evaluator(path),actor,get_guard(PREVIOUS),duration=10)
    rows=[]
    for i,r in enumerate(main):
        pool=[x for x in snapshots if x["trajectory_id"]==f"{cohort}-{i}"]
        values,logs,_=cp.evaluate(actor,"true",pool,10.) if pool else ([],[],[])
        for x,y in zip(pool,values):
            rows.append(dict(group=group,seed=seed,case=i,actual_switch=r["switch"],actual_success=r["success_10"],
                tick=x["record"]["tick"],guard=x["record"]["guard"],oracle_success=y["success_10"],reason=y["reason"]))
        if not pool:
            rows.append(dict(group=group,seed=seed,case=i,actual_switch=r["switch"],actual_success=r["success_10"],
                tick=-1,guard=False,oracle_success=False,reason="no_scanned_state"))
    return rows


def interventions(job):
    seed,domain=job
    out=folder(OUT/"seed73_diagnostics")
    case=ground_cases(12437581,1,.05)[0]
    old=policy("P0",seed)
    cap=capture("learned_reference",seed)
    rule=get_guard(PREVIOUS)
    mode="true" if domain=="true" else "learned_reference"
    path={"V1":V1,"V2":V2,"true":None}[domain]
    with backend(path):
        results,traces,_=play(mode,[case],evaluator(old),evaluator(cap),rule,duration=3.)
    tr=traces[0]
    pd.DataFrame(tr,columns=[*cp.COLUMNS,"skill"]).to_csv(out/f"policy_{seed}_{domain}.csv",index=False)
    u=tr[1:,5]
    onset=np.flatnonzero((np.signbit(u[1:])!=np.signbit(u[:-1]))&(np.abs(np.diff(u))>.3))
    onset=int(onset[0]+1) if len(onset) else int(np.argmax(abs(np.diff(u)))+1)
    cases_u={"nominal":u,"gain_0.95":np.clip(u*.95,-1,1),"gain_1.05":np.clip(u*1.05,-1,1),
             "external_delay1":np.r_[0,u[:-1]],"external_delay2":np.r_[0,0,u[:-2]]}
    for delta in (-2,-1,1,2):
        arr=u.copy()
        if delta>0:arr[onset:onset+delta]=u[max(0,onset-1)]
        else:arr[max(0,onset+delta):onset]=u[onset]
        cases_u[f"switch_{delta:+d}"]=arr
    rows=[]
    for label,commands in cases_u.items():
        t=matched("true",case,commands,rule,12437581)
        rows.append(dict(source_domain=domain,seed=seed,intervention=label,first_command_reversal_tick=onset,
            peak_rate=float(abs(t.rate).max()),max_pitch=float(t.pitch.max()),entered=bool(t.candidate.any()),
            first_candidate_s=t.time[t.candidate>0].min(),first_lift_s=t.time[(t.front>0)&(t.rear==0)].min(),
            closed_loop_success_2=results[0]["success_2"],closed_loop_switch=results[0]["switch"]))
    return rows


def association():
    from scipy.stats import spearmanr
    p=pd.concat([pd.read_csv(f) for f in (OUT/"prediction_validation/test").glob("*.csv")])
    groups=["V1","M00","M10","M01","M11"]
    phys=pd.read_csv(OUT/"closed_loop/test.csv")
    trials=pd.read_csv(OUT/"frozen_policy/summary.csv",dtype={"domain":str})
    rows=[]
    for group in groups:
        name=group if group=="V1" else group+"_42"
        f=p[(p.model==name)&(p.method=="free")&(p.subset!="A")]
        t=phys[phys.model.eq(name)]
        c=trials[(trials.group=="P0")&(trials.domain==group)].iloc[0]
        rows.append(dict(model=group,free1=f[f.h==1].rmse.median(),free25=f[f.h==25].rmse.median(),free100=f[f.h==100].rmse.median(),
            e5_ref=t[t.phase=="E5"].ref_0.median(),e4_pitch=t[t.phase=="E4"].pitch.median(),
            frozen_fraction=c.success_60/c.episodes))
    d=pd.DataFrame(rows)
    root=folder(OUT/"model_control_association")
    d.to_csv(root/"models.csv",index=False)
    raw=phys[phys.phase=="all"].merge(pd.read_csv(DATA/"trajectory_index.csv")[["trajectory_id","source_type","failed"]],left_on="id",right_on="trajectory_id")
    raw=raw[(raw.source_type.isin(["D6","D7","D8","D9","D10","D11"]))]
    raw.to_csv(root/"paired_trajectories.csv",index=False)
    rr=[]
    for model,g in raw.groupby("model"):
        for col in ("ref_0","pitch","rate","contact_mismatch"):
            rho=spearmanr(g[col],g.failed).statistic if g.failed.nunique()>1 and g[col].nunique()>1 else np.nan
            rr.append(dict(model=model,level="trajectory",metric=col,n=len(g),rho=rho))
    for col in ("free1","free25","free100","e5_ref","e4_pitch"):
        rr.append(dict(model="all",level="model",metric=col,n=len(d),rho=spearmanr(d[col],d.frozen_fraction).statistic))
    pd.DataFrame(rr).to_csv(root/"spearman.csv",index=False)


def run(stage,execute):
    if stage=="model-control-association":return association()
    if stage=="seed73-diagnosis":
        root=folder(OUT/"seed73_diagnostics")
        x=execute(interventions,list(product(SEEDS,("V1","V2","true"))))
        pd.DataFrame([r for v in x for r in v]).to_csv(root/"bounded_interventions.csv",index=False)
        x=execute(scan,list(product(("P0","P1","P2"),SEEDS)))
        pd.DataFrame([r for v in x for r in v]).to_csv(root/"offline_capture_scan.csv",index=False)
        return
    from ..phase12_4_1.robustness import spatial_variants
    from ..phase12_4_2.study import spatial_job
    root=folder(OUT/"spatial")
    d=pd.read_csv(OUT/"transfer/by_seed.csv",dtype={"domain":str})
    sub=d[(d.group=="P2")&(d.domain=="true")&(d.condition=="nominal")]
    eligible=len(sub)==3 and sub.success_60.sum()>=72 and sub.success_60.min()>=21 and sub.eligible.sum()>=81 and sub.two_wheel.sum()>=86 and sub.success_60.sum()>=.9*sub.switch.sum()
    if not eligible:
        write_json(root/"status.json",dict(status="NOT RUN",reason="Prospective nominal migration gate",success=sub.success_60.tolist()))
        return
    jobs=[]
    for tag,layout,opts,override,force in spatial_variants():
        for seed in SEEDS:
            jobs.append((root,"P2","V2","true",seed,seed,policy("P2",seed),capture("learned_reference",seed),get_guard(PREVIOUS),
                [replace(s,**override) for s in cases()[:3]],layout,60.,tag,opts,force))
    raw=execute(spatial_job,jobs)
    pd.DataFrame([r for v in raw for r in v]).to_csv(root/"episodes.csv",index=False)
    write_json(root/"status.json",dict(status="PASS",episodes=sum(map(len,raw))))
