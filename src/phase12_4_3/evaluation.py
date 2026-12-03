"""Unseen paired nominal and perturbed experiments. Keep all unsuccessful starts."""
from dataclasses import replace
from itertools import product
from pathlib import Path

from ..phase12_2.dataset import altered_mechanics
from ..phase12_2.simulation import nominal
from ..phase12_4_1.capture import COLUMNS
from ..phase12_4_1.coordination import play
from .common import *
from .ppo import backend

BASIC=("two_wheel","eligible","switch","success_2","success_10","success_30","success_60","strict_60","low_speed_10")


def policy(group,seed):
    if group=="B0":return None
    if group=="S2":return original("learned_reference",seed)
    if group=="S3":return original("true",seed)
    if group=="S3-FT":return ready(OLD,"true",seed)
    if group=="P0":return ready(OLD,"learned_reference",seed)
    if group in ("F0","F1","F2") and (group=="F1" or seed==42):
        return ROOT/"models/phase12_4_2"/{"F0":"L1","F1":"L2","F2":"L4"}[group]/str(seed)/"best.zip"
    return MODELS/group/str(seed)/"best.zip"


def params(condition):
    mech,drive,act=nominal()
    delay,zone,scale,offset,mu,initial=60,.06,1.,0.,.9,0.
    if condition.startswith("delay"):delay=int(condition[5:])
    if condition.startswith("dead"):zone=float(condition[4:])
    if condition.startswith("mass") and condition!="mass_delay":scale=float(condition[4:])/20
    if condition.startswith("com"):offset=float(condition[3:])
    if condition.startswith("mu"):mu=float(condition[2:])
    if condition=="motion":initial=.11
    if condition=="mass_delay":scale,delay=1.2,120
    if condition=="offset_dead":offset,zone=.008,.12
    if condition=="slip_motion":mu,initial=.65,.12
    return dict(mechanics=altered_mechanics(mech,scale,offset,mu),actuator={**act,"delay":delay/1000,"deadzone":zone}),initial


def trial(job):
    stage,group,domain,seed,condition,n,duration=job
    dest=folder(OUT/stage/"runs")
    stem=f"{group}_{domain}_{seed}_{condition}"
    file=dest/(stem+".csv")
    if file.exists():
        return
    cp=policy(group,seed)
    cap=None if group=="B0" else capture("true" if group in ("S3","S3-FT") else "learned_reference",seed)
    path=None if domain=="true" else V1 if domain=="V1" else V2 if domain=="V2" else MODELS/"actuator"/domain/"42.pt"
    mode="true" if path is None else "learned_reference"
    rule=get_guard(PREVIOUS,"sensor" if condition=="sensor" else "common")
    options,offset=(None,0.) if condition in ("nominal","sensor") else params(condition)
    starts=[replace(s,speed=s.speed+offset) for s in cases()[:n]]
    with backend(path):
        stats,traces,_=play(mode,starts,evaluator(cp) if cp else None,evaluator(cap) if cap else None,
                rule,duration=duration,baseline=group=="B0",plant_options=options)
    for j,(r,tr) in enumerate(zip(stats,traces)):
        r.update(group=group,domain=domain,seed=seed,condition=condition,case_id=j,initial_speed=starts[j].speed,
                 actuator_sha=digest(path) if path else "true",actor_sha=digest(cp) if cp else "traditional",
                 capture_sha=digest(cap) if cap else "feedback",expected_horizon=duration)
        post=tr[tr[:,-1]==1]
        if len(post):
            tail=post[-250:]
            r.update(tail_max_speed=float(np.max(abs(tail[:,3]))),tail_mean_speed=float(tail[:,3].mean()),
                     signed_displacement=float(tr[-1,4]-tr[0,4]),total_distance=float(np.abs(np.diff(tr[:,4])).sum()),
                     slew_rms=float(np.sqrt(np.mean(np.diff(tr[:,5])**2))))
        swing=tr[tr[:,-1]==0]
        if len(swing)>1:
            power=swing[:,15:19]*swing[:,19:23]
            r["swing_positive_work_j"]=float(np.maximum(power,0).sum()*.02)
            r["swing_absolute_work_j"]=float(abs(power).sum()*.02)
            r["swing_distance_m"]=float(abs(np.diff(swing[:,4])).sum())
    if stage!="robustness":
        np.savez_compressed(file.with_suffix(".npz"),**{f"case_{i}":x for i,x in enumerate(traces)})
    pd.DataFrame(stats).to_csv(file,index=False)
    print(stem,sum(r["success_60"] for r in stats),"/",n,flush=True)


def summary(stage):
    dest=OUT/stage
    d=pd.concat([pd.read_csv(f,dtype={"domain":str}) for f in (dest/"runs").glob("*.csv")],ignore_index=True)
    d.to_csv(dest/"episodes.csv",index=False)
    for name,keys in (("by_seed",["group","domain","condition","seed"]),("summary",["group","domain","condition"])):
        g=d.groupby(keys)
        table=g[list(BASIC)].sum()
        table["episodes"]=g.size()
        table["conditional_capture"]=table.success_60/table.switch.replace(0,np.nan)
        table.to_csv(dest/(name+".csv"))
    if stage=="robustness":
        stage_name=np.select([~d.two_wheel,~d.eligible,~d.switch,~d.success_10,~d.success_60,~d.low_speed_10],
                             ["swing","no_candidate","no_switch","capture","long_balance","low_speed"],default="complete")
        d.assign(failure_stage=stage_name).groupby(["group","condition","failure_stage"]).size().rename("episodes").to_csv(
            dest/"failure_stages.csv")
    return d


def evaluation(stage,a,execute):
    jobs=[]
    if stage=="frozen_policy":
        configs=[(g,x) for g,x in product(("S2","S3","S3-FT","P0"),("V1","V2","true"))]
        configs += [("P0",k) for k in ("M00","M10","M01","M11")]
    elif stage=="transfer":
        configs=[(g,x) for g,x in product(("P1","P2"),("V1","V2","true"))]+[(g,"true") for g in ("P3","S3-FT","B0","F0","F1","F2")]
    else:
        configs=[(g,"true") for g in ("P1","P2","R01","R11","B0")]
    conditions=("nominal",) if stage!="robustness" else ("nominal","delay40","delay80","delay100","delay120","delay140","dead0.03","dead0.09","dead0.12","mass18","mass22","mass24","com-0.005","com0.005","mu0.70","motion","mass_delay","offset_dead","slip_motion")
    for group,domain in configs:
        for seed in ([42] if group=="B0" else SEEDS):
            for condition in conditions:
                jobs.append((stage,group,domain,seed,condition,30 if condition=="nominal" else 3,60.))
            if stage=="transfer" and group in ("P1","P2") and domain=="true":
                jobs.append((stage,group,domain,seed,"sensor",30,60.))
    execute(trial,jobs)
    d=summary(stage)
    if stage=="frozen_policy":
        from .capture_diagnostic import isolated
        if not (OUT/"frozen_policy/isolated_capture/summary.csv").exists():
            isolated(execute)
    return d


def study(stage,a,execute):
    if stage in ("frozen-policy","transfer","robustness"):
        return evaluation(stage.replace("-","_"),a,execute)
    if stage in ("low-speed","velocity-observation-audit"):
        from .slow import run
        return run(stage,a,execute)
    if stage in ("seed73-diagnosis","model-control-association","spatial"):
        from .diagnosis import run
        return run(stage,execute)
    from .delivery import deliver
    return deliver(stage,a)
