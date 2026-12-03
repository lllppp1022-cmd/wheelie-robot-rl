"""Independent task matrices and the registered release gates."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..phase12_5ar.common import Z_STAR, evaluator
from ..phase12_5ar.evaluation import evaluate
from .common import GROUPS, MODELS, OUT, ROOT, SEEDS, atomic_csv, config, digest, read, record_paths, state, write_json
from .evaluation import fixed_cases, rank, save_evaluation, task
from .parents import source
from .study import parallel

PRIMARY={"constant-velocity":("A","B"),"reversal":("C","D"),"independent-full-task":("E",)}


def read_frame(relative):
    path=OUT/relative
    return pd.read_csv(path,dtype={"domain":str,"training_domain":str}) if path.exists() else pd.DataFrame()


def file_base(stage):
    return OUT/stage.replace("-","_")


def evaluate_blocks(scenarios,domain,seed,**policy):
    """Release live MuJoCo plants between batches while retaining original case IDs."""
    rows,windows,arrays,prefixes,switches=[],[],[],[],[]
    for first in range(0,len(scenarios),20):
        result=evaluate(scenarios[first:first+20],domain,seed,**policy)
        for target,frame in ((rows,result[0]),(windows,result[1]),(switches,result[4])):
            if len(frame):
                target.append(frame.assign(case=frame["case"]+first))
        arrays.extend(result[2])
        prefixes.extend(result[3])
    concat=lambda parts: pd.concat(parts,ignore_index=True) if parts else pd.DataFrame()
    return concat(rows),concat(windows),arrays,prefixes,concat(switches),[],None


def evaluated(item):
    directory, modelpath, domain, name, condition, layout, skip = item
    torch.set_num_threads(1)
    modelpath=Path(modelpath)
    run=read(modelpath)
    checkpoint=modelpath.parent/"validation_best.zip"
    seed=run["seed"]
    split="test" if condition=="nominal" and layout=="planar" else "disturbance"
    if name=="parent":
        scenarios=fixed_cases(split,(run["lineage"]["goal"],),20)
    elif condition!="nominal" or layout=="3d":
        scenarios=task(split,name,4)
    else:
        scenarios=task(split,name)
    stem=f"{run['domain']}_{run['group']}_{seed}_{domain}_{name}_{condition}_{layout}"
    base=file_base(directory)/"runs"/stem
    existing=base.with_suffix(".csv")
    if skip and existing.is_file() and base.with_suffix(".npz").is_file():
        previous=pd.read_csv(existing,dtype={"domain":str,"training_domain":str})
        if len(previous)==len(scenarios) and previous.actor_sha.eq(digest(checkpoint)).all():
            return previous
        raise ValueError(f"Stored evaluation does not match checkpoint or case count at {base}")
    raw=evaluate_blocks(scenarios,domain,2026,actor=evaluator(checkpoint),source=checkpoint,
                 zpolicy=evaluator(Z_STAR) if name=="F" else None,condition=condition,layout=layout)
    frame=raw[0]
    for key,value in dict(group=run["group"],training_domain=run["domain"],training_seed=seed,parent=run["parent"],
                          parent_seed=run["lineage"]["parent_seed"],suite=name,evaluation_initial_state_seed=config()["seed"][split],
                          plant_reset_seed=2026).items():
        frame[key]=value
    save_evaluation(base,raw,scenarios)
    print(directory,stem,int(frame.passed.sum()),"/",len(frame),flush=True)
    return frame


def tables(jobs,stage,args):
    results=parallel(evaluated,jobs,args.workers)
    base=file_base(stage)
    keycols=["group","training_domain","training_seed","domain","suite","condition","layout","case"]
    tab=pd.concat(results,ignore_index=True)
    if (base/"episodes.csv").is_file():
        old=read_frame(base.relative_to(OUT)/"episodes.csv")
        tab=pd.concat([old,tab],ignore_index=True).drop_duplicates(keycols,keep="last")
    tab=tab.sort_values(keycols,ignore_index=True)
    atomic_csv(tab,base/"episodes.csv")
    key=["group","training_domain","training_seed","domain","layout","suite","target","command_interpolation","condition"]
    measures=tab.groupby(key,dropna=False).agg(episodes=("passed","size"),completed=("complete","sum"),
        strict=("strict","sum"),passed=("passed","sum"),zero5=("grade5","sum"),active_braking=("independent_brake","sum"),
        rmse=("last_rmse","median"),bias=("last_bias","median"),
        pitch_rms=("pitch_rms","median"),ticks=("ticks","sum")).reset_index()
    atomic_csv(measures,base/"summary.csv")
    return tab


def plan(stage,models,args,names,domains=None,conditions=("nominal",),layout="planar"):
    jobs=[]
    for location in models:
        run=read(location)
        if (args.group and run["group"]!=args.group) or (args.seed is not None and run["seed"]!=args.seed):
            continue
        for name,condition,domain in product(names,conditions,domains or (run["domain"],)):
            jobs.append((stage,str(location),domain,name,condition,layout,args.skip_completed))
    if not jobs:
        state(stage,"NOT RUN","No finished registered checkpoint matches the requested stage.")
        return None
    return tables(jobs,stage,args)


def retention():
    a=read_frame("constant_velocity/episodes.csv")
    frozen=read_frame("parent_reproduction/summary.csv")
    if a.empty or frozen.empty:
        return pd.DataFrame()
    rows=[]
    phases=[]
    for path in record_paths("formal"):
        run=read(path)
        name,seed,goal=run["group"],run["seed"],run["lineage"]["goal"]
        subset=a[a.group.eq(name)&a.training_seed.eq(seed)&a.suite.eq("A")&a.target.eq(goal)]
        parent=frozen[frozen.parent.eq(run["parent"])&frozen.selected&frozen.split.eq("new")]
        if len(subset)==20 and len(parent)==1:
            ref=parent.iloc[0]
            before=float(ref.passed/ref.episodes)
            after=float(subset.passed.mean())
            rows.append(dict(group=name,seed=seed,parent=run["parent"],parent_seed=ref.parent_seed,
                             target=goal,paired_cases=len(subset),parent_rate=before,final_rate=after,
                             forgetting_pp=100*(before-after),parent_rmse=ref.rmse,final_rmse=subset.last_rmse.median(),
                             delta_rmse=subset.last_rmse.median()-ref.rmse,strict_rate=subset.strict.mean(),
                             signed_bias=subset.last_bias.median(),pitch_rms=subset.pitch_rms.median(),
                             rms_action_change=subset.action_change_rms.median()))
        origin=run["validation"][0]["parent"]
        for val in run["validation"]:
            freeze=path.parent/f"validation_{val['step']}.csv"
            panel=pd.read_csv(freeze)
            here=panel[panel.evaluation_suite.eq("parent")]
            phases.append(dict(group=name,seed=seed,parent=run["parent"],target=goal,step=val["step"],
                               parent_rate=val["parent"],forgetting_pp=100*(origin-val["parent"]),
                               support_rate=here.strict.mean(),rmse=here.last_rmse.median(),
                               bias=here.last_bias.median(),pitch_rms=here.pitch_rms.median(),
                               rms_action_change=here.action_change_rms.median()))
    frame=pd.DataFrame(rows)
    if len(frame):
        atomic_csv(frame,OUT/"parent_retention"/"official.csv")
    if phases:
        atomic_csv(pd.DataFrame(phases),OUT/"parent_retention"/"checkpoints.csv")
    return frame


def paired_effects():
    """Do not treat paired rollout cases as independent continuation seeds."""
    a=read_frame("constant_velocity/episodes.csv")
    d=read_frame("reversal/episodes.csv")
    e=read_frame("independent_full_task/episodes.csv")
    keep=read_frame("parent_retention/official.csv")
    if a.empty or d.empty or e.empty:
        return pd.DataFrame()
    middle=a[a.suite.eq("B")]
    a=a[a.suite.eq("A")]
    rows=[]
    efficiencies=[]
    for modelpath in record_paths("formal"):
        r=read(modelpath)
        group,seed=r["group"],r["seed"]
        mask=lambda frame:frame[frame.group.eq(group)&frame.training_seed.eq(seed)]
        x,y,z=mask(a),mask(d),mask(e)
        if not (len(x) and len(y) and len(z)):
            continue
        ret=keep[keep.group.eq(group)&keep.seed.eq(seed)] if len(keep) else keep
        row=dict(group=group,seed=seed,parent=r["parent"],course=r["course"],official_cases=len(x)+len(mask(middle))+len(y)+len(z),
                 strict=x.strict.mean(),zero4=x[x.target.eq(0)].passed.mean(),zero5=x[x.target.eq(0)].grade5.mean(),
                 switch=y[y.suite.eq("C")].passed.mean(),reversal=y[y.suite.eq("D")].passed.mean(),
                 full=z.passed.mean(),full_support=z.strict.mean(),fixed_rmse=x.last_rmse.median(),
                 forgetting_pp=ret.forgetting_pp.iloc[0] if len(ret) else np.nan,
                 **{f"v_{k:+.2f}":x[x.target.eq(k)].passed.mean() for k in (-.20,-.10,.10,.20)})
        rows.append(row)
        stages=r["validation"]
        first=lambda key,target:next((v["step"] for v in stages if v[key]>=target),np.nan)
        efficiencies.append(dict(group=group,seed=seed,parent=first("parent",.8),first_positive=first("positive",.8),
                                 first_negative=first("negative",.8),first_all_nonzero=first("worst",.8),
                                 first_complete_program=first("full",.7)))
    index=pd.DataFrame(rows)
    if not len(index):
        return index
    atomic_csv(index,OUT/"ablation"/"seed_results.csv")
    atomic_csv(pd.DataFrame(efficiencies),OUT/"ablation"/"sample_efficiency.csv")
    metrics=["strict","zero4","switch","reversal","full","fixed_rmse","forgetting_pp",
             *(f"v_{k:+.2f}" for k in (-.20,-.10,.10,.20))]
    effects=[]
    comparisons=[(right,left,"curriculum") for left,right in (("GC1","GC2"),("GC3","GC4"),("GC5","GC6"))]
    comparisons += [(a,b,"initialization") for a,b in (("GC3","GC1"),("GC5","GC1"),("GC3","GC5"),
                                                         ("GC4","GC2"),("GC6","GC2"),("GC4","GC6"))]
    for g,h,factor in comparisons:
        p=index[index.group.eq(g)].set_index("seed")
        q=index[index.group.eq(h)].set_index("seed")
        for key in metrics:
            values=p[key]-q[key]
            effects.append(dict(factor=factor,left=g,right=h,metric=key,seeds=values.notna().sum(),
                                mean=values.mean(),median=values.median(),low=values.min(),high=values.max(),
                                seed42=values.get(42),seed73=values.get(73),seed2026=values.get(2026)))
    atomic_csv(pd.DataFrame(effects),OUT/"ablation"/"paired_effects.csv")
    return index


def register_candidate():
    """Lock the group and visualization seed using validation before Task A–F."""
    output=OUT/"validation_nomination.json"
    records=[read(path) for path in record_paths("formal")]
    if len(records)!=len(GROUPS)*len(SEEDS):
        return None
    grouped={}
    for name in GROUPS:
        ranking=[]
        signatures={}
        for run in sorted((r for r in records if r["group"]==name),key=lambda r:r["seed"]):
            selected=next(v for v in run["validation"] if v["step"]==run["best_at"])
            ranking.append((run["seed"],rank(selected)))
            signatures[str(run["seed"])]=run["weights_sha256"]
        if {s for s,_ in ranking}!=set(SEEDS):
            raise ValueError(f"Incomplete seed set for {name}")
        grouped[name]=dict(mean=np.mean([r for _,r in ranking],axis=0).tolist(),
                           representative_seed=max(ranking,key=lambda row:row[1])[0],checkpoints=signatures)
    chosen=max(GROUPS,key=lambda name:tuple(grouped[name]["mean"]))
    nomination=dict(group=chosen,seed=grouped[chosen]["representative_seed"],groups=grouped,
                    selection="Mean pre-registered validation rank across 3 seeds at individually selected validation checkpoints. Fixed group order breaks ties.")
    if output.exists() and read(output)!=nomination:
        raise ValueError("Formal validation nomination changed after registration")
    if not output.exists():
        write_json(output,nomination)
    return nomination


def qualified_group():
    manifest=read(OUT/"qualified_velocity.json",{})
    return manifest.get("group")


def qualification():
    keep=retention()
    rows=paired_effects()
    if len(rows)!=18:
        return None
    thresholds=config()["thresholds"]
    columns=[f"v_{k:+.2f}" for k in (-.20,-.10,.10,.20)]
    results=[]
    for g,block in rows.groupby("group"):
        core=(block[columns].mean()>=thresholds["fixed_nonzero"]).all()
        stable=core and block.strict.mean()>=thresholds["strict_support"] and block.zero4.mean()>=thresholds["zero4"]
        dynamic=block.switch.mean()>=thresholds["switching"] and block.reversal.mean()>=thresholds["switching"]
        retained=(block.forgetting_pp<=100*thresholds["parent_max_forgetting"]+1e-8).all()
        common=stable and dynamic and retained and block.full.mean()>=thresholds["full"]
        reliable=retained and (block[columns]>0).all().all() and block.full.min()>=thresholds["worst_seed"]
        results.append(dict(group=g,single_actor=bool(common),reliable=bool(reliable),eligible=bool(common and reliable),
                            strict=float(block.strict.mean()),worst_target=float(block[columns].mean().min()),
                            zero4=float(block.zero4.mean()),switch=float(block.switch.mean()),reversal=float(block.reversal.mean()),
                            full=float(block.full.mean()),worst_full=float(block.full.min()),max_forgetting_pp=float(block.forgetting_pp.max())))
    atomic_csv(pd.DataFrame(results),OUT/"ablation"/"qualification.csv")
    by_group={r["group"]:r for r in results}
    nominated=register_candidate()
    group=nominated["group"]
    released=by_group[group]["eligible"]
    members=[path.parent/"validation_best.zip" for path in record_paths("formal") if read(path)["group"]==group]
    write_json(OUT/"qualified_velocity.json",dict(name="V-Star" if released else "V-Candidate",
        group=group if released else None,nominated_group=group,
        selection="Group locked by validation before independent scoring; all six groups reported.",
        checkpoints=[str(p) for p in members],official=by_group[group]))
    return results


def transfer_parent(item):
    name,domain,skip=item
    checkpoint=MODELS/"frozen_parents"/name/"expanded_initial.zip"
    scenarios=[]
    names=[]
    for label in ("A","C","D","E"):
        block=task("test",label)
        names.extend([label]*len(block))
        scenarios.extend(block)
    base=OUT/"transfer"/"parent_runs"/f"{name}_{domain}"
    if skip and base.with_suffix(".csv").exists() and base.with_suffix(".npz").exists():
        return pd.read_csv(base.with_suffix(".csv"),dtype={"domain":str})
    raw=evaluate_blocks(scenarios,domain,2026,actor=evaluator(checkpoint),source=checkpoint)
    raw[0]["suite"]=names
    raw[0]["parent"]=name
    save_evaluation(base,raw,scenarios)
    return raw[0]


def transfer_baselines(group,args):
    parent=GROUPS[group][0]
    rows=parallel(transfer_parent,[(parent,domain,args.skip_completed) for domain in ("V1","V2","true")],args.workers)
    raw=pd.concat(rows,ignore_index=True)
    atomic_csv(raw,OUT/"transfer"/"parent_zero_update_episodes.csv")
    summary=raw.groupby(["parent","domain","suite","target"],dropna=False).agg(
        count=("passed","size"),successful=("passed","sum"),strict=("strict","mean"),rmse=("last_rmse","median"),
        bias=("last_bias","median")).reset_index()
    atomic_csv(summary,OUT/"transfer"/"parent_zero_update_summary.csv")


def assess(stage,args):
    models=record_paths("formal")
    if stage=="goal-response":
        from .probe import goal_response
        return goal_response(args.skip_completed)
    if stage=="parent-retention":
        result=retention()
        state(stage,"PASS" if len(result)==18 else "PARTIAL",f"{len(result)}/18 official paired retained-task records.")
        return result
    if stage in PRIMARY:
        if not register_candidate():
            state(stage,"BLOCKED","All 18 formal runs are required for pre-test candidate registration.")
            return
        tab=plan(stage,models,args,PRIMARY[stage])
        if stage=="constant-velocity":
            retained=retention()
            state("parent-retention","PASS" if len(retained)==18 else "PARTIAL",
                  f"{len(retained)}/18 matched retained-task records, including failures.")
        if stage=="independent-full-task":
            qualification()
        return tab
    group=qualified_group()
    if not group:
        state(stage,"NOT RUN","True goal-conditioned control and three-seed acceptance did not release this stage.")
        return
    true=[p for p in models if read(p)["group"]==group]
    if stage=="transfer":
        transfer_baselines(group,args)
        result=plan(stage,true+record_paths("transfer_V1")+record_paths("transfer_V2"),args,
                    ("A","C","D","E","parent"),("V1","V2","true"))
        if result is not None:
            checks=[]
            for actuator in ("V1","V2"):
                block=result[result.training_domain.eq(actuator)&result.domain.eq("true")]
                rates=block[block.suite.eq("A")].groupby("target").passed.mean()
                programs=block[block.suite.eq("E")].groupby("training_seed").passed.mean()
                changes=block[block.suite.isin(("C","D"))].groupby("suite").passed.mean()
                checks.append(len(rates)==5 and rates.min()>=.8 and len(programs)==3 and programs.min()>=.6
                              and programs.mean()>=.7 and len(changes)==2 and changes.min()>=.75
                              and block[block.suite.eq("A")].strict.mean()>=.9)
            complete=len(result.groupby(["training_domain","domain","training_seed"]))==27
            status="PASS" if complete and any(checks) else "FAIL" if complete else "PARTIAL"
            write_json(OUT/"transfer"/"acceptance.json",dict(status=status,reason=f"V1→True={bool(checks[0])}, V2→True={bool(checks[1])}."))
        return result
    elif stage=="full-task":
        result=plan(stage,true,args,("E","B-direct","F"))
        if result is not None:
            f=result[result.suite.eq("F")]
            rates=f.groupby("training_seed").passed.mean()
            passed=len(f)==90 and f.strict.mean()>=.9 and f.passed.mean()>=.7 and rates.min()>=.6 and f.grade5.mean()>=.8
            write_json(OUT/"full_task"/"acceptance.json",dict(status="PASS" if passed else "FAIL",
                        episodes=len(f),strict=float(f.strict.mean()),full=float(f.passed.mean()),
                        final_high_quality=float(f.grade5.mean()),worst_seed=float(rates.min())))
        return result
    elif stage=="skill-handover":
        return plan(stage,true,args,("B-direct","F"))
    elif stage=="robustness":
        return plan(stage,true,args,("A","D"),conditions=("push10_0.2","push-10_0.2","push20_0.1","push-20_0.1"))
    elif stage=="spatial":
        return plan(stage,true,args,("A","C","D","F"),layout="3d")
    raise ValueError(f"Unknown evaluation stage {stage}")
