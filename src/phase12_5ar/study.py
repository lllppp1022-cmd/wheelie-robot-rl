"""Finite research budgets, independent gates and paired model evaluation."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .common import MODELS, OUT, SEEDS, Z_STAR, atomic_csv, digest, evaluator, protocol, report, write_json
from .evaluation import evaluate, fixed_trials, save, task_trials
from .training import Job, train

INITIALIZATIONS=("Scratch","C3","ZStar")


def read(path,fallback=None):
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else fallback


def pool(function,items,workers):
    if workers==1:
        return [function(item) for item in items]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(function,items,chunksize=1))


def one(job):
    config,skip,resume=job
    return Path(train(config,resume=resume,skip=skip))


def jobs_path(mode):
    return sorted((MODELS/mode).glob("*/*/*/run.json"))


def collect(mode):
    rows=[]
    for path in jobs_path(mode):
        r=read(path)
        rows.append({**r,**r["development"],"model_dir":str(path.parent)})
    return pd.DataFrame(rows)


def launch(configs,args):
    if args.seed is not None:
        configs=[j for j in configs if j.seed==args.seed]
    if args.actuator is not None:
        configs=[j for j in configs if j.domain==args.actuator]
    if args.initialization is not None:
        configs=[j for j in configs if j.initialization==args.initialization]
    if args.target_velocity is not None:
        configs=[j for j in configs if j.target==args.target_velocity]
    return pool(one,[(j,args.skip_completed,args.resume or args.skip_completed) for j in configs],args.workers)


def config(args,group,domain,initialization,seed,target,budget,mode,observation="VO2",reward="VR1",noise=None):
    training=protocol()["training"]
    return Job(group,domain,initialization,seed,target,args.timesteps or (training["quick"] if args.quick else budget),
        args.num_envs or training["envs"],args.observation_mode or observation,args.reward_mode or reward,
        args.curriculum or "mixed",training["log_std"] if noise is None else noise,mode,args.checkpoint)


def annotate(stage,status,reason):
    print(f"{stage} {status}: {reason}",flush=True)
    write_json(OUT/"stage_status"/(stage+".json"),{"stage":stage,"status":status,"reason":reason})


def fixed_qualified(episodes,initializations):
    qualified=[]
    for name in initializations:
        subset=episodes[episodes.group.eq("TP-"+name)]
        cells=subset.groupby(["training_seed","target"]).agg(
            support=("strict","mean"),tracking=("passed","mean"),cases=("case","size"))
        if len(cells)==6 and (cells.cases==20).all() and (cells.support>=.9).all() and (cells.tracking>=.8).all():
            qualified.append(name)
    return qualified


def controls_for_comparison(args):
    return args.seed is None and args.initialization is None and args.target_velocity is None and not args.quick


def train_stage(stage,args):
    cfg=protocol()["training"]
    dev=protocol()["development_seed"]
    if stage=="ideal-diagnostic":
        launch([config(args,"IP+" if goal>0 else "IP-","ideal","Scratch",dev,goal,
                       cfg["ideal"],"ideal_diagnostic",observation="VO1")
                for goal in (.2,-.2)],args)
        data=collect("ideal_diagnostic")
        if len(data):
            atomic_csv(data.drop(columns=["reward_totals","tally"]),OUT/"ideal_diagnostic"/"training.csv")
            independent_checks("ideal_diagnostic","ideal_diagnostic",args,quick=args.quick)
        return
    if stage=="ideal-domain-check":
        models=jobs_path("ideal_diagnostic")
        jobs=[("ideal_domain_check",str(path),domain,"fixed",20,args.skip_completed,"nominal","planar")
              for path,domain in product(models,("ideal","true"))]
        return summarize(jobs,"ideal_domain_check",args)
    if stage in ("fixed-positive","fixed-negative"):
        target=.20 if stage=="fixed-positive" else -.20
        launch([config(args,"TP-"+style,"true",style,dev,target,cfg["pilot"],"fixed_development")
                for style in INITIALIZATIONS],args)
        return
    if stage=="exploration-check":
        launch([config(args,f"TP-ZStar-std{noise:+.1f}","true","ZStar",dev,target,cfg["pilot"],
                       "exploration_diagnostic",noise=noise) for noise,target in product((-2.5,-1.0),(.2,-.2))],args)
        baseline=collect("fixed_development")
        baseline=baseline[baseline.initialization.eq("ZStar")] if len(baseline) else baseline
        contrast=pd.concat([baseline,collect("exploration_diagnostic")],ignore_index=True)
        if len(contrast):
            atomic_csv(contrast.drop(columns=["tally","reward_totals"]),OUT/"fixed_velocity"/"exploration.csv")
        return
    if stage=="initialization-ablation":
        pilot=collect("fixed_development")
        if pilot.empty:
            return annotate(stage,"NOT RUN","Independent True fixed-direction development is pending")
        stages=[pilot]
        controls=args.seed is None and args.initialization is None and args.target_velocity is None
        if controls_for_comparison(args):
            for budget,mode in ((2*cfg["pilot"],"fixed_extended"),(cfg["fixed"],"fixed_diagnostic")):
                if mode=="fixed_diagnostic":
                    ideal=collect("ideal_diagnostic")
                    if ideal.empty or not (ideal.success>=.8).all():
                        break
                launch([config(args,"TP-"+init,"true",init,dev,target,budget,mode)
                        for init,target in product(INITIALIZATIONS,(.20,-.20))],args)
                stages.append(collect(mode))
        combined=pd.concat(stages,ignore_index=True)
        atomic_csv(combined.drop(columns=["tally","reward_totals"]),OUT/"fixed_velocity"/"pilot_training.csv")
        latest=stages[-1]
        candidates={float(cfg["log_std"]):latest}
        variants=collect("exploration_diagnostic")
        if len(variants) and controls:
            candidates.update({float(noise):frame for noise,frame in variants.groupby("log_std")})
        assessed=[]
        for noise,frame in candidates.items():
            grouped=frame.groupby("target").agg(best_rate=("success","max"),lowest_rmse=("rmse","min"))
            viable=len(grouped)==2 and ((grouped.best_rate>=.25) | (grouped.lowest_rmse<=.075)).all()
            assessed.append(dict(log_std=noise,advance=bool(viable),evidence=grouped.reset_index().to_dict("records"),
                                 worst_success=float(grouped.best_rate.min()),worst_rmse=float(grouped.lowest_rmse.max())))
        found=[item for item in assessed if item["advance"]]
        selection=max(found,key=lambda item:(item["worst_success"],-item["worst_rmse"])) if found else assessed[0]
        go=bool(found)
        noise=selection["log_std"]
        write_json(OUT/"fixed_pilot_gate.json",dict(selection,common_budgets=sorted(map(int,combined.budget.unique())),
                   alternatives=assessed,
                   rule="Both signs require development success or median RMSE <= 0.075 m/s. The selected exploration applies equally to every formal initialization."))
        if controls and len(jobs_path("fixed_diagnostic"))==6:
            independent_checks("fixed_diagnostic","fixed_diagnostic",args)
        if not go:
            return annotate(stage,"NOT RUN","The finite True pilots did not establish fixed signed tracking in both directions")
        launch([config(args,"TP-"+init,"true",init,seed,g,cfg["fixed"],"fixed_velocity",noise=noise)
                for init,seed,g in product(INITIALIZATIONS,SEEDS,(.20,-.20))],args)
        tested=independent_checks("fixed_velocity","initialization_ablation",args,quick=args.quick)
        dev=collect("fixed_velocity")
        if len(dev):
            panel=(dev.groupby(["initialization","target"]).support.min()>=.9)&(dev.groupby(["initialization","target"]).success.mean()>=.8)
            bidirectional=panel.groupby("initialization").all()
            complete=len(dev)==18
            suitable=[name for name,allowed in bidirectional.items() if allowed and len(dev[dev.initialization.eq(name)])==6]
            confirmed=fixed_qualified(tested,suitable) if complete and tested is not None else []
            write_json(OUT/"fixed_formal_gate.json",dict(advance=bool(suitable and complete),groups=suitable,
                      deployment_qualified=confirmed,selection="development model choice and independent test confirmation",
                      registered_runs=len(dev)))
            annotate(stage,"PASS" if confirmed else "FAIL" if complete else "PARTIAL",
                     f"Completed {len(dev)}/18 formal training units. Independent bidirectional groups: {', '.join(confirmed) or 'none'}")
        return tested
    if stage=="goal-conditioned":
        fixed_gate=read(OUT/"fixed_formal_gate.json",{})
        results=OUT/"initialization_ablation"/"episodes.csv"
        if not fixed_gate.get("advance",False) or not results.is_file():
            return annotate(stage,"NOT RUN","Fixed True bidirectional learning gate was not reached")
        episodes=pd.read_csv(results)
        if not fixed_qualified(episodes,fixed_gate["groups"]):
            return annotate(stage,"NOT RUN","True fixed tracking failed the independent three-seed evaluation")
        normal=float(cfg["log_std"])
        tested_noise=read(OUT/"fixed_pilot_gate.json",{}).get("log_std",normal)
        variants=[config(args,"VG-"+init,"true",init,dev,None,cfg["conditioned"],"goal_development",noise=normal)
                  for init in INITIALIZATIONS]
        variants += [config(args,"VG-Compact","true","Scratch",dev,None,cfg["conditioned"],"goal_development",
                            observation="VO1",noise=normal),
                     config(args,"VG-Oracle","true","Scratch",dev,None,cfg["conditioned"],"goal_development",
                            observation="VO3",noise=normal)]
        launch(variants,args)
        dev_results=collect("goal_development")
        if dev_results.empty:
            return
        def rank(frame):
            deployable=frame[frame.observation.eq("VO2")]
            return deployable.sort_values(["worst_goal","switch_success","rmse"],ascending=[False,False,True]).iloc[0]

        def viable(candidate):
            return candidate.worst_goal>=.8 and candidate.switch_success>=.75 and candidate.support>=.9

        select=rank(dev_results)
        if not viable(select) and tested_noise!=normal and controls_for_comparison(args):
            launch([config(args,"VG-"+init,"true",init,dev,None,cfg["conditioned"],"goal_reduced_noise",noise=tested_noise)
                    for init in INITIALIZATIONS],args)
            dev_results=pd.concat([dev_results,collect("goal_reduced_noise")],ignore_index=True)
            select=rank(dev_results)
        atomic_csv(dev_results.drop(columns=["tally","reward_totals"]),OUT/"goal_conditioned"/"development.csv")
        ready=viable(select)
        from .goal_probe import run as probe
        probe(skip=args.skip_completed)
        write_json(OUT/"goal_pilot_gate.json",dict(advance=bool(ready),group=select.group,initialization=select.initialization,
                   observation=select.observation,reward=select.reward,log_std=select.log_std,
                   worst_goal=select.worst_goal,switch=select.switch_success,support=select.support))
        if not ready:
            return annotate(stage,"PARTIAL","Conditioned actor candidates studied. No eligible jointly tracking checkpoint")
        jobs=[config(args,"VG-"+init,"true",init,seed,None,cfg["extension"],"goal_conditioned",
                     select.observation,select.reward,float(select.log_std))
              for init,seed in product(INITIALIZATIONS,SEEDS)]
        launch(jobs,args)
        independent_checks("goal_conditioned","goal_conditioned",args,quick=args.quick)
        return
    gate=read(OUT/"goal_pilot_gate.json",{})
    if not gate.get("advance",False):
        return annotate(stage,"NOT RUN","Independent conditioned development gate was not reached")
    domain={"train-true":"true","train-v1":"V1","train-v2":"V2"}[stage]
    group={"true":"VT-True","V1":"VT-V1","V2":"VT-V2"}[domain]
    launch([config(args,group,domain,gate["initialization"],seed,None,cfg["extension"],"transfer_training",
                   gate["observation"],gate["reward"],gate["log_std"]) for seed in SEEDS],args)


def performed_job(item):
    directory,record_path,domain,task,count,skip,condition,layout=item
    torch.set_num_threads(1)
    info=read(Path(record_path))
    path=Path(record_path).parent/"validation_best.zip"
    if task=="fixed":
        split="diagnostic" if directory in ("fixed_diagnostic","ideal_domain_check") else "test"
        trials=fixed_trials(split,(info["target"],),count)
    else:
        split="disturbance" if condition!="nominal" or layout=="3d" else "test"
        trials=task_trials(split,task,count)
    tag=condition.replace(".","p")
    name=f"{info['group']}_{info['seed']}_{info['target_key'] if 'target_key' in info else ('goal' if info['target'] is None else ('plus' if info['target']>0 else 'minus'))}_{domain}_{task}_{layout}_{tag}"
    result_path=OUT/directory/"runs"/name
    if skip and result_path.with_suffix(".csv").exists() and result_path.with_suffix(".npz").exists():
        return pd.read_csv(result_path.with_suffix(".csv"),dtype={"domain":str,"training_domain":str})
    model=evaluator(path)
    values=evaluate(trials,domain,info["seed"] if info["seed"] in SEEDS else 2026,actor=model,obs=info["observation"],
                    profile=info["reward"],source=path,condition=condition,layout=layout,zpolicy=evaluator(Z_STAR))
    values[0].insert(0,"group",info["group"])
    values[0].insert(1,"training_domain",info["domain"])
    values[0].insert(2,"training_seed",info["seed"])
    save(result_path,values)
    print(directory,name,int(values[0].passed.sum()),"/",len(values[0]),flush=True)
    return values[0]


def summarize(jobs,directory,args):
    if not jobs:
        return annotate(directory,"NOT RUN","No eligible registered velocity policy for this stage")
    rows=pd.concat(pool(performed_job,jobs,args.workers),ignore_index=True)
    atomic_csv(rows,OUT/directory/"episodes.csv")
    summary=rows.groupby(["group","training_seed","training_domain","domain","task","target","layout","mode","condition"],
                         dropna=False).agg(trials=("case","size"),support=("complete","sum"),strict=("strict","sum"),
                         successes=("passed","sum"),grade5=("grade5","sum"),brake=("independent_brake","sum"),
                         rmse=("last_rmse","median")).reset_index()
    atomic_csv(summary,OUT/directory/"summary.csv")
    return rows


def independent_checks(mode,directory,args,quick=False):
    records=jobs_path(mode)
    if directory=="fixed_diagnostic":
        starts={f"{g:+.2f}":[asdict(case.start) for case in fixed_trials("diagnostic",(g,),20)] for g in (-.2,.2)}
        write_json(OUT/directory/"protocol.json",dict(split="diagnostic",duration_s=60.,starts=starts,
                   mechanisms=["speed RMSE","signed error","attitude","strict front support"],seeds=[1701]))
    jobs=[]
    for p in records:
        info=read(p)
        if args.seed is not None and info["seed"]!=args.seed:
            continue
        jobs.extend((directory,str(p),info["domain"],task,2 if quick else 20,args.skip_completed,"nominal","planar")
                    for task in (("A","C","D","E") if info["target"] is None else ("fixed",)))
    return summarize(jobs,directory,args)


def evaluation_stage(stage,args):
    models=jobs_path("transfer_training")
    if stage in ("skill-handover","full-task","robustness","spatial") and models:
        choice=select_velocity()
        if not choice:
            return annotate(stage,"NOT RUN","No conditioned deployment checkpoint passed the independent full-program development check")
        models=[m for m in models if read(m)["domain"]=="true"]
    if not models:
        return annotate(stage,"NOT RUN","The goal-conditioned control development gate did not admit a V-Star candidate")
    jobs=[]
    catalog={"transfer":("A","B","C","D","E","F"),"reversal":("B","C"),"skill-handover":("F",),
             "full-task":("E","F"),"robustness":("A","C","E"),"spatial":("A","C","F")}
    for path in models:
        info=read(path)
        if args.seed and info["seed"]!=args.seed:
            continue
        for domain,task in product(("true","V1","V2") if stage=="transfer" else ("true",),catalog[stage]):
            if args.actuator and domain!=args.actuator:
                continue
            if stage=="robustness":
                scenarios=("push10_0.2","push-10_0.2","push20_0.2","push-20_0.2","delay80","dz0.09","mass18","mu0.8")
            elif stage=="spatial":
                scenarios=("nominal","split","push10_0.2")
            else:
                scenarios=("nominal","sensor") if stage in ("full-task","skill-handover") and task=="F" else ("nominal",)
            for c in scenarios:
                jobs.append((stage,str(path),domain,task,4 if stage in ("robustness","spatial") else 30 if task=="F" else 20 if task in ("A","E") else 10 if task=="B" else 5,
                             args.skip_completed,c,"3d" if stage=="spatial" else "planar"))
    return summarize(jobs,stage,args)

def select_velocity():
    existing=read(OUT/"v_star_manifest.json")
    if existing:
        return existing
    candidates=[p for p in jobs_path("transfer_training") if read(p)["domain"]=="true"]
    records=[]
    for path in candidates:
        item=read(path)
        actor=evaluator(path.parent/"validation_best.zip")
        conditions=task_trials("development","E",8)
        result=evaluate(conditions,"true",item["seed"],actor=actor,obs=item["observation"],
                        profile=item["reward"],source=path.parent/"validation_best.zip")
        save(OUT/"goal_response"/f"candidate_{item['seed']}_development",result)
        df=result[0]
        records.append(dict(run=str(path),seed=item["seed"],support=float(df.complete.mean()),joint=float(df.passed.mean()),
                            braking=float(df.independent_brake.mean()),local=item["development"]))
    write_json(OUT/"goal_response"/"selection.json",{"candidates":records,"split":"development"})
    qualified=[x for x in records if x["support"]>=.9 and x["joint"]>=.7 and x["local"]["worst_goal"]>=.8]
    if not qualified:
        return None
    selected=max(qualified,key=lambda x:(x["joint"],x["braking"],x["local"]["worst_goal"]))
    record=Path(selected["run"])
    spec=read(record)
    cp=record.parent/"validation_best.zip"
    response=evaluate(fixed_trials("development",(-.2,-.1,0.,.1,.2),5,"rest"),"true",spec["seed"],
                      actor=evaluator(cp),obs=spec["observation"],source=cp)
    save(OUT/"goal_response"/"five_signed_goals",response)
    entry=dict(**selected,name="V-Star",sha256=digest(cp),checkpoint=str(cp))
    write_json(OUT/"v_star_manifest.json",entry)
    return entry
