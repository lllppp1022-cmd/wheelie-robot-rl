"""Freeze learned capture candidates on development data and test independent starts."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from ..experiments import write_json
from ..model import ROOT, load_config
from ..phase12_3.evaluation import policy_path
from .capture import COLUMNS, evaluate
from .common import GROUPS, MODE, SEEDS, digest, evaluator, new_path, protocol
from .dataset import eval_cases
from .training import artificial_cases


def select(root,out):
    chosen={}
    primary={}
    contenders=[]
    for mode in MODE:
        for group in ("C1","C2","C3"):
            data=[]
            for seed in SEEDS:
                cp=new_path(root,"capture",group,mode,seed)
                if not cp.with_name("run.json").is_file():
                    continue
                s=load_config(cp.with_name("best_validation.json"))
                row={"group":group,"backend":mode,"seed":seed,"checkpoint_step":s["steps"],
                     "dynamic_10":s["dynamic"]["success"],"artificial_10":s["artificial"]["success"],
                     "dynamic_seconds":s["dynamic"]["seconds"],"low_speed_10":s["dynamic"]["low_speed"],
                     "checkpoint":cp.relative_to(root).as_posix(),"sha256":digest(cp)}
                data.append(row)
                contenders.append(row)
            if len(data)==len(SEEDS):
                worst=min(x["artificial_10"] for x in data)
                quality=np.mean([x["dynamic_10"] for x in data])
                score=(float(worst>=.95),float(quality),float(worst),
                       float(np.mean([x["low_speed_10"] for x in data])))
                value={"group":group,"score":score,"seeds":data}
                if mode not in chosen or score>tuple(chosen[mode]["score"]):
                    chosen[mode]=value
                if group=="C2":
                    primary[mode]=value
    if not chosen:
        raise RuntimeError("No complete three-seed capture group exists")
    dest=out/"capture_evaluation"
    dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(contenders).to_csv(dest/"validation_selection_candidates.csv",index=False)
    write_json(dest/"frozen_selection.json",{"selected":primary or chosen,"validation_group_ranking_winner":chosen,
               "basis":"C2 prespecified for stable-start fidelity after pilot; each seed checkpoint from native validation only",
               "training_target_data":"Learned B candidates use only actual Learned B trajectory banks"})
    return primary or chosen


def chosen_checkpoint(root,out,mode,seed):
    s=load_config(out/"capture_evaluation/frozen_selection.json")["selected"][mode]
    v=next(x for x in s["seeds"] if x["seed"]==seed)
    path=root/v["checkpoint"]
    if digest(path)!=v["sha256"]:
        raise ValueError("Capture checkpoint does not match frozen selection")
    return path


def heldout(bank,backend,n):
    l=eval_cases(bank,backend,"test",n)
    if len(l)<n:
        l.extend(eval_cases(bank,backend,"perturbed_test",n-len(l)))
    return l


def evaluate_job(job):
    out,group,training,testing,seed,path,subset,cases,horizon=job
    if not path.is_file():
        return []
    learner=evaluator(path)
    data,raw,_=evaluate(learner,testing,cases,horizon)
    rows=[]
    for i,(c,r) in enumerate(zip(cases,data)):
        trial={"case_id":i,"trajectory_id":c["trajectory_id"],"source_policy":c["source"],
               "source_seed":c["seed"],"stratum":c["record"]["stratum"],"split":c["split"],
               **{p:c["record"][p] for p in ("pitch","rate","speed","ref","pending","previous_action")}} if isinstance(c,dict) else {
               "case_id":i,"trajectory_id":f"artificial-{i:03d}","source_policy":"artificial","source_seed":-1,
               "stratum":"D0","split":"independent_artificial_test","pitch":c.pitch_deg,"rate":c.rate,"speed":c.speed,
               "ref":0.,"pending":0.,"previous_action":0.}
        rows.append({"group":group,"train_actuator":training,"test_actuator":testing,"seed":seed,"subset":subset,
                     "checkpoint_sha256":digest(path),**trial,**r})
    filename=f"{group}_{training}_{testing}_{seed}_{subset}"
    pd.DataFrame(rows).to_csv(out/f"{filename}.csv",index=False)
    np.savez_compressed(out/f"{filename}.npz",columns=np.array(COLUMNS),
                        **{f"case_{j}":r.astype(np.float32) for j,r in enumerate(raw)})
    print(f"Capture eval {group}/{training}->{testing}/{seed}/{subset} {sum(r['success_10'] for r in rows)}/{len(rows)}",
          flush=True)
    return rows


def aggregate(rows,by):
    stats=[]
    for keys,x in rows.groupby(by,as_index=False,dropna=False):
        row=dict(zip(by,keys if isinstance(keys,tuple) else (keys,)))
        row["episodes"]=len(x)
        for k in ("success_2","success_10","success_30","success_60","strict_10","strict_60","low_speed_10"):
            row[k]=int(x[k].sum())
            row["rate_"+k]=float(x[k].mean())
        stable=x[x.success_10]
        row["tail_speed_success_mean"]=stable.tail_velocity_rms.mean()
        row["displacement_success_mean"]=stable.abs_displacement_m.mean()
        row["pitch_rms_success_mean"]=stable.pitch_rms_deg.mean()
        row["failures"]=repr(x.reason.value_counts().to_dict())
        stats.append(row)
    return pd.DataFrame(stats)


def evaluation(root,out,bank,execute,quick=False,skip=False,baseline_only=False):
    dest=out/"capture_evaluation"
    dest.mkdir(parents=True,exist_ok=True)
    if not baseline_only:
        select(root,out)
    n=6 if quick else protocol()["capture_eval_cases"]
    cases={m:heldout(bank,m,n) for m in MODE}
    write_json(dest/"formal_starts.json",{m:[{"trajectory":c["trajectory_id"],"tick":c["record"]["tick"],"split":c["split"]}
                                    for c in b] for m,b in cases.items()})
    candidates=[("C0","learned_reference",s,policy_path(ROOT,"G2",s)) for s in SEEDS]
    candidates.extend(("G3","true",s,policy_path(ROOT,"G3",s)) for s in SEEDS)
    if not baseline_only:
        candidates.extend((g,m,s,new_path(root,"capture",g,m,s)) for g,m,s in product(GROUPS,MODE,SEEDS)
                          if new_path(root,"capture",g,m,s).with_name("run.json").is_file())
    jobs=[]
    for group,training,s,path in candidates:
        tests=MODE if training=="learned_reference" else ("true",)
        for test in tests:
            plans=[("dynamic",cases[test],10. if quick else 60.),("artificial",artificial_cases(6 if quick else 15,False),10.)]
            if group in ("C0","C2") and not quick:
                plans.append(("unseen",eval_cases(bank,test,"unseen",8),10.))
            for subset,starts,d in plans:
                name=f"{group}_{training}_{test}_{s}_{subset}"
                if starts and not (skip and (dest/f"{name}.csv").exists() and (dest/f"{name}.npz").exists()):
                    jobs.append((dest,group,training,test,s,path,subset,starts,d))
    execute(evaluate_job,jobs)
    paths=[x for x in sorted(dest.glob("*.csv")) if x.name.endswith(("_dynamic.csv","_artificial.csv","_unseen.csv"))]
    rows=pd.concat([pd.read_csv(f,dtype={"train_actuator":str,"test_actuator":str}) for f in paths],ignore_index=True)
    rows["train_actuator"]=rows.train_actuator.str.lower()
    rows["test_actuator"]=rows.test_actuator.str.lower()
    matching=rows[rows.group=="C0"][["seed","test_actuator","subset","trajectory_id","success_10"]]
    matching=matching.rename(columns={"success_10":"original_G2_success"})
    rows=rows.merge(matching,on=["seed","test_actuator","subset","trajectory_id"],how="left",validate="many_to_one")
    rows.to_csv(dest/"episodes.csv",index=False)
    fields=["group","train_actuator","test_actuator","subset"]
    aggregate(rows,fields).to_csv(dest/"summary.csv",index=False)
    aggregate(rows,[*fields,"seed"]).to_csv(dest/"by_seed.csv",index=False)
    by_status=rows[(rows.subset=="dynamic")&rows.original_G2_success.notna()]
    aggregate(by_status,[*fields,"original_G2_success"]).to_csv(dest/"original_recovered_strata.csv",index=False)
    return None if baseline_only else assess_gate(out)


def assess_gate(out):
    dest=out/"capture_evaluation"
    choose=load_config(dest/"frozen_selection.json")["selected"]
    rows=pd.read_csv(dest/"episodes.csv",dtype={"test_actuator":str,"train_actuator":str})
    bars=protocol()["success"]
    comparisons={}
    for mode in MODE:
        if mode not in choose:
            continue
        g=choose[mode]["group"]
        dynamic=rows[(rows.group==g)&(rows.train_actuator==mode)&(rows.test_actuator=="true")&(rows.subset=="dynamic")]
        prior=rows[(rows.group=="C0")&(rows.test_actuator=="true")&(rows.subset=="dynamic")]
        static=rows[(rows.group==g)&(rows.train_actuator==mode)&(rows.test_actuator=="true")&(rows.subset=="artificial")]
        per=dynamic.groupby("seed").success_10.mean()-prior.groupby("seed").success_10.mean()
        comparisons[mode]={"group":g,"episodes":len(dynamic),"captures_10":int(dynamic.success_10.sum()),
             "captures_60":int(dynamic.success_60.sum()),"original_10":int(prior.success_10.sum()),
             "artificial_10":float(static.success_10.mean()),"gain":float(dynamic.success_10.mean()-prior.success_10.mean()),
             "gains_by_seed":{str(s):float(x) for s,x in per.items()},
             "improvement_gate":bool(len(per)==3 and (per>=0).all() and (per>0).sum()>=2 and
                dynamic.success_10.mean()-prior.success_10.mean()>=bars["min_improvement"] and
                static.success_10.mean()>=bars["artificial_10"]),
             "target_10":bool(dynamic.success_10.mean()>=bars["dynamic_10"]),
             "target_60":bool(dynamic.success_60.mean()>=bars["dynamic_60"])}
    enter=comparisons.get("learned_reference",{}).get("improvement_gate",False)
    result={"passed":enter,"improvement_min_pp":100*bars["min_improvement"],"comparisons":comparisons,
            "full_swing_training_authorized":enter}
    write_json(out/"gate_b.json",result)
    return result
