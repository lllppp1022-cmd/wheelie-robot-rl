"""Stage gates and repeatable jobs for Phase 12.4.2."""
from copy import copy
from pathlib import Path

from ..experiments import write_json
from ..model import load_config
from ..phase12_4_1.windows import reproduce
from .common import MODE, OUT, ROOT, SEEDS, audit, cfg, original
from .training import courses, select, train


def train_stage(a,out,execute,stage):
    if not a.quick and not (out/"gate_a.json").is_file():
        raise RuntimeError("Complete and retain the paired dynamic model audit first")
    first="T" if stage in ("capture-feedback-pilot","train-true","end-to-end") else "L"
    if a.group:
        first=a.group[0]
    mode=a.actuator or ("learned_reference" if first=="L" or a.group in ("E2","E4") else "true")
    if a.physics!="planar":
        raise ValueError("The study trains Planar policies; the spatial stage independently evaluates migration")
    path=out/"initialization"/f"{mode}_selected.json"
    selected=load_config(path) if path.exists() else select(out,execute,mode)
    budget=a.timesteps or (8192 if a.quick else 32768 if stage in ("capture-feedback-pilot","learned-pilot")
                           else cfg()["main_steps"])
    models=ROOT/"models/phase12_4_2" if out==OUT else out/"models"
    seeds=[a.seed] if a.seed is not None else list(SEEDS)
    prefix="T" if mode=="true" else "L"
    default={"train-true":["T2"],"train-learned":["L2"],"training-ablation":[prefix+x for x in ("1","3","4")],
             "scratch-ablation":[prefix+"3"],"feedback-ablation":[prefix+"1",prefix+"4"],
             "learned-pilot":["L2"],"capture-feedback-pilot":["T2"],
             "end-to-end":["E1","E3"] if mode=="true" else ["E2","E4"]}[stage]
    groups=[a.group] if a.group else default
    pilot=stage=="capture-feedback-pilot"
    if pilot or stage in ("training-ablation","scratch-ablation","feedback-ablation","learned-pilot","end-to-end") or a.quick:
        seeds=[a.seed or 42]
    jobs=[]
    critic_file=out/"initialization/critic_choice.json"
    critic=load_config(critic_file)["critic"] if critic_file.exists() else "inherit"
    for g in groups:
        for seed in seeds:
            path=Path(selected[str(seed)]["checkpoint"]) if g not in ("T3","L3","E1","E2") else None
            if a.init_mode in ("best","last"):
                path=original(mode,seed,a.init_mode)
            if a.init_mode=="scratch":
                path=None
            if a.checkpoint:
                path=a.checkpoint.resolve()
            for value in (("inherit","reset") if pilot else (critic,)):
                dest=(out/"capture_feedback_pilot"/g/str(seed)/value if pilot else models/g/str(seed))
                if stage=="learned-pilot":
                    dest=out/"learned_pilot"/g/str(seed)
                if a.resume:
                    dest=out/"continued_runs"/g/str(seed)/a.resume.stem
                elif a.checkpoint or a.capture_seed or a.feedback_mode or a.curriculum!="mixed" or a.init_mode!="auto":
                    dest=out/"configured_runs"/g/str(seed)
                if a.skip_completed and (dest/"run.json").exists():
                    continue
                options={"feedback_mode":a.feedback_mode,"curriculum":a.curriculum,"capture_seed":a.capture_seed}
                jobs.append((dest,mode,g,seed,budget,path,value,a.num_envs,a.resume,options))
    execute(train,jobs)
    if pilot and not (a.resume or a.checkpoint or a.capture_seed or a.feedback_mode or a.curriculum!="mixed"
                      or a.init_mode!="auto"):
        import pandas as pd
        root=out/"capture_feedback_pilot"/groups[0]/str(seeds[0])
        values={x:pd.read_csv(root/x/"validation.csv").iloc[-1].to_dict() for x in ("inherit","reset")}
        selected=max(values,key=lambda k:(values[k]["success_10"],values[k]["two_wheel"],values[k]["eligible"]))
        write_json(critic_file,{"critic":selected,"development_only":True,
                               "metrics":{k:{f:v[f] for f in ("success_10","two_wheel","eligible",
                               "natural_ground_capture_rollouts")} for k,v in values.items()}})


def run(a,out,execute):
    if a.quick:
        audit(out)
        reproduce(out,execute,quick=True)
        train_stage(a,out,execute,"train-true")
        return
    plan=("audit","model-audit","reproduce","ground-curriculum","capture-feedback-pilot","train-true",
           "train-learned","training-ablation","coordination","end-to-end","transfer",
           "robustness","spatial","render","report") if a.full else (a.stage,)
    for stage in plan:
        if stage=="audit":
            audit(out)
        elif stage=="model-audit":
            from .model_audit import run as model_audit
            if not a.skip_completed or not (out/"gate_a.json").is_file():
                model_audit(out,execute)
        elif stage=="reproduce":
            if not a.skip_completed or not (out/"handover_diagnostics/reproduction_check.json").is_file():
                reproduce(out,execute)
        elif stage=="ground-curriculum":
            write_json(out/"ground_curriculum.json",{"schedule_ground":cfg()["ground_fraction"],
                       "schedule_near":cfg()["near_fraction"],"training_bank_only":True,
                       "snapshot_pools":{m:{k:len(v) for k,v in courses(m).items()} for m in MODE}})
        elif stage in ("capture-feedback-pilot","train-true","train-learned","training-ablation",
                       "scratch-ablation","feedback-ablation","learned-pilot","end-to-end"):
            train_stage(a,out,execute,stage)
            if a.full and not a.actuator and stage in ("training-ablation","end-to-end"):
                alternate=copy(a)
                alternate.actuator="true" if stage=="training-ablation" else "learned_reference"
                train_stage(alternate,out,execute,stage)
        else:
            from .study import run as study
            study(a,out,execute,stage)
