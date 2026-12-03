"""Run only experiments whose published acceptance prerequisites are satisfied."""
from copy import copy
from itertools import product
from pathlib import Path

import pandas as pd

from ..experiments import write_json
from ..model import load_config
from .common import MODE, ROOT, SEEDS, new_path, protocol


def gate(out,name):
    f=out/f"gate_{name}.json"
    return load_config(f) if f.exists() else {}


def block(out,stage,reason):
    folder=out/"stage_status"
    folder.mkdir(parents=True,exist_ok=True)
    write_json(folder/f"{stage}.json",{"phase":stage,"state":"NOT RUN","reason":reason})
    print(f"{stage}: NOT RUN · {reason}",flush=True)


def record_pilot_gate(out):
    studies=[]
    for subdir in ("swingup_pilot","swingup_confirmed_capture_pilot"):
        for run in sorted((out/subdir).glob("*/U3/*/run.json")):
            summary=load_config(run)
            history=pd.read_csv(run.with_name("validation.csv"))
            final=history.iloc[-1]
            studies.append({"run":run.relative_to(out).as_posix(),"backend":summary["backend"],
                            "seed":summary["seed"],"actual_capture_rollouts":summary["rollouts"],
                            "latest_natural_support":float(final.natural_support),
                            "max_natural_eligible":float(history.natural_eligible.max()),
                            "max_natural_capture_10":float(history.natural_capture_10.max())})
    if studies:
        write_json(out/"gate_c_pilot.json",{"pilots":studies,"any_natural_capture":
            any(study["max_natural_capture_10"]>0 for study in studies)})


def train_swing_stage(a,out,root,execute,pilot):
    from .swingup import train_swing
    comparison=gate(out,"b")
    if not pilot and not comparison.get("full_swing_training_authorized"):
        confirmed=out/"capture_confirmation/gate_b_replication.json"
        pilot_evidence=out/"gate_c_pilot.json"
        if confirmed.exists() and pilot_evidence.exists() and load_config(
                confirmed)["tests"]["learned_reference"]["passed"] and not load_config(
                pilot_evidence)["any_natural_capture"]:
            return block(out,"train-swingup","Primary C2 gate failed; confirmed C3 pilot also did not achieve a natural ground capture")
        return block(out,"train-swingup","Primary capture strategy did not establish repeatable transfer improvement")
    rule=out/"guard_selection/frozen_guards.json"
    if not rule.exists():
        raise RuntimeError("Freeze the causal guard using the validation trajectory bank first")
    groups=(a.group,) if a.group else ("U3",)
    seeds=(a.seed,) if a.seed is not None else (42,) if pilot else SEEDS
    modes=(a.actuator,) if a.actuator else MODE
    available=load_config(out/"capture_evaluation/frozen_selection.json")["selected"]
    plans=[]
    for mode,group,seed in product(modes,groups,seeds):
        if mode not in available:
            continue
        if not pilot and not (out/"swingup_pilot"/mode/"U3"/"42"/"run.json").exists():
            continue
        if not pilot:
            proof=load_config(out/"swingup_pilot"/mode/"U3"/"42"/"run.json")
            causal=load_config(out/"swingup_pilot"/mode/"U3"/"42"/"best_validation.json")
            if proof["rollouts"]==0 or causal["support"]<.5 or causal["capture_10"]==0:
                block(out,f"train-swingup-{mode}","Pilot had insufficient verified credit or natural four-wheel progress")
                continue
        capture_override=None
        folder=(out/"swingup_pilot"/mode/group/str(seed) if pilot else new_path(root,"swingup",group,mode,seed).parent)
        if pilot and a.checkpoint:
            capture_override=a.checkpoint.resolve()
            folder=out/"swingup_confirmed_capture_pilot"/mode/group/str(seed)
        if a.skip_completed and (folder/"run.json").exists():
            continue
        budget=a.timesteps or protocol()["swing_pilot_steps" if pilot else "swing_steps"]
        plans.append((root,out,folder,mode,group,seed,budget,a.num_envs,a.resume,capture_override))
    execute(train_swing,plans)
    if pilot:
        record_pilot_gate(out)


def transfer_summary(out):
    dest=out/"transfer"
    dest.mkdir(parents=True,exist_ok=True)
    for key,folder in (("formal","coordination"),("limited_pilot","coordination_pilot")):
        p=out/folder/"summary.csv"
        if p.exists():
            df=pd.read_csv(p,dtype={"test_actuator":str,"train_actuator":str})
            df[df.variant=="common"].to_csv(dest/f"{key}.csv",index=False)


def reliable_task(out):
    p=out/"coordination/summary.csv"
    if not p.is_file():
        return False
    t=pd.read_csv(p,dtype={"test_actuator":str})
    actual=t[(t.variant=="common")&(t.test_actuator=="true")&t.combo.isin(("D","T-D"))]
    return {"D","T-D"}==set(actual.combo) and bool((actual.episodes>=90).all() and (actual.rate_success_60>=.80).all())


def run_stage(a,out,bank,root,execute,stage):
    if stage=="guard-selection":
        from .capture_study import select
        from .guards import selection
        select(root,out)
        selection(root,out,bank,execute)
    elif stage in ("swingup-pilot","train-swingup"):
        train_swing_stage(a,out,root,execute,stage=="swingup-pilot")
        confirmation=out/"capture_confirmation/gate_b_replication.json"
        if stage=="swingup-pilot" and not (a.checkpoint or a.seed or a.group or a.actuator) and confirmation.exists():
            result=load_config(confirmation)["tests"]["learned_reference"]
            if result["passed"]:
                candidates=load_config(out/"capture_evaluation/frozen_selection.json")[
                    "validation_group_ranking_winner"]["learned_reference"]["seeds"]
                pilot=copy(a)
                pilot.actuator="learned_reference"
                pilot.seed=42
                pilot.checkpoint=root/next(row["checkpoint"] for row in candidates if row["seed"]==42)
                train_swing_stage(pilot,out,root,execute,True)
    elif stage=="coordination":
        from .coordination import confirmed_replacement, cross_seed_diagnostic, full_matrix
        if a.physics=="3d" and not reliable_task(out):
            return block(out,"spatial","No qualifying three-seed nominal Planar full-task configuration")
        guards=("common","validated","sensor") if a.guard=="common" else ("common" if a.guard=="simulation" else a.guard,)
        full_matrix(root,out,execute,skip=a.skip_completed,guard_set=guards,layout=a.physics,
                    selected_seed=a.seed,capture_seed=a.capture_seed)
        if a.physics=="planar" and (out/"swingup_pilot").exists():
            full_matrix(root,out,execute,skip=a.skip_completed,pilot=True,guard_set=("common",),
                        selected_seed=a.seed or 42,capture_seed=a.capture_seed)
        transfer_summary(out)
        if a.physics=="planar" and a.seed is None and a.capture_seed is None and (
                out/"capture_confirmation/gate_b_replication.json").exists() and not (
                a.skip_completed and (out/"coordination_confirmed_capture/summary.csv").exists()):
            confirmed_replacement(root,out,execute)
        if a.physics=="planar" and a.seed is None and a.capture_seed is None and (
                out/"capture_confirmation/gate_b_replication.json").exists() and not (
                a.skip_completed and (out/"coordination_cross_seed/by_seed.csv").exists()):
            cross_seed_diagnostic(root,out,execute)
    elif stage=="transfer":
        transfer_summary(out)
    elif stage in ("robustness","spatial"):
        if not reliable_task(out):
            return block(out,stage,"No qualifying three-seed nominal Planar full-task configuration")
        if stage=="spatial":
            from .robustness import spatial
            spatial(root,out,execute)
        else:
            from .robustness import run
            run(root,out,execute)
    elif stage=="render":
        from .media import figures, render
        figures(out,root)
        render(out,root,skip_completed=a.skip_completed)
    elif stage=="report":
        from .reporting import reports
        reports(root,out,a.word_python)
