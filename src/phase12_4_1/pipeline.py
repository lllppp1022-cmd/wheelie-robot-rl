"""Orchestration with prospective gates and resumable per-seed work."""
from itertools import product
from pathlib import Path

from ..model import ROOT, load_config
from .common import BANK, GROUPS, MODE, OUT, SEEDS, audit, new_path, protocol

STAGES=("audit","reproduce","window-ablation","dataset","candidate-scan","capture-pilot","train-capture",
        "capture-evaluate","capture-confirmation","guard-selection","swingup-pilot","train-swingup","coordination",
        "transfer","robustness","spatial","render","report")


def execute_capture(a,out,bank,root,execute,pilot,quick=False):
    from .training import train_capture

    gate=out/"gate_a.json"
    if not quick and (not gate.exists() or not load_config(gate)["passed"]):
        raise RuntimeError("Prerequisite Gate A must pass before capture PPO training")
    if not a.group:
        groups=[("C1","learned_reference"),("C2","learned_reference"),("C2","true")] if pilot else [
            *( (g,"learned_reference") for g in GROUPS),("C2","true")]
    else:
        groups=[(a.group,a.actuator or "learned_reference")]
    if a.actuator:
        groups=[g for g in groups if g[1]==a.actuator]
    seeds=[a.seed] if a.seed is not None else [42] if pilot else SEEDS
    p=protocol()
    jobs=[]
    for (g,m),s in product(groups,seeds):
        dest=out/"pilot"/m/g/str(s) if pilot else new_path(root,"capture",g,m,s).parent
        if a.resume and Path(a.resume).parent.resolve()==dest.resolve():
            dest=out/"continued_capture"/m/g/str(s)
        if a.skip_completed and (dest/"run.json").exists():
            continue
        budget=a.timesteps or (8192 if quick else p["capture_pilot_steps"] if pilot else p["capture_steps"])
        jobs.append((root,dest,bank,g,m,s,budget,a.num_envs,a.resume or a.checkpoint,quick))
    execute(train_capture,jobs)


def run(a,out,execute):
    bank=BANK if out==OUT else out/"bank"
    # Earlier frozen checkpoints are always loaded from the repository. New runs are isolated per output root.
    root=ROOT if out==OUT else out/"workspace"
    from . import windows, diagnostics, dataset, capture_study

    if a.quick:
        audit(out)
        windows.reproduce(out,execute,quick=True)
        windows.ablation(out,execute,quick=True)
        dataset.build(out,bank,execute,quick=True)
        diagnostics.scan(out,bank,execute,quick=True)
        execute_capture(a,out,bank,root,execute,pilot=True,quick=True)
        return

    for stage in STAGES if a.full else (a.stage,):
        print(f"Phase 12.4.1 / {stage}",flush=True)
        if stage=="audit":
            audit(out)
        elif stage=="reproduce":
            if not a.skip_completed or not (out/"handover_diagnostics/reproduction_check.json").exists():
                windows.reproduce(out,execute)
        elif stage=="window-ablation":
            if not a.skip_completed or not (out/"handover_diagnostics/factorial_effects.csv").exists():
                windows.ablation(out,execute)
        elif stage=="dataset":
            if not a.skip_completed or not (bank/"trajectories.csv").exists():
                dataset.build(out,bank,execute)
        elif stage=="candidate-scan":
            if not a.skip_completed or not (out/"handover_diagnostics/candidate_rollouts.csv").exists():
                diagnostics.scan(out,bank,execute)
            diagnostics.gate_a(out)
        elif stage=="recoverability":
            diagnostics.recoverability(out)
            diagnostics.gate_a(out)
        elif stage in ("capture-pilot","train-capture"):
            execute_capture(a,out,bank,root,execute,stage=="capture-pilot")
        elif stage=="capture-evaluate":
            print(capture_study.evaluation(root,out,bank,execute,skip=a.skip_completed,
                                           baseline_only=a.group=="C0"),flush=True)
        elif stage=="capture-confirmation":
            from .confirmation import confirm
            confirm(root,out,execute)
        else:
            from .downstream import run_stage
            run_stage(a,out,bank,root,execute,stage)
