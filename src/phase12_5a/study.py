"""Phase stages, finite budgets and gates driven by saved independent evidence."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import os
from shutil import copyfile

from filelock import FileLock
import numpy as np
import pandas as pd
import torch

from ..phase12_4_4.common import evaluator
from .common import MODELS, OUTPUT, SEEDS, Z_STAR, digest, protocol, report, write_json
from .control import fixed
from .evaluation import Trial, run_trials, save_trials, trial_cases
from .training import TrainJob, expansion, train

FORMAL = {"GT-True": "true", "GL-V1": "V1", "GL-V2": "V2"}
ZERO = {"K1": "true", "K2": "V1", "K3": "V2"}
PILOT = (("GT1", "OG1", "original", "Z-Star"), ("GT2", "OG2", "original", "Z-Star"),
         ("GT3", "OG3", "original", "Z-Star"), ("GT4", "OG1", "original", "C3"),
         ("GT1-M", "OG1", "moderate", "Z-Star"))
FOLLOWUP = ("GT2-G", "OG2", "original", "Z-Star")


def pool_map(function, items, workers):
    if workers == 1:
        return [function(item) for item in items]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, items, chunksize=1))


def training_task(args):
    torch.set_num_threads(1)
    job, resume, skip = args
    return train(job, resume=resume, skip=skip)


def train_batch(jobs, args):
    chosen_jobs = [job for job in jobs if (args.seed is None or args.seed == job.seed) and
                   (args.actuator is None or args.actuator == job.domain)]
    if not chosen_jobs:
        raise ValueError("No requested seed/backend in this training stage")
    return pool_map(training_task, [(job, args.resume or args.skip_completed, args.skip_completed) for job in chosen_jobs], args.workers)


def training_jobs(stage, args):
    cfg = protocol()["ppo"]
    n_envs = args.num_envs or cfg["environments"]
    common = dict(swing_seed=args.swingup_seed, curriculum=args.curriculum or "mixed", reward=args.reward_mode or "R2",
                  checkpoint=args.checkpoint)
    if stage == "pilot-followup":
        group, obs, exploration, initialization = FOLLOWUP
        budget = args.timesteps or (4096 if args.quick else 131072)
        return [TrainJob(group, "true", 2026, obs, budget, n_envs, exploration, initialization,
                         **(common | {"reward": "R2G"}))]
    if stage == "zero-consolidation":
        budget = args.timesteps or (4096 if args.quick else cfg["consolidation"])
        return [TrainJob(group, domain, seed, "O0", budget, n_envs, **common)
                for (group, domain), seed in product(ZERO.items(), SEEDS)]
    if stage in ("true-pilot", "observation-ablation"):
        budget = args.timesteps or (4096 if args.quick else cfg["pilot"])
        return [TrainJob(group, "true", 2026, args.observation_mode or obs, budget, n_envs, noise, source, **common)
                for group, obs, noise, source in PILOT]
    gate = OUTPUT / "pilot_gate.json"
    if not gate.is_file():
        raise ValueError("Run true-pilot and observation-ablation first")
    chosen = json.loads(gate.read_text(encoding="utf8"))
    if not chosen["advance"] and not args.quick:
        return []
    domains = {"train-true": "GT-True", "train-v1": "GL-V1", "train-v2": "GL-V2"}
    group = domains[stage]
    obs = chosen["observation"]
    noise = chosen["noise"]
    budget = args.timesteps or (4096 if args.quick else cfg["formal"])
    settings = common | {"reward": args.reward_mode or chosen.get("reward", "R2")}
    return [TrainJob(group, FORMAL[group], seed, obs, budget, n_envs, noise, **settings) for seed in SEEDS]


def pilot_summary():
    rows = []
    for name, obs, noise, source in (*PILOT, FOLLOWUP):
        file = MODELS / name / "2026/run.json"
        if file.is_file():
            row = json.loads(file.read_text(encoding="utf8"))
            rows.append(dict(group=name, observation=obs, exploration=noise, initialization=source,
                             steps=row["steps"], reward=row["reward"], **row["best_on_development"]))
    if not rows:
        raise ValueError("No actual True pilot runs")
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT / "observation_ablation.csv", index=False)
    usable = df[(df.observation != "OG3") & (df.initialization == "Z-Star")]
    chosen = usable.sort_values(["narrow", "wide", "switching", "zero_rms", "rms"], ascending=[False, False, False, True, True]).iloc[0]
    passes = bool(chosen.negative_narrow >= .8 and chosen.positive_narrow >= .8 and
                  chosen.support >= .9 and chosen.zero_rms <= .05)
    write_json(OUTPUT / "pilot_gate.json", {
        "advance": passes, "observation": chosen.observation, "noise": chosen.exploration, "group": chosen.group,
        "reward": chosen.reward,
        "criterion": "Both signed ±0.10 >=80%, support >=90%, fixed-zero RMSE <=0.05 on paired development",
        "negative_narrow": float(chosen.negative_narrow), "positive_narrow": float(chosen.positive_narrow),
        "zero_rms": float(chosen.zero_rms), "development_only": True})
    report("OBSERVATION_ABLATION", "# True 可测观测与 Oracle 开发对照\n\n" +
           df.round(4).to_string(index=False) + "\n\n正式扩展门槛为双方向 ±0.10 m/s 各至少 80%、支撑 ≥90% 及零速末窗 RMS ≤0.05 m/s。")
    return passes


def evaluations(stage, args):
    catalog = {
        "zero-regression": ("A", "Zs", "Zm", "Zt"), "constant-velocity": ("B", "E"), "reversal": ("C",),
        "full-task": ("D",), "transfer": ("A", "B", "C", "D", "E"), "robustness": ("A", "B", "C"),
        "spatial": ("A", "B", "C", "D"),
    }[stage]
    available = []
    for group, domain in FORMAL.items():
        for seed in SEEDS:
            record = MODELS / group / str(seed) / "run.json"
            if record.exists():
                spec = json.loads(record.read_text(encoding="utf8"))
                available.append((group, seed, domain, str(record.parent / "validation_best.zip"), spec["observation"]))
    formal_done = len(available) == 9
    if stage == "zero-regression":
        for group, domain in ZERO.items():
            for seed in SEEDS:
                path = MODELS / group / str(seed) / "validation_best.zip"
                if path.is_file():
                    available.append((group, seed, domain, str(path), "O0"))
                    final = path.with_name("final.zip")
                    if final.is_file():
                        available.append((f"{group}-final", seed, domain, str(final), "O0"))
        available += [("K0", seed, "true", str(Z_STAR), "O0") for seed in SEEDS]
    elif stage not in ("transfer", "constant-velocity"):
        available += [("Z-Star", 2026, "true", str(Z_STAR), "O0")]
    if stage in ("constant-velocity", "reversal", "full-task", "transfer"):
        available += [("Traditional", seed, "true", None, "O0") for seed in SEEDS]
    gate_path = OUTPUT / "pilot_gate.json"
    if not formal_done and gate_path.is_file() and stage != "zero-regression":
        gate = json.loads(gate_path.read_text(encoding="utf8"))
        name = gate["group"]
        path = MODELS / name / "2026/validation_best.zip"
        if path.is_file():
            available.append((name, 2026, "true", str(path), gate["observation"]))
    jobs = []
    for group, seed, train_domain, checkpoint, obs in available:
        if args.seed is not None and seed != args.seed:
            continue
        backends = ("true", "V1", "V2") if group == "K0" or stage == "transfer" and group != "Traditional" else (
            ("true", train_domain) if stage == "zero-regression" and train_domain != "true" else ("true",))
        for task, domain in product(catalog, backends):
            if args.actuator and domain != args.actuator:
                continue
            conditions = ("nominal",)
            if stage == "robustness":
                conditions = ("push10_0.2", "push-10_0.2", "push20_0.2", "push-20_0.2", "delay80", "dz0.09", "mu0.7")
            elif stage == "spatial":
                conditions = ("nominal", "split")
            elif stage == "full-task":
                conditions = ("nominal", "sensor")
            for condition in conditions:
                jobs.append((stage, group, seed, train_domain, checkpoint, obs, task, domain, condition,
                             "3d" if stage == "spatial" else "planar", args.quick, args.skip_completed, args.swingup_seed))
    return jobs


def evaluate(item):
    torch.set_num_threads(1)
    stage, group, seed, train_domain, checkpoint, obs, task, domain, condition, layout, quick, skip, swing_seed = item
    subset = "disturbance" if stage in ("robustness", "spatial") else "test"
    key = OUTPUT / stage / "runs" / f"{group}_{seed}_{domain}_{task}_{condition}_{layout}"
    if skip and all(key.with_suffix(s).is_file() for s in (".csv", ".npz", ".windows.csv")):
        return key.with_suffix(".csv")
    tests = trial_cases(subset, task, quick)
    if stage == "transfer" and swing_seed is None:
        # The individual task stages use the exact registered nominal cases.
        # Reuse an existing physical run only when the frozen Actor identity and
        # denominator match. Learned-domain model fits remain separate trials.
        source_stage = {"A":"zero-regression","B":"constant-velocity","C":"reversal","D":"full-task","E":"constant-velocity"}[task]
        existing=(OUTPUT / source_stage / "runs" / key.name)
        if all(existing.with_suffix(ext).is_file() for ext in (".csv",".windows.csv",".npz")):
            evidence=pd.read_csv(existing.with_suffix(".csv"),dtype={"domain":str,"training_domain":str})
            expected=digest(Path(checkpoint)) if checkpoint else "independent_feedback"
            if len(evidence)==len(tests) and set(evidence.actor_sha256)=={expected} and set(evidence.training_domain)=={train_domain}:
                key.parent.mkdir(parents=True,exist_ok=True)
                for ext in (".npz",".windows.csv",".csv"):
                    source,target=existing.with_suffix(ext),key.with_suffix(ext)
                    try:
                        os.link(source,target)
                    except OSError:
                        copyfile(source,target)
                print(f"{stage} reused identical {source_stage} physical run {key.name}",flush=True)
                return key.with_suffix(".csv")
    if stage == "robustness":
        for i, entry in enumerate(tests):
            if entry.duration < 16.:
                tests[i] = replace(entry, duration=18.)
    model = evaluator(checkpoint) if checkpoint else None
    records, windows, arrays, prefixes, _, _ = run_trials(model, obs, domain, seed, tests, condition, layout,
                                                          swing_seed=swing_seed, controller_name=group)
    records.insert(0, "group", group)
    records.insert(1, "training_domain", train_domain)
    records["actor_sha256"] = digest(Path(checkpoint)) if checkpoint else "independent_feedback"
    save_trials(key, records, windows, arrays, prefixes)
    print(f"{stage} {group}/{seed} {domain} {task} {condition} {records.tracked.sum()}/{len(records)}", flush=True)
    return key.with_suffix(".csv")


def evaluate_stage(stage, args):
    jobs = evaluations(stage, args)
    if not jobs:
        return
    dest = OUTPUT / stage
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(str(dest / "stage.lock")):
        records = pd.concat([pd.read_csv(p, dtype={"domain": str, "training_domain": str}) for p in pool_map(evaluate, jobs, args.workers)], ignore_index=True)
        grouped = records.groupby(["group", "training_domain", "domain", "seed", "task", "label", "condition", "layout"], dropna=False)
        summary = grouped.agg(trials=("case", "size"), support=("finished", "sum"), tracked=("tracked", "sum"),
                              high_zero=("high_60", "sum"), level4_zero=("low_60", "sum"),
                              strict=("strict_60", "sum"), rms=("terminal_tracking_rmse", "median"))
        records.to_csv(dest / "episodes.csv", index=False)
        pending = dest / "summary.tmp.csv"
        summary.to_csv(pending)
        pending.replace(dest / "summary.csv")
    return records


def goal_response():
    from ..phase12_4_4.evaluation import initial_state
    from ..phase12_4_4.common import PREVIOUS, get_guard
    from ..phase12_4_4.plant import predict
    from .control import GoalEnv
    rows = []
    names = [g for g, _, _, _ in (*PILOT, FOLLOWUP)] + list(FORMAL)
    for group, seed in product(names, SEEDS):
        path = MODELS / group / str(seed) / "run.json"
        if not path.exists():
            continue
        job = json.loads(path.read_text(encoding="utf8"))
        actor = evaluator(path.parent / "validation_best.zip")
        for i, case in enumerate(trial_cases("development", "B", quick=True)[:4]):
            plant, history, estimate, _, _ = initial_state("true", case.start, seed, "B", get_guard(PREVIOUS), {}, "planar", group)
            env = GoalEnv("true", seed, job["observation"])
            state = env.attach(plant, history, estimate, 12.)
            states = np.repeat(state[None], 5, axis=0)
            goals = np.array([-.2, -.1, 0, .1, .2])
            states[:, 32] = goals / .2
            permuted = states.copy()
            permuted[:, 32] = states[::-1, 32]
            for goal, u, u_permuted in zip(goals, predict(actor, states).ravel(), predict(actor, permuted).ravel()):
                rows.append(dict(group=group, seed=seed, case=i, goal=goal, action=u, permuted_action=u_permuted))
    target = OUTPUT / "goal-response"
    target.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(target / "local_actions.csv", index=False)
    report("GOAL_RESPONSE", "# 目标输入利用诊断\n\n对同一合法观测干预目标输入，并交换目标顺序。动作响应与闭环跟踪数据分别报告。")
