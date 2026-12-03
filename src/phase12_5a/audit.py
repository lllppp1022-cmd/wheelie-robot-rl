"""Resolve Z-Star by matching the historical checkpoint, rollout and selection ledger."""
import json
import os
import platform
import subprocess
from time import perf_counter

import mujoco
import numpy as np
import pandas as pd
import stable_baselines3
import torch
from stable_baselines3 import PPO

from ..model import load_config
from ..phase12_2.simulation import nominal
from ..phase12_4_4.common import V1, V2
from .common import (ROOT, PARENT, PREVIOUS_RESULTS, Z_STAR, OUTPUT, digest,
                     protocol, registered_cases, report, write_json)

REPORT_NAMES = (
    "PHASE12_2_FINAL_REPORT", "PHASE12_3_FINAL_REPORT", "PHASE12_4_FINAL_REPORT",
    "PHASE12_4_1_FINAL_REPORT", "PHASE12_4_2_FINAL_REPORT", "PHASE12_4_3_FINAL_REPORT",
    "PHASE12_4_4_FINAL_REPORT", "PHASE12_4_4_REWARD_ABLATION", "PHASE12_4_4_EQUAL_BUDGET_REPORT",
    "PHASE12_4_4_TRANSFER_REPORT", "PHASE12_4_4_FULL_TASK_REPORT", "PHASE12_4_4_CONTROL_MECHANISM",
    "PHASE12_4_4_VELOCITY_ESTIMATION_REPORT", "PHASE12_4_4_NEXT_STAGE_PHASE12_5_GATE",
)


def git(*args):
    return subprocess.check_output(["git", "-c", "core.quotepath=false", *args], cwd=ROOT).decode("utf8")


def audit(skip=False):
    if skip and all((OUTPUT / name).is_file() for name in ("freeze_manifest.json", "z_star_manifest.json", "evaluation_protocol.json")):
        manifest = json.loads((OUTPUT / "z_star_manifest.json").read_text(encoding="utf8"))
        if manifest["checkpoint_sha256"] != digest(Z_STAR):
            raise ValueError("Frozen Z-Star checkpoint digest changed")
        return
    reports = {name: (ROOT / "reports" / f"{name}.md").read_text(encoding="utf8") for name in REPORT_NAMES}
    history = json.loads((PREVIOUS_RESULTS / "freeze_manifest.json").read_text(encoding="utf8"))["files"]
    tree = git("ls-tree", "-r", "--name-only", PARENT).splitlines()
    frozen = set(history) | {
        p for p in tree if "phase12_4_4" in p.lower() or p.endswith("双轮零速稳定与动态制动强化学习控制研究报告.docx")
        or p.endswith("双轮零速稳定与动态制动强化学习控制研究报告.pdf")
    }
    frozen.update(f"reports/{name}.md" for name in reports)
    changed = frozen.intersection(git("diff", "--name-only", PARENT, "--").splitlines())
    if changed:
        raise ValueError(f"Frozen repository inputs changed: {sorted(changed)}")
    hashes = {name: digest(ROOT / name) for name in sorted(frozen)}
    if any(hashes[name] != sha for name, sha in history.items()):
        raise ValueError("Historical SHA-256 verification failed")

    evidence = PREVIOUS_RESULTS / "full_task/runs/A01_true_2026_C_test_nominal_planar.csv"
    episodes = pd.read_csv(evidence)
    spatial = pd.read_csv(PREVIOUS_RESULTS / "spatial/by_seed.csv").query(
        "group == 'A01' and seed == 2026 and task == 'C' and condition == 'nominal'").iloc[0]
    selection = json.loads((Z_STAR.parent / "run.json").read_text(encoding="utf8"))
    validation = pd.read_csv(Z_STAR.parent / "validation.csv")
    sha = digest(Z_STAR)
    if set(episodes.actor_sha256) != {sha} or selection["validation_best"] != sha:
        raise ValueError("Z-Star could not be matched to the historical trajectory ledger")
    if (len(episodes), int(episodes.high_60.sum()), spatial.trials, spatial.high_60) != (30, 30, 10, 10):
        raise ValueError("Historical Z-Star planar/spatial evidence does not match")

    model = PPO.load(Z_STAR, device="cpu")
    assert model.observation_space.shape == (32,)
    assert model.get_vec_normalize_env() is None
    relatives = Z_STAR.relative_to(ROOT).as_posix()
    weights = model.policy.state_dict()
    source_cfg = load_config(ROOT / "configs/phase12_4_4/protocol.yaml")
    write_json(OUTPUT / "z_star_manifest.json", {
        "name": "Z-Star", "origin": "A01 Seed 2026", "checkpoint": relatives,
        "checkpoint_sha256": sha, "policy_log_std": model.policy.log_std.detach().tolist(),
        "actor_weights": {k: list(v.shape) for k, v in weights.items() if "policy_net" in k or "action_net" in k},
        "critic_weights": {k: list(v.shape) for k, v in weights.items() if "value_net" in k},
        "observation_normalization": "Frozen H-Compact encoder, no VecNormalize",
        "action_distribution_config": {"type": type(model.policy.action_dist).__name__, "deterministic_evaluation": True},
        "network_architecture": {"activation": model.policy.activation_fn.__name__, "net_arch": model.policy.net_arch},
        "reward_config": {"profile": selection["reward"], **source_cfg["reward"]},
        "training_config": selection,
        "evaluation_config": json.loads((PREVIOUS_RESULTS / "evaluation_protocol.json").read_text(encoding="utf8")),
        "checkpoint_selection_record": {"validation": (Z_STAR.parent / "validation.csv").relative_to(ROOT).as_posix(),
                                        "rows": len(validation), "independent_historical_log": evidence.relative_to(ROOT).as_posix()},
        "historical_metrics": {"planar_high": int(episodes.high_60.sum()), "spatial_high": int(spatial.high_60),
                               "speed_rms": float(episodes.v_rms.median()), "pitch_rms": float(episodes.pitch_rms.median()),
                               "brake_time": float(episodes.brake_time.median())},
    })
    hardware = {"platform": platform.platform(), "cpu": os.getenv("PROCESSOR_IDENTIFIER", platform.processor()),
                "threads": os.cpu_count(), "gpu": system_probe(["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader"]),
                "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.cuda.is_available(),
                "mujoco": mujoco.__version__, "sb3": stable_baselines3.__version__,
                "memory": system_probe(["powershell", "-NoProfile", "-Command",
                                        "Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,TotalVisibleMemorySize | ConvertTo-Json -Compress"])}
    mechanics, drive, actuator = nominal()
    write_json(OUTPUT / "freeze_manifest.json", {
        "parent": PARENT, "files": hashes, "hardware": hardware,
        "mechanics": mechanics, "wheel_pd": drive, "true_actuator": actuator,
        "v1": digest(V1), "v2": digest(V2), "throughput": throughput(model),
    })
    from .control import full
    from .evaluation import trial_cases
    from dataclasses import asdict
    registered = {split: {task: [asdict(case) for case in trial_cases(split, task)] for task in ("A","B","C","D","E","Zs","Zm","Zt")}
                  for split in ("development", "validation", "test", "disturbance")}
    pd.DataFrame({"capture_time_s": np.arange(3001) * .02, "goal_m_s": full().samples(60.),
                  "mirror_goal_m_s": full(-1).samples(60.)}).to_csv(OUTPUT / "command_schedule_60s.csv", index=False)
    write_json(OUTPUT / "evaluation_protocol.json", {
        "protocol": protocol(), "initial_states": registered_cases(), "control_dt": .02,
        "physics_dt": .002, "baseline": PARENT, "history_training_domain": "True",
        "trials": registered, "evaluation_code_sha256": digest(ROOT / "src/phase12_5a/evaluation.py"),
        "command_sha256": digest(OUTPUT / "command_schedule_60s.csv"),
        "scoring": {"tail_fixed_s": 5, "tail_program_s": 2, "settling_s": 1},
    })
    report("BASELINE_FREEZE", f"""
# Phase 12.5A 历史冻结与 Z-Star 来源

从 {PARENT} 核验 {len(hashes)} 项 SHA-256，其中 {len(history)} 项来自上一阶段冻结账本。供诊断与训练的公共检查点为 {relatives}，SHA-256 为 {sha}。

检查点与原验证记录、标称逐回合实际使用摘要一致。历史标称平面五级低速 30/30，三维 10/10。三个新种子分别从同一个 Z-Star 继续学习。V1/V2 组共享 True 预训练历史。

工作站为 {hardware['cpu']}，MuJoCo {hardware['mujoco']}，SB3 {hardware['sb3']}，PyTorch {hardware['torch']}。设备和吞吐量详见冻结清单。
""")
    print(f"Frozen {len(hashes)} files; Z-Star {sha}", flush=True)


def system_probe(command):
    try:
        return subprocess.check_output(command, cwd=ROOT, text=True, errors="replace").strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def throughput(model):
    from ..phase12_4_4.plant import ZeroEnv
    result = []
    for count in (1, 4):
        envs = [ZeroEnv("true", i, "O0", curriculum="static") for i in range(count)]
        for env in envs:
            env.evaluating = True
        obs = np.array([env.reset()[0] for env in envs])
        then = perf_counter()
        for _ in range(250):
            action = model.predict(obs, deterministic=True)[0]
            obs = np.asarray([env.step(u)[0] for env, u in zip(envs, action)])
        elapsed = perf_counter() - then
        result.append({"environments": count, "control_ticks": 250 * count, "seconds": elapsed,
                       "control_ticks_per_second": 250 * count / elapsed})
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    audit()
