"""Frozen actors, measured finite-horizon velocity, and causal sensitivities."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import os

import numpy as np
import pandas as pd
import torch

from ..phase12_4_4.common import cases, evaluator
from ..phase12_4_4.evaluation import LOG, I, batch, controller, rms
from ..phase12_4_1.capture import encode
from ..phase12_4_4.evaluation import initial_state
from ..phase12_4_4.common import get_guard, PREVIOUS
from .common import DT, OUTPUT, SEEDS, SPEED_SCAN, Z_STAR, digest, split_cases, report

COHORT = (
    ("Z0", 42), ("Z0", 73), ("Z0", 2026),
    ("A01", 42), ("A01", 73), ("A01", 2026),
    ("LZ1", 42), ("LZ1", 73), ("LZ1", 2026),
    ("LZ2", 42), ("LZ2", 73), ("LZ2", 2026),
    ("TZ", 42), ("TZ", 73), ("TZ", 2026),
    ("Z6", 42), ("Z6", 73), ("Z6", 2026), ("Traditional", 2026),
)


def trial(job):
    stage, group, seed, backend, task, mode, perturbation, layout, duration, quick, skip = job
    torch.set_num_threads(1)
    basename = f"{group}_{seed}_{backend}_{task}_{mode}_{perturbation}_{layout}"
    output = OUTPUT / stage / "runs"
    output.mkdir(parents=True, exist_ok=True)
    raw_path = output / f"{basename}.npz"
    report_path = output / f"{basename}.csv"
    if skip and report_path.is_file() and raw_path.is_file():
        return report_path
    if mode == "historical":
        reference = cases("test", "C")
        if layout == "3d":
            reference = reference[:10]
        starts = reference[:2] if quick else reference
    elif mode == "grid":
        starts = [start for speed in SPEED_SCAN
                  for start in split_cases("diagnostics", "scan", 1 if quick else 3, speed)]
    elif task == "C":
        starts = split_cases("diagnostics", "ground", 2 if quick else 8)
    elif task == "B":
        starts = [start for speed in (-.2, .2)
                  for start in split_cases("diagnostics", "moving", 1 if quick else 5, speed)]
    else:
        starts = split_cases("diagnostics", "static", 2 if quick else 5)
    rows, traces, _, prefixes = batch(backend, group, seed, task, starts, duration=duration, label=perturbation, layout=layout)
    expanded = []
    for row, trajectory in zip(rows, traces):
        row.update(mode=mode, duration=duration)
        for seconds in (10, 30, 60, 120):
            stop = round(seconds / DT)
            if len(trajectory) < stop:
                continue
            tail = trajectory[stop - 250:stop]
            v, u = tail[:, I["v"]], tail[:, I["u"]]
            expanded.append({
                **row, "window_s": seconds, "tail_speed": float(v.mean()), "tail_speed_rms": rms(v),
                "tail_speed_std": float(v.std()), "tail_pitch": float(tail[:, I["pitch_error"]].mean()),
                "tail_pitch_rate": float(tail[:, I["rate"]].mean()), "tail_action": float(u.mean()),
                "tail_action_std": float(u.std()), "tail_reference": float(tail[:, I["reference"]].mean()),
                "tail_torque": float(tail[:, I["torque"]].mean()), "window_strict": bool(trajectory[:stop, I["strict"]].all()),
                "action_le_003": float((abs(u) <= .03).mean()), "action_le_006": float((abs(u) <= .06).mean()),
                "action_le_009": float((abs(u) <= .09).mean()), "action_saturation": float((abs(u) >= .995).mean()),
                "positive_action": float((u > 0).mean()), "negative_action": float((u < 0).mean()),
                "sign_change_hz": float(np.count_nonzero(u[:-1] * u[1:] < 0) / (len(u) * DT)),
            })
        if not any(entry["case"] == row["case"] for entry in expanded):
            expanded.append({**row, "window_s": None})
    temp = output / f"{basename}.tmp.npz"
    np.savez_compressed(temp, columns=LOG, **{f"case_{i}": tr for i, tr in enumerate(traces)},
                        **{f"prefix_{i}": tr for i, tr in enumerate(prefixes)})
    temp.replace(raw_path)
    temp = output / f"{basename}.tmp.csv"
    pd.DataFrame(expanded).to_csv(temp, index=False)
    temp.replace(report_path)
    print(f"{stage} {basename} {sum(int(r['high_60']) for r in rows)}/{len(rows)} grade 5", flush=True)
    return report_path


def plan(stage, quick, skip):
    if stage == "reproduce-z-star":
        keys = [
            ("A01", 2026, "true", "C", "historical", "nominal", layout, 60.)
            for layout in ("planar", "3d")
        ]
        keys += [("A01", 2026, domain, task, "new", "nominal", "planar", 60.)
                 for domain, task in product(("true", "V1", "V2"), "ABC")]
        if not quick:
            keys += [(group, seed, "true", task, "new", "nominal", "planar", 60.)
                     for (group, seed), task in product(COHORT, "ABC") if (group, seed) != ("A01", 2026)]
    elif stage == "equilibrium-scan":
        subset = (("A01", 2026), ("A01", 42), ("Z0", 73)) if quick else COHORT
        keys = [(g, s, "true", "B", "grid", "nominal", "planar", 120.) for g, s in subset]
        keys += [(g, s, "true", "A", "new", perturb, "planar", 60.)
                 for (g, s), perturb in product(subset, ("push3_0.2", "push-3_0.2"))]
    elif stage == "deadzone-diagnostics":
        subset = (("A01", 2026), ("A01", 42)) if quick else (
            ("A01", 2026), ("A01", 42), ("A01", 73), ("LZ1", 73),
            ("LZ2", 73), ("TZ", 42), ("Traditional", 2026)
        )
        keys = [(g, s, "true", "A", "new", f"dz{x:.2f}", "planar", 60.)
                for (g, s), x in product(subset, (.0, .03, .06, .09, .12))]
        keys += [(g, s, "true", task, "new", f"delay{x}", "planar", 60.)
                 for (g, s), task, x in product(subset, "AC", (40, 60, 80, 100, 120))]
    else:
        raise ValueError(stage)
    return [(stage, *key, quick, skip) for key in keys]


def replay(stage, workers=3, quick=False, skip=True):
    jobs = plan(stage, quick, skip)
    paths = []
    if workers == 1:
        for job in jobs:
            paths.append(trial(job))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for path in pool.map(trial, jobs, chunksize=1):
                paths.append(path)
    records = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    records.to_csv(OUTPUT / stage / "episodes.csv", index=False)
    if stage == "reproduce-z-star":
        historical = records[records["mode"].eq("historical")]
        if not quick:
            for layout, n in (("planar", 30), ("3d", 10)):
                subset = historical[historical.layout.eq(layout) & historical.window_s.eq(60)]
                if len(subset) != n or subset.high_60.sum() != n:
                    raise RuntimeError(f"Z-Star regression in historical {layout}")
        report("Z_STAR_REPRODUCTION", "# Z-Star 与冻结对照复现\n\n" +
               historical.groupby("layout").high_60.agg(["sum", "count"]).to_string() + "\n\n" +
               "逐回合速度、支撑、姿态及制动记录见 results/phase12_5a/reproduce-z-star/episodes.csv。")
    elif stage == "equilibrium-scan":
        report("EQUILIBRIUM_ANALYSIS", "# 闭环速度扫描\n\n每个合法初态连续积分至 120 秒或失效。10、30、60、120 秒的末五秒独立计量。\n\n" +
               "这些结果用于描述有限时域准稳态及外力后恢复，不作为渐近稳定证明。原始数据见 results/phase12_5a/equilibrium-scan。")
    else:
        report("DEADZONE_SENSITIVITY", "# 死区与绝对时滞单因素试验\n\n在同一组配对初态及冻结 Actor 下对比死区 0–0.12、绝对时滞 40–120 ms。\n\n" +
               "逐回合数据分别记录接管、动作死区占比、速度和支撑。正式标称动力学参数不受诊断影响。")


def actor_response():
    from ..phase12_4_4.plant import Velocity
    from ..phase12_4.plant import g2_observation
    from ..phase12_4_4.plant import body_speed
    rows = []
    for group, seed in COHORT:
        actor, mode = controller(group, seed)
        if actor is None:
            continue
        for speed in SPEED_SCAN:
            for i, start in enumerate(split_cases("diagnostics", "local", 3, speed)):
                plant, history, velocity, _, _ = initial_state("true", start, seed, "B", get_guard(PREVIOUS), {}, "planar", group)
                compact = encode(history, "H-Compact")
                if actor.observation_space.shape[0] == 7:
                    compact = compact[:7]
                elif mode != "O0":
                    value = body_speed(plant) if mode == "O4" else velocity.values[int(mode[-1]) - 1]
                    compact = np.r_[compact, np.float32(value / .35)]
                x = torch.tensor(compact[None], dtype=torch.float32, requires_grad=True)
                mu = actor.policy.get_distribution(x).distribution.mean
                gradient, = torch.autograd.grad(mu.sum(), x)
                entry = {"group": group, "seed": seed, "case": i, "speed": body_speed(plant),
                         "pitch_error_rad": (plant._orientation()[0] - plant.target),
                         "actor_mean": mu.detach().item(), "actor_executed": float(np.clip(mu.detach().item(), -1, 1))}
                entry.update({f"d_mean_d_obs_{k}": float(g) for k, g in enumerate(gradient[0])})
                rows.append(entry)
    target = OUTPUT / "actor-response"
    target.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(target / "local_gradients.csv", index=False)
    report("ACTOR_RESPONSE_ANALYSIS", "# 冻结 Actor 局部响应\n\n在合法双轮状态上计算未限幅动作均值对各归一化输入的梯度，同时记录真实输入状态和限幅动作。观测梯度与闭环反馈响应分别解释。\n\n原始数据为 results/phase12_5a/actor-response/local_gradients.csv。")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["reproduce-z-star", "equilibrium-scan", "deadzone-diagnostics", "actor-response"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "actor-response":
        actor_response()
    else:
        replay(args.stage, args.workers, args.quick)
