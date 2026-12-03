"""Vary prior commands using physical prefix integration, then freeze the Actor."""
from collections import deque

import numpy as np
import pandas as pd

from ..phase12_3.environment import BalanceEnv
from ..phase12_4.plant import g2_observation, swing_step
from ..phase12_4_4.common import evaluator
from ..phase12_4_4.evaluation import cache_traction, grade, rms, series
from ..phase12_4_4.plant import Velocity, ZeroEnv, body_speed, initialize, predict
from .common import DT, OUTPUT, Z_STAR, actor_path, split_cases

PREFIX = {
    "quiet": [0.] * 18,
    "forward": [0.] * 11 + [.09] * 7,
    "reverse": [0.] * 11 + [-.09] * 7,
    "reversal": [.09] * 9 + [-.09] * 9,
}
ACTORS = (("Z-Star", 2026, Z_STAR), ("A01", 42, actor_path("A01", 42)), ("A01", 73, actor_path("A01", 73)))


def run(skip=True):
    directory = OUTPUT / "history-sensitivity"
    directory.mkdir(exist_ok=True, parents=True)
    target = directory / "summary.csv"
    if skip and target.is_file():
        return
    rows = []
    traces = {}
    for group, seed, path in ACTORS:
        actor = evaluator(path)
        for i, start in enumerate(split_cases("diagnostics", "history", 4)):
            nominal = None
            for label, input_prefix in PREFIX.items():
                plant = initialize(BalanceEnv("true", "planar", 1, log_details=True), start, seed)
                est = Velocity()
                est.update(plant)
                hist = deque([g2_observation(plant)], maxlen=6)
                for u in input_prefix:
                    swing_step(plant, u)
                    hist.append(g2_observation(plant))
                    est.update(plant)
                robot = plant.robot
                initial = np.array([body_speed(plant), *plant._orientation()[:2]])
                x = float(robot.data.xpos[robot.base, 0])
                if nominal is None:
                    nominal = initial
                fifo = robot.actuator.fifo[:, 0].copy().tolist()
                pending = float(robot.actuator.delayed[0])
                reference = float(robot.reference[0])
                trace, extended = [], []
                cache_traction(plant)
                env = ZeroEnv("true", seed, "O0")
                env.evaluating = True
                obs = env.attach(plant, hist, est, 60.)
                for tick in range(3000):
                    u = predict(actor, obs[None])[0]
                    obs, _, done, trunc, info = env.step(u)
                    raw = series(plant, est, info)
                    trace.append(raw)
                    extended.append((*raw, robot.actuator.delayed[0], robot.actuator.effective[0], robot.actuator.z[0]))
                    if done or trunc:
                        break
                row = grade(trace, info["reason"], True, initial[0], x)
                tail = np.array(extended[-250:])
                deltas = initial - nominal
                rows.append(dict(**row, group=group, seed=seed, case=i, history=label,
                                 prefix_speed=initial[0], prefix_pitch=initial[1], prefix_rate=initial[2],
                                 paired_speed_delta=deltas[0], paired_pitch_delta=deltas[1], paired_rate_delta=deltas[2],
                                 reference_at_switch=reference, fifo_at_switch=str(fifo), delayed_at_switch=pending,
                                 mean_effective_tail=float(tail[:, -2].mean())))
                traces[f"{group}_{seed}_{i}_{label}"] = np.array(extended, dtype=np.float32)
    np.savez_compressed(directory / "history_rollouts.npz", **traces)
    pd.DataFrame(rows).to_csv(target, index=False)
    print(f"Integrated {len(rows)} causal history interventions", flush=True)


if __name__ == "__main__":
    run()
