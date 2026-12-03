"""Pure PPO from a common frozen Actor, with development-only checkpoint choice."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter

from filelock import FileLock
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from ..phase12_4_4.common import DOMAINS, backend
from .common import MODELS, OUTPUT, Z_STAR, actor_path, digest, protocol, report, split_cases, write_json
from .control import GoalEnv, OBSERVATIONS, fixed, switching
from .evaluation import Trial, run_trials


@dataclass(frozen=True)
class TrainJob:
    group: str
    domain: str
    seed: int
    observation: str
    steps: int
    envs: int
    noise: str = "original"
    starting_policy: str = "Z-Star"
    swing_seed: int | None = None
    reward: str = "R2"
    curriculum: str = "mixed"
    zero_probability: float | None = None
    checkpoint: str | None = None

    @property
    def source(self):
        if self.checkpoint:
            return Path(self.checkpoint)
        return Z_STAR if self.starting_policy == "Z-Star" else actor_path("Z0", self.seed)

    @property
    def folder(self):
        return MODELS / self.group / str(self.seed)


def new_model(job, vec):
    cfg = protocol()["ppo"]
    source = PPO.load(job.source, device="cpu")
    if source.observation_space.shape != (32,):
        raise ValueError("Goal expansion requires the original 32 input policy")
    model = PPO("MlpPolicy", vec, device="cpu", policy_kwargs=source.policy_kwargs,
                seed=job.seed, n_steps=cfg["rollout"], batch_size=cfg["batch"], n_epochs=cfg["epochs"],
                learning_rate=cfg["learning_rate"], gamma=cfg["gamma"], gae_lambda=.95,
                clip_range=cfg["clip"], target_kl=cfg["target_kl"], max_grad_norm=.5)
    original = source.policy.state_dict()
    expanded = model.policy.state_dict()
    for key, parameter in expanded.items():
        old = original[key]
        if parameter.shape == old.shape:
            parameter.copy_(old)
        elif parameter.ndim == 2 and parameter.shape[1] == OBSERVATIONS[job.observation] and old.shape[1] == 32:
            parameter.zero_()
            parameter[:, :32].copy_(old)
        else:
            raise ValueError(f"Unexpected network tensor {key}: {old.shape} → {parameter.shape}")
    model.policy.load_state_dict(expanded)
    rng = np.random.default_rng(12503501)
    obs = rng.uniform(-1, 1, (128, 32)).astype(np.float32)
    extras = rng.uniform(-1, 1, (128, OBSERVATIONS[job.observation] - 32)).astype(np.float32)
    y_old = source.predict(obs, deterministic=True)[0]
    y_new = model.predict(np.concatenate((obs, extras), axis=1), deterministic=True)[0]
    difference = float(np.max(abs(y_old - y_new)))
    if difference > 1e-6:
        raise ValueError(f"Goal Actor initialization changed deterministic output by {difference}")
    if job.noise == "moderate":
        with torch.no_grad():
            model.policy.log_std.fill_(cfg["moderate_log_std"])
    initialization = {
        "source": str(job.source), "source_sha256": digest(job.source), "max_initial_action_difference": difference,
        "log_std": model.policy.log_std.detach().tolist(), "new_input_columns": extras.shape[1],
        "parameters": sum(p.numel() for p in model.policy.parameters()),
        "critic": "copied with zero appended weights", "optimizer": "fresh Adam",
        "goal_column_norm": float(goal_weights(model)[0]), "critic_goal_column_norm": float(goal_weights(model)[1]),
    }
    return model, initialization


def goal_weights(model):
    actor = model.policy.mlp_extractor.policy_net[0].weight.detach().cpu().numpy()
    critic = model.policy.mlp_extractor.value_net[0].weight.detach().cpu().numpy()
    if actor.shape[1] == 32:
        return 0., 0.
    return float(np.linalg.norm(actor[:, 32])), float(np.linalg.norm(critic[:, 32]))


def validation_cases(split, consolidate=False):
    initial = split_cases(split, "static", 3)
    ground = split_cases(split, "ground", 3)
    if consolidate:
        return [Trial(case, fixed(0.), ((0, 60, 0.),), "A", "zero", 60., True) for case in ground]
    trials = [Trial(case, fixed(0.), ((0, 12, 0.),), "B", "zero", 12., True) for case in ground[:2]]
    for i, goal in enumerate(protocol()["benchmark_goals"]):
        for start in (initial[i % len(initial)], ground[i % len(ground)]):
            trials.append(Trial(start, fixed(goal), ((0, 12, goal),), "B", f"{goal:+.2f}", 12., start in ground))
    for goal in (.1, -.1, .2, -.2):
        command = switching(0, goal, True, True, start=4., hold=6.)
        trials.append(Trial(initial[0], command, ((5.5, 10., goal), (11.5, 16., 0.)), "C", f"{goal:+.2f}", 16.))
    return trials


def validate(model, job, step, split="validation"):
    trials = validation_cases(split, consolidate=job.observation == "O0")
    records, _, _, _, _, _ = run_trials(model, job.observation, job.domain, job.seed, trials, swing_seed=job.swing_seed)
    records.insert(0, "step", step)
    return records


def summarize_validation(df, consolidate=False):
    if consolidate:
        return dict(support=float(df.success_60.mean()), grade5=float(df.high_60.mean()),
                    grade4=float(df.low_60.mean()), rms=float(df.v_rms.fillna(3.).median()))
    by = df[df.task.eq("B")].set_index("label")
    z = by.loc[["zero"]]
    nonzero = by[by.index != "zero"]
    return dict(support=float(df.finished.mean()), zero_rms=float(z.terminal_tracking_rmse.fillna(3.).max()),
                zero_pass=float(z.tracked.mean()), narrow=float(nonzero[nonzero.index.isin(["-0.10", "+0.10"])].tracked.mean()),
                negative_narrow=float(by.loc[["-0.10"]].tracked.mean()), positive_narrow=float(by.loc[["+0.10"]].tracked.mean()),
                wide=float(nonzero[nonzero.index.isin(["-0.20", "+0.20"])].tracked.mean()),
                switching=float(df[df.task.eq("C")].tracked.mean()),
                rms=float(nonzero.terminal_tracking_rmse.fillna(3.).mean()),
                tracking_score=float(nonzero.tracked.mean()))


def score(stats, consolidate=False):
    if consolidate:
        return stats["support"], stats["grade5"], stats["grade4"], -stats["rms"]
    return (stats["support"] >= .9, stats["zero_rms"] <= .05, stats["negative_narrow"] > 0 and stats["positive_narrow"] > 0,
            stats["narrow"] + stats["wide"] + .5 * stats["switching"], -stats["rms"])


def atomic_save(model, dest):
    tmp = dest.with_suffix(".tmp.zip")
    model.save(tmp)
    tmp.replace(dest)


class Track(BaseCallback):
    def __init__(self, job, previous=None):
        super().__init__()
        self.job = job
        self.previous = previous or {}
        self.folder = job.folder
        self.consolidate = job.observation == "O0"
        self.every = min(32768, job.steps)
        self.seen = set()
        self.best = tuple(self.previous.get("best", ()))
        self.start = perf_counter()
        self.last_stage = None

    def save(self):
        step = self.model.num_timesteps
        if step in self.seen:
            return
        self.seen.add(step)
        job = self.job
        evidence = validate(self.model, job, step)
        target = self.folder / f"validation_{step}.csv"
        evidence.to_csv(target, index=False)
        stats = summarize_validation(evidence, self.consolidate)
        candidate = score(stats, self.consolidate)
        if not self.best or candidate > self.best:
            self.best = candidate
            atomic_save(self.model, self.folder / "validation_best.zip")
        if step in (0, 65536, 131072, 262144, 524288, job.steps):
            atomic_save(self.model, self.folder / ("initial.zip" if step == 0 else f"{step}.zip"))
        tally, program, stages, rewards = ({}, {}, {}, {})
        for e in self.training_env.envs:
            for dest, signal in ((tally, e.tally), (program, e.goal_episodes), (stages, e.stage_tally), (rewards, e.reward_totals)):
                for key, val in signal.items():
                    dest[key] = dest.get(key, 0) + val
        for key, dictionary in (("curriculum", tally), ("program", program), ("stages", stages), ("reward_totals", rewards)):
            for sub, v in self.previous.get(key, {}).items():
                dictionary[sub] = dictionary.get(sub, 0) + v
        actor, critic = goal_weights(self.model)
        atomic_save(self.model, self.folder / "resume.zip")
        write_json(self.folder / "resume.json", dict(step=step, best=self.best, last=stats, curriculum=tally,
                       program=program, stages=stages, reward_totals=rewards, actor_goal_column=actor,
                       critic_goal_column=critic, log_std=self.model.policy.log_std.detach().tolist(),
                       wall_s=self.previous.get("wall_s", 0) + perf_counter() - self.start))
        print(job.group, job.seed, step, stats, "goal column", actor, flush=True)

    def _on_rollout_start(self):
        step = self.model.num_timesteps
        if (step == 0 or step % self.every == 0) and step != self.previous.get("step", -1):
            self.save()
        fraction = step / self.job.steps
        stage = int(np.searchsorted(protocol()["course"]["fraction"], fraction, side="right") - 1)
        if stage != self.last_stage:
            self.training_env.env_method("set_stage", stage)
            self.last_stage = stage

    def _on_step(self):
        return True

    def _on_training_end(self):
        self.save()


def train(job, resume=True, skip=True):
    torch.set_num_threads(1)
    job.folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(job.folder / "run.lock")), backend(DOMAINS[job.domain]):
        config = asdict(job)
        old = job.folder / "job.json"
        if old.is_file() and json.loads(old.read_text(encoding="utf8")) != config:
            raise ValueError(f"Existing {job.group}/{job.seed} has a different training protocol")
        if (job.folder / "run.json").is_file() and skip:
            return job.folder / "run.json"
        write_json(old, config)
        progress = job.folder / "resume.json"
        previous = json.loads(progress.read_text(encoding="utf8")) if resume and progress.is_file() else None
        start_step = previous["step"] if previous else 0
        stride = job.envs * protocol()["ppo"]["rollout"]
        if job.steps % stride:
            raise ValueError(f"Budget must align with the {stride}-step PPO rollout")
        vec = DummyVecEnv([lambda i=i: GoalEnv(job.domain, job.seed + 137 * i + start_step, job.observation,
                                              job.reward, job.curriculum, swing_seed=job.swing_seed or job.seed,
                                              zero_probability=job.zero_probability)
                           for i in range(job.envs)])
        logger_path = job.folder / ("progress" if not previous else f"progress_resume_{start_step}")
        if previous:
            model = PPO.load(job.folder / "resume.zip", env=vec, device="cpu")
            if model.num_timesteps != start_step:
                raise ValueError("Resume archive and step ledger disagree")
        else:
            model, metadata = new_model(job, vec)
            write_json(job.folder / "initialization.json", metadata)
        model.set_logger(configure(str(logger_path), ["csv"]))
        try:
            if job.steps > start_step:
                model.learn(job.steps - start_step, callback=Track(job, previous), reset_num_timesteps=False)
            atomic_save(model, job.folder / "final.zip")
            ledger = json.loads(progress.read_text(encoding="utf8"))
            best = PPO.load(job.folder / "validation_best.zip", device="cpu")
            evidence = validate(best, job, job.steps, "development")
            evidence.to_csv(job.folder / "development_best.csv", index=False)
            record = dict(config | ledger, curriculum_mode=job.curriculum, initial_actor=digest(job.source),
                          validation_best=digest(job.folder / "validation_best.zip"),
                          best_on_development=summarize_validation(evidence, job.observation == "O0"),
                          physical_substeps=(ledger["step"] + ledger["curriculum"].get("prefix_ticks", 0)) * 10)
            write_json(job.folder / "run.json", record)
        finally:
            vec.close()
        return job.folder / "run.json"


def expansion():
    class Probe:
        pass
    output = []
    for obs in ("OG1", "OG2", "OG3"):
        vec = DummyVecEnv([lambda: GoalEnv("true", 2026, obs)])
        try:
            _, entry = new_model(TrainJob("probe", "true", 2026, obs, 4096, 1), vec)
            output.append(dict(mode=obs, **entry))
        finally:
            vec.close()
    write_json(OUTPUT / "goal_expansion.json", output)
    report("GOAL_CONDITIONING", "# 目标速度条件化控制\n\n冻结 H-Compact 观测依次扩展到 33、34、34 维。新输入列置零，复用原 Actor、Critic 及动作分布，重新建立 Adam。\n\n" +
           "\n".join(f"- {entry['mode']} 初始动作最大差 {entry['max_initial_action_difference']:.2g}" for entry in output))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--group", default="GT1")
    p.add_argument("--domain", default="true")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--obs", default="OG1", choices=OBSERVATIONS)
    p.add_argument("--budget", type=int, default=65536)
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--noise", default="original", choices=("original", "moderate"))
    p.add_argument("--source", default="Z-Star", choices=("Z-Star", "C3"))
    p.add_argument("--expand", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.expand:
        expansion()
    else:
        train(TrainJob(a.group, a.domain, a.seed, a.obs, a.budget, a.envs, a.noise, a.source))
