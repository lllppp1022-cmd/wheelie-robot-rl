"""Goal schedules may change observations and rewards, never MuJoCo state or actuation."""
from dataclasses import dataclass

from gymnasium import spaces
import numpy as np

from ..phase12_4_4.plant import ZeroEnv, body_speed, reward
from .common import DT, protocol

OBSERVATIONS = {"O0": 32, "OG1": 33, "OG2": 34, "OG3": 34}
FULL_KNOTS = ((0, 0), (8, 0), (10, .10), (16, .10), (18, .20), (24, .20),
              (26, 0), (30, 0), (32, -.10), (38, -.10), (40, -.20), (46, -.20),
              (48, .20), (52, .20), (54, 0), (60, 0))
FULL_WINDOWS = ((10, 16, .1), (18, 24, .2), (26, 30, 0), (32, 38, -.1),
                (40, 46, -.2), (48, 52, .2), (54, 60, 0))


@dataclass(frozen=True)
class Command:
    knots: tuple
    interpolate: bool = False
    name: str = "constant"

    def __post_init__(self):
        time, goal = zip(*self.knots)
        if time[0] != 0 or any(b <= a for a, b in zip(time, time[1:])):
            raise ValueError("Command must begin at zero with strictly increasing knot times")
        if not all(np.isfinite(value) and abs(value) <= protocol()["scale_target"] for value in goal):
            raise ValueError("Command exceeds the Phase 12.5A target range")

    def samples(self, seconds):
        times = np.arange(round(seconds / DT) + 1) * DT
        knots, goals = np.asarray(self.knots, dtype=float).T
        if self.interpolate:
            return np.interp(times, knots, goals)
        return goals[np.searchsorted(knots, times, side="right") - 1]


def fixed(goal):
    return Command(((0., float(goal)),))


def full(mirror=1):
    return Command(tuple((time, mirror * v) for time, v in FULL_KNOTS), True, "full")


def switching(before, after, out_and_back=False, ramp=False, start=7., hold=7.):
    step = ((0., before), (start, after))
    if ramp:
        step = ((0., before), (start, before), (start + 1.5, after))
    if out_and_back:
        step += ((start + hold, before),) if not ramp else (
            (start + hold, after), (start + hold + 1.5, before))
    return Command(step, ramp, "return" if out_and_back else "reversal")


def curriculum_command(rng, stage, fixed_zero=False, zero_probability=None):
    draw = rng.random()
    probabilities = (1., .40, .30, .25, .25, .25)
    zero = probabilities[stage] if zero_probability is None else zero_probability
    if fixed_zero or stage == 0 or draw < zero:
        return fixed(0.), "zero"
    magnitude = .1 if stage == 1 else float(rng.choice((.1, .2)))
    target = magnitude * float(rng.choice((-1, 1)))
    conditional = (draw - zero) / (1 - zero)
    if stage <= 2 or conditional < (.33 if stage == 3 else .20):
        return fixed(target), "constant"
    if stage == 3:
        return switching(0., target, True, bool(rng.integers(2)), 4., float(rng.uniform(4., 7.))), "switching"
    if stage == 4:
        return switching(target, -target, False, bool(rng.integers(2)), 7.), "reversal"
    return Command(((0, 0), (4, 0), (6, target), (11, target), (13, 0), (16, 0),
                    (18, -target), (23, -target), (25, 0)), True, "course-full"), "natural"


class GoalEnv(ZeroEnv):
    def __init__(self, domain, seed, observation="OG1", reward_mode="R2", curriculum="mixed",
                 initial_velocity=None, swing_seed=None, zero_probability=None):
        super().__init__(domain, seed, "O0", reward_mode, curriculum, initial_velocity, swing_seed)
        self.observation_mode = observation
        self.observation_space = spaces.Box(-10, 10, (OBSERVATIONS[observation],), dtype=np.float32)
        self.zero_probability = zero_probability
        self.command = fixed(0.)
        self.targets = self.command.samples(60.)
        self.evaluating = True
        self.train_rewards = True
        self.goal_episodes = {k: 0 for k in ("zero", "constant", "switching", "reversal", "natural")}
        self.stage_tally = {}

    def observe(self):
        encoded = super().observe()
        if self.observation_mode == "O0":
            return encoded
        cfg = protocol()
        target = self.targets[self.ticks] / cfg["scale_target"]
        features = [target]
        if self.observation_mode == "OG2":
            features.append(self.velocity.values[1] / cfg["scale_speed"])
        if self.observation_mode == "OG3":
            features.append(body_speed(self.plant) / cfg["scale_speed"])
        return np.concatenate((encoded, np.asarray(features, dtype=np.float32)))

    def attach(self, plant, history, velocity, seconds):
        self.targets = self.command.samples(seconds)
        return super().attach(plant, history, velocity, seconds)

    def reset(self, *, seed=None, options=None):
        # The inherited reset runs only at an episode boundary; it owns mechanical
        # compatibility and same-backend snapshot restoration.
        schedule_stage = self.stage
        self.stage = min(schedule_stage, 4)
        try:
            _, info = super().reset(seed=seed, options=options)
        finally:
            self.stage = schedule_stage
        self.command, kind = curriculum_command(self.np_random, self.stage,
                                                 self.observation_mode == "O0", self.zero_probability)
        if self.stage == 5 and self.curriculum == "mixed" and info["source"] == "live" and kind == "natural":
            self.stage_tally["live_natural"] = self.stage_tally.get("live_natural", 0) + 1
        seconds = protocol()["course"]["episode_s"][self.stage]
        self.targets = self.command.samples(seconds)
        self.plant.limit = round(seconds / DT)
        self.goal_episodes[kind] += 1
        key = f"{self.stage}/{info['source']}/{kind}"
        self.stage_tally[key] = self.stage_tally.get(key, 0) + 1
        return self.observe(), {**info, "program": kind}

    def step(self, action):
        target = self.targets[self.ticks]
        previous_speed, previous_action = self.previous_speed, self.previous
        obs, _, end, timeout, info = super().step(action)
        terms = {}
        if self.train_rewards:
            error = info["body_speed"] - target
            terms = reward(info["pitch_error"], info["pitch_rate"], error,
                           previous_speed - target, self.previous, previous_action,
                           info["strict_support"], end, "R2" if self.reward_mode == "R2G" else self.reward_mode)
            if self.reward_mode == "R2G" and target != 0.:
                terms["speed"] *= 2.
            for name, value in terms.items():
                self.reward_totals[name] = self.reward_totals.get(name, 0.) + value
        info.update(target_velocity=float(target), tracking_error=info["body_speed"] - target, zero_reward=terms)
        return obs, float(sum(terms.values())), end, timeout, info
