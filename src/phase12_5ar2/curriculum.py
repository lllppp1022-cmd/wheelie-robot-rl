"""The two courses share physical starts, task timing, and the final distribution."""
from bisect import bisect_right

import numpy as np

from ..phase12_5ar.control import VelocityEnv, Program, fixed
from .common import GOALS, PARENT_GOAL, config


def course_stage(step):
    return bisect_right(config()["boundaries"], step) - 1


def goal_range(parent, course, stage):
    if course == "direct" or stage == 5:
        return -.20, .20
    return tuple(config()["progressive"][parent][stage])


def choose_goal(rng, bounds):
    low, high = bounds
    if low == high:
        return float(low)
    levels = tuple(sorted({low, high, *(g for g in GOALS if low <= g <= high)}))
    if rng.random() < .70:
        return float(rng.choice(levels))
    return float(rng.uniform(low, high))


def sample(parent, course, stage, rng):
    bounds = goal_range(parent, course, stage)
    hold = stage < 5 and rng.random() < .25
    goal = PARENT_GOAL[parent] if hold else choose_goal(rng, bounds)
    dynamic_probability = (0., 0., .10, .20, .30, .55)[stage]
    # Consume the same task-type draw; singleton ranges naturally cannot change target.
    if rng.random() >= dynamic_probability or bounds[0] == bounds[1]:
        return fixed(goal)
    first, after = goal, choose_goal(rng, bounds)
    if stage >= 4 and bounds[0] < 0 < bounds[1] and rng.random() < .45:
        first = float(rng.uniform(bounds[0], -.02)) if bounds[0] < -.02 else bounds[0]
        after = float(rng.uniform(.02, bounds[1])) if bounds[1] > .02 else bounds[1]
        if rng.random() < .5:
            first, after = after, first
    if stage >= 3 and bounds[0] <= 0 <= bounds[1] and rng.random() < .35:
        first = 0.
        if after == 0.:
            after = bounds[int(rng.integers(2))]
    ramp = bool(rng.integers(2))
    switch = float(rng.uniform(5.5, 8.0))
    knots = ((0., first), (switch, first), (switch + 1.5, after)) if ramp else ((0., first), (switch, after))
    if first == 0. and after != 0. and rng.random() < .75:
        knots += ((15., after), (17., 0.)) if ramp else ((15., 0.),)
    return Program(knots, ramp, "course_ramp" if ramp else "course_step")


class CourseEnv(VelocityEnv):
    """Freeze VR1 and use one independent physical initial-state stream."""

    def __init__(self, domain, seed, parent, course):
        super().__init__(domain, seed, observation_mode="VO2", reward_mode="VR1")
        self.parent_name = parent
        self.course_name = course
        self.command_rng = np.random.default_rng(seed + 7_643_293)
        self.command_hist = {}
        self.episode_hist = {}
        self.episode_reward = 0.
        self.episode_counter = 0

    def distribution(self):
        program = sample(self.parent_name, self.course_name, self.stage, self.command_rng)
        # Phase 3 constructs an actual causal drive prefix. The frozen legal
        # start distribution and prefix use a dedicated RNG in every group.
        phase = int(self.np_random.choice((1, 2, 3), p=(.50, .25, .25)))
        for time, goal in program.knots:
            key=f"{self.stage}/{program.name}/{goal:+.3f}"
            self.episode_hist[key] = self.episode_hist.get(key, 0) + 1
        return program, 0., phase, 24.

    def reset(self, *, seed=None, options=None):
        self.episode_reward=0.
        return super().reset(seed=seed,options=options)

    def step(self, action):
        target = self.goal
        next_obs, reward, terminal, truncated, info = super().step(action)
        key = f"{self.stage}/{target:+.3f}"
        self.command_hist[key] = self.command_hist.get(key, 0) + 1
        self.episode_reward += reward
        if terminal or truncated:
            self.episode_counter += 1
            info.update(episode=dict(r=self.episode_reward, l=self.steps),
                        velocity_success=bool(truncated and abs(info["speed"]-target) <= .05))
            self.episode_reward = 0.
        return next_obs, reward, terminal, truncated, info
