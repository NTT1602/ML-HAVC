"""Gymnasium environment for the RL study: one decision per hour, residual on a base controller.

The environment *streams* buildings: it loads a random training scenario (dev30 + gen_train,
never gen_hold), runs it from day 0 like the competition does, and cuts the stream into
episodes of EP_HOURS decisions (truncation, so value-based and actor-critic methods bootstrap).
When the 30-day scenario ends it loads another one. Loading a scenario costs ~19 s, a
simulated day ~22 s, so streaming wastes far less time than reloading per episode.

resample_days (v2 of the training environment, 2026-12-06). With the default (None, v1) the
stream above means an 8000-decision run only ever sees ~11 scenarios: the first pid runs got
332 training days from 4 climates, 82% phoenix/singapore, and none of the cold-winter windows
that make up 4 of the 6 held-out scenarios. With resample_days=N the environment instead loads
a fresh random (scenario, start offset 0..29-N days) every N days: ~166 different windows in
8000 decisions for N=2, at the price of one ~19 s load per 2 simulated days.

obs     18 features (rlstudy.core.FEATURE_NAMES), roughly unit scale
action  Box(-1, 1, (3,)), or Discrete(27) with discrete=True (DQN; rlstudy.agents.DQN_TABLE)
reward  100 x the mean competition reward per 5-minute step over the hour
        (score units x 100; e.g. -0.6 for CtrlX-level control, -6 for pid_water)
info    raw hour totals: reward / comfort / energy / carbon, steps, scenario id
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from rlstudy import core
from rlstudy.agents import DQN_TABLE

EP_HOURS = 24
REWARD_SCALE = 100.0


class ResidualEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, base="pid", seed=0, discrete=False, train_sets=core.TRAIN_SETS, ep_hours=EP_HOURS,
                 resample_days=None, context=False, hold_b8=False):
        super().__init__()
        self.base = base
        self.context = core.normalize_context(context)
        self.resample_days = int(resample_days) if resample_days else None
        self.discrete = bool(discrete)
        self.ep_hours = int(ep_hours)
        self.rng = np.random.default_rng(seed)
        self.scenarios = [sid for sid, _ in core.scenario_paths(train_sets)]
        held = set(core.EVAL6) | {s for s, _ in core.scenario_paths("gen_hold")}
        if hold_b8:
            held |= set(core.B8)
        self.scenarios = [s for s in self.scenarios if s not in held]
        self.observation_space = gym.spaces.Box(-20.0, 20.0, (core.n_obs(self.context),), np.float32)
        self.action_space = gym.spaces.Discrete(len(DQN_TABLE)) if self.discrete else \
            gym.spaces.Box(-1.0, 1.0, (core.N_ACT,), np.float32)
        self.b = None
        self.k = 0
        self.loads = 0

    def _new_building(self):
        sid = self.scenarios[int(self.rng.integers(len(self.scenarios)))]
        off = int(self.rng.integers(0, 30 - self.resample_days)) if self.resample_days else 0
        self.b = core.Building(self.base, sid, off, context=self.context)
        self.loads += 1

    def _used_up(self):
        if self.b is None or self.b.done or self.b.t > core.EPISODE_STEPS - core.DECISION_STEPS:
            return True
        return bool(self.resample_days) and self.b.t >= self.resample_days * core.DAY

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self._used_up():
            self._new_building()
        self.k = 0
        return self.b.features(), {"sid": self.b.sid, "t": self.b.t}

    def step(self, action):
        u = DQN_TABLE[int(action)] if self.discrete else np.asarray(action, dtype=float)
        R, C, E, K, n = self.b.hour(u)
        self.k += 1
        obs = self.b.features()
        reward = REWARD_SCALE * R / max(n, 1)
        terminated = False
        truncated = self.k >= self.ep_hours or self._used_up()
        info = {"raw_reward": R, "comfort": C, "energy": E, "carbon": K, "steps": n,
                "sid": self.b.sid if not self.b.offset else f"{self.b.sid}+{self.b.offset}d"}
        return obs, float(reward), terminated, bool(truncated), info


def make_env_fn(base, seed, discrete=False, resample_days=None, context=False, hold_b8=False,
                train_sets=core.TRAIN_SETS):
    """Picklable factory for SubprocVecEnv (spawn)."""
    def _init():
        from stable_baselines3.common.monitor import Monitor
        env = ResidualEnv(base=base, seed=seed, discrete=discrete, train_sets=train_sets,
                          resample_days=resample_days, context=context, hold_b8=hold_b8)
        return Monitor(env, info_keywords=())
    return _init
