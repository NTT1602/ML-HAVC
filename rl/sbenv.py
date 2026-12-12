"""Worker side of the residual-PPO trainer: runs one chunk of one scenario.

Each worker process loads the simulator once (`init_worker`), then for every task builds the
environment exactly like `sbx/evalrun.py` / the competition's `evaluate.py` does
(load_hybrid_environment, metrics_path = None, occupancy normalisation 125,
create_building_meta_data), runs CtrlXResidual with the residual switched off for a warm-up
(so CtrlX's online model has data, as it would mid-episode), then runs the chunk with the
residual on and returns one row per hourly decision.

Differences from evalrun, on purpose:
  * no second reward query per step (evalrun's default "parity" mode makes one to match
    evaluate.py's tracker bit-for-bit; the Kaggle gateway does not, and it costs ~7% CPU);
  * a chunk is a 1-8 day window of the 30-day episode, starting `offset_days` in
    (evalrun's own `_shifted_config` rewrites the start date).

`mock=True` swaps the simulator for rl/toybuilding.py so the whole pipeline can be tested
without it.
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys
import time
import traceback
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from policies.ctrl_x_rppo import N_ACTIONS, CtrlXResidual, actor_from_weights  # noqa: E402

STEPS_PER_DAY = 288
_STATE: dict = {}


def init_worker(sim="corrected", fast=True, cenv=None, mock=False):
    _STATE.update(sim=sim, mock=bool(mock))
    if mock:
        return
    from sbx import simload

    simload.use_sim(sim)
    if fast:
        from sbx import fastpatch

        fastpatch.apply(simload.sim_root(sim), dense_air_side=True, exact_zone_means=True)
    if cenv:
        from cenv import install

        install(cenv, sim_root=simload.sim_root(sim), verbose=False)


class Sampler:
    """Stands in for the policy's controller: Gaussian around the actor's mean, records every call.

    `const` replaces the actor by a fixed u (diagnostics); `mask` zeroes action dimensions that
    an experiment does not learn (E3)."""

    def __init__(self, weights, log_std, rng, deterministic=False, const=None, mask=None):
        self.actor = actor_from_weights(weights) if weights else None
        self.std = np.exp(np.asarray(log_std, dtype=np.float64)) if log_std is not None else np.zeros(N_ACTIONS)
        self.rng = rng
        self.deterministic = deterministic
        self.const = None if const is None else np.asarray(const, dtype=np.float64)
        self.mask = np.ones(N_ACTIONS) if mask is None else np.asarray(mask, dtype=np.float64)
        self.feats, self.us = [], []

    def __call__(self, f):
        if self.const is not None:
            u = self.const.copy()
        else:
            mean = self.actor(f) if self.actor is not None else np.zeros(N_ACTIONS)
            u = mean if self.deterministic else mean + self.std * self.rng.standard_normal(N_ACTIONS)
        u = u * self.mask
        self.feats.append(np.array(f, dtype=np.float64))
        self.us.append(np.array(u, dtype=np.float64))
        return u


class RuleController:
    """Hand-set residual for the small experiments (rl/xp.py), mode 'rule':

        u = mean + noise_std * eps   (eps ~ N(0, I) per hourly decision, seeded per chunk)

    applied only in `window` ('all', 'occ' = comfort_now on, 'unocc' = comfort_now off), else 0.
    The same noise_seed gives the same eps sequence whatever mean / noise_std / window, so
    configs compare on common random numbers. Records feats / us like Sampler."""

    _NOW, _SOON = 3, 4  # indices of comfort_now / comfort_soon in policies.ctrl_x_rppo.FEATURE_NAMES

    def __init__(self, mean=None, noise_std=None, window="all", noise_seed=0):
        self.mean = np.zeros(N_ACTIONS) if mean is None else np.asarray(mean, dtype=np.float64)
        self.noise = np.zeros(N_ACTIONS) if noise_std is None else np.asarray(noise_std, dtype=np.float64)
        self.window = window
        self.rng = np.random.default_rng(int(noise_seed))
        self.feats, self.us = [], []

    def __call__(self, f):
        eps = self.rng.standard_normal(N_ACTIONS)  # drawn every hour, so windows keep the same stream
        now, soon = float(f[self._NOW]) > 0.5, float(f[self._SOON]) > 0.5
        active = (self.window == "all" or (self.window == "occ" and now) or (self.window == "unocc" and not now)
                  or (self.window == "night" and not now and not soon))  # night: not the morning pre-heat either
        u = self.mean + self.noise * eps if active else np.zeros(N_ACTIONS)
        self.feats.append(np.array(f, dtype=np.float64))
        self.us.append(np.array(u, dtype=np.float64))
        return u


class ComponentTap:
    """Captures comfort / energy / carbon of each step's own reward computation (no extra query):
    wraps env.reward_function.compute_reward like sbx/evalrun.py's 'hook' mode."""

    def __init__(self, env):
        self.last = None
        fn = env.reward_function
        original = fn.compute_reward

        def compute_reward(reward_info):
            response = original(reward_info)
            self.last = response
            return response

        fn.compute_reward = compute_reward

    def read(self):
        r = self.last
        if r is None:
            return 0.0, 0.0, 0.0
        return (float(r.productivity_weight) * float(r.normalized_productivity_regret),
                -float(r.energy_cost_weight) * float(r.normalized_energy_cost),
                -float(r.carbon_emission_weight) * float(r.normalized_carbon_emission))


def _make_env(task):
    if _STATE.get("mock"):
        from rl.toybuilding import ToyBuilding, make_meta

        env_seed = int(task.get("env_seed", task["seed"]))  # same building for every run of one chunk
        r = np.random.default_rng(env_seed)
        meta = make_meta(n_ahus=int(r.integers(1, 3)), zones_per_ahu=int(r.integers(2, 5)))
        env = ToyBuilding(meta, outside_mean=float(r.uniform(263.0, 288.0)), seed=env_seed)
        env.t = int(task["offset_days"]) * STEPS_PER_DAY  # start on a different weekday
        return env, meta, None, None

    from smart_buildings import evaluate
    from sbx.evalrun import _shifted_config

    config_path = Path(task["config_path"])
    scenario_dir = config_path.parent
    if task["offset_days"]:
        # one folder per worker: on Windows os.replace onto a gin another worker has open fails (WinError 5)
        config_path = _shifted_config(config_path, int(task["offset_days"]), Path(task["tmp_dir"]) / str(os.getpid()))
    env = evaluate.load_hybrid_environment(config_path)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = evaluate.create_building_meta_data(env, scenario_dir)
    return env, meta, env.action_spec(), evaluate


def _policy_class(ctrl_params):
    """CtrlXResidual, or a subclass with some CtrlX PARAMS overridden (rl/xp.py X8)."""
    if not ctrl_params:
        return CtrlXResidual
    return type("CtrlXResidualP", (CtrlXResidual,), {"PARAMS": {**CtrlXResidual.PARAMS, **ctrl_params}})


def run_chunk(task):
    """task keys: scenario, config_path, offset_days, warmup_steps, chunk_steps, mode
    ('train' | 'eval' | 'baseline' | 'fixed'), weights, log_std, seed, tmp_dir; optional
    const_u (mode 'fixed'), action_mask, env_seed (mock only), key and role (echoed back)."""
    t0, c0 = time.time(), time.process_time()
    env, meta, action_spec, evaluate = _make_env(task)
    policy_class = _policy_class(task.get("ctrl_params"))
    if evaluate is not None:
        policy = evaluate.initialize_policy(policy_class, meta, action_spec)

        def act(o):
            return evaluate.validate_action(evaluate.get_policy_action(policy, o), action_spec)
    else:
        policy = policy_class(meta, None)
        act = policy.get_action

    obs, _ = env.reset() if evaluate is not None else (env._obs(), {})
    policy.residual_enabled = False
    warm_reward, warm_steps, ended = 0.0, 0, False
    for _ in range(int(task["warmup_steps"])):
        obs, r, term, trunc, _ = env.step(act(obs))
        warm_reward += float(r)
        warm_steps += 1
        if term or trunc:
            ended = True
            break

    mode = task["mode"]
    sampler = None
    if mode == "baseline":
        policy.controller = None
    elif mode == "rule":
        sampler = RuleController(task.get("mean_u"), task.get("noise_std"), task.get("window", "all"),
                                 task.get("noise_seed", task["seed"]))
        policy.controller = sampler
    else:
        sampler = Sampler(task.get("weights"), task.get("log_std"), np.random.default_rng(task["seed"]),
                          deterministic=(mode in ("eval", "fixed")),
                          const=task.get("const_u") if mode == "fixed" else None,
                          mask=task.get("action_mask"))
        policy.controller = sampler
    policy.residual_enabled = True
    policy._steps_enabled = 0
    policy._prev_u = np.zeros(N_ACTIONS)
    policy._delta = np.zeros(N_ACTIONS)

    k = policy.DECISION_STEPS
    n_dec = int(task["chunk_steps"]) // k
    rewards = np.zeros(n_dec)
    try:
        start_hour = float(policy._hour(np.asarray(obs, dtype=float).reshape(-1)))  # hour of day at chunk start
    except Exception:  # noqa: BLE001 -- only used to label diagnostics
        start_hour = None
    tap = ComponentTap(env) if task.get("components") and evaluate is not None else None
    comps = np.zeros((n_dec, 3))  # comfort, energy, carbon per hour (sum = reward)
    done_steps = 0
    if not ended:
        for step in range(n_dec * k):
            obs, r, term, trunc, _ = env.step(act(obs))
            rewards[step // k] += float(r)
            if tap is not None:
                comps[step // k] += tap.read()
            done_steps += 1
            if term or trunc:
                break
    n_full = done_steps // k
    out = dict(
        key=task.get("key"), role=task.get("role"), start_hour=start_hour,
        scenario=task["scenario"], mode=mode, offset_days=int(task["offset_days"]),
        warmup_steps=warm_steps, chunk_steps=done_steps, n_decisions=n_full,
        warm_rate=warm_reward / max(warm_steps, 1),
        chunk_rate=float(np.sum(rewards[:n_full])) / max(n_full * k, 1),
        rewards=rewards[:n_full], wall=0.0, cpu=0.0,
    )
    if tap is not None:
        out["components"] = comps[:n_full]
    if sampler is not None:
        feats = np.array(sampler.feats[:n_full]).reshape(n_full, -1)
        us = np.array(sampler.us[:n_full]).reshape(n_full, N_ACTIONS)
        # V(s_T) bootstrap: the state the next decision would have seen
        boot = sampler.feats[n_full] if len(sampler.feats) > n_full else policy.features(obs)
        out.update(feats=feats, us=us, boot_feats=np.asarray(boot, dtype=np.float64))
    out["wall"], out["cpu"] = time.time() - t0, time.process_time() - c0
    return out


def run_chunk_safe(task):
    try:
        return run_chunk(task)
    except Exception:  # noqa: BLE001 -- reported by the trainer
        return {"scenario": task.get("scenario"), "mode": task.get("mode"), "key": task.get("key"),
                "role": task.get("role"), "error": traceback.format_exc()}
