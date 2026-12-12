"""Deterministic agents f(features) -> u used at evaluation time, built from a JSON-able spec.

    {"kind": "zero"}                               the base controller itself (u = 0)
    {"kind": "rule", "name": "preheat"}            a hand-written rule (no learning), for comparison
    {"kind": "linear", "theta": [...]}             u = tanh(W f + b), the ES / CMA-ES policy class
    {"kind": "sb3", "algo": "ppo", "path": "..."}  a Stable-Baselines3 checkpoint (.zip)
"""
from __future__ import annotations

import itertools

import numpy as np

from rlstudy.core import FEATURE_NAMES, N_ACT, N_FEAT

FI = {n: i for i, n in enumerate(FEATURE_NAMES)}

# DQN: a 3 x 3 x 3 grid over (low, high, water) offsets, as fractions of the full scale
DQN_LEVELS = (-0.5, 0.0, 0.5)
DQN_TABLE = np.array(list(itertools.product(DQN_LEVELS, repeat=N_ACT)), dtype=np.float32)
N_LIN = N_ACT * N_FEAT + N_ACT


def linear_policy(theta):
    th = np.asarray(theta, dtype=float)
    W, b = th[: N_ACT * N_FEAT].reshape(N_ACT, N_FEAT), th[N_ACT * N_FEAT:]
    return lambda f: np.tanh(W @ np.asarray(f, dtype=float) + b)


def rule_preheat(f):
    """Hand rule (domain knowledge, no learning): on a workday, in the 3 hours before the
    occupied period starts, raise the lower band edge by 2 K (= 0.5 of LOW_K)."""
    hours_to_start = f[FI["to_start_frac"]] * 24.0
    workday = f[FI["workday"]] > 0.5
    u = np.zeros(N_ACT)
    if workday and 0.0 < hours_to_start <= 3.0:
        u[0] = 0.5
    return u


RULES = {"preheat": rule_preheat}


def make_agent(spec):
    kind = spec.get("kind", "zero")
    if kind == "zero":
        return None
    if kind == "rule":
        return RULES[spec["name"]]
    if kind == "linear":
        return linear_policy(spec["theta"])
    if kind == "sb3":
        import torch

        torch.set_num_threads(1)
        if spec["algo"] == "ugr_sac" or spec.get("ugr"):
            from rlstudy.ugr_sac import UGRSAC, load_calib

            model = UGRSAC.load(spec["path"], device="cpu")
            calib = load_calib(spec["path"])
            eta = float(spec.get("eta", 0.0))

            class _UGRAgent:
                def __init__(self):
                    self.diag = []

                def __call__(self, f):
                    u, info = model.predict_gated(f, eta=eta, calib=calib)
                    self.diag.append(info)
                    return u

            return _UGRAgent()
        model = load_sb3(spec["algo"], spec["path"])
        if spec["algo"] == "dqn":
            return lambda f: DQN_TABLE[int(model.predict(np.asarray(f, np.float32), deterministic=True)[0])]
        if spec["algo"] == "rppo":
            state = {"h": None, "start": np.ones((1,), dtype=bool)}

            def act(f):
                a, state["h"] = model.predict(np.asarray(f, np.float32)[None], state=state["h"],
                                              episode_start=state["start"], deterministic=True)
                state["start"] = np.zeros((1,), dtype=bool)
                return a[0]
            return act
        return lambda f: model.predict(np.asarray(f, np.float32), deterministic=True)[0]
    raise ValueError(f"unknown agent kind {kind!r}")


def sb3_class(algo):
    if algo in ("ppo", "a2c", "sac", "td3", "ddpg", "dqn"):
        import stable_baselines3 as sb3
        return {"ppo": sb3.PPO, "a2c": sb3.A2C, "sac": sb3.SAC, "td3": sb3.TD3, "ddpg": sb3.DDPG, "dqn": sb3.DQN}[algo]
    import sb3_contrib as c
    return {"tqc": c.TQC, "trpo": c.TRPO, "ars": c.ARS, "rppo": c.RecurrentPPO}[algo]


def load_sb3(algo, path):
    return sb3_class(algo).load(path, device="cpu")
