"""Subprocess worker for rlstudy.vecenv.LightSubprocVecEnv.

Same message protocol as stable_baselines3's SubprocVecEnv worker, but this module imports
neither stable_baselines3 nor torch, so each simulator process saves ~300 MB of RAM (it matters
on a 16 GB machine where one simulator already takes ~1.1 GB). The episode bookkeeping that
SB3's Monitor wrapper would add (info["episode"] = {r, l, t}) is done here instead.

The environment is built from a plain (kind, kwargs) spec, so nothing needs cloudpickle.
"""
from __future__ import annotations

import time


def make(spec):
    kind, kw = spec
    if kind == "residual":
        from rlstudy.env import ResidualEnv
        return ResidualEnv(**kw)
    if kind == "pure":
        from rlstudy.pure import PureEnv
        return PureEnv(**kw)
    if kind == "dummy":  # protocol test without a simulator
        import gymnasium as gym
        import numpy as np

        class _D(gym.Env):
            observation_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
            action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

            def reset(self, *, seed=None, options=None):
                self.k = 0
                return np.zeros(4, np.float32), {}

            def step(self, a):
                self.k += 1
                return np.full(4, self.k / 10, np.float32), float(-abs(a).sum()), False, self.k >= 5, {"raw_reward": 0.0,
                       "comfort": 0.0, "energy": 0.0, "carbon": 0.0, "steps": 12, "sid": "dummy"}
        return _D()
    raise ValueError(kind)


def worker(remote, parent_remote, spec):
    parent_remote.close()
    env = make(spec)
    ep_r, ep_l, t0 = 0.0, 0, time.time()
    reset_info = {}
    while True:
        try:
            cmd, data = remote.recv()
            if cmd == "step":
                obs, reward, terminated, truncated, info = env.step(data)
                ep_r += float(reward)
                ep_l += 1
                done = terminated or truncated
                info["TimeLimit.truncated"] = truncated and not terminated
                if done:
                    info["episode"] = {"r": round(ep_r, 6), "l": ep_l, "t": round(time.time() - t0, 6)}
                    info["terminal_observation"] = obs
                    ep_r, ep_l = 0.0, 0
                    obs, reset_info = env.reset()
                remote.send((obs, reward, done, info, reset_info))
            elif cmd == "reset":
                kw = {"options": data[1]} if data[1] else {}
                obs, reset_info = env.reset(seed=data[0], **kw)
                ep_r, ep_l = 0.0, 0
                remote.send((obs, reset_info))
            elif cmd == "close":
                env.close()
                remote.close()
                break
            elif cmd == "get_spaces":
                remote.send((env.observation_space, env.action_space))
            elif cmd == "env_method":
                remote.send(getattr(env, data[0])(*data[1], **data[2]))
            elif cmd == "get_attr":
                remote.send(getattr(env, data))
            elif cmd == "has_attr":
                remote.send(hasattr(env, data))
            elif cmd == "set_attr":
                remote.send(setattr(env, data[0], data[1]))
            elif cmd == "is_wrapped":
                remote.send(False)
            elif cmd == "render":
                remote.send(None)
            else:
                raise NotImplementedError(cmd)
        except (EOFError, KeyboardInterrupt):
            break
