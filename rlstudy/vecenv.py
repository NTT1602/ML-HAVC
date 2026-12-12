"""SubprocVecEnv whose workers do not import torch / stable_baselines3 (see rlstudy/vecworker.py).

    venv = LightSubprocVecEnv([("residual", dict(base="pid", seed=0)), ("residual", dict(base="pid", seed=1))])

Everything except process start-up is inherited from stable_baselines3's SubprocVecEnv, which
talks to the workers with the same messages.
"""
from __future__ import annotations

import multiprocessing as mp

from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.vec_env.base_vec_env import VecEnv


class LightSubprocVecEnv(SubprocVecEnv):
    def __init__(self, specs, start_method="spawn"):  # noqa: D107 -- deliberately not calling SubprocVecEnv.__init__
        from rlstudy.vecworker import worker

        self.waiting = False
        self.closed = False
        ctx = mp.get_context(start_method)
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in specs])
        self.processes = []
        for work_remote, remote, spec in zip(self.work_remotes, self.remotes, specs):
            p = ctx.Process(target=worker, args=(work_remote, remote, spec), daemon=True)
            p.start()
            self.processes.append(p)
            work_remote.close()
        self.remotes[0].send(("get_spaces", None))
        observation_space, action_space = self.remotes[0].recv()
        VecEnv.__init__(self, len(specs), observation_space, action_space)
