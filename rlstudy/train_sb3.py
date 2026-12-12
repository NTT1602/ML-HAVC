"""Train one Stable-Baselines3 / sb3-contrib agent on the residual interface of one base.

    python -m rlstudy.train_sb3 --base pid --algo sac --steps 15000 --n-envs 6 --out runs/rlstudy/zoo_pid/sac_s0

Budget is in *decisions* (env steps = hours of simulated building), not wall-clock, so the
algorithm comparison stays fair whatever else the machine is doing. Checkpoints are written
at --ckpts evenly spaced fractions of the budget; rlstudy.evaluate scores them on the
held-out scenarios afterwards (learning curve on unseen buildings).

Outputs in --out:
    config.json        all settings
    progress.csv       one row per finished training episode (1 simulated day, with exploration)
    checkpoints.json   [{path, steps, minutes}]
    ckpt_XXXXXX.zip    the models
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from rlstudy import core

ALGOS = ("ppo", "a2c", "trpo", "rppo", "sac", "td3", "tqc", "ddpg", "dqn", "ars")


def build_model(algo, venv, seed, n_envs, total, comfort_budget=0.0, prefill=0, bc_alpha=0.0, ugr_cfg=None):
    from rlstudy.agents import sb3_class

    if algo == "sac" and ugr_cfg:
        from rlstudy.ugr_sac import UGRSAC

        n_critics = int(ugr_cfg.get("n_critics", 5))
        init_ent = float(ugr_cfg.get("init_ent", 0.1))
        ent_str = f"auto_{init_ent}"
        kw = dict(
            seed=seed, verbose=0, device="cpu", buffer_size=100_000, batch_size=256, train_freq=1,
            gradient_steps=n_envs, gamma=0.97, learning_rate=3e-4,
            policy_kwargs=dict(net_arch=[64, 64], n_critics=n_critics),
            ent_coef=ent_str, tau=0.005, learning_starts=int(prefill) if prefill else 50 * n_envs,
        )
        model = UGRSAC("MlpPolicy", venv, **kw)
        model.init_log_std = float(ugr_cfg.get("init_log_std", -1.5))
        model.beta_target = float(ugr_cfg.get("beta_target", 1.0))
        model.beta_actor = float(ugr_cfg.get("beta_actor", 1.0))
        model.huber_beta = float(ugr_cfg.get("huber_beta", 5.0))
        model._init_actor_zero()
        return model

    cls = sb3_class(algo)
    if algo == "sac" and (comfort_budget or prefill or bc_alpha):
        # the RL story's one-change variants (rlstudy/story_sac.py); plain SAC otherwise
        from rlstudy import story_sac
        kw = dict(seed=seed, verbose=0, device="cpu", buffer_size=100_000, batch_size=256, train_freq=1,
                  gradient_steps=n_envs, gamma=0.97, learning_rate=3e-4, policy_kwargs=dict(net_arch=[64, 64]),
                  ent_coef="auto", tau=0.005, learning_starts=int(prefill) if prefill else 50 * n_envs)
        if comfort_budget:
            kw["replay_buffer_class"] = story_sac.LagrangeReplayBuffer
        if bc_alpha:  # dropped former chapter 7: chapter 4 + TD3+BC actor regularizer toward the base (u = 0)
            model = story_sac.BCRegSAC("MlpPolicy", venv, **kw)
            model.bc_alpha = float(bc_alpha)
            return model
        return (story_sac.StorySAC if prefill else cls)("MlpPolicy", venv, **kw)
    net = dict(net_arch=[64, 64])
    common = dict(seed=seed, verbose=0, device="cpu")
    g = 0.97
    if algo == "ppo":
        return cls("MlpPolicy", venv, n_steps=64, batch_size=128, n_epochs=10, learning_rate=3e-4, gamma=g,
                   gae_lambda=0.95, clip_range=0.2, target_kl=0.03,
                   policy_kwargs=dict(**net, log_std_init=-1.0), **common)
    if algo == "rppo":
        return cls("MlpLstmPolicy", venv, n_steps=64, batch_size=128, n_epochs=10, learning_rate=3e-4, gamma=g,
                   gae_lambda=0.95, target_kl=0.03,
                   policy_kwargs=dict(**net, log_std_init=-1.0, lstm_hidden_size=32), **common)
    if algo == "trpo":
        return cls("MlpPolicy", venv, n_steps=64, batch_size=128, learning_rate=1e-3, gamma=g, gae_lambda=0.95,
                   target_kl=0.01, policy_kwargs=dict(**net, log_std_init=-1.0), **common)
    if algo == "a2c":
        return cls("MlpPolicy", venv, n_steps=8, learning_rate=7e-4, gamma=g, gae_lambda=0.95,
                   policy_kwargs=dict(**net, log_std_init=-1.0), **common)
    off = dict(buffer_size=100_000, learning_starts=50 * n_envs, batch_size=256, train_freq=1,
               gradient_steps=n_envs, gamma=g, learning_rate=3e-4, policy_kwargs=dict(**net), **common)
    if algo in ("sac", "tqc"):
        return cls("MlpPolicy", venv, ent_coef="auto", tau=0.005, **off)
    if algo in ("td3", "ddpg"):
        from stable_baselines3.common.noise import NormalActionNoise
        noise = NormalActionNoise(mean=np.zeros(core.N_ACT), sigma=0.2 * np.ones(core.N_ACT))
        return cls("MlpPolicy", venv, action_noise=noise, tau=0.005, **off)
    if algo == "dqn":
        return cls("MlpPolicy", venv, buffer_size=100_000, learning_starts=50 * n_envs, batch_size=128,
                   train_freq=1, gradient_steps=n_envs, gamma=g, learning_rate=3e-4,
                   target_update_interval=500, exploration_fraction=0.3, exploration_final_eps=0.05,
                   policy_kwargs=dict(**net), **common)
    if algo == "ars":
        # linear policy initialised at zero (= the base controller), like the CMA-ES runs
        return cls("LinearPolicy", venv, n_delta=8, n_top=4, delta_std=0.05, learning_rate=0.02,
                   zero_policy=True, n_eval_episodes=1, **common)
    raise ValueError(algo)


class Logger:
    """SB3 callback: per-episode stats in competition units, checkpoints, wall-clock."""

    def __new__(cls, *a, **k):
        from stable_baselines3.common.callbacks import BaseCallback

        class _CB(BaseCallback):
            def __init__(self, out, total, n_ckpt, n_envs):
                super().__init__()
                self.out, self.total, self.n_envs = out, total, n_envs
                self.marks = [int(round(total * (i + 1) / n_ckpt)) for i in range(n_ckpt)]
                self.t0 = time.time()
                self.acc = np.zeros((n_envs, 5))  # raw reward, comfort, energy, carbon, steps
                self.ckpts = []
                self.recent = []  # training-episode scores, for the progress line
                self.next_print = total // 10
                self.f = open(out / "progress.csv", "w", newline="", encoding="utf-8")
                self.w = csv.writer(self.f)
                self.w.writerow(["minutes", "timesteps", "env", "ep_return", "score", "comfort", "energy", "carbon", "sid"])

            def _save(self):
                p = self.out / f"ckpt_{self.num_timesteps:06d}.zip"
                self.model.save(p)
                calib_info = None
                if hasattr(self.model, "calibrate_uncertainty"):
                    from rlstudy.ugr_sac import save_calib
                    calib_info = self.model.calibrate_uncertainty()
                    save_calib(p, calib_info)
                entry = dict(path=str(p.relative_to(core.ROOT)), steps=int(self.num_timesteps),
                             minutes=(time.time() - self.t0) / 60)
                if calib_info is not None:
                    entry["sigma_75"] = round(calib_info["sigma_75"], 4)
                    entry["sigma_scale"] = round(calib_info["sigma_scale"], 4)
                self.ckpts.append(entry)
                (self.out / "checkpoints.json").write_text(json.dumps(self.ckpts, indent=1), encoding="utf-8")
                extra = f"  sigma75={calib_info['sigma_75']:.3f}" if calib_info else ""
                print(f"[train] checkpoint {p.name}  {self.num_timesteps} steps  {(time.time() - self.t0) / 60:.1f} min{extra}", flush=True)

            def _on_step(self):
                infos = self.locals.get("infos") or []
                dones = self.locals.get("dones")
                for i, info in enumerate(infos):
                    if "raw_reward" in info and i < len(self.acc):
                        self.acc[i] += (info["raw_reward"], info["comfort"], info["energy"], info["carbon"], info["steps"])
                    ep = info.get("episode")
                    if ep is not None and i < len(self.acc):
                        a = self.acc[i]
                        n = max(a[4], 1)
                        self.w.writerow([f"{(time.time() - self.t0) / 60:.2f}", self.num_timesteps, i, f"{ep['r']:.4f}",
                                         f"{-a[0] / n:.6f}", f"{a[1] / n:.6f}", f"{a[2] / n:.6f}", f"{a[3] / n:.6f}",
                                         info.get("sid", "")])
                        self.recent = (self.recent + [-a[0] / n])[-50:]
                        self.acc[i] = 0.0
                if dones is not None and len(infos) and self.num_timesteps % (50 * self.n_envs) < self.n_envs:
                    self.f.flush()
                if self.num_timesteps >= self.next_print:
                    self.next_print += max(1, self.total // 10)
                    sc = f"{np.mean(self.recent) * 100:.3f}" if self.recent else "-"
                    print(f"[train] {self.num_timesteps}/{self.total} decisions  {(time.time() - self.t0) / 60:.1f} min  "
                          f"training score x100 (last {len(self.recent)} days, with exploration) {sc}", flush=True)
                while self.marks and self.num_timesteps >= self.marks[0]:
                    self.marks.pop(0)
                    self._save()
                return self.num_timesteps < self.total

            def _on_training_end(self):
                if not self.ckpts or self.ckpts[-1]["steps"] != self.num_timesteps:
                    self._save()
                self.f.close()

        return _CB(*a, **k)


class SpacesOnly:
    """Main-process stand-in for ARS (which evaluates in its own worker processes): spaces only,
    so the trainer does not load a 1 GB simulator it never steps."""

    def __new__(cls, discrete=False):
        import gymnasium as gym
        from rlstudy.agents import DQN_TABLE

        class _E(gym.Env):
            observation_space = gym.spaces.Box(-20.0, 20.0, (core.N_FEAT,), np.float32)
            action_space = gym.spaces.Discrete(len(DQN_TABLE)) if discrete else gym.spaces.Box(-1.0, 1.0, (core.N_ACT,), np.float32)

            def reset(self, *, seed=None, options=None):
                return np.zeros(core.N_FEAT, np.float32), {}

            def step(self, a):
                return np.zeros(core.N_FEAT, np.float32), 0.0, False, True, {}

        return _E()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="pid", choices=core.BASES)
    ap.add_argument("--algo", required=True, choices=ALGOS)
    ap.add_argument("--steps", type=int, default=15000, help="budget in hourly decisions, all envs together")
    ap.add_argument("--n-envs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpts", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resample-days", type=int, default=0,
                    help="0 = v1 stream (whole 30-day scenarios); N = v2, new random scenario + start every N days")
    ap.add_argument("--comfort-budget", type=float, default=0.0,
                    help="SAC only. >0: comfort is a constraint, mean comfort penalty per 5-min step <= this "
                         "(score units), Lagrange multiplier by dual ascent (rlstudy/story_sac.py)")
    ap.add_argument("--lambda-eta", type=float, default=0.1)
    ap.add_argument("--lambda-max", type=float, default=20.0)
    ap.add_argument("--prefill", type=int, default=0,
                    help="SAC only. >0: the first N decisions play u = 0 (the base controller) instead of "
                         "random actions, and learning starts after them")
    ap.add_argument("--bc-alpha", type=float, default=0.0,
                    help="SAC only. >0: TD3+BC actor loss lam*Q - ||mu(s) - 0||^2, lam = alpha/mean|Q| "
                         "(former story chapter 7, dropped 2026-12-09; 2.5 = the paper's alpha)")
    ap.add_argument("--context", action="store_true",
                    help="chapter 7 (HBD knobs): append the online building context (core.CTX_NAMES) to the 18 features")
    ap.add_argument("--context-v2", action="store_true",
                    help="Direction 1: append 5-dim online building-ID context (core.CTX_V2_NAMES) to the 18 features")
    ap.add_argument("--hold-b8", action="store_true",
                    help="chapter 7 (HBD knobs): keep building_train_8 out of training so b8 is a held-out bench")
    ap.add_argument("--train-sets", default=core.TRAIN_SETS,
                    help="comma-separated training scenario sets (default dev30,gen_train; e.g. dev30 for S1 scaling)")
    ap.add_argument("--ugr", action="store_true",
                    help="Direction 1: Uncertainty-Gated Residual SAC (K-critic Huber LCB + zero-init actor + OOD gate)")
    ap.add_argument("--n-critics", type=int, default=5)
    ap.add_argument("--beta-actor", type=float, default=1.0)
    ap.add_argument("--beta-target", type=float, default=1.0)
    ap.add_argument("--huber-beta", type=float, default=5.0)
    ap.add_argument("--init-log-std", type=float, default=-1.5)
    ap.add_argument("--init-ent", type=float, default=0.1)
    ap.add_argument("--note", default="", help="free text stored in config.json (e.g. the story chapter)")
    a = ap.parse_args()
    if (a.comfort_budget or a.prefill or a.bc_alpha or a.ugr) and a.algo != "sac":
        ap.error("--comfort-budget / --prefill / --bc-alpha / --ugr are implemented for SAC only")
    if a.context and a.context_v2:
        ap.error("choose at most one of --context and --context-v2")

    import torch
    from stable_baselines3.common.vec_env import SubprocVecEnv

    from rlstudy.env import make_env_fn

    torch.set_num_threads(2)
    ctx_mode = "v2" if a.context_v2 else bool(a.context)
    out = core.ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    cfg_dump = vars(a).copy()
    cfg_dump["context"] = ctx_mode
    (out / "config.json").write_text(json.dumps(cfg_dump, indent=1), encoding="utf-8")
    discrete = a.algo == "dqn"
    rs = a.resample_days or None
    fns = [make_env_fn(a.base, a.seed * 1000 + i, discrete, rs, ctx_mode, a.hold_b8, a.train_sets) for i in range(a.n_envs)]
    t0 = time.time()
    print(f"[train] {'ugr_sac' if a.ugr else a.algo} on base {a.base} (sets={a.train_sets}, ctx={ctx_mode}): "
          f"{a.steps} decisions, {a.n_envs} envs, "
          f"{'v2: new scenario every %d days' % rs if rs else 'v1: stream 30-day scenarios'} -> {out}", flush=True)
    if a.algo == "ars":
        from sb3_contrib.common.vec_env import AsyncEval
        from stable_baselines3.common.vec_env import DummyVecEnv

        venv = DummyVecEnv([lambda: SpacesOnly(discrete)])
        model = build_model(a.algo, venv, a.seed, a.n_envs, a.steps)
        async_eval = AsyncEval(fns, model.policy)
        cb = Logger(out, a.steps, a.ckpts, a.n_envs)
        try:
            model.learn(total_timesteps=a.steps, callback=cb, async_eval=async_eval)
        finally:
            async_eval.close()
    else:
        from rlstudy.vecenv import LightSubprocVecEnv  # workers without torch: ~300 MB less each
        venv = LightSubprocVecEnv([("residual", dict(base=a.base, seed=a.seed * 1000 + i, discrete=discrete,
                                                     train_sets=a.train_sets, resample_days=rs,
                                                     context=ctx_mode, hold_b8=a.hold_b8))
                                   for i in range(a.n_envs)])
        ugr_cfg = (dict(n_critics=a.n_critics, beta_actor=a.beta_actor, beta_target=a.beta_target,
                        huber_beta=a.huber_beta, init_log_std=a.init_log_std, init_ent=a.init_ent)
                   if a.ugr else None)
        model = build_model(a.algo, venv, a.seed, a.n_envs, a.steps, a.comfort_budget, a.prefill, a.bc_alpha, ugr_cfg)
        if a.ugr:
            model.ugr_csv = str(out / "ugr.csv")
            print(f"[train] UGR-SAC: K={a.n_critics} critics, beta_a={a.beta_actor}, beta_t={a.beta_target}, "
                  f"huber={a.huber_beta}, init_log_std={a.init_log_std}, init_ent={a.init_ent}", flush=True)
        if a.bc_alpha:
            model.bc_csv = str(out / "bc.csv")
            print(f"[train] BC regularizer toward the base: alpha {a.bc_alpha} (TD3+BC)", flush=True)
        cb = Logger(out, a.steps, a.ckpts, a.n_envs)
        if a.comfort_budget:
            from stable_baselines3.common.callbacks import CallbackList

            from rlstudy.story_sac import LagrangeCallback
            cb = CallbackList([cb, LagrangeCallback(out, a.comfort_budget, a.lambda_eta, 0.0, a.lambda_max,
                                                    n_envs=a.n_envs)])
            print(f"[train] comfort constraint: budget {a.comfort_budget:.5f} per step, eta {a.lambda_eta}", flush=True)
        if a.prefill:
            print(f"[train] warm-up: first {a.prefill} decisions play u = 0 (the base)", flush=True)
        try:
            model.learn(total_timesteps=a.steps, callback=cb)
        finally:
            venv.close()
    (out / "done.json").write_text(json.dumps(dict(minutes=(time.time() - t0) / 60, steps=int(model.num_timesteps))), encoding="utf-8")
    print(f"[train] done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
