"""The SAC variants of the RL story (rlstudy/story.py). Each one is exactly one change to plain SAC.

Chapter 3: comfort as a constraint (RCPO-style Lagrangian SAC; Tessler et al., ICLR 2019)
    The SAC reward stays the competition reward. Each transition also stores its comfort cost
        c = mean comfort penalty per 5-minute step over the hour, x100 (reward units, >= 0).
    The critic is trained on   r - lam * c.
    lam is a Lagrange multiplier updated by dual ascent after every finished training day:
        lam <- clip(lam + eta * (c_bar / d - 1), 0, lam_max)
    Here c_bar is the mean comfort cost of the last W training days, and d is the budget
    (default: the base controller's own comfort cost on the training distribution, from
    `python -m rlstudy.story calibrate`). The buffer keeps r and c apart and rewrites r - lam*c
    whenever lam moves, so the critic always sees the current Lagrangian.
    With lam fixed at 0 this is plain SAC.

Chapter 7: Chapter 4 + behaviour-cloning regularizer (TD3+BC, see BCRegSAC)

Chapter 4: start from the rule (pre-fill)
    During the warm-up, plain SAC acts uniformly at random (100 decisions). StorySAC instead
    plays u = 0, which is the base controller step for step, for the first `learning_starts`
    decisions. Those decisions count in the same budget. Learning starts after them.

The classes live at module level so that a saved model can be loaded with plain SAC.load.
"""
from __future__ import annotations

import csv
from pathlib import Path
from collections import deque

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback

REWARD_SCALE = 100.0  # rlstudy.env.REWARD_SCALE (not imported: keep this module light)


def comfort_cost(info) -> float:
    """Mean comfort penalty per 5-minute step over the hour, in reward units (>= 0)."""
    n = max(int(info.get("steps", 0)), 1)
    return REWARD_SCALE * max(0.0, -float(info.get("comfort", 0.0))) / n


class LagrangeReplayBuffer(ReplayBuffer):
    """Replay buffer that serves r - lam * c (see module docstring)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lam = 0.0
        self.raw_rewards = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.costs = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, infos):
        p = self.pos
        r = np.asarray(reward, dtype=np.float32).reshape(self.n_envs)
        c = np.array([comfort_cost(i) for i in infos], dtype=np.float32).reshape(self.n_envs)
        self.raw_rewards[p] = r
        self.costs[p] = c
        super().add(obs, next_obs, action, r - self.lam * c, done, infos)

    def set_lambda(self, lam: float):
        self.lam = float(lam)
        n = self.buffer_size if self.full else self.pos
        self.rewards[:n] = self.raw_rewards[:n] - self.lam * self.costs[:n]


class LagrangeCallback(BaseCallback):
    """Dual ascent on lam after every finished training day; log in <out>/lagrange.csv."""

    def __init__(self, out, budget, eta=0.1, lam0=0.0, lam_max=20.0, window=10, n_envs=1):
        super().__init__()
        self.budget = float(budget)          # comfort cost per 5-min step, score units
        self.eta, self.lam, self.lam_max = float(eta), float(lam0), float(lam_max)
        self.recent = deque(maxlen=int(window))
        self.acc = np.zeros((n_envs, 2))     # comfort cost sum (score units x steps), steps
        self.f = open(out / "lagrange.csv", "w", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        self.w.writerow(["timesteps", "lambda", "c_day", "c_bar", "budget"])

    def _on_training_start(self):
        self.model.replay_buffer.set_lambda(self.lam)

    def _on_step(self):
        for i, info in enumerate(self.locals.get("infos") or []):
            if i >= len(self.acc) or "steps" not in info:
                continue
            self.acc[i] += (max(0.0, -float(info.get("comfort", 0.0))), float(info["steps"]))
            if info.get("episode") is not None:
                c_day = self.acc[i, 0] / max(self.acc[i, 1], 1.0)
                self.acc[i] = 0.0
                self.recent.append(c_day)
                c_bar = float(np.mean(self.recent))
                self.lam = float(np.clip(self.lam + self.eta * (c_bar / self.budget - 1.0), 0.0, self.lam_max))
                self.model.replay_buffer.set_lambda(self.lam)
                self.w.writerow([self.num_timesteps, f"{self.lam:.5f}", f"{c_day:.6f}", f"{c_bar:.6f}", f"{self.budget:.6f}"])
                self.f.flush()
        return True

    def _on_training_end(self):
        self.f.close()


class StorySAC(SAC):
    """SAC whose warm-up plays u = 0 (the base controller) instead of uniform random actions."""

    prefill_zero = True

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        if self.prefill_zero and self.num_timesteps < learning_starts:
            a = np.zeros((n_envs, *self.action_space.shape), dtype=np.float32)
            return a, a.copy()
        return super()._sample_action(learning_starts, action_noise, n_envs)


class BCRegSAC(StorySAC):
    """Chapter 7: Chapter 4 + a behaviour-cloning term in the actor loss (TD3+BC, Fujimoto & Gu, NeurIPS 2021).

    TD3+BC's actor objective is   max  lam * Q(s, pi(s)) - (pi(s) - a_demo)^2,   lam = alpha / mean|Q|.
    On the residual interface the demonstrator is the base controller itself and its action is u = 0
    (rlstudy/core.py: u = 0 reproduces the base step for step), so the BC term is ||mu(s)||^2: a pull of the
    policy's deterministic action (tanh of the Gaussian mean) back to the rule. SAC's entropy term stays inside
    the Q part. Everything else (critic, entropy tuning, warm-up on the rule) is Chapter 4 unchanged.
    `bc_alpha` = TD3+BC's alpha (2.5 in the paper); larger = more RL, smaller = closer to the rule.
    """

    bc_alpha = 2.5
    bc_csv = None          # optional path: one row per 200 gradient steps

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        import torch as th
        import torch.nn.functional as F
        from stable_baselines3.common.utils import polyak_update

        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)
        stats = getattr(self, "_bc_stats", None)
        if stats is None:
            stats = self._bc_stats = {"n": 0, "lam": 0.0, "bc": 0.0, "q": 0.0, "mu_abs": 0.0}

        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma
            if self.use_sde:
                self.actor.reset_noise()
            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
            else:
                ent_coef = self.ent_coef_tensor
            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values
            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            # ---- the one change: TD3+BC actor loss, demonstrator action = 0 (the base controller) ----
            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
            lam = self.bc_alpha / (min_qf_pi.abs().mean().detach() + 1e-6)
            mean_actions, _log_std, _kw = self.actor.get_action_dist_params(replay_data.observations)
            mu = th.tanh(mean_actions)                       # deterministic action in [-1, 1]
            bc = (mu ** 2).mean()                            # ||mu - a_rule||^2 with a_rule = 0
            actor_loss = lam * (ent_coef * log_prob - min_qf_pi).mean() + bc
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

            stats["n"] += 1
            stats["lam"] += float(lam)
            stats["bc"] += float(bc.item())
            stats["q"] += float(min_qf_pi.mean().item())
            stats["mu_abs"] += float(mu.abs().mean().item())
            if self.bc_csv and stats["n"] >= 200:
                new = not Path(self.bc_csv).exists()
                with open(self.bc_csv, "a", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(["timesteps", "lam", "bc_term", "q_pi", "mean_abs_mu"])
                    k = stats["n"]
                    w.writerow([self.num_timesteps, f"{stats['lam'] / k:.5f}", f"{stats['bc'] / k:.5f}",
                                f"{stats['q'] / k:.4f}", f"{stats['mu_abs'] / k:.4f}"])
                for key in stats:
                    stats[key] = 0 if key == "n" else 0.0

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
