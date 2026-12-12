"""Uncertainty-Gated Residual SAC (UGR-SAC) for Direction 1: Contextual Generalization on Unseen Buildings.

Directly addresses the three diagnosed failure modes of plain SAC on pid_water (rlstudy/paper/main_vi.tex):
  1. Zero-initialized residual actor (mu = 0, initial log_std = -1.5, ent_coef = 'auto_0.1') + prefill u = 0:
     prevents the post-prefill entropy explosion (-112% at 2k steps in Chapter 4) so learning starts smoothly
     from the base controller while the critic first calibrates Q^{pi_b}(s, 0).
  2. Ensemble Critic (K = 5 Q-networks) + Huber loss + Epistemic Lower Confidence Bound (LCB):
     - Huber loss prevents extreme cold scenarios (25x larger reward scale -> 640x MSE variance) from
       destabilizing critic gradients;
     - Epistemic std sigma_Q(s, a) = std_k Q_k(s, a) penalizes uncertain/OOD actions in both the Bellman
       target (mean - beta_target * std) and the actor objective (mean - beta_actor * std - alpha * log_pi).
  3. Test-Time Uncertainty-Aware Residual Gating (direct instantiation of Proposition 1):
     At checkpoint save time, sigma_Q(s, mu(s)) is calibrated on the in-distribution replay buffer to obtain
     (sigma_50, sigma_75, sigma_90, sigma_scale). At test time:
         delta(s) = exp(-eta * max(0, (sigma_Q(s, mu(s)) - sigma_75) / sigma_scale))
         u_exec(s) = delta(s) * mu(s)
     When facing an unfamiliar OOD building/state (high critic disagreement), delta(s) smoothly contracts
     toward 0 (safe base rule), directly bounding |Delta| <= (L_tr + L_te) * delta(s).
     Evaluating the same checkpoint with eta = 0.0 vs eta = 1.0 cleanly ablates test-time gating at zero
     extra training cost.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3.common.utils import polyak_update

from rlstudy.story_sac import StorySAC


class UGRSAC(StorySAC):
    """Uncertainty-Gated Residual SAC with K-critic Huber LCB and zero-initialized residual actor."""

    zero_init_actor = True
    init_log_std = -1.5
    beta_target = 1.0
    beta_actor = 1.0
    huber_beta = 5.0
    grad_clip = 10.0
    ugr_csv = None

    def _setup_model(self) -> None:
        super()._setup_model()
        if self.zero_init_actor:
            self._init_actor_zero()

    def _init_actor_zero(self) -> None:
        with th.no_grad():
            if hasattr(self.actor, "mu") and isinstance(self.actor.mu, nn.Linear):
                nn.init.zeros_(self.actor.mu.weight)
                nn.init.zeros_(self.actor.mu.bias)
            if hasattr(self.actor, "log_std") and isinstance(self.actor.log_std, nn.Linear):
                nn.init.zeros_(self.actor.log_std.weight)
                nn.init.constant_(self.actor.log_std.bias, float(self.init_log_std))

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)

        stats = getattr(self, "_ugr_stats", None)
        if stats is None:
            stats = self._ugr_stats = {
                "n": 0, "q_mean": 0.0, "q_std": 0.0, "ent": 0.0,
                "mu_abs": 0.0, "c_loss": 0.0, "a_loss": 0.0,
            }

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

            # ---- Pessimistic LCB Bellman target over K critics ----
            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_q_all = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_mean = next_q_all.mean(dim=1, keepdim=True)
                next_q_std = next_q_all.std(dim=1, unbiased=False, keepdim=True)
                next_q_lcb = next_q_mean - float(self.beta_target) * next_q_std
                next_q_values = next_q_lcb - ent_coef * next_log_prob.reshape(-1, 1)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values

            # ---- Robust Huber critic update (prevents extreme cold scenarios from dominating) ----
            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = 0.5 * sum(
                F.smooth_l1_loss(cq, target_q_values, beta=float(self.huber_beta))
                for cq in current_q_values
            )
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            if self.grad_clip and self.grad_clip > 0:
                th.nn.utils.clip_grad_norm_(self.critic.parameters(), float(self.grad_clip))
            self.critic.optimizer.step()

            # ---- Conservative LCB actor update ----
            q_all_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            q_mean_pi = q_all_pi.mean(dim=1, keepdim=True)
            q_std_pi = q_all_pi.std(dim=1, unbiased=False, keepdim=True)
            q_lcb_pi = q_mean_pi - float(self.beta_actor) * q_std_pi
            actor_loss = (ent_coef * log_prob - q_lcb_pi).mean()

            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            if self.grad_clip and self.grad_clip > 0:
                th.nn.utils.clip_grad_norm_(self.actor.parameters(), float(self.grad_clip))
            self.actor.optimizer.step()

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

            with th.no_grad():
                mean_actions, _, _ = self.actor.get_action_dist_params(replay_data.observations)
                mu_abs = float(th.tanh(mean_actions).abs().mean().item())
            stats["n"] += 1
            stats["q_mean"] += float(q_mean_pi.mean().item())
            stats["q_std"] += float(q_std_pi.mean().item())
            stats["ent"] += float(ent_coef.item())
            stats["mu_abs"] += mu_abs
            stats["c_loss"] += float(critic_loss.item())
            stats["a_loss"] += float(actor_loss.item())

            if self.ugr_csv and stats["n"] >= 200:
                p = Path(self.ugr_csv)
                new = not p.exists()
                with open(p, "a", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(["timesteps", "q_mean", "q_std", "ent_coef", "mean_abs_mu", "critic_loss", "actor_loss"])
                    k = stats["n"]
                    w.writerow([
                        self.num_timesteps,
                        f"{stats['q_mean'] / k:.4f}",
                        f"{stats['q_std'] / k:.4f}",
                        f"{stats['ent'] / k:.5f}",
                        f"{stats['mu_abs'] / k:.4f}",
                        f"{stats['c_loss'] / k:.4f}",
                        f"{stats['a_loss'] / k:.4f}",
                    ])
                for key in stats:
                    stats[key] = 0 if key == "n" else 0.0

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")

    @th.no_grad()
    def calibrate_uncertainty(self, n_samples: int = 2048) -> dict:
        """Estimate in-distribution ensemble disagreement sigma_Q(s, mu(s)) from the replay buffer."""
        buf = self.replay_buffer
        n_avail = buf.buffer_size if buf.full else buf.pos
        if n_avail <= 0:
            return dict(n=0, sigma_50=0.0, sigma_75=0.0, sigma_90=0.0, sigma_mean=0.0, sigma_scale=1.0)
        obs_all = buf.observations[:n_avail].reshape(-1, buf.observations.shape[-1])
        m = min(int(n_samples), len(obs_all))
        idx = np.random.default_rng(0).choice(len(obs_all), size=m, replace=False)
        obs_t = th.as_tensor(obs_all[idx], dtype=th.float32, device=self.device)
        self.policy.set_training_mode(False)
        mu = self.actor(obs_t, deterministic=True)
        qs = th.cat(self.critic(obs_t, mu), dim=1)
        sig = qs.std(dim=1, unbiased=False).cpu().numpy()
        s50, s75, s90 = [float(np.percentile(sig, p)) for p in (50, 75, 90)]
        scale = max(s90 - s50, 0.1 * max(s75, 1e-3), 0.05)
        return dict(
            n=int(m),
            sigma_50=s50,
            sigma_75=s75,
            sigma_90=s90,
            sigma_mean=float(np.mean(sig)),
            sigma_scale=float(scale),
        )

    @th.no_grad()
    def predict_gated(self, obs: np.ndarray, eta: float = 1.0, calib: dict | None = None):
        """Deterministic residual action contracted by epistemic uncertainty gate delta(s) in (0, 1]."""
        self.policy.set_training_mode(False)
        obs_t = th.as_tensor(np.asarray(obs, dtype=np.float32).reshape(1, -1), device=self.device)
        mu_t = self.actor(obs_t, deterministic=True)
        qs = th.cat(self.critic(obs_t, mu_t), dim=1)
        sigma = float(qs.std(dim=1, unbiased=False).item())
        mu = mu_t[0].cpu().numpy().astype(np.float64)
        if eta <= 0.0 or not calib or calib.get("n", 0) <= 0:
            gate = 1.0
        else:
            s75 = float(calib["sigma_75"])
            scale = max(float(calib["sigma_scale"]), 1e-6)
            z = max(0.0, (sigma - s75) / scale)
            gate = float(math.exp(-float(eta) * z))
        return (gate * mu).astype(np.float32), dict(sigma_q=sigma, gate=gate, raw_u=mu.tolist())


def calib_path_for(ckpt_path: str | Path) -> Path:
    p = Path(ckpt_path)
    return p.with_name(f"{p.stem}_calib.json")


def save_calib(ckpt_path: str | Path, calib: dict) -> Path:
    cp = calib_path_for(ckpt_path)
    cp.write_text(json.dumps(calib, indent=1), encoding="utf-8")
    return cp


def load_calib(ckpt_path: str | Path) -> dict | None:
    cp = calib_path_for(ckpt_path)
    if cp.exists():
        return json.loads(cp.read_text(encoding="utf-8"))
    return None
