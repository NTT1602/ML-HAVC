"""PPO-clip learner in plain numpy (hand-written gradients, no autograd).

Learner side only: it never touches the simulator. The trainer hands it batches of
decisions (features, sampled residual u, reward) collected by the workers and asks it
for actor weights in the format `policies/ctrl_x_rppo.py` reads.

Algorithm: PPO-clip (Schulman et al., 2017, arXiv:1707.06347) with GAE
(Schulman et al., 2016, arXiv:1506.02438), diagonal Gaussian policy with a state-
independent log-std, separate actor/critic MLPs, advantage normalisation per minibatch,
global-norm gradient clipping and a KL early stop -- the usual "37 implementation
details" defaults (Huang et al., ICLR Blog Track 2022). The MLP/Adam code is the numpy
twin written earlier for this project (ppo_numpy_twin.py).
"""
from __future__ import annotations

import math

import numpy as np

LOG2PI = math.log(2.0 * math.pi)
OBS_CLIP = 10.0  # must match policies/ctrl_x_rppo.py


def orthogonal(n_in, n_out, gain, rng):
    """Like torch.nn.init.orthogonal_, returned as (n_in, n_out) for x @ W."""
    if gain == 0.0:
        return np.zeros((n_in, n_out))
    a = rng.standard_normal((max(n_in, n_out), min(n_in, n_out)))
    q, r = np.linalg.qr(a)
    q = q * np.sign(np.diag(r))
    w = q if n_in >= n_out else q.T
    return gain * w[:n_in, :n_out]


class MLP:
    """tanh hidden layers, linear output, hand-written backward."""

    def __init__(self, sizes, gains, rng):
        self.W = [orthogonal(sizes[i], sizes[i + 1], gains[i], rng) for i in range(len(sizes) - 1)]
        self.b = [np.zeros(sizes[i + 1]) for i in range(len(sizes) - 1)]
        self.inputs = []

    @property
    def params(self):
        return self.W + self.b

    def forward(self, x):
        self.inputs = [x]
        h = x
        last = len(self.W) - 1
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < last:
                h = np.tanh(h)
                self.inputs.append(h)
        return h

    def backward(self, dout):
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        d = dout
        for i in reversed(range(len(self.W))):
            gW[i] = self.inputs[i].T @ d
            gb[i] = d.sum(axis=0)
            if i > 0:
                d = (d @ self.W[i].T) * (1.0 - self.inputs[i] ** 2)
        return gW + gb


class Adam:
    def __init__(self, params, lr, eps=1e-5, b1=0.9, b2=0.999):
        self.params, self.lr, self.eps, self.b1, self.b2 = params, lr, eps, b1, b2
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


def clip_grads(grads, max_norm):
    norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
    if max_norm and norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        grads = [g * scale for g in grads]
    return grads, norm


class RunningMeanStd:
    """Parallel-variance running mean/var (Chan et al.), as in SB3's VecNormalize."""

    def __init__(self, shape):
        self.mean = np.zeros(shape)
        self.var = np.ones(shape)
        self.count = 1e-4

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None]
        b_mean, b_var, b_count = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = b_mean - self.mean
        total = self.count + b_count
        self.mean = self.mean + delta * b_count / total
        m2 = self.var * self.count + b_var * b_count + delta ** 2 * self.count * b_count / total
        self.var = m2 / total
        self.count = total


def normalize(x, mean, var):
    return np.clip((np.asarray(x, dtype=np.float64) - mean) / np.sqrt(var + 1e-8), -OBS_CLIP, OBS_CLIP)


def gae(rewards, values, boot_value, gamma, lam):
    """One truncated trajectory: rewards[t], values[t], V(s_T) -> advantages, returns."""
    n = len(rewards)
    adv = np.zeros(n)
    last = 0.0
    for t in reversed(range(n)):
        next_v = boot_value if t == n - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_v - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + values


DEFAULTS = dict(
    hidden=64, log_std_init=-1.0, log_std_min=-3.0, log_std_max=0.0,
    lr_actor=3e-4, lr_critic=1e-3, epochs=10, minibatch=256, clip=0.2,
    ent_coef=0.0, max_grad_norm=0.5, target_kl=0.03, gamma=0.97, lam=0.95,
    reward_scale=10.0, action_mask=None,
)


class ResidualPPO:
    def __init__(self, n_features, n_actions, n_critic_extra=0, seed=0, **cfg):
        self.cfg = {**DEFAULTS, **cfg}
        self.n_features, self.n_actions, self.n_extra = n_features, n_actions, n_critic_extra
        rng = np.random.default_rng(seed)
        self.rng = rng
        h, s2 = int(self.cfg["hidden"]), math.sqrt(2.0)
        # Final actor layer at zero: the untrained policy's mean residual is exactly 0 (= CtrlX).
        self.actor = MLP([n_features, h, h, n_actions], [s2, s2, 0.0], rng)
        self.critic = MLP([n_features + n_critic_extra, h, h, 1], [s2, s2, 1.0], rng)
        self.log_std = np.full(n_actions, float(self.cfg["log_std_init"]))
        # dimensions with mask 0 are not learned: always u = 0 there, no log-prob, no gradient
        m = self.cfg.get("action_mask")
        self.mask = np.ones(n_actions) if m is None else np.asarray(m, dtype=np.float64).reshape(n_actions)
        self.obs_rms = RunningMeanStd(n_features)
        self.opt_actor = Adam(self.actor.params + [self.log_std], self.cfg["lr_actor"])
        self.opt_critic = Adam(self.critic.params, self.cfg["lr_critic"])
        self.value_initialised = False
        self.updates = 0

    # ---------------------------------------------------------------- inference
    def norm(self, F):
        return normalize(F, self.obs_rms.mean, self.obs_rms.var)

    def mean_action(self, F):
        return self.actor.forward(self.norm(F))

    def value(self, F, extra):
        x = self.norm(F)
        if self.n_extra:
            x = np.concatenate([x, np.asarray(extra, dtype=np.float64).reshape(len(x), -1)], axis=1)
        return self.critic.forward(x)[:, 0]

    def logprob(self, u, mu, log_std):
        z = (u - mu) / np.exp(log_std)
        return np.sum(self.mask * (-0.5 * z ** 2 - log_std - 0.5 * LOG2PI), axis=-1)

    def actor_weights(self):
        """Dict for policies/ctrl_x_rppo_weights.py (and for the workers)."""
        return {
            "W": [w.copy() for w in self.actor.W],
            "b": [b.copy() for b in self.actor.b],
            "obs_mean": self.obs_rms.mean.copy(),
            "obs_var": self.obs_rms.var.copy(),
        }

    # ------------------------------------------------------------------- update
    def build_batch(self, trajectories):
        """trajectories: list of dicts with feats (n,F), us (n,A), rewards (n,), boot_feats (F,), extra (E,).

        Returns flat arrays with old log-probs, advantages and returns under the current
        (collection-time) parameters.
        """
        cfg = self.cfg
        if not self.value_initialised:
            r = np.concatenate([t["rewards"] for t in trajectories]) * cfg["reward_scale"]
            self.critic.b[-1][:] = float(np.mean(r)) / (1.0 - cfg["gamma"])
            self.value_initialised = True
        F, U, X, LP, ADV, RET = [], [], [], [], [], []
        for t in trajectories:
            n = len(t["rewards"])
            if n == 0:
                continue
            feats = np.asarray(t["feats"], dtype=np.float64)
            us = np.asarray(t["us"], dtype=np.float64)
            extra = np.tile(np.asarray(t.get("extra", []), dtype=np.float64), (n + 1, 1))
            allf = np.vstack([feats, np.asarray(t["boot_feats"], dtype=np.float64)[None]])
            v = self.value(allf, extra) if self.n_extra else self.value(allf, None)
            adv, ret = gae(np.asarray(t["rewards"]) * cfg["reward_scale"], v[:-1], v[-1], cfg["gamma"], cfg["lam"])
            mu = self.mean_action(feats)
            F.append(feats); U.append(us); X.append(extra[:-1]); ADV.append(adv); RET.append(ret)
            LP.append(self.logprob(us, mu, self.log_std))
        return dict(F=np.vstack(F), U=np.vstack(U), X=np.vstack(X), logp=np.concatenate(LP),
                    adv=np.concatenate(ADV), ret=np.concatenate(RET))

    def _actor_loss_grads(self, Fn, U, old_logp, adv):
        cfg = self.cfg
        B = len(U)
        mu = self.actor.forward(Fn)
        std = np.exp(self.log_std)
        z = (U - mu) / std
        new_logp = np.sum(self.mask * (-0.5 * z ** 2 - self.log_std - 0.5 * LOG2PI), axis=-1)
        logratio = new_logp - old_logp
        ratio = np.exp(logratio)
        l1 = -adv * ratio
        l2 = -adv * np.clip(ratio, 1 - cfg["clip"], 1 + cfg["clip"])
        loss = float(np.mean(np.maximum(l1, l2)))
        g_logp = np.where(l1 >= l2, -adv, 0.0) / B * ratio
        d_mu = g_logp[:, None] * z / std * self.mask
        d_logstd = (np.sum(g_logp[:, None] * (z ** 2 - 1.0), axis=0) - cfg["ent_coef"]) * self.mask
        grads = self.actor.backward(d_mu) + [d_logstd]
        stats = dict(pg_loss=loss, approx_kl=float(np.mean((ratio - 1) - logratio)),
                     clipfrac=float(np.mean(np.abs(ratio - 1) > cfg["clip"])))
        return stats, grads

    def _critic_loss_grads(self, Xc, ret):
        v = self.critic.forward(Xc)[:, 0]
        loss = float(0.5 * np.mean((v - ret) ** 2))
        return loss, self.critic.backward(((v - ret) / len(ret))[:, None])

    def update(self, batch):
        cfg = self.cfg
        Fn = self.norm(batch["F"])
        Xc = np.concatenate([Fn, batch["X"]], axis=1) if self.n_extra else Fn
        N = len(Fn)
        mb = int(min(cfg["minibatch"], N))
        log = dict(pg_loss=[], v_loss=[], approx_kl=[], clipfrac=[], grad_norm=[])
        stopped = None
        for epoch in range(int(cfg["epochs"])):
            perm = self.rng.permutation(N)
            kls = []
            for start in range(0, N - mb + 1, mb):
                idx = perm[start:start + mb]
                adv = batch["adv"][idx]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                st, ga = self._actor_loss_grads(Fn[idx], batch["U"][idx], batch["logp"][idx], adv)
                ga, gn = clip_grads(ga, cfg["max_grad_norm"])
                self.opt_actor.step(ga)
                np.clip(self.log_std, cfg["log_std_min"], cfg["log_std_max"], out=self.log_std)
                vl, gc = self._critic_loss_grads(Xc[idx], batch["ret"][idx])
                gc, _ = clip_grads(gc, cfg["max_grad_norm"])
                self.opt_critic.step(gc)
                for k, v in (("pg_loss", st["pg_loss"]), ("v_loss", vl), ("approx_kl", st["approx_kl"]),
                             ("clipfrac", st["clipfrac"]), ("grad_norm", gn)):
                    log[k].append(v)
                kls.append(st["approx_kl"])
            if cfg["target_kl"] and np.mean(kls) > cfg["target_kl"]:
                stopped = epoch + 1
                break
        self.updates += 1
        v_all = self.critic.forward(Xc)[:, 0]
        explained = 1.0 - np.var(batch["ret"] - v_all) / (np.var(batch["ret"]) + 1e-12)
        out = {k: float(np.mean(v)) if v else float("nan") for k, v in log.items()}
        out.update(epochs_run=stopped or int(cfg["epochs"]), explained_var=float(explained),
                   std=[float(s) for s in np.exp(self.log_std)], n=int(N))
        return out

    # -------------------------------------------------------------- checkpoint
    def state_dict(self):
        d = {}
        for name, net in (("actor", self.actor), ("critic", self.critic)):
            for i, p in enumerate(net.params):
                d[f"{name}.{i}"] = p
        d["log_std"] = self.log_std
        d["rms.mean"], d["rms.var"], d["rms.count"] = self.obs_rms.mean, self.obs_rms.var, np.array(self.obs_rms.count)
        for name, opt in (("opt_actor", self.opt_actor), ("opt_critic", self.opt_critic)):
            for i, (m, v) in enumerate(zip(opt.m, opt.v)):
                d[f"{name}.m{i}"], d[f"{name}.v{i}"] = m, v
            d[f"{name}.t"] = np.array(opt.t)
        d["value_initialised"] = np.array(self.value_initialised)
        d["updates"] = np.array(self.updates)
        return {k: np.array(v, copy=True) for k, v in d.items()}

    def load_state_dict(self, d):
        for name, net in (("actor", self.actor), ("critic", self.critic)):
            for i, p in enumerate(net.params):
                p[...] = d[f"{name}.{i}"]
        self.log_std[...] = d["log_std"]
        self.obs_rms.mean = np.array(d["rms.mean"], dtype=np.float64)
        self.obs_rms.var = np.array(d["rms.var"], dtype=np.float64)
        self.obs_rms.count = float(d["rms.count"])
        for name, opt in (("opt_actor", self.opt_actor), ("opt_critic", self.opt_critic)):
            for i in range(len(opt.m)):
                opt.m[i][...] = d[f"{name}.m{i}"]
                opt.v[i][...] = d[f"{name}.v{i}"]
            opt.t = int(d[f"{name}.t"])
        self.value_initialised = bool(d["value_initialised"])
        self.updates = int(d["updates"])
