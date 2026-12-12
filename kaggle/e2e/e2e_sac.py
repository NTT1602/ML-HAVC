"""SAC for the end-to-end submission: PyTorch, same update rule and hyper-parameters as the
stable-baselines3 2.9 SAC of the RL story (rlstudy/train_sb3.py), written out so the Kaggle
image needs only torch.

Same as SB3 SAC (MlpPolicy, net_arch [64, 64], ReLU):
  * actor: MLP -> mu, log_std (clamped to [-20, 2]), tanh-squashed Gaussian,
    log-prob with the 1e-6 tanh correction; deterministic action tanh(mu)
  * twin Q critics MLP(obs + act) -> 1, target critics, Polyak tau 0.005 every gradient step
  * entropy coefficient 'auto': log_alpha starts at 0 (alpha 1), target entropy -dim(A)
  * Adam lr 3e-4 for actor, critics and alpha; batch 256; buffer 100k; gamma 0.97
  * update order per gradient step: alpha, critics, actor, target
  * time-limit truncation is not a terminal: the target always bootstraps from the
    episode's final observation
  * warm-up: uniform random actions for the first `learning_starts` decisions (50 per env)
  * one gradient step per collected decision (SB3: train_freq 1, gradient_steps = n_envs)

Different from SB3, on purpose: collection is asynchronous. Each env worker steps on its own
and the learner handles whichever finishes first, so one slow building (85 zones, or a
scenario load) does not stall the others. Each action comes from the newest actor.

Two options from the story, both off by default (one change per version):
  * comfort_budget > 0: Lagrangian SAC (chapter 3). Reward used for learning is
    r - lambda * c with c = 100 x comfort penalty per step; after every finished day lambda
    += eta * (mean of last 10 days' comfort cost / budget - 1), clipped to [0, lambda_max].
  * prefill > 0: the warm-up plays u = 0 (the base controller) instead of random actions,
    and lasts `prefill` decisions (chapter 4).
"""
from __future__ import annotations

import csv
import json
import math
import multiprocessing as mp
import os
import signal
import sys
import time
import traceback
from collections import deque
from multiprocessing.connection import wait
from pathlib import Path

import numpy as np

import e2e_core as core

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0
REWARD_SCALE = 100.0


# --------------------------------------------------------------------------- env workers
def _worker(remote, parent_remote, cfg):
    """One training building per process (spawn). Never imports torch."""
    parent_remote.close()
    for p in reversed(cfg.get("sys_path", [])):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import importlib

        e2e_sim = importlib.import_module(cfg.get("env_module") or "e2e_sim")  # tests swap in a toy module
        e2e_sim.setup(cfg["mount"], cfg.get("fast", False))
        env = e2e_sim.TrainEnv(cfg["mount"], cfg["seed"], cfg["tmp_dir"], cfg["resample_days"],
                               scenarios=cfg.get("scenarios"))
        sim_file = getattr(sys.modules.get("smart_buildings"), "__file__", None)
        remote.send(("ready", {"patched": list(e2e_sim._STATE.get("patched", ())), "n_scenarios": len(env.configs),
                               "sim_file": sim_file}))
    except Exception:
        remote.send(("fatal", traceback.format_exc()))
        return
    while True:
        try:
            cmd, data = remote.recv()
        except (EOFError, OSError):
            return
        if cmd == "close":
            remote.close()
            return
        try:
            if cmd == "reset":
                remote.send(("obs", env.reset()))
            elif cmd == "step":
                obs, r, trunc, info = env.step(data)
                final = None
                if trunc:
                    final = obs
                    obs = env.reset()
                info["loads"], info["load_s"] = env.loads, env.load_s
                remote.send(("step", (obs, r, trunc, info, final)))
        except (EOFError, OSError, BrokenPipeError):
            return
        except Exception:
            # a broken window: drop it, report, carry on with a fresh one
            msg = traceback.format_exc(limit=3)
            env.b = None
            try:
                remote.send(("broken", (env.reset(), msg)))
            except Exception:
                try:
                    remote.send(("fatal", msg + "\n" + traceback.format_exc(limit=3)))
                except Exception:
                    pass
                return


class Workers:
    def __init__(self, n, cfg_for):
        ctx = mp.get_context("spawn")
        self.remotes, self.procs = [], []
        for i in range(n):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, parent, cfg_for(i)), daemon=True)
            p.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(p)
        self.index = {id(r): i for i, r in enumerate(self.remotes)}

    def close(self, timeout=60.0):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        end = time.time() + timeout
        for p in self.procs:
            p.join(max(0.1, end - time.time()))
            if p.is_alive():
                p.terminate()


# --------------------------------------------------------------------------- SAC
def _torch():
    import torch

    torch.set_num_threads(1)
    return torch


def _mlp(nn, n_in, hidden, n_out=None):
    layers, last = [], n_in
    for h in hidden:
        layers += [nn.Linear(last, h), nn.ReLU()]
        last = h
    if n_out is not None:
        layers.append(nn.Linear(last, n_out))
    return nn.Sequential(*layers)


class SAC:
    def __init__(self, n_obs=core.N_FEAT, n_act=core.N_ACT, seed=0, hidden=(64, 64), lr=3e-4, gamma=0.97,
                 tau=0.005, batch=256, buffer=100_000):
        torch = self.torch = _torch()
        nn = torch.nn
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_obs, self.n_act = n_obs, n_act
        self.gamma, self.tau, self.batch = gamma, tau, batch
        self.latent = _mlp(nn, n_obs, hidden)
        self.mu = nn.Linear(hidden[-1], n_act)
        self.log_std = nn.Linear(hidden[-1], n_act)
        self.q = nn.ModuleList([_mlp(nn, n_obs + n_act, hidden, 1) for _ in range(2)])
        self.q_target = nn.ModuleList([_mlp(nn, n_obs + n_act, hidden, 1) for _ in range(2)])
        self.q_target.load_state_dict(self.q.state_dict())
        for p in self.q_target.parameters():
            p.requires_grad_(False)
        self.log_alpha = torch.zeros(1, requires_grad=True)
        self.target_entropy = -float(n_act)
        actor_params = list(self.latent.parameters()) + list(self.mu.parameters()) + list(self.log_std.parameters())
        self.opt_actor = torch.optim.Adam(actor_params, lr=lr)
        self.opt_q = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr)
        # replay buffer (numpy); rewards are kept raw, costs separately (Lagrangian option)
        self.cap = int(buffer)
        self.o = np.zeros((self.cap, n_obs), np.float32)
        self.o2 = np.zeros((self.cap, n_obs), np.float32)
        self.a = np.zeros((self.cap, n_act), np.float32)
        self.r = np.zeros(self.cap, np.float32)
        self.c = np.zeros(self.cap, np.float32)
        self.d = np.zeros(self.cap, np.float32)
        self.n = self.pos = 0
        self.lam = 0.0
        self.updates = 0
        self.last = {}

    # ---- acting
    def _dist(self, obs):
        h = self.latent(obs)
        mean = self.mu(h)
        log_std = self.log_std(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def _sample(self, obs):
        torch = self.torch
        mean, log_std = self._dist(obs)
        std = log_std.exp()
        g = mean + std * torch.randn_like(mean)
        act = torch.tanh(g)
        logp = torch.distributions.Normal(mean, std).log_prob(g).sum(-1)
        logp = logp - torch.log(1.0 - act.pow(2) + 1e-6).sum(-1)
        return act, logp

    def act(self, obs, deterministic=False):
        torch = self.torch
        with torch.no_grad():
            o = torch.as_tensor(np.asarray(obs, np.float32).reshape(1, -1))
            if deterministic:
                return torch.tanh(self._dist(o)[0]).numpy()[0]
            return self._sample(o)[0].numpy()[0]

    # ---- data
    def add(self, o, a, r, o2, done, cost=0.0):
        i = self.pos
        self.o[i], self.a[i], self.r[i], self.o2[i], self.d[i], self.c[i] = o, a, r, o2, done, cost
        self.pos = (self.pos + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    # ---- learning
    def _q(self, nets, o, a):
        x = self.torch.cat([o, a], dim=1)
        return [net(x) for net in nets]

    def update(self):
        torch = self.torch
        F = torch.nn.functional
        idx = self.rng.integers(0, self.n, size=self.batch)
        o = torch.as_tensor(self.o[idx])
        a = torch.as_tensor(self.a[idx])
        r = torch.as_tensor(self.r[idx] - self.lam * self.c[idx]).reshape(-1, 1)
        o2 = torch.as_tensor(self.o2[idx])
        d = torch.as_tensor(self.d[idx]).reshape(-1, 1)

        a_pi, logp = self._sample(o)
        logp = logp.reshape(-1, 1)
        alpha = torch.exp(self.log_alpha.detach())
        alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
        self.opt_alpha.zero_grad()
        alpha_loss.backward()
        self.opt_alpha.step()

        with torch.no_grad():
            a2, logp2 = self._sample(o2)
            q2 = torch.min(torch.cat(self._q(self.q_target, o2, a2), dim=1), dim=1, keepdim=True)[0]
            q2 = q2 - alpha * logp2.reshape(-1, 1)
            target = r + (1.0 - d) * self.gamma * q2
        qs = self._q(self.q, o, a)
        q_loss = 0.5 * sum(F.mse_loss(q, target) for q in qs)
        self.opt_q.zero_grad()
        q_loss.backward()
        self.opt_q.step()

        q_pi = torch.min(torch.cat(self._q(self.q, o, a_pi), dim=1), dim=1, keepdim=True)[0]
        actor_loss = (alpha * logp - q_pi).mean()
        self.opt_actor.zero_grad()
        actor_loss.backward()
        self.opt_actor.step()

        with torch.no_grad():
            for p, pt in zip(self.q.parameters(), self.q_target.parameters()):
                pt.mul_(1.0 - self.tau).add_(p, alpha=self.tau)
        self.updates += 1
        self.last = {"alpha": float(alpha), "q_loss": float(q_loss), "actor_loss": float(actor_loss)}

    # ---- export
    def actor_arrays(self):
        sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in self.latent.state_dict().items()}
        return {"w0": sd["0.weight"], "b0": sd["0.bias"], "w1": sd["2.weight"], "b1": sd["2.bias"],
                "w_mu": self.mu.weight.detach().numpy().astype(np.float32),
                "b_mu": self.mu.bias.detach().numpy().astype(np.float32)}


def export_actor(sac, path: Path, **meta):
    """Atomic npz write (the scoring process may be reading the previous one)."""
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    arrays = sac.actor_arrays()
    meta_json = json.dumps(meta)
    np.savez(tmp, meta=np.array(meta_json), **arrays)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- training loop
class Status:
    """status.json heartbeat the scoring policy reads (atomic writes)."""

    def __init__(self, out: Path, **fields):
        self.path = out / "status.json"
        self.fields = dict(fields)
        self.write()

    def write(self, **fields):
        self.fields.update(fields, heartbeat_unix=time.time())
        tmp = self.path.with_name("status.tmp.json")
        tmp.write_text(json.dumps(self.fields, indent=1))
        os.replace(tmp, self.path)


def train(cfg: dict) -> dict:
    """Run SAC until cfg['minutes'] of wall clock or cfg['max_decisions'] decisions.

    Writes into cfg['out']: status.json (heartbeat), actor_latest.npz (every export_every s),
    actor_final.npz, curve.csv (one row per finished training day), lagrange.csv (option),
    train_log.txt via stdout."""
    t0 = time.time()
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    minutes = float(cfg["minutes"])
    deadline = t0 + 60.0 * minutes
    n_envs = int(cfg["n_envs"])
    max_dec = int(cfg.get("max_decisions") or 0)
    prefill = int(cfg.get("prefill") or 0)
    learning_starts = prefill if prefill > 0 else 50 * n_envs
    budget = float(cfg.get("comfort_budget") or 0.0)
    status = Status(out, phase="starting", pid=os.getpid(), start_unix=t0, deadline_unix=deadline,
                    config={k: v for k, v in cfg.items() if k != "sys_path"}, decisions=0)
    stop = {"flag": False}

    def _sigterm(_signum, _frame):
        stop["flag"] = True

    try:
        signal.signal(signal.SIGTERM, _sigterm)
    except Exception:
        pass

    def log(msg):
        print(f"[e2e_train {time.time() - t0:7.0f}s] {msg}", flush=True)

    sac = SAC(seed=int(cfg["seed"]))
    log(f"SAC ready (torch {sac.torch.__version__}); {n_envs} env workers, budget {minutes:g} min"
        + (f" / {max_dec} decisions" if max_dec else "")
        + (f"; Lagrangian comfort budget {budget:g}" if budget > 0 else "")
        + (f"; first {prefill} decisions play u=0" if prefill > 0 else f"; {learning_starts} random warm-up decisions"))

    def cfg_for(i):
        return dict(mount=cfg["mount"], seed=int(cfg["seed"]) * 1000 + i, tmp_dir=str(out / "gin"),
                    resample_days=int(cfg["resample_days"]), fast=bool(cfg.get("fast")),
                    scenarios=cfg.get("scenarios"), sys_path=cfg.get("sys_path", []),
                    env_module=cfg.get("env_module"))

    workers = Workers(n_envs, cfg_for)
    alive = set()
    for r in workers.remotes:
        try:
            kind, payload = r.recv()
        except EOFError:
            kind, payload = "fatal", "worker died during start-up"
        if kind == "ready":
            alive.add(id(r))
            info = payload
        else:
            log(f"worker {workers.index[id(r)]} failed to start:\n{payload}")
    if not alive:
        status.write(phase="failed", error="no env worker started")
        workers.close(5)
        raise RuntimeError("no env worker started")
    log(f"{len(alive)} workers up in {time.time() - t0:.0f}s; {info['n_scenarios']} training scenarios; "
        f"fast patch: {', '.join(info['patched']) or 'off'}; simulator {info.get('sim_file')}")

    last_obs, last_act = {}, {}
    ep_ret, ep_cost = {}, {}
    days = deque(maxlen=32)
    lam_days = deque(maxlen=int(cfg.get("lambda_window", 10)))
    eta, lam_max = float(cfg.get("lambda_eta", 0.1)), float(cfg.get("lambda_max", 20.0))
    decisions = broken = 0
    loads = {}
    curve_f = open(out / "curve.csv", "w", newline="", encoding="utf-8")
    curve = csv.writer(curve_f)
    curve.writerow(["decisions", "minutes", "day_return", "mean_last32", "alpha", "q_loss", "actor_loss", "lambda",
                    "updates", "scenario"])
    lag_f = None
    if budget > 0:
        lag_f = open(out / "lagrange.csv", "w", newline="", encoding="utf-8")
        lag = csv.writer(lag_f)
        lag.writerow(["decisions", "lambda", "c_day", "c_bar", "budget"])

    def choose(i, obs):
        if decisions < learning_starts:
            if prefill > 0:
                return np.zeros(core.N_ACT, np.float32)
            return sac.rng.uniform(-1.0, 1.0, core.N_ACT).astype(np.float32)
        return sac.act(obs).astype(np.float32)

    for r in workers.remotes:
        if id(r) in alive:
            r.send(("reset", None))
    pending = set()
    for r in workers.remotes:
        if id(r) not in alive:
            continue
        kind, obs = r.recv()
        i = workers.index[id(r)]
        last_obs[i], ep_ret[i], ep_cost[i] = obs, 0.0, [0.0, 0.0]
        last_act[i] = choose(i, obs)
        r.send(("step", last_act[i]))
        pending.add(id(r))

    status.write(phase="training")
    next_export = time.time() + float(cfg.get("export_every", 120))
    next_beat = time.time() + 20.0
    next_log = time.time() + 120.0
    remote_of = {id(r): r for r in workers.remotes}
    done_reason = "time"
    while pending:
        now = time.time()
        stopping = stop["flag"] or now >= deadline or (max_dec and decisions >= max_dec)
        ready = wait([remote_of[k] for k in pending], timeout=5.0)
        for r in ready:
            i = workers.index[id(r)]
            try:
                kind, payload = r.recv()
            except (EOFError, OSError):
                kind, payload = "fatal", "worker pipe closed"
            if kind == "fatal":
                log(f"worker {i} died:\n{payload}")
                pending.discard(id(r))
                alive.discard(id(r))
                continue
            if kind == "broken":
                obs, msg = payload
                broken += 1
                log(f"worker {i}: window dropped after an error ({broken} so far): {msg.strip().splitlines()[-1]}")
                last_obs[i], ep_ret[i], ep_cost[i] = obs, 0.0, [0.0, 0.0]
            else:
                obs, rew, trunc, info, final = payload
                n = max(int(info.get("steps", 0)), 1)
                comfort_pen = max(0.0, -float(info.get("comfort", 0.0)))
                cost = REWARD_SCALE * comfort_pen / n
                sac.add(last_obs[i], last_act[i], rew, final if trunc else obs, 0.0, cost)
                decisions += 1
                ep_ret[i] += rew
                ep_cost[i][0] += comfort_pen
                ep_cost[i][1] += n
                loads[i] = (info.get("loads", 0), info.get("load_s", 0.0))
                if decisions > learning_starts:  # as SB3: batches sample with replacement from the start
                    sac.update()
                if trunc:
                    days.append(ep_ret[i])
                    if budget > 0:
                        c_day = ep_cost[i][0] / max(ep_cost[i][1], 1.0)
                        lam_days.append(c_day)
                        c_bar = float(np.mean(lam_days))
                        sac.lam = float(np.clip(sac.lam + eta * (c_bar / budget - 1.0), 0.0, lam_max))
                        lag.writerow([decisions, f"{sac.lam:.5f}", f"{c_day:.6f}", f"{c_bar:.6f}", f"{budget:.6f}"])
                        lag_f.flush()
                    L = sac.last
                    curve.writerow([decisions, f"{(time.time() - t0) / 60:.2f}", f"{ep_ret[i]:.4f}",
                                    f"{np.mean(days):.4f}", f"{L.get('alpha', 1.0):.5f}", f"{L.get('q_loss', 0):.5f}",
                                    f"{L.get('actor_loss', 0):.5f}", f"{sac.lam:.5f}", sac.updates, info.get("sid", "")])
                    curve_f.flush()
                    ep_ret[i], ep_cost[i] = 0.0, [0.0, 0.0]
                last_obs[i] = obs
            if stopping:
                pending.discard(id(r))
                continue
            last_act[i] = choose(i, last_obs[i])
            r.send(("step", last_act[i]))
        now = time.time()
        if stop["flag"]:
            done_reason = "sigterm"
        elif max_dec and decisions >= max_dec:
            done_reason = "decisions"
        if not alive:
            done_reason = "workers died"
            break
        if now >= next_beat:
            status.write(decisions=decisions, updates=sac.updates, broken=broken, alive=len(alive),
                         mean_last32=float(np.mean(days)) if days else None)
            next_beat = now + 20.0
        if now >= next_export and decisions > learning_starts:
            export_actor(sac, out / "actor_latest.npz", decisions=decisions, minutes=(now - t0) / 60)
            next_export = now + float(cfg.get("export_every", 120))
        if now >= next_log:
            nl = sum(v[0] for v in loads.values())
            ls = sum(v[1] for v in loads.values())
            log(f"{decisions} decisions ({decisions / max(now - t0, 1) * 60:.0f}/min), {sac.updates} updates, "
                f"day return (last 32) {np.mean(days) if days else float('nan'):.3f}, "
                f"alpha {sac.last.get('alpha', 1.0):.3f}" + (f", lambda {sac.lam:.3f}" if budget > 0 else "")
                + f"; {nl} windows loaded ({ls / max(nl, 1):.0f}s each)")
            next_log = now + 120.0

    elapsed = time.time() - t0
    result = dict(decisions=decisions, updates=sac.updates, minutes=elapsed / 60, broken=broken,
                  reason=done_reason, days=len(days), mean_last32=float(np.mean(days)) if days else None,
                  lam=sac.lam, workers_alive=len(alive))
    curve_f.close()
    if lag_f:
        lag_f.close()
    if decisions > learning_starts:
        export_actor(sac, out / "actor_final.npz", **result)
        log(f"done ({done_reason}): {decisions} decisions, {sac.updates} updates in {elapsed / 60:.1f} min -> actor_final.npz")
        status.write(phase="done", **result)
    else:
        log(f"stopped before learning started ({decisions} decisions <= warm-up {learning_starts})")
        status.write(phase="failed", error="too few decisions to learn", **result)
    workers.close(30)
    return result
