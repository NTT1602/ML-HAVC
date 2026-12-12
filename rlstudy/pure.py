"""Experiment D: pure RL -- no base controller at all. The agent writes every actuator command.

One building (building_train_1: 4 AHUs, 39 zones -> 92 continuous + 5 on/off commands; the
command count differs between buildings, so a raw-action policy cannot move between them).
Train on four of its weather strips, evaluate on the fifth (atlanta_2, a mild climate,
interpolation rather than extrapolation), 7 days from day 0 like the other benches.

    obs     the 352-field observation, standardised with fixed statistics measured once on a
            pid_water rollout (runs/rlstudy/pure/obs_norm.npz), clipped to +-10
    action  Box(-1, 1, (97,)): 92 normalised setpoints/commands + 5 on/off (> 0 = on),
            held for one hour like every other experiment
    reward  as rlstudy.env (100 x mean competition reward per step)

    python -m rlstudy.pure norm                     # observation statistics (once)
    python -m rlstudy.pure train --algo sac --steps 8000 --n-envs 3
    python -m rlstudy.pure eval  --run runs/rlstudy/pure/sac_s0
    python -m rlstudy.pure ladder                   # u=0 bases + "all mid-range" on the eval strip
"""
from __future__ import annotations

import argparse
import json
import time
import traceback

import gymnasium as gym
import numpy as np

from rlstudy import core

BUILDING = "building_train_1"
TRAIN = [f"{BUILDING}/{w}" for w in ("fairbanks_1", "denver_7", "phoenix_5", "singapore_8")]
EVAL = f"{BUILDING}/atlanta_2"
OUT = core.ROOT / "runs" / "rlstudy" / "pure"
NORM = OUT / "obs_norm.npz"
DAYS = 7


def _norm():
    z = np.load(NORM)
    return z["mean"], z["std"]


class RawBuilding:
    def __init__(self, sid):
        from rl.sbenv import ComponentTap
        self.sid = sid
        self.env, self.meta, self.spec, self.ev = core.make_env(sid, 0)
        self.nc = int(self.meta["n_continuous_action"])
        self.nd = int(self.meta["n_discrete_action"])
        self.tap = ComponentTap(self.env)
        self.obs, _ = self.env.reset()
        self.t, self.done = 0, False

    def hour(self, a, max_steps=None):
        a = np.clip(np.nan_to_num(np.asarray(a, dtype=np.float32).reshape(-1)), -1.0, 1.0)
        act = {"continuous_action": a[: self.nc].astype(np.float32),
               "discrete_action": (a[self.nc: self.nc + self.nd] > 0.0).astype(np.int32)}
        act = self.ev.validate_action(act, self.spec)
        R = C = E = K = 0.0
        n = 0
        for _ in range(core.DECISION_STEPS if max_steps is None else min(core.DECISION_STEPS, max_steps)):
            self.obs, r, term, trunc, _ = self.env.step(act)
            c, e, k = self.tap.read()
            R += float(r); C += c; E += e; K += k
            n += 1
            self.t += 1
            if term or trunc or self.t >= core.EPISODE_STEPS:
                self.done = True
                break
        return R, C, E, K, n


class PureEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, seed=0, ep_hours=24):
        super().__init__()
        self.rng = np.random.default_rng(seed)
        self.mean, self.std = _norm()
        self.ep_hours = ep_hours
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (len(self.mean),), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (92 + 5,), np.float32)
        self.b, self.k = None, 0

    def _o(self):
        return np.clip((np.asarray(self.b.obs, float) - self.mean) / self.std, -10, 10).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        if self.b is None or self.b.done or self.b.t > core.EPISODE_STEPS - core.DECISION_STEPS:
            core.init_sim()
            self.b = RawBuilding(TRAIN[int(self.rng.integers(len(TRAIN)))])
            assert self.b.nc + self.b.nd == self.action_space.shape[0]
        self.k = 0
        return self._o(), {}

    def step(self, action):
        R, C, E, K, n = self.b.hour(action)
        self.k += 1
        trunc = self.k >= self.ep_hours or self.b.done or self.b.t > core.EPISODE_STEPS - core.DECISION_STEPS
        info = {"raw_reward": R, "comfort": C, "energy": E, "carbon": K, "steps": n, "sid": self.b.sid}
        return self._o(), float(100.0 * R / max(n, 1)), False, bool(trunc), info


def make_pure_fn(seed):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        return Monitor(PureEnv(seed=seed))
    return _init


# --------------------------------------------------------------------------- commands
def cmd_norm(a):
    """Observation mean/std from 1 day of pid_water on each training strip (4 climates)."""
    OUT.mkdir(parents=True, exist_ok=True)
    xs = []
    for sid in TRAIN:
        b = core.Building("pid", sid, 0)
        xs.append(np.asarray(b.obs, float))
        for _ in range(24):
            b.hour(np.zeros(3))
            xs.append(np.asarray(b.obs, float))
    X = np.array(xs)
    np.savez(NORM, mean=X.mean(0), std=np.maximum(X.std(0), 1e-3 + 0.05 * np.abs(X.mean(0))))
    print(f"[pure] obs stats from {len(X)} hourly samples -> {NORM}", flush=True)


def _rollout(task):
    try:
        core.init_sim()
        if task["kind"] == "base":
            r = core.run_episode(task["base"], EVAL, DAYS, None, 0)
            r["key"] = task["key"]
            return r
        b = RawBuilding(EVAL)
        mean, std = _norm()
        if task["kind"] == "sb3":
            import torch
            torch.set_num_threads(1)
            from rlstudy.agents import load_sb3
            model = load_sb3(task["algo"], task["path"])
            pol = lambda o: model.predict(np.clip((np.asarray(o, float) - mean) / std, -10, 10).astype(np.float32), deterministic=True)[0]
        else:  # "midrange": every normalised command 0, everything on (the notebook shell's fallback)
            pol = lambda o: np.concatenate([np.zeros(b.nc), np.ones(b.nd)])
        left, tot, n = DAYS * core.DAY, np.zeros(4), 0
        t0 = time.time()
        while left > 0 and not b.done:
            R, C, E, K, m = b.hour(pol(b.obs), max_steps=left)
            tot += (R, C, E, K); n += m; left -= m
        return dict(key=task["key"], sid=EVAL, steps=n, reward=tot[0], comfort=tot[1], energy=tot[2], carbon=tot[3],
                    score=-tot[0] / max(n, 1), wall=time.time() - t0)
    except Exception:  # noqa: BLE001
        return dict(key=task["key"], error=traceback.format_exc())


def _pool_run(tasks, workers):
    from multiprocessing import get_context
    out = {}
    with get_context("spawn").Pool(min(workers, len(tasks)), maxtasksperchild=2) as pool:
        for r in pool.imap_unordered(_rollout, tasks):
            if "error" in r:
                print(f"[pure] {r['key']} FAILED\n{r['error']}", flush=True)
            else:
                out[r["key"]] = r
                print(f"[pure] {r['key']:<22} score {r['score']:.5f}", flush=True)
    return out


def cmd_ladder(a):
    f = OUT / f"ladder_d{DAYS}.json"
    have = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    tasks = [dict(key=f"base_{b}", kind="base", base=b) for b in core.BASES if f"base_{b}" not in have]
    if "midrange" not in have:
        tasks.append(dict(key="midrange", kind="midrange"))
    if tasks:
        have.update(_pool_run(tasks, a.workers))
        OUT.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(have, indent=1), encoding="utf-8")
    for k, r in sorted(have.items(), key=lambda kv: kv[1]["score"]):
        print(f"[pure] ladder {k:<14} {r['score']:.5f}", flush=True)


def cmd_train(a):
    import torch
    from rlstudy.train_sb3 import Logger, build_model

    if not NORM.exists():
        cmd_norm(a)
    torch.set_num_threads(2)
    out = OUT / f"{a.algo}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(vars(a), base="none", building=BUILDING, train=TRAIN, eval=EVAL), indent=1), encoding="utf-8")
    from rlstudy.vecenv import LightSubprocVecEnv
    venv = LightSubprocVecEnv([("pure", dict(seed=a.seed * 1000 + i)) for i in range(a.n_envs)])
    t0 = time.time()
    model = build_model(a.algo, venv, a.seed, a.n_envs, a.steps)
    cb = Logger(out, a.steps, a.ckpts, a.n_envs)
    try:
        model.learn(total_timesteps=a.steps, callback=cb)
    finally:
        venv.close()
    (out / "done.json").write_text(json.dumps(dict(minutes=(time.time() - t0) / 60, steps=int(model.num_timesteps))), encoding="utf-8")
    print(f"[pure] {a.algo} done in {(time.time() - t0) / 60:.1f} min", flush=True)


def cmd_eval(a):
    run = core.ROOT / a.run
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    ckpts = json.loads((run / "checkpoints.json").read_text(encoding="utf-8"))
    ev = run / f"evals_d{DAYS}.jsonl"
    done = {json.loads(l)["steps"] for l in ev.read_text(encoding="utf-8").splitlines() if l.strip()} if ev.exists() else set()
    tasks = [dict(key=f"s{c['steps']}", kind="sb3", algo=cfg["algo"], path=str(core.ROOT / c["path"]), steps=c["steps"])
             for c in ckpts if c["steps"] not in done]
    res = _pool_run(tasks, a.workers) if tasks else {}
    ladder = json.loads((OUT / f"ladder_d{DAYS}.json").read_text(encoding="utf-8")) if (OUT / f"ladder_d{DAYS}.json").exists() else {}
    ref = ladder.get("base_pid", {}).get("score")
    with open(ev, "a", encoding="utf-8") as f:
        for t in tasks:
            r = res.get(t["key"])
            if r:
                pct = (ref - r["score"]) / ref * 100 if ref else None
                f.write(json.dumps(dict(steps=t["steps"], score=r["score"], comfort=r["comfort"] / r["steps"],
                                        energy=r["energy"] / r["steps"], carbon=r["carbon"] / r["steps"],
                                        pct_vs_pid=pct)) + "\n")
                print(f"[pure] {run.name} @ {t['steps']}: score {r['score']:.5f}" + (f" ({pct:+.1f}% vs pid_water)" if ref else ""), flush=True)
    if any(t["steps"] == max(c["steps"] for c in ckpts) and t["key"] in res for t in tasks):
        (run / f"eval_done_d{DAYS}.json").write_text("{}", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("norm")
    p = sub.add_parser("ladder")
    p.add_argument("--workers", type=int, default=3)
    p = sub.add_parser("train")
    p.add_argument("--algo", default="sac")
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--n-envs", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpts", type=int, default=4)
    p = sub.add_parser("eval")
    p.add_argument("--run", required=True)
    p.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    {"norm": cmd_norm, "ladder": cmd_ladder, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
