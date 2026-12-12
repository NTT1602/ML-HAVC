"""Experiment E: imitation first, then RL -- does RL improve on the controller it learned from?

Same pure-RL setting as rlstudy/pure.py (building_train_1, 97 raw commands held for one hour,
trained on 4 weather strips, evaluated 7 days on atlanta_2). The difference is the start point:

  1. collect   run a teacher controller (default CtrlX) on the training strips; at the start of
               every hour record (observation, the teacher's command vector)
  2. bc        behaviour cloning: fit the actor of an SB3 PPO policy (same 352-64-64-97 network
               as pure PPO) to those pairs by least squares  -> runs/rlstudy/imitate/bc_<teacher>
  3. hold      the teacher itself, but its command is held for the hour like the agent's is
               (the best a perfect clone could do under the hourly interface)
  4. finetune  continue the cloned policy with PPO on the real reward  -> bcppo_<teacher>_s0

Read against: pure PPO from scratch (runs/rlstudy/pure/ppo_s0) and the teacher (pure ladder).

    python -m rlstudy.imitate collect  --teacher ctrlx --days 14 --workers 3
    python -m rlstudy.imitate bc       --teacher ctrlx
    python -m rlstudy.imitate hold     --teacher ctrlx
    python -m rlstudy.imitate finetune --teacher ctrlx --steps 8000 --n-envs 3
    python -m rlstudy.pure eval --run runs/rlstudy/imitate/bc_ctrlx          (and bcppo_ctrlx_s0)
"""
from __future__ import annotations

import argparse
import json
import time
import traceback

import numpy as np

from rlstudy import core
from rlstudy import pure

OUT = core.ROOT / "runs" / "rlstudy" / "imitate"


def _flat(act):
    return np.concatenate([np.asarray(act["continuous_action"], float).reshape(-1),
                           2.0 * np.asarray(act["discrete_action"], float).reshape(-1) - 1.0])


def _teacher_run(task):
    """Teacher controls every 5-minute step. mode 'collect': record hour-start (obs, command);
    mode 'hold': apply the hour-start command for the whole hour (teacher still sees every step)."""
    try:
        core.init_sim()
        from rl.sbenv import ComponentTap
        env, meta, spec, ev = core.make_env(task["sid"], 0)
        policy = ev.initialize_policy(core.base_class(task["teacher"]), meta, spec)
        tap = ComponentTap(env)
        obs, _ = env.reset()
        X, Y = [], []
        held = None
        tot = np.zeros(4)
        n = 0
        t0 = time.time()
        for t in range(int(task["days"] * core.DAY)):
            act = ev.validate_action(ev.get_policy_action(policy, obs), spec)
            if t % core.DECISION_STEPS == 0:
                X.append(np.asarray(obs, float).copy())
                Y.append(_flat(act))
                held = {k: np.array(v, copy=True) for k, v in act.items()}
            obs, r, term, trunc, _ = env.step(held if task["mode"] == "hold" else act)
            c, e, k = tap.read()
            tot += (float(r), c, e, k)
            n += 1
            if term or trunc:
                break
        out = dict(sid=task["sid"], steps=n, reward=tot[0], comfort=tot[1], energy=tot[2], carbon=tot[3],
                   score=-tot[0] / max(n, 1), wall=time.time() - t0)
        if task["mode"] == "collect":
            OUT.mkdir(parents=True, exist_ok=True)
            f = OUT / f"data_{task['teacher']}_{task['sid'].replace('/', '__')}.npz"
            np.savez_compressed(f, X=np.array(X), Y=np.array(Y))
            out["file"] = str(f)
        return out
    except Exception:  # noqa: BLE001
        return dict(sid=task["sid"], error=traceback.format_exc())


def _pool(tasks, workers):
    from multiprocessing import get_context
    res = []
    with get_context("spawn").Pool(min(workers, len(tasks)), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_teacher_run, tasks):
            if "error" in r:
                print(f"[imitate] {r['sid']} FAILED\n{r['error']}", flush=True)
            else:
                print(f"[imitate] {r['sid']:<32} score {r['score']:.5f}  ({r['wall']:.0f}s)", flush=True)
                res.append(r)
    return res


def cmd_collect(a):
    tasks = [dict(sid=s, teacher=a.teacher, days=a.days, mode="collect") for s in pure.TRAIN
             if not (OUT / f"data_{a.teacher}_{s.replace('/', '__')}.npz").exists()]
    if tasks:
        _pool(tasks, a.workers)
    print("[imitate] data ready", flush=True)


def cmd_hold(a):
    f = OUT / f"hold_{a.teacher}_d{pure.DAYS}.json"
    if f.exists():
        print(f"[imitate] {f.name} exists", flush=True)
        return
    r = _pool([dict(sid=pure.EVAL, teacher=a.teacher, days=pure.DAYS, mode="hold")], 1)
    if r:
        f.write_text(json.dumps(r[0]), encoding="utf-8")


def _ppo(env, lr):
    from stable_baselines3 import PPO
    return PPO("MlpPolicy", env, n_steps=64, batch_size=128, n_epochs=10, learning_rate=lr, gamma=0.97,
               gae_lambda=0.95, clip_range=0.2, target_kl=0.03, device="cpu", verbose=0, seed=0,
               policy_kwargs=dict(net_arch=[64, 64], log_std_init=-2.0))


def cmd_bc(a):
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv

    import gymnasium as gym

    torch.manual_seed(0)
    mean, std = pure._norm()
    files = sorted(OUT.glob(f"data_{a.teacher}_*.npz"))
    if len(files) < len(pure.TRAIN):
        raise SystemExit(f"collect first: {len(files)}/{len(pure.TRAIN)} strips")
    X = np.concatenate([np.load(f)["X"] for f in files])
    Y = np.concatenate([np.load(f)["Y"] for f in files]).clip(-1, 1)
    Xn = np.clip((X - mean) / std, -10, 10).astype(np.float32)

    class _Spaces(gym.Env):
        observation_space = gym.spaces.Box(-10.0, 10.0, (Xn.shape[1],), np.float32)
        action_space = gym.spaces.Box(-1.0, 1.0, (Y.shape[1],), np.float32)

        def reset(self, *, seed=None, options=None):
            return np.zeros(Xn.shape[1], np.float32), {}

        def step(self, act):
            return np.zeros(Xn.shape[1], np.float32), 0.0, False, True, {}

    model = _ppo(DummyVecEnv([_Spaces]), 1e-4)
    pol = model.policy
    params = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
    opt = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-5)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(Xn))
    val, tr = idx[: len(idx) // 5], idx[len(idx) // 5:]
    xt, yt = torch.tensor(Xn), torch.tensor(Y, dtype=torch.float32)

    def loss_on(ix):
        lat = pol.mlp_extractor.policy_net(xt[ix])
        return ((pol.action_net(lat) - yt[ix]) ** 2).mean()

    best, best_state, hist = 1e9, None, []
    for ep in range(300):
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 128)):
            opt.zero_grad()
            l = loss_on(b)
            l.backward()
            opt.step()
        with torch.no_grad():
            v = float(loss_on(val))
            t = float(loss_on(tr))
        hist.append((ep, t, v))
        if v < best - 1e-5:
            best = v
            best_state = [p.detach().clone() for p in params]
        elif ep - max(h[0] for h in hist if h[2] <= best + 1e-12) > 30:
            break
    with torch.no_grad():
        for p, s in zip(params, best_state):
            p.copy_(s)
    run = OUT / f"bc_{a.teacher}"
    run.mkdir(parents=True, exist_ok=True)
    model.save(run / "ckpt_000000.zip")
    (run / "config.json").write_text(json.dumps(dict(algo="ppo", base="none", teacher=a.teacher, samples=int(len(Xn)),
                                                     val_mse=best, epochs=len(hist))), encoding="utf-8")
    (run / "checkpoints.json").write_text(json.dumps([dict(path=str((run / "ckpt_000000.zip").relative_to(core.ROOT)),
                                                           steps=0, minutes=0.0)]), encoding="utf-8")
    (run / "bc_history.json").write_text(json.dumps(hist), encoding="utf-8")
    (run / "done.json").write_text("{}", encoding="utf-8")
    base_mse = float(((Y[val] - Y[tr].mean(0)) ** 2).mean())
    print(f"[imitate] BC on {len(Xn)} samples: val MSE {best:.4f} (predict-the-mean {base_mse:.4f}), {len(hist)} epochs -> {run}", flush=True)


def cmd_finetune(a):
    import torch
    from stable_baselines3 import PPO

    from rlstudy.train_sb3 import Logger

    torch.set_num_threads(2)
    src = OUT / f"bc_{a.teacher}" / "ckpt_000000.zip"
    run = OUT / f"bcppo_{a.teacher}_s{a.seed}"
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(dict(vars(a), algo="ppo", base="none", init=str(src))), encoding="utf-8")
    from rlstudy.vecenv import LightSubprocVecEnv
    venv = LightSubprocVecEnv([("pure", dict(seed=a.seed * 1000 + i)) for i in range(a.n_envs)])
    t0 = time.time()
    model = PPO.load(src, env=venv, device="cpu", custom_objects=dict(learning_rate=1e-4))
    cb = Logger(run, a.steps, a.ckpts, a.n_envs)
    try:
        model.learn(total_timesteps=a.steps, callback=cb, reset_num_timesteps=True)
    finally:
        venv.close()
    (run / "done.json").write_text(json.dumps(dict(minutes=(time.time() - t0) / 60, steps=int(model.num_timesteps))), encoding="utf-8")
    print(f"[imitate] fine-tune done in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("collect", "bc", "hold", "finetune"):
        p = sub.add_parser(name)
        p.add_argument("--teacher", default="ctrlx", choices=core.BASES)
        p.add_argument("--workers", type=int, default=3)
        p.add_argument("--days", type=int, default=14)
        p.add_argument("--steps", type=int, default=8000)
        p.add_argument("--n-envs", type=int, default=3)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--ckpts", type=int, default=4)
    a = ap.parse_args()
    {"collect": cmd_collect, "bc": cmd_bc, "hold": cmd_hold, "finetune": cmd_finetune}[a.cmd](a)


if __name__ == "__main__":
    main()
