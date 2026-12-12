"""Self-tests for the residual-PPO code. No simulator needed; ~1-3 minutes.

    python -m rl.test_rppo            (from the workspace root)

1. CtrlXResidual with no controller / a zero controller reproduces CtrlX action for action.
2. A non-zero residual changes the actions, is decided once an hour, and shifts the band.
3. Trained weights round-trip into the policy's numpy controller.
4. PPO gradients match finite differences.
5. PPO learns a contextual bandit (u* depends on the features).
6. The whole trainer (spawned workers, eval, checkpoint, resume, export) runs on the toy building.
7. Paired reward (E2), action mask (E3) and rl.diagnose run on the toy building.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from policies import ctrl_x_rppo as R  # noqa: E402
from policies.ctrl_x import CtrlX  # noqa: E402
from rl import ppo as P  # noqa: E402
from rl.toybuilding import ToyBuilding, make_meta  # noqa: E402


def rollout(policy, steps, meta, seed=0):
    env = ToyBuilding(meta, seed=seed)
    obs, _ = env.reset()
    acts = []
    for _ in range(steps):
        a = policy.get_action(obs)
        acts.append(np.concatenate([a["continuous_action"], np.asarray(a["discrete_action"], float)]))
        obs, *_ = env.step(a)
    return np.array(acts)


def test_zero_residual_is_ctrlx():
    meta = make_meta()
    base = rollout(CtrlX(meta, None), 3 * 288, meta)
    res = R.CtrlXResidual(meta, None)
    res.controller = None
    assert np.array_equal(base, rollout(res, 3 * 288, meta)), "controller=None must be CtrlX"
    res = R.CtrlXResidual(meta, None)
    res.controller = lambda f: np.zeros(3)
    assert np.array_equal(base, rollout(res, 3 * 288, meta)), "u=0 must be CtrlX"
    print("1. zero residual == CtrlX, 864 steps: OK")


def test_residual_active():
    meta = make_meta()
    base = rollout(CtrlX(meta, None), 2 * 288, meta)
    res = R.CtrlXResidual(meta, None)
    calls = []

    def ctrl(f):
        assert f.shape == (R.N_FEATURES,) and np.all(np.isfinite(f))
        calls.append(f.copy())
        return np.array([0.8, -0.5, 1.7])

    res.controller = ctrl
    acts = rollout(res, 2 * 288, meta)
    assert len(calls) == 2 * 288 // 12
    assert np.allclose(res._delta, [0.8, -0.5, 8.0])
    assert np.allclose(calls[1][-3:], [0.8, -0.5, 1.0])
    assert not np.array_equal(acts, base)
    env = ToyBuilding(meta)
    obs, _ = env.reset()
    t = res._zone_temperatures(obs)
    res._delta = np.zeros(3)
    lo0, hi0, _ = res._band(obs, t)
    res._delta = np.array([0.7, -3.0, 0.0])
    lo1, hi1, _ = res._band(obs, t)
    assert np.allclose(lo1 - lo0, 0.7) and np.all(hi1 >= lo1 + res.MIN_BAND_GAP_K - 1e-9)
    print("2. residual active, hourly decisions, band shift: OK")


def test_weights_roundtrip():
    agent = P.ResidualPPO(R.N_FEATURES, R.N_ACTIONS, 1, seed=3)
    agent.actor.W[-1][:] = np.random.default_rng(0).normal(size=agent.actor.W[-1].shape) * 0.1
    agent.obs_rms.update(np.random.default_rng(1).normal(size=(50, R.N_FEATURES)))
    from rl.train_rppo import export_weights, to_jsonable

    tmp = Path(tempfile.mkdtemp())
    export_weights(to_jsonable(agent.actor_weights()), tmp / "w.py", "test")
    ns = {}
    exec((tmp / "w.py").read_text(), ns)
    f = R.actor_from_weights(ns["WEIGHTS"])
    x = np.random.default_rng(2).normal(size=(5, R.N_FEATURES))
    assert np.allclose(np.array([f(r) for r in x]), agent.mean_action(x), atol=1e-6)
    print("3. exported weights == learner's actor: OK")


def test_gradients():
    rng = np.random.default_rng(0)
    agent = P.ResidualPPO(6, 2, 1, seed=1, hidden=8, clip=10.0)  # wide clip: smooth loss for the check
    for W in agent.actor.W:
        W[:] = rng.normal(size=W.shape) * 0.5
    F, U = rng.normal(size=(16, 6)), rng.normal(size=(16, 2))
    old = rng.normal(size=16) - 3
    adv = rng.normal(size=16)
    Fn = agent.norm(F)
    _, g = agent._actor_loss_grads(Fn, U, old, adv)
    params = agent.actor.params + [agent.log_std]
    for pi in (0, 2, 3, 5, 6):
        p = params[pi]
        j = tuple(rng.integers(s) for s in p.shape)
        e = 1e-6
        p[j] += e
        lp = agent._actor_loss_grads(Fn, U, old, adv)[0]["pg_loss"]
        p[j] -= 2 * e
        lm = agent._actor_loss_grads(Fn, U, old, adv)[0]["pg_loss"]
        p[j] += e
        num = (lp - lm) / (2 * e)
        assert abs(num - g[pi][j]) < 1e-5 * max(1.0, abs(num)), (pi, num, g[pi][j])
    X = np.concatenate([Fn, rng.normal(size=(16, 1))], axis=1)
    ret = rng.normal(size=16)
    _, gc = agent._critic_loss_grads(X, ret)
    p = agent.critic.W[0]
    p[1, 2] += 1e-6
    lp = agent._critic_loss_grads(X, ret)[0]
    p[1, 2] -= 2e-6
    lm = agent._critic_loss_grads(X, ret)[0]
    p[1, 2] += 1e-6
    assert abs((lp - lm) / 2e-6 - gc[0][1, 2]) < 1e-6
    print("4. PPO gradients match finite differences: OK")


def test_bandit():
    """One-step episodes: reward = -|u - u*(f)|^2 with u*(f) = 0.6 tanh(f0), -0.4, 0.5 f2 clipped."""
    rng = np.random.default_rng(0)
    agent = P.ResidualPPO(R.N_FEATURES, R.N_ACTIONS, 1, seed=0, gamma=0.0, lam=0.0, reward_scale=1.0)

    def target(F):
        return np.stack([0.6 * np.tanh(F[:, 0]), np.full(len(F), -0.4), np.clip(0.5 * F[:, 2], -1, 1)], axis=1)

    def run(n, deterministic=False):
        F = rng.normal(size=(n, R.N_FEATURES))
        mu = agent.mean_action(F)
        U = mu if deterministic else mu + np.exp(agent.log_std) * rng.normal(size=mu.shape)
        r = -np.sum((np.clip(U, -1, 1) - target(F)) ** 2, axis=1)
        return F, U, r

    F, U, r0 = run(2000, True)
    for _ in range(60):
        F, U, r = run(512)
        trajs = [dict(feats=F[i:i + 1], us=U[i:i + 1], rewards=r[i:i + 1], boot_feats=F[i], extra=[0.0])
                 for i in range(len(F))]
        if agent.updates == 0:
            agent.obs_rms.update(F)
        agent.update(agent.build_batch(trajs))
        agent.obs_rms.update(F)
    _, _, r1 = run(2000, True)
    print(f"5. bandit: mean reward of the mean action {r0.mean():.3f} -> {r1.mean():.3f}", end="")
    assert r1.mean() > 0.5 * r0.mean(), "PPO did not learn the bandit"
    print(": OK")


def test_action_mask():
    """E3: masked dimensions are never learned (u = 0 there), unmasked ones are."""
    rng = np.random.default_rng(1)
    agent = P.ResidualPPO(R.N_FEATURES, R.N_ACTIONS, 1, seed=0, gamma=0.0, lam=0.0, reward_scale=1.0,
                          action_mask=[0, 0, 1])
    std0 = agent.log_std.copy()
    for _ in range(15):
        F = rng.normal(size=(256, R.N_FEATURES))
        mu = agent.mean_action(F)
        U = (mu + np.exp(agent.log_std) * rng.normal(size=mu.shape)) * agent.mask
        r = -np.sum((U - np.array([0.5, 0.5, 0.5])) ** 2, axis=1)
        trajs = [dict(feats=F[i:i + 1], us=U[i:i + 1], rewards=r[i:i + 1], boot_feats=F[i], extra=[0.0])
                 for i in range(len(F))]
        agent.update(agent.build_batch(trajs))
    mu = agent.mean_action(rng.normal(size=(100, R.N_FEATURES)))
    assert np.all(mu[:, :2] == 0.0) and np.allclose(agent.log_std[:2], std0[:2]), "masked dims moved"
    assert mu[:, 2].mean() > 0.1, mu[:, 2].mean()
    print("5b. action mask: masked dimensions stay at u = 0, the other one learns: OK")


def test_paired_and_diagnose():
    """E2 on the toy building: pool, cached CtrlX runs, paired reward, train/held-out curves; diagnose."""
    from rl import diagnose, train_rppo
    from rl import pool as PL

    tmp = Path(tempfile.mkdtemp())
    common = ["--mock", "--pool-dir", str(tmp / "pool"), "--workers", "2", "--chunk-days", "1"]
    assert diagnose.main(common + ["--out", str(tmp / "diag"), "--warmup-days", "1", "--determinism", "--snr",
                                   "--snr-n", "2", "--train-n", "2"]) == 0
    d = json.loads((tmp / "diag" / "diag.json").read_text())
    assert d["determinism"]["ctrlx_twice_identical"] and d["determinism"]["u0_equals_ctrlx"], d["determinism"]
    assert len(d["snr"]) == 6
    n_cached = len(PL.RewardCache(tmp / "pool" / "ctrlx_hourly.json"))
    assert n_cached >= 2
    out = tmp / "e2"
    args = common + ["--out", str(out), "--paired", "--chunks", "4", "--warmup-min-days", "1", "--eval-every", "1",
                     "--eval-n", "2", "--eval-chunk-days", "1", "--train-eval-n", "2", "--minibatch", "32"]
    assert train_rppo.main(args + ["--iters", "3"]) == 0
    rows = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
    assert all("train_noisy_improvement_pct" in r for r in rows)
    assert [("train_eval_improvement_pct" in r) for r in rows] == [False, True, True]
    assert len(PL.RewardCache(tmp / "pool" / "ctrlx_hourly.json")) >= n_cached
    w = out / rows[-1]["weights_file"]
    assert diagnose.main(common + ["--out", str(tmp / "diag2"), "--warmup-days", "1", "--train-n", "2",
                                   "--eval-n", "2", "--eval-chunk-days", "1", "--weights", str(w),
                                   "--heldout-baseline", str(out / "eval_baseline.json")]) == 0
    d = json.loads((tmp / "diag2" / "diag.json").read_text())
    (entry,) = d["weights"].values()
    assert entry["train"]["n"] == 2 and entry["held"]["n"] == 2
    shutil.rmtree(tmp, ignore_errors=True)
    print("7. paired reward (E2) + diagnostics on the toy building: OK")


def test_pipeline():
    from rl import train_rppo

    tmp = Path(tempfile.mkdtemp())
    out = tmp / "run"
    common = ["--mock", "--out", str(out), "--workers", "2", "--chunks", "4", "--chunk-days", "1",
              "--warmup-min-days", "0", "--warmup-max-days", "1", "--eval-every", "1", "--eval-n", "2",
              "--eval-chunk-days", "1", "--minibatch", "32"]
    assert train_rppo.main(common + ["--iters", "2"]) == 0
    assert train_rppo.main(common + ["--iters", "3", "--resume"]) == 0
    rows = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in rows] == [0, 1, 2], rows
    assert [("eval_improvement_pct" in r) for r in rows] == [False, True, True], rows
    dest = tmp / "ctrl_x_rppo_weights.py"
    assert train_rppo.main(["--out", str(out), "--export", "best", "--export-to", str(dest)]) == 0
    ns = {}
    exec(dest.read_text(), ns)
    best = json.loads((out / "best.json").read_text()) if (out / "best.json").exists() else None
    assert (ns["WEIGHTS"] is None) == (best is None), (best, ns["WEIGHTS"] is None)
    if ns["WEIGHTS"] is not None:
        assert R.actor_from_weights(ns["WEIGHTS"]) is not None
    assert train_rppo.main(["--out", str(out), "--export", "weights_it0002.json", "--export-to", str(dest)]) == 0
    ns = {}
    exec(dest.read_text(), ns)
    assert R.actor_from_weights(ns["WEIGHTS"]) is not None
    shutil.rmtree(tmp, ignore_errors=True)
    print("6. trainer on the toy building (2 workers, eval, resume, export): OK")


if __name__ == "__main__":
    test_zero_residual_is_ctrlx()
    test_residual_active()
    test_weights_roundtrip()
    test_gradients()
    test_bandit()
    test_action_mask()
    test_pipeline()
    test_paired_and_diagnose()
    print("ALL TESTS PASSED")
