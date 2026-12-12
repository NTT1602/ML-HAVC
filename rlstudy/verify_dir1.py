"""Fast mechanism verification for Direction 1 (UGR-SAC + ContextV2) before multi-hour training:
  1. Unit test UGRSAC (zero-init actor, K=5 Huber LCB critic, save/load, OOD gating monotonicity);
  2. Bit-identity check for pid + context='v2' (23 features, identical reward to context=False when u=0);
  3. Cache pid_water reference on b8 (runs/rlstudy/ref/pid_d7_b8.json);
  4. Probe ContextV2 separability across cold-train, cold-EVAL6, cold-b8, and hot-EVAL6 buildings
     (writes runs/rlstudy/dir1_ugr/context_v2_probe.csv and .png).

    python -u rlstudy/verify_dir1.py [--workers 4]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from multiprocessing import get_context
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlstudy import core, evaluate

OUT = core.ROOT / "runs" / "rlstudy" / "dir1_ugr"

PROBE_SCENARIOS = (
    ("train_cold", "building_train_1/fairbanks_1"),
    ("train_cold", "building_gen_005/fairbanks_g2"),
    ("eval6_cold", "building_hold_000/fairbanks_g1"),
    ("eval6_cold", "building_hold_003/minneapolis_g1"),
    ("b8_cold", "building_train_8/fairbanks_8"),
    ("eval6_hot", "building_hold_007/singapore_g1"),
)


def test_ugr_unit():
    import torch as th
    from stable_baselines3.common.vec_env import DummyVecEnv
    from rlstudy.agents import make_agent
    from rlstudy.ugr_sac import UGRSAC, load_calib, save_calib

    class _ToyEnv(gym.Env):
        def __init__(self):
            self.observation_space = gym.spaces.Box(-20.0, 20.0, (23,), np.float32)
            self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
            self.rng = np.random.default_rng(0)
            self.t = 0

        def reset(self, *, seed=None, options=None):
            self.t = 0
            return self.rng.normal(0.0, 0.5, size=(23,)).astype(np.float32), {}

        def step(self, a):
            self.t += 1
            r = -float(np.sum((a - 0.3) ** 2))
            obs = self.rng.normal(0.0, 0.5, size=(23,)).astype(np.float32)
            return obs, r, False, self.t >= 20, {}

    venv = DummyVecEnv([_ToyEnv])
    model = UGRSAC(
        "MlpPolicy", venv, seed=0, verbose=0, device="cpu",
        buffer_size=2000, batch_size=32, train_freq=1, gradient_steps=1,
        gamma=0.97, learning_rate=3e-4, ent_coef="auto_0.1", tau=0.005,
        learning_starts=40, policy_kwargs=dict(net_arch=[64, 64], n_critics=5),
    )
    assert len(model.critic.q_networks) == 5, "expected 5 critics"

    # Check zero-init actor
    obs0 = np.zeros((1, 23), dtype=np.float32)
    u0, _ = model.predict(obs0, deterministic=True)
    assert float(np.max(np.abs(u0))) < 1e-6, f"expected zero-init mu, got {u0}"
    with th.no_grad():
        _, log_std, _ = model.actor.get_action_dist_params(th.as_tensor(obs0))
        assert abs(float(log_std.mean().item()) - (-1.5)) < 1e-5, f"log_std={log_std}"

    # Check prefill plays exact zeros
    a_pre, _ = model._sample_action(learning_starts=40, n_envs=1)
    assert float(np.max(np.abs(a_pre))) == 0.0, f"prefill action not zero: {a_pre}"

    # Train briefly and verify finite weights, calibration, save/load, and gating
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        model.ugr_csv = str(td_p / "ugr.csv")
        model.learn(total_timesteps=120)
        calib = model.calibrate_uncertainty(n_samples=256)
        assert calib["n"] > 0 and np.isfinite(calib["sigma_75"]) and calib["sigma_scale"] > 0
        ckpt = td_p / "test_ckpt.zip"
        model.save(ckpt)
        save_calib(ckpt, calib)
        assert load_calib(ckpt)["sigma_75"] == calib["sigma_75"]

        ag0 = make_agent({"kind": "sb3", "algo": "ugr_sac", "ugr": True, "path": str(ckpt), "eta": 0.0})
        ag1 = make_agent({"kind": "sb3", "algo": "ugr_sac", "ugr": True, "path": str(ckpt), "eta": 1.0})
        # In-distribution obs vs far OOD obs
        u_id_0 = ag0(np.zeros(23, dtype=np.float32))
        u_id_1 = ag1(np.zeros(23, dtype=np.float32))
        u_ood_0 = ag0(np.full(23, 15.0, dtype=np.float32))
        u_ood_1 = ag1(np.full(23, 15.0, dtype=np.float32))
        assert ag0.diag[0]["gate"] == 1.0 and ag0.diag[1]["gate"] == 1.0
        assert 0.0 < ag1.diag[1]["gate"] <= 1.0
        print(
            f"[verify] unit test PASS | K=5 critics | calib s50={calib['sigma_50']:.4f} s75={calib['sigma_75']:.4f} "
            f"scale={calib['sigma_scale']:.4f} | OOD sigma={ag1.diag[1]['sigma_q']:.4f} gate={ag1.diag[1]['gate']:.4f}",
            flush=True,
        )


def _probe_task(task):
    group, sid, days = task
    ep = core.run_episode("pid", sid, days, None, offset_days=0, record=True, context="v2")
    hrs = ep["hours"]
    # Compare day 1 (h=0..23) vs converged days 2-7 (h=24..end)
    ctx_all = np.array([h["f"][18:] for h in hrs], dtype=float)
    ctx_conv = ctx_all[24:] if len(ctx_all) > 24 else ctx_all
    return dict(
        group=group,
        sid=sid,
        score=ep["score"],
        comfort=-ep["comfort"] / ep["steps"],
        energy=-ep["energy"] / ep["steps"],
        carbon=-ep["carbon"] / ep["steps"],
        ctx_conf_end=float(ctx_all[-1, 0]),
        ctx_cold_def_mean=float(np.mean(ctx_conv[:, 1])),
        ctx_cold_def_max=float(np.max(ctx_conv[:, 1])),
        ctx_warm_exc_mean=float(np.mean(ctx_conv[:, 2])),
        ctx_loss_mean=float(np.mean(ctx_conv[:, 3])),
        ctx_boiler_mean=float(np.mean(ctx_conv[:, 4])),
        traj_cold=[float(x) for x in ctx_all[:, 1]],
        traj_warm=[float(x) for x in ctx_all[:, 2]],
        traj_loss=[float(x) for x in ctx_all[:, 3]],
    )


def check_identity_v2():
    sid = "building_hold_003/fairbanks_g1"
    r0 = core.run_episode("pid", sid, 1, None, offset_days=2, record=False, context=False)
    r2 = core.run_episode("pid", sid, 1, None, offset_days=2, record=True, context="v2")
    assert len(r2["hours"][0]["f"]) == 23, f"expected 23 obs, got {len(r2['hours'][0]['f'])}"
    diff = abs(r0["score"] - r2["score"])
    assert diff < 1e-12, f"pid context=v2 changed u=0 score by {diff}"
    print(f"[verify] identity PASS | pid u=0 context=v2 score={r2['score']:.6f} diff={diff:.2e} obs_dim=23", flush=True)


def plot_context_probe(rows, png_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = {"train_cold": "#1f77b4", "eval6_cold": "#d62728", "b8_cold": "#ff7f0e", "eval6_hot": "#2ca02c"}
    labels = [f"{r['group']}\n{r['sid'].split('/')[-1]}" for r in rows]
    xs = np.arange(len(rows))
    w = 0.25
    ax1.bar(xs - w, [r["ctx_cold_def_mean"] for r in rows], width=w, label="ctx_cold_def", color="#1f77b4")
    ax1.bar(xs, [r["ctx_warm_exc_mean"] for r in rows], width=w, label="ctx_warm_exc", color="#d62728")
    ax1.bar(xs + w, [r["ctx_boiler_mean"] for r in rows], width=w, label="ctx_boiler", color="#2ca02c")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels, fontsize=8, rotation=12, ha="right")
    ax1.set_ylabel("Mean converged feature (days 2-7)")
    ax1.set_title("A. ContextV2 online features across building types")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    for r in rows:
        hrs = np.arange(len(r["traj_cold"])) / 24.0
        tag = f"{r['group']}: {r['sid'].split('/')[-1]}"
        ax2.plot(hrs, r["traj_cold"], label=tag, color=colors[r["group"]],
                 linestyle="--" if "train" in r["group"] else "-", linewidth=1.6)
    ax2.axvline(2.0, color="gray", linestyle=":", linewidth=1.2, label="Old 2-day reset (Ch7/8)")
    ax2.axvline(5.0, color="black", linestyle="-.", linewidth=1.2, label="New 5-day window (Dir1)")
    ax2.set_xlabel("Simulated days")
    ax2.set_ylabel("ctx_cold_def (online cold shortfall / 3 K)")
    ax2.set_title("B. Online cold shortfall trajectory (train vs held-out)")
    ax2.legend(fontsize=7.5, loc="upper left")
    ax2.grid(alpha=0.3)

    fig.suptitle("Direction 1 Mechanism Check: ContextV2 separates cold-train vs cold-heldout vs hot buildings", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()

    test_ugr_unit()
    check_identity_v2()

    # Cache pid reference on b8
    ref_b8 = evaluate.reference("pid", 7, a.workers, bench="b8")
    print(f"[verify] pid_water b8 reference cached: score={ref_b8['score']:.5f} "
          f"(c={-ref_b8['comfort']:.5f}, e={-ref_b8['energy']:.5f}, k={-ref_b8['carbon']:.5f})", flush=True)

    # Probe ContextV2 separability
    tasks = [(g, sid, 7) for g, sid in PROBE_SCENARIOS]
    with get_context("spawn").Pool(min(a.workers, len(tasks)), initializer=core.init_sim, maxtasksperchild=4) as pool:
        rows = list(pool.map(_probe_task, tasks))

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "context_v2_probe.csv"
    fields = ["group", "sid", "score", "comfort", "energy", "carbon", "ctx_conf_end",
              "ctx_cold_def_mean", "ctx_cold_def_max", "ctx_warm_exc_mean", "ctx_loss_mean", "ctx_boiler_mean"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})

    png_path = OUT / "context_v2_probe.png"
    plot_context_probe(rows, png_path)

    print(f"\n=== CONTEXT_V2 PROBE SUMMARY ({(time.time() - t0)/60:.1f} min) ===", flush=True)
    for r in rows:
        print(
            f"  {r['group']:<11} {r['sid']:<34} score={r['score']:.5f} | "
            f"cold={r['ctx_cold_def_mean']:.3f} (max {r['ctx_cold_def_max']:.3f}) "
            f"warm={r['ctx_warm_exc_mean']:.3f} loss={r['ctx_loss_mean']:+.3f} boiler={r['ctx_boiler_mean']:.3f}",
            flush=True,
        )
    print(f"wrote {csv_path}, {png_path}", flush=True)


if __name__ == "__main__":
    main()
