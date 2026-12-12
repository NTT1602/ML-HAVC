"""D2 diagnostic: Open-loop 24-hour supervisory oracle on ApexCrown (and positive control on pid_water).

For each scenario, runs sep-CMA-ES over theta in R^72 (24 hours x 3 supervisory dims u in [-1, 1]^3,
repeated daily, u = clip(theta[hour], -1, 1)) minimizing 3-day score via rlstudy.core.run_episode.
After optimization, evaluates theta* and base (u=0) over 7 full days (days 1-3 optimized, days 4-7
held-out temporal check), decomposing comfort / energy / carbon, and plots:
  (a) CMA-ES convergence curve (3-day % gain vs base),
  (b) learned hourly profile u*(hour) for low / high / water,
  (c) 7-day comfort / energy / carbon breakdown (oracle vs base).

Outputs:
  runs/rlstudy/oracle/<base>_<scenario>/
      config.json, log.jsonl, best.json, eval7.json, done.json,
      convergence.csv, profile.csv, components.csv, oracle_panel.png
  runs/rlstudy/oracle/summary.csv, summary.png

    python -u -m rlstudy.oracle [--workers 4] [--pop 12] [--gens 25] [--sigma 0.3] [--only pid|apex|all]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from rlstudy import core

OUT_ROOT = core.ROOT / "runs" / "rlstudy" / "oracle"

DEFAULT_RUNS = (
    ("pid", "building_train_1/fairbanks_1"),       # positive control: must show large headroom
    ("apex", "building_train_1/fairbanks_1"),      # TRAIN6 shipped cold
    ("apex", "building_train_1/denver_7"),         # TRAIN6 shipped mild/cold
    ("apex", "building_gen_014/denver_g4"),        # TRAIN6 generated
)


class _HourlyAgent:
    """Open-loop 24-hour policy: u = clip(theta[hour], -1, 1)."""

    def __init__(self, theta):
        self.table = np.clip(np.asarray(theta, dtype=float).reshape(24, core.N_ACT), -1.0, 1.0)

    def __call__(self, f):
        h = int(round((math.atan2(float(f[0]), float(f[1])) / (2.0 * math.pi) * 24.0) % 24.0)) % 24
        return self.table[h]


def _eval_task(task):
    try:
        agent = None if task["theta"] is None else _HourlyAgent(task["theta"])
        r = core.run_episode(
            task["base"],
            task["sid"],
            task["days"],
            agent,
            offset_days=task.get("offset", 0),
            record=bool(task.get("record", False)),
        )
        r["cand"] = task["cand"]
        return r
    except Exception:  # noqa: BLE001
        return dict(cand=task["cand"], error=traceback.format_exc())


def _split_days(ep: dict) -> dict:
    """Split a recorded 7-day episode into days 1-3 (opt window) and days 4-7 (held-out check)."""
    hours = ep.get("hours", [])
    if not hours:
        return {}
    def _agg(hs):
        n = sum(h["n"] for h in hs)
        if n <= 0:
            return dict(steps=0, score=0.0, comfort=0.0, energy=0.0, carbon=0.0)
        return dict(
            steps=n,
            score=float(-sum(h["r"] for h in hs) / n),
            comfort=float(-sum(h["c"] for h in hs) / n),
            energy=float(-sum(h["e"] for h in hs) / n),
            carbon=float(-sum(h["k"] for h in hs) / n),
        )
    return dict(
        all7=_agg(hours),
        days1_3=_agg(hours[:72]),
        days4_7=_agg(hours[72:]),
    )


def _plot_scenario(out_dir: Path, base: str, sid: str, log_rows: list[dict], theta_best: np.ndarray, eval7: dict):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Write exact CSVs behind every panel
    with open(out_dir / "convergence.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["gen", "gen_best_gain_pct", "gen_median_gain_pct", "incumbent_gain_pct", "sigma"])
        w.writeheader()
        for r in log_rows:
            w.writerow(
                dict(
                    gen=r["gen"],
                    gen_best_gain_pct=r["gen_best_gain_pct"],
                    gen_median_gain_pct=r["gen_median_gain_pct"],
                    incumbent_gain_pct=r["incumbent_gain_pct"],
                    sigma=r["sigma"],
                )
            )

    tbl = np.clip(theta_best.reshape(24, 3), -1.0, 1.0)
    with open(out_dir / "profile.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["hour", "u_low", "u_high", "u_water", "d_low_K", "d_high_K", "d_water_K"])
        w.writeheader()
        for h in range(24):
            w.writerow(
                dict(
                    hour=h,
                    u_low=float(tbl[h, 0]),
                    u_high=float(tbl[h, 1]),
                    u_water=float(tbl[h, 2]),
                    d_low_K=float(tbl[h, 0] * core.LOW_K),
                    d_high_K=float(tbl[h, 1] * core.HIGH_K),
                    d_water_K=float(tbl[h, 2] * core.WATER_K),
                )
            )

    b7, o7 = eval7["base"]["all7"], eval7["oracle"]["all7"]
    comp_rows = [
        dict(policy="base", total=b7["score"], comfort=b7["comfort"], energy=b7["energy"], carbon=b7["carbon"]),
        dict(policy="oracle", total=o7["score"], comfort=o7["comfort"], energy=o7["energy"], carbon=o7["carbon"]),
    ]
    with open(out_dir / "components.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "total", "comfort", "energy", "carbon"])
        w.writeheader()
        w.writerows(comp_rows)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.6))

    # (a) Convergence
    gens = [r["gen"] for r in log_rows]
    ax1.plot(gens, [r["incumbent_gain_pct"] for r in log_rows], "k-o", markersize=3.5, linewidth=1.8, label="Best so far")
    ax1.plot(gens, [r["gen_best_gain_pct"] for r in log_rows], "--", color="#1f77b4", alpha=0.8, label="Gen best")
    ax1.plot(gens, [r["gen_median_gain_pct"] for r in log_rows], ":", color="#ff7f0e", alpha=0.8, label="Gen median")
    ax1.axhline(0.0, color="gray", linewidth=0.8)
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("3-day gain vs base (%)")
    ax1.set_title("(a) CMA-ES convergence (3 days)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    # (b) Hourly profile u*(hour)
    hrs = np.arange(24)
    ax2.plot(hrs, tbl[:, 0] * core.LOW_K, "-o", markersize=3, label="low band (±4 K)", color="#d62728")
    ax2.plot(hrs, tbl[:, 1] * core.HIGH_K, "-s", markersize=3, label="high band (±4 K)", color="#1f77b4")
    ax2.set_xlabel("Hour of day")
    ax2.set_ylabel("Band shift (K)")
    ax2.set_xticks(range(0, 24, 3))
    ax2.axhline(0.0, color="gray", linewidth=0.8)
    ax2.grid(alpha=0.3)
    ax2b = ax2.twinx()
    ax2b.plot(hrs, tbl[:, 2] * core.WATER_K, "--^", markersize=3, label="water (±10 K)", color="#2ca02c")
    ax2b.set_ylabel("Water shift (K)", color="#2ca02c")
    ax2.set_title("(b) Learned daily profile u*(hour)")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5)

    # (c) 7-day component breakdown
    cats = ["Total", "Comfort", "Energy", "Carbon"]
    bv = [b7["score"] * 1e3, b7["comfort"] * 1e3, b7["energy"] * 1e3, b7["carbon"] * 1e3]
    ov = [o7["score"] * 1e3, o7["comfort"] * 1e3, o7["energy"] * 1e3, o7["carbon"] * 1e3]
    xs = np.arange(len(cats))
    w = 0.35
    ax3.bar(xs - w / 2, bv, width=w, label=f"Base ({base})", color="#7f7f7f")
    ax3.bar(xs + w / 2, ov, width=w, label="Oracle (7d)", color="#2ca02c")
    for x, b_i, o_i in zip(xs, bv, ov):
        ax3.annotate(f"{o_i - b_i:+.2f}", (x + w / 2, max(b_i, o_i)), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
    ax3.set_xticks(xs)
    ax3.set_xticklabels(cats, fontsize=9)
    ax3.set_ylabel("Cost per step (×1e-3, lower = better)")
    ax3.set_title(
        f"(c) 7d: {eval7['gain7_pct']:+.2f}% (d1-3 {eval7['gain13_pct']:+.2f}%, d4-7 {eval7['gain47_pct']:+.2f}%)",
        fontsize=9.5,
    )
    ax3.legend(fontsize=8)
    ax3.grid(axis="y", alpha=0.3)

    fig.suptitle(f"D2 Oracle: base={base} | {sid}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "oracle_panel.png", dpi=150)
    plt.close(fig)


def run_one(base: str, sid: str, pop: int, gens: int, sigma: float, workers: int, seed: int, opt_days: int, eval_days: int):
    import cma

    slug = f"{base}_{sid.replace('/', '__')}"
    out_dir = OUT_ROOT / slug
    done_file = out_dir / "done.json"
    if done_file.exists():
        print(f"[oracle] SKIP {slug} (done.json exists)", flush=True)
        return json.loads(done_file.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(base=base, sid=sid, pop=pop, gens=gens, sigma=sigma, workers=workers, seed=seed, opt_days=opt_days, eval_days=eval_days)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")

    t0 = time.time()
    print(f"[oracle] START {slug}: pop={pop}, gens={gens}, sigma={sigma}, workers={workers}, opt={opt_days}d, eval={eval_days}d", flush=True)

    with get_context("spawn").Pool(workers, initializer=core.init_sim, maxtasksperchild=8) as pool:
        # 1. Base 3-day reference
        ref3 = pool.apply(_eval_task, (dict(cand=0, base=base, sid=sid, days=opt_days, theta=None),))
        if "error" in ref3:
            raise RuntimeError(f"base ref3 failed:\n{ref3['error']}")
        ref_score = float(ref3["score"])
        print(f"[oracle] {slug} base {opt_days}d score = {ref_score:.6f} ({ref3['wall']:.1f}s)", flush=True)

        es = cma.CMAEvolutionStrategy(
            np.zeros(24 * core.N_ACT),
            sigma,
            {"popsize": pop, "seed": seed + 1, "CMA_diagonal": True, "bounds": [-1.5, 1.5], "verbose": -9},
        )
        best_theta = np.zeros(24 * core.N_ACT)
        best_score = ref_score
        (out_dir / "best.json").write_text(
            json.dumps(dict(gen=-1, score3=best_score, ref3=ref_score, gain3_pct=0.0, theta=best_theta.tolist()), indent=1),
            encoding="utf-8",
        )
        log_rows = []

        with open(out_dir / "log.jsonl", "w", encoding="utf-8") as logf:
            for gen in range(gens):
                tg = time.time()
                xs = [np.asarray(x, dtype=float) for x in es.ask()]
                tasks = [dict(cand=k, base=base, sid=sid, days=opt_days, theta=x.tolist()) for k, x in enumerate(xs)]
                res = {r["cand"]: r for r in pool.imap_unordered(_eval_task, tasks)}
                bad = [k for k, r in res.items() if "error" in r]
                if bad:
                    raise RuntimeError(f"gen {gen} cand {bad[0]} failed:\n{res[bad[0]]['error']}")
                scores = np.array([float(res[k]["score"]) for k in range(pop)], dtype=float)
                fits = scores / max(ref_score, 1e-12) - 1.0  # negative = better than base
                es.tell(xs, list(fits))

                k_best = int(np.argmin(scores))
                if scores[k_best] < best_score:
                    best_score = float(scores[k_best])
                    best_theta = xs[k_best].copy()
                    (out_dir / "best.json").write_text(
                        json.dumps(dict(gen=gen, score3=best_score, ref3=ref_score, gain3_pct=100.0 * (ref_score - best_score) / ref_score, theta=best_theta.tolist()), indent=1),
                        encoding="utf-8",
                    )

                row = dict(
                    gen=gen,
                    ref_score=ref_score,
                    gen_best_score=float(scores[k_best]),
                    gen_best_gain_pct=float(100.0 * (ref_score - scores[k_best]) / ref_score),
                    gen_median_gain_pct=float(100.0 * (ref_score - np.median(scores)) / ref_score),
                    incumbent_score=best_score,
                    incumbent_gain_pct=float(100.0 * (ref_score - best_score) / ref_score),
                    sigma=float(es.sigma),
                    gen_min=float((time.time() - tg) / 60.0),
                    elapsed_min=float((time.time() - t0) / 60.0),
                )
                log_rows.append(row)
                logf.write(json.dumps(row) + "\n")
                logf.flush()
                print(
                    f"[oracle] {slug} gen {gen:02d}/{gens-1}: gen_best={row['gen_best_gain_pct']:+.2f}%  "
                    f"incumbent={row['incumbent_gain_pct']:+.2f}%  sigma={row['sigma']:.3f}  ({row['gen_min']:.1f}m)",
                    flush=True,
                )

        # 2. Final 7-day paired evaluation: base vs best_theta (and es.mean just in case, keep best_theta per spec)
        ev_tasks = [
            dict(cand="base", base=base, sid=sid, days=eval_days, theta=None, record=True),
            dict(cand="oracle", base=base, sid=sid, days=eval_days, theta=best_theta.tolist(), record=True),
        ]
        ev_res = {r["cand"]: r for r in pool.imap_unordered(_eval_task, ev_tasks)}
        for k in ("base", "oracle"):
            if "error" in ev_res[k]:
                raise RuntimeError(f"eval7 {k} failed:\n{ev_res[k]['error']}")

    sb = _split_days(ev_res["base"])
    so = _split_days(ev_res["oracle"])
    gain = lambda b, o: float(100.0 * (b - o) / max(b, 1e-12))  # noqa: E731
    eval7 = dict(
        base=sb,
        oracle=so,
        gain7_pct=gain(sb["all7"]["score"], so["all7"]["score"]),
        gain13_pct=gain(sb["days1_3"]["score"], so["days1_3"]["score"]),
        gain47_pct=gain(sb["days4_7"]["score"], so["days4_7"]["score"]),
    )
    (out_dir / "eval7.json").write_text(json.dumps(eval7, indent=1), encoding="utf-8")
    _plot_scenario(out_dir, base, sid, log_rows, best_theta, eval7)

    summary = dict(
        slug=slug,
        base=base,
        sid=sid,
        base7=sb["all7"]["score"],
        oracle7=so["all7"]["score"],
        gain7_pct=eval7["gain7_pct"],
        gain13_pct=eval7["gain13_pct"],
        gain47_pct=eval7["gain47_pct"],
        base_comfort=sb["all7"]["comfort"],
        oracle_comfort=so["all7"]["comfort"],
        base_energy=sb["all7"]["energy"],
        oracle_energy=so["all7"]["energy"],
        base_carbon=sb["all7"]["carbon"],
        oracle_carbon=so["all7"]["carbon"],
        minutes=float((time.time() - t0) / 60.0),
    )
    done_file.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(
        f"[oracle] DONE {slug} ({summary['minutes']:.1f}m): 7d base={summary['base7']:.5f} oracle={summary['oracle7']:.5f} "
        f"gain7={summary['gain7_pct']:+.2f}% (d1-3={summary['gain13_pct']:+.2f}%, d4-7={summary['gain47_pct']:+.2f}%)",
        flush=True,
    )
    return summary


def write_overall_summary(rows: list[dict]):
    if not rows:
        return
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_ROOT / "summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    labels = [f"{r['base']}\n{r['sid'].split('/')[-1]}" for r in rows]
    xs = np.arange(len(rows))
    w = 0.25
    ax.bar(xs - w, [r["gain13_pct"] for r in rows], width=w, label="Days 1-3 (optimized)", color="#1f77b4")
    ax.bar(xs, [r["gain47_pct"] for r in rows], width=w, label="Days 4-7 (held-out days)", color="#ff7f0e")
    ax.bar(xs + w, [r["gain7_pct"] for r in rows], width=w, label="Full 7 days", color="#2ca02c")
    ax.axhline(1.0, color="#d62728", linestyle="--", linewidth=1.1, label="1% cutoff (D2 rule)")
    ax.axhline(3.0, color="#9467bd", linestyle="--", linewidth=1.1, label="3% high-priority (D2 rule)")
    ax.axhline(0.0, color="black", linewidth=0.7)
    for x, g7 in zip(xs, [r["gain7_pct"] for r in rows]):
        ax.annotate(f"{g7:+.2f}%", (x + w, max(g7, 0.0)), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Oracle gain vs base (%)")
    ax.set_title("D2: 24-hour open-loop CMA-ES oracle headroom (3d opt -> 7d eval)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_ROOT / "summary.png", dpi=150)
    plt.close(fig)

    apex_rows = [r for r in rows if r["base"] == "apex"]
    if apex_rows:
        h = float(np.mean([r["gain7_pct"] for r in apex_rows]))
        print(f"\n=== D2 OVERALL SUMMARY: mean ApexCrown 7d headroom h = {h:+.2f}% over {len(apex_rows)} scenarios ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--gens", type=int, default=25)
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opt-days", type=int, default=3)
    ap.add_argument("--eval-days", type=int, default=7)
    ap.add_argument("--only", choices=["all", "pid", "apex"], default="all")
    a = ap.parse_args()

    runs = [r for r in DEFAULT_RUNS if a.only == "all" or r[0] == a.only]
    summaries = []
    for base, sid in runs:
        summaries.append(run_one(base, sid, a.pop, a.gens, a.sigma, a.workers, a.seed, a.opt_days, a.eval_days))
    write_overall_summary(summaries)


if __name__ == "__main__":
    main()
