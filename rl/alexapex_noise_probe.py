"""D1 diagnostic: attribute ApexCrown exploration-noise cost (std=0.08) across the 5 actuator groups, without training.

Loads init_ft258k_zerohead.pt (heads=0 -> deterministic mean == ApexCrown), sets one actuator group at a time to
std=0.08 and all others to log_std=-10 (plus 'none' and 'all' controls), runs paired rollouts on 3 TRAIN6 scenarios
for 2 days each (honest bill, matching E1b), and writes runs/alexft/noise_probe.csv, noise_probe_per_scenario.csv,
and noise_probe.png.

    python -u rl/alexapex_noise_probe.py [--days 2] [--std 0.08] [--workers 3]
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "runs" / "alexft" / "root"
KIT = REPO / "sims" / "corrected"
OUT = REPO / "runs" / "alexft"

DEFAULT_SCENARIOS = (
    "building_train_1/fairbanks_1",
    "building_train_1/denver_7",
    "building_gen_014/denver_g4",
)
DAY = 288

# (group_name, display_label, zone_cols, ahu_cols, plant_cols)
GROUPS = (
    ("none", "None\n(std≈0)", (), (), ()),
    ("zone", "Zone\n(dmp, rht)", (0, 1, 2), (), ()),
    ("ahu_cont", "AHU cont.\n(T, P, rec)", (), (0, 1, 2), ()),
    ("ahu_switch", "AHU sw.\n(vote)", (), (3,), ()),
    ("plant_cont", "Plant cont.\n(wT, wP)", (), (), (0, 1)),
    ("plant_switch", "Plant sw.\n(vote)", (), (), (2,)),
    ("all", "All\n(std=0.08)", (0, 1, 2), (0, 1, 2, 3), (0, 1, 2)),
)


def _load_zerohead(path: Path):
    import torch
    from skynet.nets import FlatNets

    try:
        ck = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        if "runs/alexft" not in path.resolve().as_posix():
            raise
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
    net = FlatNets.from_checkpoint(ck)
    return net, ck["params"], float(ck["args"]["scale"]), int(ck["args"].get("latch", 1))


def _set_group_log_std(net, z_cols, a_cols, p_cols, on_log_std: float, off_log_std: float):
    import torch

    with torch.no_grad():
        for ls in net.stds():
            ls.fill_(off_log_std)
        for c in z_cols:
            net.zone_log_std[c] = on_log_std
        for c in a_cols:
            net.ahu_log_std[c] = on_log_std
        for c in p_cols:
            net.plant_log_std[c] = on_log_std


def _worker(task):
    try:
        os.environ["SB_KIT"] = str(KIT)
        tmp = Path(os.environ.get("TEMP", "/tmp")) / "alexft_cache"
        os.environ.setdefault("NUMBA_CACHE_DIR", str(tmp / "numba"))
        os.environ.setdefault("MPLCONFIGDIR", str(tmp / "mpl"))
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(REPO))

        import torch

        torch.set_num_threads(1)
        import sbrl
        from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
        from skynet.base import make_floor
        from skynet.features import BuildingIndex, Latch
        from skynet.nets import pad
        from rl.sbenv import ComponentTap

        if task["bill"] == "honest":
            sbrl.honest_bill()

        sid = task["sid"]
        b, w = sid.split("/")
        steps = int(task["days"] * DAY)
        on_log_std = math.log(float(task["std"]))
        off_log_std = float(task["off_log_std"])

        net, params, scale, latch_hold = _load_zerohead(Path(task["ckpt"]))
        assert params.get("controller") == "apex", f"expected apex base, got {params}"

        t0 = time.time()
        E, env, meta, spec, _ = sbrl.make_base(str(KIT / "smart_buildings" / "training_scenarios" / b), w)
        tap = ComponentTap(env)

        # 1. Deterministic ApexCrown shadow rollout (recorded once; verified against 'none' below)
        sfloor = make_floor(meta, spec, params, PIDWaterResetPolicy, E.validate_action)
        obs, _ = env.reset()
        base_r = np.zeros(steps, dtype=np.float64)
        base_c = np.zeros((steps, 3), dtype=np.float64)
        for t in range(steps):
            act = sfloor.finish(*sfloor.propose(obs))
            obs, r, te, tr, _ = env.step(act)
            base_r[t] = float(r)
            base_c[t] = tap.read()
            if te or tr:
                steps = t + 1
                base_r = base_r[:steps]
                base_c = base_c[:steps]
                break
        t_base = time.time() - t0
        print(
            f"[probe] {sid} base ApexCrown ({steps} steps, {t_base:.1f}s): "
            f"score={-base_r.mean():.5f} (c={-base_c[:,0].mean():.5f}, e={-base_c[:,1].mean():.5f}, k={-base_c[:,2].mean():.5f})",
            flush=True,
        )

        rows = []
        for gname, glabel, zc, ac, pc in GROUPS:
            tg = time.time()
            _set_group_log_std(net, zc, ac, pc, on_log_std, off_log_std)
            torch.manual_seed(int(task["seed"]))
            np.random.seed(int(task["seed"]))

            floor = make_floor(meta, spec, params, PIDWaterResetPolicy, E.validate_action)
            ix = BuildingIndex(meta)
            latch = Latch(ix.K + 1, latch_hold)
            obs, _ = env.reset()

            rs = np.zeros(steps, dtype=np.float64)
            comps = np.zeros((steps, 3), dtype=np.float64)
            overrides = 0
            cont_l1_sum = 0.0

            for t in range(steps):
                pc_a, pd_a = floor.propose(obs)
                f = ix.features(obs, pc_a, pd_a)
                Z, zm, A, am, P = pad([f])
                with torch.no_grad():
                    mu, _ = net(Z, zm, A, am, P)
                    acts_t = [m + ls.exp() * torch.randn_like(m) for m, ls in zip(mu, net.stds())]
                zone_a, ahu_a, plant_a = acts_t[0][0].numpy(), acts_t[1][0].numpy(), acts_t[2][0].numpy()

                votes = np.concatenate([ahu_a[:, 3], plant_a[2:3]])
                na, npl = ahu_a.copy(), plant_a.copy()
                na[:, 3] = 0.0
                npl[2] = 0.0
                cont, disc = ix.compose(pc_a, pd_a, zone_a, na, npl, scale)
                disc, _ = latch.apply(disc, list(range(ix.K)) + [ix.n_discrete - 1], votes)
                overrides += int((disc != pd_a).sum())
                cont_l1_sum += float(np.mean(np.abs(cont - pc_a)))
                act = floor.finish(cont, disc)
                obs, r, te, tr, _ = env.step(act)
                rs[t] = float(r)
                comps[t] = tap.read()
                if te or tr:
                    break

            dr = rs - base_r
            dc = comps - base_c  # reward delta; negative means worse -> cost delta = -dc
            row = dict(
                sid=sid,
                group=gname,
                steps=int(steps),
                base_score=float(-base_r.mean()),
                noisy_score=float(-rs.mean()),
                paired_reward=float(dr.mean()),
                paired_cost=float(-dr.mean()),
                d_comfort=float(-dc[:, 0].mean()),
                d_energy=float(-dc[:, 1].mean()),
                d_carbon=float(-dc[:, 2].mean()),
                overrides=int(overrides),
                overrides_per_1k=float(1000.0 * overrides / steps),
                mean_cont_l1=float(cont_l1_sum / steps),
                wall=float(time.time() - tg),
            )
            rows.append(row)
            print(
                f"[probe] {sid:<30} {gname:<13} paired_r={row['paired_reward']:+.6f} "
                f"(dC={row['d_comfort']:+.6f}, dE={row['d_energy']:+.6f}, dK={row['d_carbon']:+.6f}) "
                f"ov/1k={row['overrides_per_1k']:.2f} ({row['wall']:.0f}s)",
                flush=True,
            )
        return dict(sid=sid, rows=rows)
    except Exception:  # noqa: BLE001
        return dict(sid=task["sid"], error=traceback.format_exc())


def plot_results(summary_rows, png_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {g[0]: g[1] for g in GROUPS}
    order = [g[0] for g in GROUPS]
    by_g = {r["group"]: r for r in summary_rows}

    xs = np.arange(len(order))
    dc = np.array([by_g[g]["d_comfort"] * 1e3 for g in order])
    de = np.array([by_g[g]["d_energy"] * 1e3 for g in order])
    dk = np.array([by_g[g]["d_carbon"] * 1e3 for g in order])
    tot = np.array([by_g[g]["paired_cost"] * 1e3 for g in order])
    shares = [by_g[g]["share_pct"] for g in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.38, 1.0]})

    # Panel A: Total paired cost per group with component breakdown (grouped bars + total marker)
    w = 0.22
    ax1.bar(xs - w, dc, width=w, label="Comfort", color="#d62728")
    ax1.bar(xs, de, width=w, label="Energy", color="#1f77b4")
    ax1.bar(xs + w, dk, width=w, label="Carbon", color="#2ca02c")
    ax1.scatter(xs, tot, color="black", marker="D", s=48, zorder=5, label="Total paired cost")
    ax1.axhline(0.0, color="gray", linewidth=0.8)
    for i, (t, sh) in enumerate(zip(tot, shares)):
        txt = f"{t:+.3f}" + (f"\n({sh:.1f}%)" if sh is not None else "")
        ax1.annotate(
            txt,
            (xs[i], max(t, dc[i], de[i], dk[i], 0.0)),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8.2,
        )
    ax1.set_xticks(xs)
    ax1.set_xticklabels([labels[g] for g in order], fontsize=8.8)
    ax1.set_ylabel("Paired cost per step (×1e-3, >0 = worse than ApexCrown)")
    ax1.set_title("A. Exploration noise cost (std=0.08) by actuator group")
    ax1.set_ylim(min(-0.06, float(np.min(np.r_[dc, de, dk, tot])) - 0.05), float(np.max(tot)) * 1.18)
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)

    # Panel B: Share of the 5 individual actuator groups with 50% mask threshold
    indiv = ["zone", "ahu_cont", "ahu_switch", "plant_cont", "plant_switch"]
    ixs = np.arange(len(indiv))
    ishares = [by_g[g]["share_pct"] for g in indiv]
    colors = ["#e377c2" if s >= 50.0 else "#4c72b0" for s in ishares]
    bars = ax2.bar(ixs, ishares, color=colors, edgecolor="black", linewidth=0.6)
    ax2.axhline(50.0, color="#d62728", linestyle="--", linewidth=1.3, label="50% mask threshold (D1 rule)")
    for b, s in zip(bars, ishares):
        ax2.annotate(f"{s:.1f}%", (b.get_x() + b.get_width() / 2, max(s, 0.0)), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8.8)
    ax2.set_xticks(ixs)
    ax2.set_xticklabels([labels[g] for g in indiv], fontsize=8.8)
    ax2.set_ylabel("Share of 5-group sum (%)")
    ax2.set_title("B. Share of noise cost across 5 groups")
    ax2.set_ylim(min(0.0, min(ishares) - 5.0), max(65.0, max(ishares) + 12.0))
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("D1: ApexCrown paired exploration noise probe (3 TRAIN6 scenarios × 2 days, honest bill)", fontsize=11)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=OUT / "init_ft258k_zerohead.pt")
    ap.add_argument("--days", type=int, default=2)
    ap.add_argument("--std", type=float, default=0.08)
    ap.add_argument("--off-log-std", type=float, default=-10.0)
    ap.add_argument("--bill", choices=["honest", "shipped"], default="honest")
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--scenarios", default=",".join(DEFAULT_SCENARIOS))
    ap.add_argument("--out-prefix", default="noise_probe")
    ap.add_argument("--replot", action="store_true", help="re-render PNG from existing summary CSV without running sims")
    a = ap.parse_args()

    if a.replot:
        sum_csv = OUT / f"{a.out_prefix}.csv"
        summary = []
        with open(sum_csv, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                summary.append(
                    dict(
                        group=r["group"],
                        paired_cost=float(r["paired_cost"]),
                        d_comfort=float(r["d_comfort"]),
                        d_energy=float(r["d_energy"]),
                        d_carbon=float(r["d_carbon"]),
                        share_pct=None if r["share_pct"] == "" else float(r["share_pct"]),
                    )
                )
        png_path = OUT / f"{a.out_prefix}.png"
        plot_results(summary, png_path)
        print(f"replotted {png_path} from {sum_csv}", flush=True)
        return

    sids = [s.strip() for s in a.scenarios.split(",") if s.strip()]
    tasks = [
        dict(
            sid=s,
            ckpt=str(a.ckpt.resolve()),
            days=a.days,
            std=a.std,
            off_log_std=a.off_log_std,
            bill=a.bill,
            seed=a.seed,
        )
        for s in sids
    ]

    t0 = time.time()
    all_rows = []
    with get_context("spawn").Pool(min(a.workers, len(tasks))) as pool:
        for res in pool.imap_unordered(_worker, tasks):
            if "error" in res:
                print(f"[probe] {res['sid']} FAILED\n{res['error']}", flush=True)
                sys.exit(1)
            all_rows.extend(res["rows"])

    OUT.mkdir(parents=True, exist_ok=True)
    per_scen_csv = OUT / f"{a.out_prefix}_per_scenario.csv"
    per_fields = [
        "sid", "group", "steps", "base_score", "noisy_score", "paired_reward",
        "paired_cost", "d_comfort", "d_energy", "d_carbon", "overrides", "overrides_per_1k", "mean_cont_l1", "wall",
    ]
    all_rows.sort(key=lambda r: (sids.index(r["sid"]), [g[0] for g in GROUPS].index(r["group"])))
    with open(per_scen_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=per_fields)
        w.writeheader()
        w.writerows(all_rows)

    indiv_names = {"zone", "ahu_cont", "ahu_switch", "plant_cont", "plant_switch"}
    summary = []
    for gname, _, _, _, _ in GROUPS:
        sub = [r for r in all_rows if r["group"] == gname]
        tot_steps = sum(r["steps"] for r in sub)
        wavg = lambda k: sum(r[k] * r["steps"] for r in sub) / max(tot_steps, 1)  # noqa: E731
        summary.append(
            dict(
                group=gname,
                n_scenarios=len(sub),
                total_steps=tot_steps,
                base_score=wavg("base_score"),
                noisy_score=wavg("noisy_score"),
                paired_reward=wavg("paired_reward"),
                paired_cost=wavg("paired_cost"),
                d_comfort=wavg("d_comfort"),
                d_energy=wavg("d_energy"),
                d_carbon=wavg("d_carbon"),
                overrides_per_1k=wavg("overrides_per_1k"),
                mean_cont_l1=wavg("mean_cont_l1"),
                share_pct=None,
            )
        )

    indiv_sum = sum(r["paired_cost"] for r in summary if r["group"] in indiv_names)
    for r in summary:
        if r["group"] in indiv_names:
            r["share_pct"] = (100.0 * r["paired_cost"] / indiv_sum) if abs(indiv_sum) > 1e-12 else 0.0

    sum_csv = OUT / f"{a.out_prefix}.csv"
    sum_fields = [
        "group", "n_scenarios", "total_steps", "base_score", "noisy_score",
        "paired_reward", "paired_cost", "d_comfort", "d_energy", "d_carbon",
        "overrides_per_1k", "mean_cont_l1", "share_pct",
    ]
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sum_fields)
        w.writeheader()
        for r in summary:
            row_out = dict(r)
            row_out["share_pct"] = "" if r["share_pct"] is None else f"{r['share_pct']:.2f}"
            w.writerow(row_out)

    png_path = OUT / f"{a.out_prefix}.png"
    plot_results(summary, png_path)

    print(f"\n=== D1 SUMMARY ({time.time() - t0:.1f}s) | sum of 5 groups = {indiv_sum:.6f} ===", flush=True)
    for r in summary:
        sh = f"{r['share_pct']:6.1f}%" if r["share_pct"] is not None else "    -- "
        print(
            f"  {r['group']:<13} paired_r={r['paired_reward']:+.6f}  cost={r['paired_cost']:+.6f}  "
            f"(dC={r['d_comfort']:+.6f}, dE={r['d_energy']:+.6f}, dK={r['d_carbon']:+.6f})  "
            f"ov/1k={r['overrides_per_1k']:5.2f}  share={sh}",
            flush=True,
        )
    print(f"wrote {sum_csv}, {per_scen_csv}, {png_path}", flush=True)


if __name__ == "__main__":
    main()
