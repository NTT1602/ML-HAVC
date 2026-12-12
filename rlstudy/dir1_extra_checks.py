#!/usr/bin/env python3
"""Lightweight eval-only verification checks for Direction 1 (UGR-SAC):
  1) OOD gate sensitivity sweep: eta in {0.0, 0.5, 1.0, 2.0, 4.0} on m2_ugr_sac_s0 & s1_ugr_5bldg_s0 (7d, EVAL6 + b8)
     -- reuses existing eta=0.0 and eta=1.0 results; runs only {0.5, 2.0, 4.0} on ckpt_016000.zip.
  2) Full 30-day competition-horizon verification of s1_ugr_5bldg_s0 (sb15, eta=1.0) vs pid_water on EVAL6 + b8.
  3) Generates CSVs + publication figure runs/rlstudy/dir1_ugr/fig_dir1_sensitivity_30d.png.

Resumable via JSON caches; safe at --workers 4 (~4.5 GB RAM).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rlstudy import core, evaluate

OUT = core.ROOT / "runs" / "rlstudy" / "dir1_ugr"
ETAS = (0.0, 0.5, 1.0, 2.0, 4.0)
SWEEP_RUNS = ("m2_ugr_sac_s0", "s1_ugr_5bldg_s0")


def _load_existing_last(run_name: str, bench: str, eta: float):
    sfx = ("" if bench == "eval6" else f"_{bench}") + f"_eta{str(eta).replace('.', 'p')}"
    p = OUT / run_name / f"evals_d7{sfx}.jsonl"
    if not p.exists():
        return None
    lines = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return lines[-1] if lines else None


def _summarize_entry(entry: dict) -> dict:
    per = entry["per_scenario"]
    rows = entry.get("rows", [])
    gates = [r["gate_mean"] for r in rows if "gate_mean" in r]
    sigs = [r["sigma_q_mean"] for r in rows if "sigma_q_mean" in r]
    return dict(
        pct=float(entry["pct"]),
        score=float(entry["score"]),
        ref_score=float(entry["ref_score"]),
        worst=float(min(per.values())),
        wins=int(sum(v > 0 for v in per.values())),
        n=int(len(per)),
        gate_mean=float(np.mean(gates)) if gates else 1.0,
        sigma_mean=float(np.mean(sigs)) if sigs else 0.0,
        per_scenario=per,
    )


def run_eta_sweep(workers: int):
    cache_path = OUT / "eta_sweep_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    for bench in ("eval6", "b8"):
        ref = evaluate.reference("pid", 7, workers, bench)
        scen = core.EVAL_SETS[bench]
        specs = {}
        key_map = {}
        for run_name in SWEEP_RUNS:
            ckpt = OUT / run_name / "ckpt_016000.zip"
            for eta in ETAS:
                ckey = f"{run_name}|{bench}|{eta:g}"
                if ckey in cache:
                    continue
                existing = _load_existing_last(run_name, bench, eta)
                if existing is not None:
                    cache[ckey] = _summarize_entry(existing)
                    cache_path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
                    continue
                skey = f"{run_name[:2]}_e{str(eta).replace('.', 'p')}"
                specs[skey] = {
                    "kind": "sb3",
                    "algo": "ugr_sac",
                    "ugr": True,
                    "path": str(ckpt),
                    "eta": float(eta),
                    "context": "v2",
                }
                key_map[skey] = ckey
        if specs:
            print(f"[extra] eta sweep on {bench}: running {list(specs.keys())}", flush=True)
            res = evaluate.run_specs("pid", specs, 7, workers, scenarios=scen)
            for skey, rows in res.items():
                if len(rows) != len(scen):
                    print(f"[extra] WARNING incomplete {skey}: {len(rows)}/{len(scen)}", flush=True)
                    continue
                cmp_ = evaluate.compare(rows, ref)
                cmp_["rows"] = [{k: v for k, v in r.items() if k != "hours"} for r in rows]
                cache[key_map[skey]] = _summarize_entry(cmp_)
            cache_path.write_text(json.dumps(cache, indent=1), encoding="utf-8")

    # Write CSV
    csv_path = OUT / "eta_sensitivity.csv"
    fields = ["run", "eta", "eval6_pct", "eval6_worst", "eval6_wins", "eval6_gate",
              "b8_pct", "b8_worst", "b8_wins", "b8_gate"]
    rows_out = []
    for run_name in SWEEP_RUNS:
        for eta in ETAS:
            e6 = cache[f"{run_name}|eval6|{eta:g}"]
            b8 = cache[f"{run_name}|b8|{eta:g}"]
            rows_out.append(dict(
                run=run_name, eta=eta,
                eval6_pct=e6["pct"], eval6_worst=e6["worst"], eval6_wins=e6["wins"], eval6_gate=e6["gate_mean"],
                b8_pct=b8["pct"], b8_worst=b8["worst"], b8_wins=b8["wins"], b8_gate=b8["gate_mean"],
            ))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_out)
    print(f"[extra] wrote {csv_path}", flush=True)
    return cache


def run_eval30(workers: int):
    cache_path = OUT / "eval30_s1_s0.json"
    data = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    ckpt = OUT / "s1_ugr_5bldg_s0" / "ckpt_016000.zip"
    spec = {"kind": "sb3", "algo": "ugr_sac", "ugr": True, "path": str(ckpt), "eta": 1.0, "context": "v2"}

    for bench in ("eval6", "b8"):
        if bench in data:
            continue
        print(f"[extra] 30-day reference + UGR-SAC eval on {bench}", flush=True)
        ref = evaluate.reference("pid", 30, workers, bench)
        scen = core.EVAL_SETS[bench]
        rows = evaluate.run_specs("pid", {"s1_30d": spec}, 30, workers, scenarios=scen)["s1_30d"]
        if len(rows) != len(scen):
            raise RuntimeError(f"30d eval incomplete on {bench}: {len(rows)}/{len(scen)}")
        cmp_ = evaluate.compare(rows, ref)
        ref_by = {r["sid"]: r for r in ref["rows"]}
        per_rows = []
        for r in rows:
            br = ref_by[r["sid"]]
            per_rows.append(dict(
                sid=r["sid"],
                score_ugr=float(r["score"]),
                score_base=float(br["score"]),
                pct=float(cmp_["per_scenario"][r["sid"]]),
                comfort_ugr=float(r["comfort"]) / max(r["steps"], 1),
                comfort_base=float(br["comfort"]) / max(br["steps"], 1),
                energy_ugr=float(r["energy"]) / max(r["steps"], 1),
                energy_base=float(br["energy"]) / max(br["steps"], 1),
                carbon_ugr=float(r["carbon"]) / max(r["steps"], 1),
                carbon_base=float(br["carbon"]) / max(br["steps"], 1),
                gate_mean=float(r.get("gate_mean", 1.0)),
                sigma_q_mean=float(r.get("sigma_q_mean", 0.0)),
            ))
        data[bench] = dict(
            pct=float(cmp_["pct"]),
            score=float(cmp_["score"]),
            ref_score=float(cmp_["ref_score"]),
            wins=int(sum(v > 0 for v in cmp_["per_scenario"].values())),
            n=len(scen),
            comfort=float(cmp_["comfort"]),
            ref_comfort=float(cmp_["ref_comfort"]),
            energy=float(cmp_["energy"]),
            ref_energy=float(cmp_["ref_energy"]),
            carbon=float(cmp_["carbon"]),
            ref_carbon=float(cmp_["ref_carbon"]),
            rows=per_rows,
        )
        cache_path.write_text(json.dumps(data, indent=1), encoding="utf-8")

    # Compare 7d vs 30d per scenario
    e6_7 = _load_existing_last("s1_ugr_5bldg_s0", "eval6", 1.0)["per_scenario"]
    b8_7 = _load_existing_last("s1_ugr_5bldg_s0", "b8", 1.0)["per_scenario"]
    per7 = {**e6_7, **b8_7}

    csv_path = OUT / "eval30_summary.csv"
    fields = ["bench", "sid", "pct_7d", "pct_30d", "score_base_30d", "score_ugr_30d",
              "comfort_base_30d", "comfort_ugr_30d", "gate_mean_30d", "sigma_q_30d"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for bench in ("eval6", "b8"):
            for r in sorted(data[bench]["rows"], key=lambda x: x["sid"]):
                w.writerow(dict(
                    bench=bench, sid=r["sid"],
                    pct_7d=per7.get(r["sid"], ""),
                    pct_30d=r["pct"],
                    score_base_30d=r["score_base"],
                    score_ugr_30d=r["score_ugr"],
                    comfort_base_30d=r["comfort_base"],
                    comfort_ugr_30d=r["comfort_ugr"],
                    gate_mean_30d=r["gate_mean"],
                    sigma_q_30d=r["sigma_q_mean"],
                ))
    print(f"[extra] wrote {csv_path}", flush=True)
    return data, per7


def plot_extra(eta_cache: dict, eval30: dict, per7: dict):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Panel A: Sensitivity over eta in {0, 0.5, 1, 2, 4}
    xs = np.arange(len(ETAS))
    styles = [
        ("m2_ugr_sac_s0", "eval6", "M2 (21 bldg) EVAL6", "#1f77b4", "-o"),
        ("m2_ugr_sac_s0", "b8",    "M2 (21 bldg) b8",    "#1f77b4", "--s"),
        ("s1_ugr_5bldg_s0", "eval6", "S1 (5 bldg) EVAL6", "#d62728", "-o"),
        ("s1_ugr_5bldg_s0", "b8",    "S1 (5 bldg) b8",    "#d62728", "--s"),
    ]
    for rn, bench, lbl, col, fmt in styles:
        ys = [eta_cache[f"{rn}|{bench}|{e:g}"]["pct"] for e in ETAS]
        ax1.plot(xs, ys, fmt, color=col, linewidth=1.9, markersize=5.5, label=lbl)
    # Also plot worst-case EVAL6 for M2 to highlight OOD floor protection
    m2_worst = [eta_cache[f"m2_ugr_sac_s0|eval6|{e:g}"]["worst"] for e in ETAS]
    ax1.plot(xs, m2_worst, ":^", color="#2ca02c", linewidth=1.7, markersize=5.5, label="M2 worst EVAL6 scen")

    ax1.axvline(2, color="gray", linestyle=":", linewidth=1.2)
    ax1.axhline(0.0, color="black", linewidth=0.8)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"η={e:g}" for e in ETAS], fontsize=9)
    ax1.set_xlabel("OOD gate strength η")
    ax1.set_ylabel("Held-out gain vs pid_water (%)")
    ax1.set_title("A. Proposition-1 OOD gate sensitivity (7-day held-out)")
    ax1.legend(fontsize=7.8, loc="lower right")
    ax1.grid(alpha=0.3)

    # Panel B: 7-day vs 30-day per-scenario comparison for S1 (sb15, eta=1.0)
    items = []
    for bench in ("eval6", "b8"):
        for r in sorted(eval30[bench]["rows"], key=lambda x: x["sid"]):
            b, wt = r["sid"].split("/")
            short = f"{b.replace('building_hold_', 'h').replace('building_train_', 'b')}/{wt}"
            items.append((short, float(per7[r["sid"]]), float(r["pct"])))
    ys = np.arange(len(items))
    h = 0.36
    v7 = [x[1] for x in items]
    v30 = [x[2] for x in items]
    ax2.barh(ys - h / 2, v7, height=h, color="#7eb0d5", label="7-day eval")
    ax2.barh(ys + h / 2, v30, height=h, color="#1f77b4", edgecolor="black", linewidth=0.4, label="30-day competition horizon")
    ax2.axvline(0.0, color="black", linewidth=0.8)
    for y, a, b in zip(ys, v7, v30):
        ax2.annotate(f"{b:+.1f}%", (max(b, 0.0), y + h / 2), textcoords="offset points",
                     xytext=(4, 0), va="center", ha="left", fontsize=7.5, fontweight="bold")
    ax2.set_yticks(ys)
    ax2.set_yticklabels([x[0] for x in items], fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlim(min(min(v7), min(v30), 0.0) - 5.0, max(max(v7), max(v30)) + 16.0)
    ax2.set_xlabel("Gain vs pid_water (%)")
    e6_30 = eval30["eval6"]["pct"]
    b8_30 = eval30["b8"]["pct"]
    ax2.set_title(f"B. S1 (sb15, η=1): 7d vs 30d (30d: E6 {e6_30:+.1f}%, b8 {b8_30:+.1f}%)")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(axis="x", alpha=0.3)

    fig.suptitle("UGR-SAC Verification: OOD Gate Sensitivity & Full 30-Day Competition Horizon", fontsize=12)
    fig.tight_layout()
    png_path = OUT / "fig_dir1_sensitivity_30d.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"[extra] wrote {png_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    eta_cache = run_eta_sweep(a.workers)
    eval30, per7 = run_eval30(a.workers)
    plot_extra(eta_cache, eval30, per7)

    print("\n=== ETA SENSITIVITY SUMMARY ===")
    for rn in SWEEP_RUNS:
        for e in ETAS:
            e6 = eta_cache[f"{rn}|eval6|{e:g}"]
            b8 = eta_cache[f"{rn}|b8|{e:g}"]
            print(f"  {rn:<16} eta={e:<3g} | E6 {e6['pct']:+6.2f}% (w={e6['wins']}/6, min={e6['worst']:+6.2f}%, g={e6['gate_mean']:.2f})"
                  f" | b8 {b8['pct']:+6.2f}% (w={b8['wins']}/5, min={b8['worst']:+6.2f}%, g={b8['gate_mean']:.2f})")

    print("\n=== 30-DAY HORIZON SUMMARY (s1_ugr_5bldg_s0, eta=1.0) ===")
    for bench in ("eval6", "b8"):
        d = eval30[bench]
        print(f"  {bench:<6} 30d: {d['pct']:+6.2f}% (w={d['wins']}/{d['n']}) | score {d['score']:.5f} vs {d['ref_score']:.5f}"
              f" | comfort {d['comfort']:.5f} vs {d['ref_comfort']:.5f}")


if __name__ == "__main__":
    main()
