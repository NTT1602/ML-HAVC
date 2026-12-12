"""Summarize and plot X4 (Alex checkpoint ensemble) vs single checkpoints and base rule on EVAL6 and b8.

Writes runs/alexft/x4_ensemble.csv, runs/alexft/x4_ensemble_per_scenario.csv, and runs/alexft/x4_ensemble.png.

    python -u rl/alexft_x4_plot.py [--ens-tag x4_ens3]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "runs" / "alexft"


def load_eval(tag: str) -> dict:
    p = OUT / f"eval_{tag}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ens-tag", default="x4_ens3")
    ap.add_argument("--out-prefix", default="x4_ensemble")
    a = ap.parse_args()

    variants = [
        ("rule", "Alex rule (zt)", "rule", "b8_rule"),
        ("alex_orig", "Alex RL orig (7.0M)", "rl", "b8_alexrl"),
        ("sb10_258k", "sb10 (ft 258k)", "ft_ourgen_258k", "b8_ft258k"),
        ("ft_504k", "ft 504k (final)", "ft_ourgen_final", "b8_ftfinal"),
        ("x4_ens3", "X4 ensemble (3 ckpts)", a.ens_tag, f"b8_{a.ens_tag}"),
    ]

    rule_e6 = load_eval("rule")
    rule_b8 = load_eval("b8_rule")
    sb10_e6 = load_eval("ft_ourgen_258k")
    sb10_b8 = load_eval("b8_ft258k")

    rule_e6_map = {r["sid"]: r["score"] for r in rule_e6["rows"]}
    rule_b8_map = {r["sid"]: r["score"] for r in rule_b8["rows"]}
    sb10_e6_map = {r["sid"]: r["score"] for r in sb10_e6["rows"]}
    sb10_b8_map = {r["sid"]: r["score"] for r in sb10_b8["rows"]}

    summary_rows = []
    per_rows = []
    for key, label, t_e6, t_b8 in variants:
        d_e6 = load_eval(t_e6)
        d_b8 = load_eval(t_b8)
        s_e6, s_b8 = float(d_e6["score"]), float(d_b8["score"])
        vs_rule_e6 = 100.0 * (rule_e6["score"] - s_e6) / rule_e6["score"]
        vs_rule_b8 = 100.0 * (rule_b8["score"] - s_b8) / rule_b8["score"]
        vs_sb10_e6 = 100.0 * (sb10_e6["score"] - s_e6) / sb10_e6["score"]
        vs_sb10_b8 = 100.0 * (sb10_b8["score"] - s_b8) / sb10_b8["score"]

        e6_map = {r["sid"]: r["score"] for r in d_e6["rows"]}
        b8_map = {r["sid"]: r["score"] for r in d_b8["rows"]}
        wins_rule_e6 = sum(e6_map[k] < rule_e6_map[k] for k in rule_e6_map)
        wins_rule_b8 = sum(b8_map[k] < rule_b8_map[k] for k in rule_b8_map)
        wins_sb10_e6 = sum(e6_map[k] < sb10_e6_map[k] for k in sb10_e6_map)
        wins_sb10_b8 = sum(b8_map[k] < sb10_b8_map[k] for k in sb10_b8_map)

        summary_rows.append(
            dict(
                variant=key,
                label=label,
                eval6_score=s_e6,
                b8_score=s_b8,
                eval6_vs_rule_pct=vs_rule_e6,
                b8_vs_rule_pct=vs_rule_b8,
                eval6_vs_sb10_pct=vs_sb10_e6,
                b8_vs_sb10_pct=vs_sb10_b8,
                wins_vs_rule_e6=f"{wins_rule_e6}/{len(rule_e6_map)}",
                wins_vs_rule_b8=f"{wins_rule_b8}/{len(rule_b8_map)}",
                wins_vs_sb10_e6=f"{wins_sb10_e6}/{len(sb10_e6_map)}",
                wins_vs_sb10_b8=f"{wins_sb10_b8}/{len(sb10_b8_map)}",
            )
        )
        for set_name, m, rmap, smap in (
            ("eval6", e6_map, rule_e6_map, sb10_e6_map),
            ("b8", b8_map, rule_b8_map, sb10_b8_map),
        ):
            for sid in rmap:
                per_rows.append(
                    dict(
                        set=set_name,
                        sid=sid,
                        variant=key,
                        score=m[sid],
                        vs_rule_pct=100.0 * (rmap[sid] - m[sid]) / rmap[sid],
                        vs_sb10_pct=100.0 * (smap[sid] - m[sid]) / smap[sid],
                    )
                )

    sum_csv = OUT / f"{a.out_prefix}.csv"
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    per_csv = OUT / f"{a.out_prefix}_per_scenario.csv"
    with open(per_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_rows[0].keys()))
        w.writeheader()
        w.writerows(per_rows)

    # Plot
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rl_rows = [r for r in summary_rows if r["variant"] != "rule"]
    xs = np.arange(len(rl_rows))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    e6_pct = [r["eval6_vs_rule_pct"] for r in rl_rows]
    b8_pct = [r["b8_vs_rule_pct"] for r in rl_rows]
    b1 = ax1.bar(xs - w / 2, e6_pct, width=w, label="EVAL6 (our held-out, 6)", color="#1f77b4")
    b2 = ax1.bar(xs + w / 2, b8_pct, width=w, label="b8 (Alex held-out, 5)", color="#ff7f0e")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:+.2f}%", (bar.get_x() + bar.get_width() / 2, h), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8.5)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([r["label"] for r in rl_rows], rotation=12, ha="right", fontsize=9)
    ax1.set_ylabel("% improvement over Alex rule (higher = better)")
    ax1.set_title("A. Overall gain vs Alex rule (zt_off_all)")
    ax1.legend(fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)

    # Panel B: per-scenario gain of X4 ensemble vs sb10 (best single ckpt) across all 11 scenarios
    ens_per = [r for r in per_rows if r["variant"] == "x4_ens3"]
    def _short_sid(r):
        b, w = r["sid"].split("/")
        btag = b.replace("building_hold_", "h").replace("building_train_", "b")
        return f"{btag}/{w}"
    p_labels = [_short_sid(r) for r in ens_per]
    p_vals = [r["vs_sb10_pct"] for r in ens_per]
    p_cols = ["#2ca02c" if v > 0 else "#d62728" for v in p_vals]
    ys = np.arange(len(ens_per))
    ax2.barh(ys, p_vals, color=p_cols, edgecolor="black", linewidth=0.5)
    ax2.axvline(0.0, color="black", linewidth=0.8)
    ax2.set_xlim(min(p_vals) - 0.30, max(p_vals) + 0.28)
    for y, v in zip(ys, p_vals):
        ax2.annotate(f"{v:+.2f}%", (v, y), textcoords="offset points", xytext=(4 if v >= 0 else -4, 0),
                     va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax2.set_yticks(ys)
    ax2.set_yticklabels(p_labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("% vs sb10 (positive = X4 ensemble better)")
    ax2.set_title("B. X4 ensemble vs sb10 per scenario (11 scenarios)")
    ax2.grid(axis="x", alpha=0.3)

    fig.suptitle("X4: Mean-action ensemble of 3 Alex-line PPO checkpoints (orig + ft258k + ft504k)", fontsize=11)
    fig.tight_layout()
    png_path = OUT / f"{a.out_prefix}.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    print("=== X4 SUMMARY ===")
    for r in summary_rows:
        print(
            f"  {r['label']:<22} EVAL6={r['eval6_score']:.5f} ({r['eval6_vs_rule_pct']:+.2f}% vs rule, {r['eval6_vs_sb10_pct']:+.2f}% vs sb10, w={r['wins_vs_sb10_e6']})"
            f" | b8={r['b8_score']:.5f} ({r['b8_vs_rule_pct']:+.2f}% vs rule, {r['b8_vs_sb10_pct']:+.2f}% vs sb10, w={r['wins_vs_sb10_b8']})"
        )
    print(f"wrote {sum_csv}, {per_csv}, {png_path}")


if __name__ == "__main__":
    main()
