"""Figures for the report from training runs (history.jsonl) and diagnostics (diag.json).

    python -m rl.plot_runs --runs runs/rppo runs/rppo_e2 --labels E1 E2 --diag runs/diag/diag.json --out report_figs

Writes PNGs (and the numbers behind each as CSV) to --out:
  heldout_curve.png      improvement over CtrlX vs iteration, held-out chunks (solid) and, for
                         paired runs, the same policy on training chunks (dashed); +-1 s.e.
  policy_<label>.png     how far the mean residual moves from 0 (|mean u|) and the exploration std
  critic.png             explained variance of the critic per iteration
  generalization.png     (diag) training vs held-out improvement of each evaluated policy
  snr.png                (diag) score change of constant offsets u = +-snr_u per dimension
  effect_by_hour.png     (diag) mean hourly reward change of the + offsets by hour of day
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[1]

# reference categorical palette (first three slots validate all-pairs), diverging blue/red, text inks
SERIES = ["#257de0", "#f47230", "#00b894"]
POS, NEG = "#257de0", "#ec4647"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
DIMS = ("low_offset", "high_offset", "water_offset")
DIM_VI = {"low_offset": "cận dưới", "high_offset": "cận trên", "water_offset": "nước nóng"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlecolor": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
})


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else WORKSPACE / p


def read_history(run):
    path = resolve(run) / "history.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def zero_line(ax, label="CtrlX"):
    ax.axhline(0, color=TEXT2, linewidth=1, zorder=1)
    ax.annotate(label, xy=(1, 0), xycoords=("axes fraction", "data"), xytext=(-2, 3),
                textcoords="offset points", ha="right", va="bottom", color=TEXT2, fontsize=8)


def end_label(ax, x, y, text, color):
    ax.annotate(text, xy=(x, y), xytext=(4, 0), textcoords="offset points", va="center", color=TEXT, fontsize=8)
    ax.plot([x], [y], "o", color=color, markersize=5, markeredgecolor="white", markeredgewidth=1, zorder=4)


def plot_curves(runs, labels, out):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    rows = []
    for i, (run, label) in enumerate(zip(runs, labels)):
        color = SERIES[i % len(SERIES)]
        hist = read_history(run)
        for key, se_key, style, name in (("eval_improvement_pct", "eval_stderr_pct", "-", "held-out"),
                                         ("train_eval_improvement_pct", "train_eval_stderr_pct", "--", "train")):
            pts = [(r["iteration"], r[key], r.get(se_key) or 0.0) for r in hist if key in r]
            if not pts:
                continue
            x, y, e = zip(*pts)
            ax.errorbar(x, y, yerr=e, color=color, linestyle=style, marker="o", markersize=5,
                        markeredgecolor="white", markeredgewidth=1, capsize=2, elinewidth=1,
                        label=f"{label} – {name}")
            end_label(ax, x[-1], y[-1], f"{label} {name}", color)
            rows += [(label, name, a, b, c) for a, b, c in pts]
    zero_line(ax)
    ax.set_xlabel("iteration")
    ax.set_ylabel("cải thiện so với CtrlX (%)")
    ax.set_title("Policy (u = mean) so với CtrlX trên cùng các đoạn")
    ax.legend(loc="lower left", fontsize=8)
    ax.margins(x=0.12)
    fig.tight_layout()
    fig.savefig(out / "heldout_curve.png")
    plt.close(fig)
    write_csv(out / "heldout_curve.csv", ["run", "set", "iteration", "improvement_pct", "stderr_pct"], rows)


def plot_policy(run, label, out):
    hist = read_history(run)
    it = [r["iteration"] for r in hist]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for d, name in enumerate(DIMS):
        color = SERIES[d]
        u = [r["u_abs_mean_action"][d] for r in hist]
        s = [r["std"][d] for r in hist]
        axes[0].plot(it, u, color=color, label=DIM_VI[name])
        axes[1].plot(it, s, color=color, label=DIM_VI[name])
        end_label(axes[0], it[-1], u[-1], DIM_VI[name], color)
        end_label(axes[1], it[-1], s[-1], DIM_VI[name], color)
    axes[0].set_title(f"{label}: |u| trung bình (mean của policy)")
    axes[1].set_title(f"{label}: độ lệch chuẩn khám phá")
    for ax in axes:
        ax.set_xlabel("iteration")
        ax.margins(x=0.25)
    axes[0].set_ylim(bottom=0)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"policy_{label}.png")
    plt.close(fig)
    write_csv(out / f"policy_{label}.csv", ["iteration"] + [f"abs_u_{d}" for d in DIMS] + [f"std_{d}" for d in DIMS],
              [[r["iteration"], *r["u_abs_mean_action"], *r["std"]] for r in hist])


def plot_critic(runs, labels, out):
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for i, (run, label) in enumerate(zip(runs, labels)):
        hist = read_history(run)
        x = [r["iteration"] for r in hist]
        y = [r["explained_var"] for r in hist]
        ax.plot(x, y, color=SERIES[i % len(SERIES)], label=label)
        end_label(ax, x[-1], y[-1], label, SERIES[i % len(SERIES)])
    ax.set_title("Critic: explained variance của return")
    ax.set_xlabel("iteration")
    ax.legend(loc="lower right", fontsize=8)
    ax.margins(x=0.12)
    fig.tight_layout()
    fig.savefig(out / "critic.png")
    plt.close(fig)


def plot_diag(diag, out):
    if diag.get("weights"):
        labels, tr, tre, ho, hoe = [], [], [], [], []
        for label, e in diag["weights"].items():
            if "train" in e and "held" in e:
                labels.append(label)
                tr.append(e["train"]["improvement_pct"]); tre.append(e["train"]["stderr_pct"])
                ho.append(e["held"]["improvement_pct"]); hoe.append(e["held"]["stderr_pct"])
        if labels:
            fig, ax = plt.subplots(figsize=(max(4.0, 1.6 * len(labels) + 2), 3.2))
            x = range(len(labels))
            w = 0.36
            b1 = ax.bar([i - w / 2 - 0.01 for i in x], tr, w, yerr=tre, color=SERIES[0], label="đoạn train",
                        capsize=3, error_kw=dict(ecolor=TEXT2, elinewidth=1))
            b2 = ax.bar([i + w / 2 + 0.01 for i in x], ho, w, yerr=hoe, color=SERIES[1], label="đoạn held-out",
                        capsize=3, error_kw=dict(ecolor=TEXT2, elinewidth=1))
            for bars, vals in ((b1, tr), (b2, ho)):
                for bar, v in zip(bars, vals):
                    ax.annotate(f"{v:+.1f}%", xy=(bar.get_x() + bar.get_width() / 2, 0), xytext=(0, 3 if v < 0 else -10),
                                textcoords="offset points", ha="center", fontsize=8, color=TEXT)
            zero_line(ax)
            ax.set_xticks(list(x))
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_ylabel("cải thiện so với CtrlX (%)")
            ax.set_title("Cùng một policy trên đoạn train và đoạn held-out")
            ax.legend(loc="best", fontsize=8)
            fig.tight_layout()
            fig.savefig(out / "generalization.png")
            plt.close(fig)

    snr = diag.get("snr") or {}
    if snr:
        names = list(snr)
        vals = [snr[n]["improvement_pct"] for n in names]
        errs = [snr[n]["stderr_pct"] for n in names]
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        ax.bar(range(len(names)), vals, 0.62, yerr=errs, color=[POS if v >= 0 else NEG for v in vals],
               capsize=3, error_kw=dict(ecolor=TEXT2, elinewidth=1))
        for i, v in enumerate(vals):
            ax.annotate(f"{v:+.2f}%", xy=(i, v), xytext=(0, 4 if v >= 0 else -11), textcoords="offset points",
                        ha="center", fontsize=8, color=TEXT)
        zero_line(ax)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([f"{DIM_VI[snr[n]['dimension']]}\nu = {snr[n]['u']:+g}" for n in names], fontsize=8)
        ax.set_ylabel("cải thiện so với CtrlX (%)")
        ax.set_title("Offset cố định trên từng chiều (xanh: tốt hơn CtrlX, đỏ: tệ hơn)")
        fig.tight_layout()
        fig.savefig(out / "snr.png")
        plt.close(fig)
        write_csv(out / "snr.csv", ["setting", "dimension", "u", "improvement_pct", "stderr_pct", "mean_hourly_effect",
                                    "std_hourly_effect", "std_hourly_reward", "variance_reduction"],
                  [[n, snr[n]["dimension"], snr[n]["u"], snr[n]["improvement_pct"], snr[n]["stderr_pct"],
                    snr[n]["mean_hourly_effect"], snr[n]["std_hourly_effect"], snr[n]["std_hourly_reward"],
                    snr[n]["variance_reduction"]] for n in names])

        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        plotted = 0
        for n in names:
            if snr[n]["u"] <= 0:
                continue
            d = DIMS.index(snr[n]["dimension"])
            ys = snr[n]["effect_by_hour"]
            pts = [(h, y) for h, y in enumerate(ys) if y is not None]
            if not pts:
                continue
            x, y = zip(*pts)
            ax.plot(x, y, color=SERIES[d], marker="o", markersize=4, markeredgecolor="white", markeredgewidth=0.8,
                    label=f"{DIM_VI[snr[n]['dimension']]} u = {snr[n]['u']:+g}")
            plotted += 1
        if plotted:
            zero_line(ax, "không đổi")
            ax.set_xlabel("giờ trong ngày")
            ax.set_ylabel("Δ reward mỗi giờ (policy − CtrlX)")
            ax.set_xticks(range(0, 24, 3))
            ax.set_title("Hiệu ứng của offset dương theo giờ trong ngày")
            ax.legend(loc="best", fontsize=8)
            fig.tight_layout()
            fig.savefig(out / "effect_by_hour.png")
        plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--labels", nargs="*", default=None)
    p.add_argument("--diag", default=None)
    p.add_argument("--out", default="report_figs")
    args = p.parse_args(argv)
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [r for r in args.runs if (resolve(r) / "history.jsonl").exists()]
    labels = args.labels or [Path(r).name for r in args.runs]
    labels = [lab for r, lab in zip(args.runs, labels) if r in runs]
    if runs:
        plot_curves(runs, labels, out)
        plot_critic(runs, labels, out)
        for run, label in zip(runs, labels):
            plot_policy(run, label, out)
    if args.diag and resolve(args.diag).exists():
        plot_diag(json.loads(resolve(args.diag).read_text(encoding="utf-8")), out)
    print(f"[plot] figures in {out}: " + ", ".join(sorted(f.name for f in out.glob("*.png"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
