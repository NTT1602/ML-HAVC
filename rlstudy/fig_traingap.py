"""Figure for the train-vs-held-out diagnostic (rlstudy/traingap.py): runs/rlstudy/story/figs/traingap.png

    python -m rlstudy.fig_traingap

(a) % better than the base on the TRAINING distribution (24 paired windows) vs on the held-out bench,
    one pair of bars per chapter (seed-0 runs that have a traingap.json).
(b) per window / scenario for chapter 2: x = mean outside temperature, y = % better than the base.
    Circles: training windows (2 days). Squares: held-out scenarios (7 days).
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from rlstudy import core
from rlstudy.story import CH_COLOR, FIGS, GRID, INK, INK2, STORY, _climate, _plt, _zero

RUNS = {1: "runs/rlstudy/zoo_pid/sac_s0", 2: "runs/rlstudy/story/ch2_data/sac_s0",
        3: "runs/rlstudy/story/ch3_constraint/sac_s0", 4: "runs/rlstudy/story/ch4_prefill/sac_s0"}
LABEL = {1: "1. plain SAC (v1)", 2: "2. + diverse data (v2)", 3: "3. + comfort constraint", 4: "4. + start from base"}

_weather = {}


def mean_temp(sid, offset, days):
    paths = _paths()
    txt = open(paths[sid], encoding="utf-8").read()
    w = re.search(r"weather_csv_path = '([^']+)'", txt).group(1)
    st = pd.Timestamp(re.search(r"start_timestamp = '([^']+)'", txt).group(1)) + pd.Timedelta(days=offset)
    if w not in _weather:
        d = pd.read_csv(paths[sid].split("smart_buildings")[0] + w)
        _weather[w] = d.set_index(pd.to_datetime(d["Time"], format="%Y%m%d-%H%M"))["TempC"]
    x = _weather[w]
    return float(x[(x.index >= st) & (x.index < st + pd.Timedelta(days=days))].mean())


_P = {}


def _paths():
    if not _P:
        _P.update(dict(core.scenario_paths(core.TRAIN_SETS)))
        _P.update(dict(core.scenario_paths("gen_hold")))
    return _P


def main():
    plt = _plt()
    have = {}
    for ch, rel in RUNS.items():
        d = core.ROOT / rel
        if (d / "traingap.json").exists() and (d / "evals_d7.jsonl").exists():
            gap = json.loads((d / "traingap.json").read_text(encoding="utf-8"))
            ev = [json.loads(l) for l in (d / "evals_d7.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            have[ch] = (gap, max(ev, key=lambda e: e["steps"]))
    if not have:
        print("no run with traingap.json yet")
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw=dict(width_ratios=[1.2, 1.4]))
    fig.suptitle("Training distribution vs held-out buildings (seed 0)", x=0.01, ha="left", fontsize=12)

    # (a) train distribution vs held-out, per chapter
    ax = axes[0]
    chs = sorted(have)
    w = 0.36
    for i, ch in enumerate(chs):
        gap, ev = have[ch]
        for j, (val, hatch) in enumerate([(gap["pct"], None), (ev["pct"], "//")]):
            x = i + (j - 0.5) * w
            ax.bar(x, val, width=w * 0.92, color=CH_COLOR[ch], alpha=1.0 if j == 0 else 0.55, hatch=hatch,
                   edgecolor="white", linewidth=2)
            ax.annotate(f"{val:+.0f}%", (x, val), xytext=(0, 4 if val >= 0 else -4), textcoords="offset points",
                        ha="center", va="bottom" if val >= 0 else "top", fontsize=9, color=INK)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=INK2, edgecolor="white", label="training distribution (24 windows)"),
                       Patch(facecolor=INK2, alpha=0.55, hatch="//", edgecolor="white", label="held-out (6 scenarios)")],
              loc="upper right", frameon=False, fontsize=8)
    ax.set_xticks(range(len(chs)))
    ax.set_xticklabels([LABEL[c].replace(". ", ".\n", 1) for c in chs], fontsize=8)
    ax.set_ylabel("% better than the base")
    ax.set_title("(a) Same policy, two test sets", loc="left", fontsize=10)
    ax.axhline(0, color=INK, lw=0.9)
    lo = min(min(have[c][0]["pct"], have[c][1]["pct"]) for c in chs)
    ax.set_ylim(min(-100, lo - 15), 60)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)

    # (b) chapter 2 per window / scenario vs outside temperature
    ax = axes[1]
    ch = 2 if 2 in have else chs[-1]
    gap, ev = have[ch]
    calib = {(r["sid"], r["offset"]): r for r in json.loads((STORY / "calib_pid_v2.json").read_text(encoding="utf-8"))["rows"]}
    xs, ys = [], []
    for r in gap["rows"]:
        b = calib[(r["sid"], r["offset"])]
        if b["score"] <= 1e-3:          # nearly free windows: a % of ~0 is noise
            continue
        xs.append(mean_temp(r["sid"], r["offset"], 2))
        ys.append((b["score"] - r["score"]) / b["score"] * 100)
    ax.scatter(xs, ys, s=64, color=CH_COLOR[ch], edgecolor="white", linewidth=2, zorder=3,
               label="training windows (2 days)")
    hx, hy, hl = [], [], []
    for sid, pct in ev["per_scenario"].items():
        hx.append(mean_temp(sid, 0, 7))
        hy.append(pct)
        hl.append(f"{_climate(sid)} {sid.split('/')[0].replace('building_', '')}")
    ax.scatter(hx, hy, s=70, marker="s", color=INK, edgecolor="white", linewidth=2, zorder=4,
               label="held-out scenarios (7 days)")
    fb = [i for i, t in enumerate(hl) if t.startswith("fairbanks")]
    for i, (x, y, t) in enumerate(zip(hx, hy, hl)):
        if t.startswith("minneapolis"):
            ax.annotate(t, (x, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    if fb:   # the two held-out Fairbanks buildings share the weather and land on top of each other
        ax.annotate("fairbanks, March (2 held-out buildings)", (hx[fb[0]], np.mean([hy[i] for i in fb])),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    k = int(np.argmin(xs))
    ax.annotate("Fairbanks, January (train building)", (xs[k], ys[k]), xytext=(8, 0), textcoords="offset points",
                va="center", fontsize=8, color=INK)
    _zero(ax, "base")
    ax.set_xlabel("mean outside temperature of the window (°C)")
    ax.set_ylabel("% better than the base")
    ax.set_title(f"(b) Chapter {ch}: colder is not the problem, the building is", loc="left", fontsize=10)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "traingap.png", dpi=110)
    print(FIGS / "traingap.png")


if __name__ == "__main__":
    main()
