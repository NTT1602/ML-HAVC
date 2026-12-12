"""Figures + summary for the RL study -> runs/rlstudy/report/ (PNG + CSV of the plotted numbers + summary.md).

    python -m rlstudy.report

Works on whatever has finished so far (missing runs are skipped).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from rlstudy import core

R = core.ROOT / "runs" / "rlstudy"
OUT = R / "report"
DAYS = 7

ALGOS = ("sac", "td3", "tqc", "ddpg", "dqn", "ppo", "a2c", "trpo", "rppo", "cma", "rs", "ars")
FAMILY = {"sac": "off-policy", "td3": "off-policy", "tqc": "off-policy", "ddpg": "off-policy", "dqn": "off-policy",
          "ppo": "on-policy", "a2c": "on-policy", "trpo": "on-policy", "rppo": "on-policy",
          "cma": "evolution", "rs": "evolution", "ars": "evolution"}
FAM_ORDER = ("on-policy", "off-policy", "evolution")
LABEL = {"sac": "SAC", "td3": "TD3", "tqc": "TQC", "ddpg": "DDPG", "dqn": "DQN", "ppo": "PPO", "a2c": "A2C",
         "trpo": "TRPO", "rppo": "RecurrentPPO", "cma": "CMA-ES (paired)", "rs": "Random search (paired)", "ars": "ARS"}
BASE_LABEL = {"pid": "pid_water (starter kit)", "wu": "Wu adaptive", "ctrlx": "CtrlX", "apex": "ApexCrown"}

# reference categorical palette, fixed order (dataviz skill, references/palette.md)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FAM_COLOR = {"on-policy": C[0], "off-policy": C[1], "evolution": C[2]}
# one fixed colour per algorithm (colour follows the entity); colours repeat only across family panels
ALGO_COLOR = {"sac": C[0], "ppo": C[1], "cma": C[2], "dqn": C[3], "td3": C[4], "a2c": C[5], "ars": C[6], "tqc": C[7],
              "trpo": C[0], "rs": C[1], "rppo": C[3], "ddpg": C[5]}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

# Versions of the training environment (one change each; experiment folders get the suffix).
#   v1  stream whole 30-day scenarios                         (zoo_pid/, base_<b>/)
#   v2  new random scenario + start offset every 2 days       (zoo_pid_v2/, base_<b>_v2/)
# CMA-ES / random search never use that environment (they draw their own windows), so their runs
# in zoo_pid/ are shown with both versions.
VERSIONS = {"": "v1", "_v2": "v2"}
VERSION_NOTE = {"": "v1: training streams whole 30-day scenarios",
                "_v2": "v2: new random scenario + start every 2 days"}
ES_ALGOS = ("cma", "rs")


def version_of(exp):
    return "v2" if exp.endswith("_v2") else "v1"


def zoo_runs(runs, tag):
    own = [r for r in runs if r["exp"] == "zoo_pid" + tag]
    if tag:
        have = {r["algo"] for r in own}
        own += [r for r in runs if r["exp"] == "zoo_pid" and r["algo"] in ES_ALGOS and r["algo"] not in have]
    return own


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "savefig.dpi": 150, "savefig.bbox": "tight"})
    return plt


def _csv(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _jsonl(p):
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_run(d: Path):
    if not (d / "config.json").exists():
        return None
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    algo = cfg.get("algo") or cfg.get("mode")
    run = dict(dir=d, algo=algo, base=cfg["base"], cfg=cfg, done=(d / "done.json").exists())
    if run["done"]:
        run["done_info"] = json.loads((d / "done.json").read_text(encoding="utf-8"))
    run["evals"] = sorted(_jsonl(d / f"evals_d{DAYS}.jsonl"), key=lambda r: r["steps"])
    run["final"] = run["evals"][-1] if run["evals"] else None
    prog = []
    if (d / "progress.csv").exists():
        with open(d / "progress.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                prog.append((int(row["timesteps"]), float(row["score"])))
    run["progress"] = prog
    run["es_log"] = _jsonl(d / "log.jsonl")
    tr = d / f"trace_last_d{DAYS}.json"
    run["trace"] = json.loads(tr.read_text(encoding="utf-8")) if tr.exists() else None
    return run


def load_all():
    runs = []
    for exp in sorted(R.glob("*")):
        if not exp.is_dir() or exp.name in ("ref", "fixed", "report", "tmp", "_smoke"):
            continue
        for d in sorted(exp.glob("*_s*")):
            r = load_run(d)
            if r:
                r["exp"] = exp.name
                runs.append(r)
    refs = {}
    for f in (R / "ref").glob(f"*_d{DAYS}.json"):
        x = json.loads(f.read_text(encoding="utf-8"))
        refs[x["base"]] = x
    fixed = {}
    for f in (R / "fixed").glob(f"*_d{DAYS}.json"):
        fixed[f.stem] = json.loads(f.read_text(encoding="utf-8"))
    return runs, refs, fixed


# --------------------------------------------------------------------------- figures
def fig_zoo_final(zoo, fixed, tag=""):
    plt = _plt()
    rows = [r for r in zoo if r["final"]]
    if not rows:
        return None
    rows.sort(key=lambda r: r["final"]["pct"])
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1.4))
    y = np.arange(len(rows))
    for i, r in enumerate(rows):
        fam = FAMILY.get(r["algo"], "evolution")
        ax.barh(i, r["final"]["pct"], height=0.55, color=FAM_COLOR[fam], zorder=2)
        per = list(r["final"]["per_scenario"].values())
        ax.scatter(per, [i] * len(per), s=14, color=INK2, zorder=3, linewidths=0)
        ax.annotate(f"{r['final']['pct']:+.1f}%", (max([r["final"]["pct"], 0] + per), i), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [LABEL.get(r["algo"], r["algo"]) for r in rows])
    ax.axvline(0, color=INK, lw=0.8)
    rule = fixed.get(f"pid_rule_preheat_d{DAYS}")
    if rule:
        ax.axvline(rule["pct"], color=INK2, lw=1, ls="--")
        ax.annotate(f"hand rule (no learning) {rule['pct']:+.1f}%", (rule["pct"], len(rows) - 0.4), xytext=(3, 0),
                    textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xlabel("held-out improvement over pid_water, % (bars = pooled, dots = each of 6 scenarios)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAM_COLOR[f]) for f in FAM_ORDER]
    ax.legend(handles, FAM_ORDER, loc="lower right", fontsize=8)
    ax.set_title("Same interface, same budget: what each algorithm adds to pid_water"
                 + ("\n[" + VERSION_NOTE[tag] + "]" if tag else ""), loc="left", fontsize=10)
    fig.savefig(OUT / f"fig1_zoo_final{tag}.png")
    plt.close(fig)
    _csv(f"fig1_zoo_final{tag}.csv", ["algo", "family", "pct_pooled", "score", "base_score"] + list(core.EVAL6),
         [[r["algo"], FAMILY.get(r["algo"]), r["final"]["pct"], r["final"]["score"], r["final"]["ref_score"]]
          + [r["final"]["per_scenario"].get(s, "") for s in core.EVAL6] for r in rows])
    return f"fig1_zoo_final{tag}.png"


def fig_zoo_curves(zoo, tag=""):
    plt = _plt()
    fams = [f for f in FAM_ORDER if any(FAMILY.get(r["algo"]) == f and (r["evals"] or r["progress"] or r["es_log"]) for r in zoo)]
    if not fams:
        return None
    fig, axes = plt.subplots(2, len(fams), figsize=(4.2 * len(fams), 6.4), squeeze=False, sharex=True)
    out_rows = []
    for j, fam in enumerate(fams):
        members = [r for r in zoo if FAMILY.get(r["algo"]) == fam]
        for k, r in enumerate(members):
            col = ALGO_COLOR.get(r["algo"], C[k % len(C)])
            lab = LABEL.get(r["algo"], r["algo"])
            if r["evals"]:
                xs = [0] + [e["steps"] for e in r["evals"]]
                ys = [0.0] + [e["pct"] for e in r["evals"]]
                axes[0, j].plot(xs, ys, color=col, lw=2, marker="o", ms=5, label=lab)
                out_rows += [[r["algo"], "heldout_pct", x, yv] for x, yv in zip(xs, ys)]
            if r["progress"]:
                t = np.array([p[0] for p in r["progress"]], float)
                s = np.array([p[1] for p in r["progress"]], float) * 100
                w = max(5, len(s) // 12)
                if len(s) >= w:
                    sm = np.convolve(s, np.ones(w) / w, mode="valid")
                    axes[1, j].plot(t[w - 1:], sm, color=col, lw=2, label=lab)
                    out_rows += [[r["algo"], "train_score_x100", x, yv] for x, yv in zip(t[w - 1:], sm)]
            elif r["es_log"]:
                xs = [g["used"] for g in r["es_log"]]
                ys = [-min(g["fits"]) * 100 for g in r["es_log"]]
                axes[1, j].plot(xs, ys, color=col, lw=1, marker=".", ms=6, label=lab + " (best candidate vs base, %)")
                out_rows += [[r["algo"], "es_best_cand_pct", x, yv] for x, yv in zip(xs, ys)]
        axes[0, j].axhline(0, color=INK, lw=0.8)
        axes[0, j].set_title(fam, loc="left", fontsize=10)
        axes[0, j].legend(fontsize=8)
        axes[1, j].legend(fontsize=7)
        axes[1, j].set_xlabel("training decisions (hours of building)")
    axes[0, 0].set_ylabel("held-out % better than base")
    axes[1, 0].set_ylabel("training: mean |reward|/step x100\n(moving avg, with exploration; lower = better)")
    fig.suptitle("Learning curves on pid_water (top: deterministic policy on unseen buildings)"
                 + (f"  [{VERSION_NOTE[tag]}]" if tag else ""), x=0.01, ha="left", fontsize=10)
    fig.savefig(OUT / f"fig2_zoo_curves{tag}.png")
    plt.close(fig)
    _csv(f"fig2_zoo_curves{tag}.csv", ["algo", "series", "decisions", "value"], out_rows)
    return f"fig2_zoo_curves{tag}.png"


def fig_components(zoo, refs, fixed, tag=""):
    plt = _plt()
    if "pid" not in refs:
        return None
    entries = [("pid_water (u=0)", refs["pid"]["comfort"], refs["pid"]["energy"], refs["pid"]["carbon"])]
    rule = fixed.get(f"pid_rule_preheat_d{DAYS}")
    if rule:
        entries.append(("hand rule", rule["comfort"], rule["energy"], rule["carbon"]))
    for r in sorted([r for r in zoo if r["final"]], key=lambda r: -r["final"]["pct"]):
        f = r["final"]
        entries.append((LABEL.get(r["algo"], r["algo"]), f["comfort"], f["energy"], f["carbon"]))
    fig, ax = plt.subplots(figsize=(7.5, 0.4 * len(entries) + 1.3))
    names = ["comfort", "energy", "carbon"]
    for i, (lab, c, e, k) in enumerate(entries):
        left = 0.0
        for j, v in enumerate((-c, -e, -k)):
            ax.barh(i, v * 100, left=left, height=0.55, color=C[j], edgecolor="white", linewidth=1, zorder=2)
            left += v * 100
        ax.annotate(f"{left:.2f}", (left, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set_yticks(range(len(entries)), [x[0] for x in entries])
    ax.invert_yaxis()
    ax.set_xlabel("loss per 5-min step x100 (= score x100), held-out 6 scenarios x 7 days")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=C[j]) for j in range(3)], names, loc="lower left",
              bbox_to_anchor=(0, 1.0), ncol=3, fontsize=8)
    ax.set_title("Where the gain comes from: comfort vs energy vs carbon" + (f"  [{VERSION_NOTE[tag]}]" if tag else ""),
                 loc="left", fontsize=10, pad=22)
    fig.savefig(OUT / f"fig3_components{tag}.png")
    plt.close(fig)
    _csv(f"fig3_components{tag}.csv", ["policy", "comfort", "energy", "carbon"], [list(x) for x in entries])
    return f"fig3_components{tag}.png"


def _u_by_hour(trace, workday_only=True):
    acc = np.zeros((24, 3))
    cnt = np.zeros(24)
    for sc in trace:
        for h in sc.get("hours", []):
            f = h["f"]
            if workday_only and f[2] < 0.5:
                continue
            hour = int(round((math.atan2(f[0], f[1]) / (2 * math.pi) * 24) % 24)) % 24
            acc[hour] += np.asarray(h["u"]) * core.SCALE
            cnt[hour] += 1
    return acc / np.maximum(cnt[:, None], 1)


def fig_learned(zoo, tag=""):
    plt = _plt()
    rows = [r for r in zoo if r["trace"] and r["final"]]
    if not rows:
        return None
    rows = sorted(rows, key=lambda r: -r["final"]["pct"])[:4]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharex=True)
    titles = ["lower band edge offset (K)", "upper band edge offset (K)", "hot-water offset (K)"]
    out_rows = []
    for k, r in enumerate(rows):
        u = _u_by_hour(r["trace"])
        for d in range(3):
            axes[d].plot(range(24), u[:, d], color=ALGO_COLOR.get(r["algo"], C[k]), lw=2, label=LABEL.get(r["algo"], r["algo"]))
        out_rows += [[r["algo"], h, *u[h]] for h in range(24)]
    for d in range(3):
        axes[d].axhline(0, color=INK, lw=0.8)
        axes[d].set_title(titles[d], loc="left", fontsize=10)
        axes[d].set_xlabel("hour of day (workdays)")
        axes[d].set_xticks(range(0, 25, 3))
    axes[0].axvspan(6, 19, color=GRID, alpha=0.5, lw=0)
    axes[0].legend(fontsize=8)
    fig.suptitle("What the learned policies do (best 4, held-out, mean by hour; shaded = occupied hours)"
                 + (f"  [{VERSION_NOTE[tag]}]" if tag else ""), x=0.01, ha="left", fontsize=10)
    fig.savefig(OUT / f"fig4_learned_u{tag}.png")
    plt.close(fig)
    _csv(f"fig4_learned_u{tag}.csv", ["algo", "hour", "low_K", "high_K", "water_K"], out_rows)
    return f"fig4_learned_u{tag}.png"


def fig_base_strength(runs, refs, tag=""):
    plt = _plt()
    bases = [b for b in core.BASES if b in refs]
    runs = [r for r in runs if r["exp"] in ("zoo_pid" + tag, f"base_{r['base']}" + tag)]
    algos = [a for a in ("sac", "ppo") if any(r["algo"] == a and r["final"] for r in runs)]
    if len(bases) < 2 or not algos:
        return None
    best = {}
    for r in runs:
        if r["final"] and r["algo"] in algos:
            best[(r["base"], r["algo"])] = r["final"]["pct"]
    bases.sort(key=lambda b: -refs[b]["score"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True, gridspec_kw=dict(width_ratios=[1, 1.4], wspace=0.08))
    a1.barh(range(len(bases)), [refs[b]["score"] * 100 for b in bases], height=0.55, color=INK2, zorder=2)
    for i, b in enumerate(bases):
        a1.annotate(f"{refs[b]['score']:.5f}", (refs[b]["score"] * 100, i), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8)
    a1.set_yticks(range(len(bases)), [BASE_LABEL[b] for b in bases])
    a1.invert_yaxis()
    a1.set_xlim(0, max(refs[b]["score"] for b in bases) * 100 * 1.3)
    a1.set_xlabel("base score x100 (lower = stronger base)")
    a1.set_title("How strong is the base?", loc="left", fontsize=10)
    w = 0.38
    rows = []
    for k, al in enumerate(algos):
        vals = [best.get((b, al), np.nan) for b in bases]
        a2.barh(np.arange(len(bases)) + (k - (len(algos) - 1) / 2) * w, vals, height=w * 0.9, color=ALGO_COLOR[al],
                label=LABEL[al], zorder=2)
        for i, v in enumerate(vals):
            if np.isfinite(v):
                a2.annotate(f"{v:+.2f}%", (max(v, 0), i + (k - (len(algos) - 1) / 2) * w), xytext=(4, 0),
                            textcoords="offset points", va="center", fontsize=8)
        rows += [[b, al, refs[b]["score"], v] for b, v in zip(bases, vals)]
    a2.tick_params(axis="y", left=False)
    a2.axvline(0, color=INK, lw=0.8)
    a2.set_xlabel("held-out % better than its own base")
    a2.legend(fontsize=8, loc="lower right")
    a2.set_title("What the same RL adds on top of it" + (f"  [{VERSION_NOTE[tag]}]" if tag else ""), loc="left", fontsize=10)
    fig.savefig(OUT / f"fig5_base_strength{tag}.png")
    plt.close(fig)
    _csv(f"fig5_base_strength{tag}.csv", ["base", "algo", "base_score", "pct_vs_base"], rows)
    return f"fig5_base_strength{tag}.png"


def load_pure():
    """Experiments D (pure RL) and E (imitation + RL), all on building_train_1/atlanta_2."""
    P, I = R / "pure", R / "imitate"
    lad = P / f"ladder_d{DAYS}.json"
    ladder = json.loads(lad.read_text(encoding="utf-8")) if lad.exists() else {}
    runs = {}
    for d in sorted(list(P.glob("*_s*")) + list(I.glob("bc_*")) + list(I.glob("bcppo_*"))):
        ev = sorted(_jsonl(d / f"evals_d{DAYS}.jsonl"), key=lambda r: r["steps"])
        if ev:
            runs[d.name] = ev
    holds = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in I.glob(f"hold_*_d{DAYS}.json")}
    return ladder, runs, holds


def fig_pure(ladder, runs, holds):
    plt = _plt()
    if not ladder and not runs:
        return None, []
    entries = []  # (label, score, learned?)
    names = {"midrange": "no controller (all commands mid-range)", "base_pid": "pid_water", "base_wu": "Wu adaptive",
             "base_ctrlx": "CtrlX", "base_apex": "ApexCrown"}
    for k, r in ladder.items():
        entries.append((names.get(k, k), r["score"], False))
    for k, r in holds.items():
        entries.append((f"{k.split('_')[1]} teacher, command held 1 h", r["score"], False))
    pretty = {"sac_s0": "pure RL: SAC from scratch", "ppo_s0": "pure RL: PPO from scratch",
              "bc_ctrlx": "imitation only (clone of CtrlX)", "bcppo_ctrlx_s0": "imitation + PPO fine-tune"}
    for k, ev in runs.items():
        entries.append((pretty.get(k, k), ev[-1]["score"], True))
    entries.sort(key=lambda e: e[1])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 0.38 * len(entries) + 1.6), gridspec_kw=dict(width_ratios=[1.3, 1]))
    for i, (lab, sc, learned) in enumerate(entries):
        a1.barh(i, sc * 100, height=0.55, color=C[0] if learned else INK2, zorder=2)
        a1.annotate(f"{sc:.4f}", (sc * 100, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
    a1.set_yticks(range(len(entries)), [e[0] for e in entries])
    a1.invert_yaxis()
    hi = max(e[1] for e in entries) / max(min(e[1] for e in entries), 1e-9)
    if hi > 20:
        a1.set_xscale("log")
    a1.set_xlabel("score x100 on building_train_1/atlanta_2, 7 days (lower = better)")
    a1.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (INK2, C[0])], ["no learning", "learned"], loc="lower left",
              bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
    a1.set_title("No base controller: how far does RL get?", loc="left", fontsize=10, pad=22)
    rows = []
    for k, ev in runs.items():
        xs, ys = [e["steps"] for e in ev], [e["score"] * 100 for e in ev]
        col = {"sac_s0": C[0], "ppo_s0": C[1], "bc_ctrlx": C[3], "bcppo_ctrlx_s0": C[5]}.get(k, C[6])
        a2.plot(xs, ys, marker="o", ms=5, lw=2, color=col, label=pretty.get(k, k))
        rows += [[k, x, y] for x, y in zip(xs, ys)]
    for k, lab in (("base_pid", "pid_water"), ("base_ctrlx", "CtrlX")):
        if k in ladder:
            a2.axhline(ladder[k]["score"] * 100, color=INK2, lw=1, ls="--")
            a2.annotate(lab, (0.01, ladder[k]["score"] * 100), xycoords=("axes fraction", "data"), xytext=(0, 3),
                        textcoords="offset points", fontsize=8, color=INK2)
    a2.set_xlabel("training decisions")
    a2.set_ylabel("score x100 (held-out strip)")
    a2.legend(fontsize=8)
    a2.set_title("Learning curves", loc="left", fontsize=10)
    fig.savefig(OUT / "fig6_pure_imitation.png")
    plt.close(fig)
    _csv("fig6_pure_imitation.csv", ["policy", "score", "learned"], [list(e) for e in entries])
    return "fig6_pure_imitation.png", entries


def fig_versions(runs):
    """v1 vs v2 of the training environment, same algorithm, same budget, same held-out bench."""
    plt = _plt()
    v1 = {r["algo"]: r for r in runs if r["exp"] == "zoo_pid" and r["final"] and r["algo"] not in ES_ALGOS}
    v2 = {r["algo"]: r for r in runs if r["exp"] == "zoo_pid_v2" and r["final"]}
    algos = [a for a in ALGOS if a in v1 and a in v2]
    if not algos:
        return None
    fig, ax = plt.subplots(figsize=(8, 0.9 * len(algos) + 1.6))
    cold = [s for s in core.EVAL6 if "fairbanks" in s or "minneapolis" in s]
    rows = []
    for i, al in enumerate(algos):
        for k, (ver, r, col) in enumerate((("v1", v1[al], INK2), ("v2", v2[al], C[0]))):
            y = i + (k - 0.5) * 0.38
            pct = r["final"]["pct"]
            ax.barh(y, pct, height=0.34, color=col, zorder=2)
            for sname, v in r["final"]["per_scenario"].items():
                ax.scatter([v], [y], s=18, zorder=3, color=INK if sname in cold else "white", edgecolors=INK, linewidths=0.8)
            per = list(r["final"]["per_scenario"].values())
            ax.annotate(f"{ver} {pct:+.1f}%", (max([pct, 0] + per), y), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
            rows.append([al, ver, pct] + [r["final"]["per_scenario"].get(sn, "") for sn in core.EVAL6])
    ax.set_yticks(range(len(algos)), [LABEL.get(a, a) for a in algos])
    ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("held-out % better than pid_water (bar = pooled; filled dot = cold scenario, open dot = warm)")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=INK2), plt.Rectangle((0, 0), 1, 1, color=C[0])],
              [VERSION_NOTE[""], VERSION_NOTE["_v2"]], loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, ncol=1)
    ax.set_title("One change: how training scenarios are drawn", loc="left", fontsize=10, pad=34)
    fig.savefig(OUT / "fig7_versions.png")
    plt.close(fig)
    _csv("fig7_versions.csv", ["algo", "version", "pct_pooled"] + list(core.EVAL6), rows)
    return "fig7_versions.png"


CLIMATES = ("atlanta", "denver", "fairbanks", "minneapolis", "phoenix", "singapore")
CLIMATE_COLOR = dict(zip(CLIMATES, (C[0], C[1], C[2], C[6], C[3], C[4])))


def _climate(sid):
    return sid.split("/")[1].split("_")[0] if "/" in sid else "?"


def training_days_by_climate(d):
    """Training days per climate, from progress.csv (one row per finished 24 h episode)."""
    cnt = {}
    if (d / "progress.csv").exists():
        with open(d / "progress.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                c = _climate(row["sid"])
                cnt[c] = cnt.get(c, 0) + 1
    return cnt


def fig_coverage(runs):
    plt = _plt()
    rows = [r for r in runs if r["progress"] and (r["exp"].startswith("zoo_pid") or r["exp"].startswith("base_"))]
    if not rows:
        return None
    rows.sort(key=lambda r: (version_of(r["exp"]), r["exp"], r["algo"]))
    entries = [("held-out bench (6 scenarios)", {c: sum(_climate(s) == c for s in core.EVAL6) for c in CLIMATES}, True)]
    for r in rows:
        cnt = training_days_by_climate(r["dir"])
        n = {}
        with open(r["dir"] / "progress.csv", encoding="utf-8") as f:
            n = {row["sid"] for row in csv.DictReader(f)}
        entries.append((f"{version_of(r['exp'])}  {LABEL.get(r['algo'], r['algo'])} on {r['base']}  ({len(n)} windows)", cnt, False))
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(entries) + 1.5))
    out = []
    for i, (lab, cnt, ref) in enumerate(entries):
        tot = max(sum(cnt.values()), 1)
        left = 0.0
        for c in CLIMATES:
            w = 100.0 * cnt.get(c, 0) / tot
            if w:
                ax.barh(i, w, left=left, height=0.6, color=CLIMATE_COLOR[c], edgecolor="white", linewidth=1, zorder=2,
                        hatch="//" if ref else None)
            left += w
        out.append([lab] + [cnt.get(c, 0) for c in CLIMATES])
    ax.set_yticks(range(len(entries)), [e[0] for e in entries])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of training days by climate, % (top row: what the held-out bench contains)")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=CLIMATE_COLOR[c]) for c in CLIMATES], CLIMATES, loc="lower left",
              bbox_to_anchor=(0, 1.0), ncol=6, fontsize=8)
    ax.set_title("What the agent actually trained on", loc="left", fontsize=10, pad=22)
    fig.savefig(OUT / "fig8_coverage.png")
    plt.close(fig)
    _csv("fig8_coverage.csv", ["run"] + list(CLIMATES), out)
    return "fig8_coverage.png"


# --------------------------------------------------------------------------- summary
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs, refs, fixed = load_all()
    tags = [""] + (["_v2"] if any(version_of(r["exp"]) == "v2" for r in runs) else [])
    ladder, pruns, holds = load_pure()
    f6, pure_entries = fig_pure(ladder, pruns, holds)
    figs = []
    for tag in tags:
        zoo = zoo_runs(runs, tag)
        figs += [fig_zoo_final(zoo, fixed, tag), fig_zoo_curves(zoo, tag), fig_components(zoo, refs, fixed, tag),
                 fig_learned(zoo, tag), fig_base_strength(runs, refs, tag)]
    figs += [f6, fig_versions(runs), fig_coverage(runs)]
    figs = [f for f in figs if f]
    L = ["# Nghiên cứu RL — RL đóng góp được bao nhiêu\n",
         f"Bench: 6 kịch bản held-out (`rlstudy.core.EVAL6`) x {DAYS} ngày từ đầu episode; mỗi policy so với chính base của nó (u = 0) trên cùng kịch bản. "
         "% tốt hơn = (điểm base − điểm policy) / điểm base, gộp mọi bước.\n",
         "Phiên bản môi trường train (mỗi bản đúng một thay đổi): "
         + "; ".join(f"**{VERSIONS[t]}** = {VERSION_NOTE[t].split(': ', 1)[1]}" for t in VERSIONS)
         + ". CMA-ES / random search tự bốc cửa sổ train nên không phụ thuộc phiên bản.\n",
         "## Mốc (base, u = 0)\n", "| Base | Điểm (thấp = tốt) | comfort | energy | carbon |", "|---|---|---|---|---|"]
    for b in core.BASES:
        if b in refs:
            x = refs[b]
            L.append(f"| {BASE_LABEL[b]} | {x['score']:.5f} | {-x['comfort']:.5f} | {-x['energy']:.5f} | {-x['carbon']:.5f} |")
    if fixed:
        L += ["", "Chính sách cố định (không học):", ""]
        for k, x in sorted(fixed.items()):
            L.append(f"- `{k}`: {x['pct']:+.2f}% so với base (điểm {x['score']:.5f})")
    L += ["", "## Thuật toán (base pid_water, cùng giao diện, cùng ngân sách)\n",
          "| Bản | Thuật toán | Họ | Quyết định đã dùng | Phút train | Held-out % (50% ngân sách) | Held-out % (cuối) | Thắng/6 kịch bản |",
          "|---|---|---|---|---|---|---|---|"]
    for tag in tags:
        zoo = [r for r in runs if r["exp"] == "zoo_pid" + tag]
        for r in sorted(zoo, key=lambda r: -(r["final"]["pct"] if r["final"] else -1e9)):
            ev = r["evals"]
            mid = f"{ev[0]['pct']:+.2f}%" if len(ev) > 1 else "–"
            fin = f"{ev[-1]['pct']:+.2f}%" if ev else "chưa chấm"
            wins = f"{sum(v > 0 for v in ev[-1]['per_scenario'].values())}/{len(ev[-1]['per_scenario'])}" if ev else "–"
            mins = f"{r['done_info']['minutes']:.0f}" if r["done"] else "chưa xong"
            used = r["done_info"].get("steps", "") if r["done"] else ""
            ver = "–" if r["algo"] in ES_ALGOS else VERSIONS[tag]
            L.append(f"| {ver} | {LABEL.get(r['algo'], r['algo'])} | {FAMILY.get(r['algo'])} | {used} | {mins} | {mid} | {fin} | {wins} |")
    other = [r for r in runs if r["exp"].startswith("base_")]
    if other:
        L += ["", "## Cùng một RL trên các base mạnh dần\n", "| Bản | Base | Thuật toán | Held-out % so với base | Thắng/6 |", "|---|---|---|---|---|"]
        for r in sorted(other, key=lambda r: (version_of(r["exp"]), core.BASES.index(r["base"]), r["algo"])):
            ev = r["evals"]
            fin = f"{ev[-1]['pct']:+.2f}%" if ev else "chưa chấm"
            wins = f"{sum(v > 0 for v in ev[-1]['per_scenario'].values())}/6" if ev else "–"
            L.append(f"| {version_of(r['exp'])} | {BASE_LABEL[r['base']]} | {LABEL.get(r['algo'])} | {fin} | {wins} |")
    cov = [r for r in runs if r["progress"]]
    if cov:
        L += ["", "## Agent đã thực sự train trên những gì (số ngày theo khí hậu)\n",
              "| Bản | Run | " + " | ".join(CLIMATES) + " |", "|---|---|" + "---|" * len(CLIMATES)]
        for r in sorted(cov, key=lambda r: (version_of(r["exp"]), r["exp"], r["algo"])):
            cnt = training_days_by_climate(r["dir"])
            L.append(f"| {version_of(r['exp'])} | {r['exp']}/{r['algo']} | " + " | ".join(str(cnt.get(c, 0)) for c in CLIMATES) + " |")
    if pure_entries:
        L += ["", "## Không có base: RL thuần và bắt chước + RL (building_train_1/atlanta_2, 7 ngày)", "",
              "| Chính sách | Điểm (thấp = tốt) | Có học? |", "|---|---|---|"]
        L += [f"| {lab} | {sc:.5f} | {'có' if learned else 'không'} |" for lab, sc, learned in pure_entries]
    L += ["", "## Hình", ""] + [f"![{f}]({f})" for f in figs]
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[report] {len(runs)} runs, {len(figs)} figures -> {OUT / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
