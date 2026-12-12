"""Direction 1 driver & report generator: Contextual Uncertainty-Gated Residual SAC (UGR-SAC) & Data Scaling.

Stages (each resumable via done.json / eval_done_*.json; never overwrites earlier chapters):
    m1_s0, m1_s1, m1_s2   Plain SAC + ContextV2 + 5-day window + 16k + hold-b8 (21 buildings)
    m2_s0, m2_s1, m2_s2   UGR-SAC (K=5 Huber LCB + zero-init actor + OOD gate) on 21 buildings (= S2)
    s1_s0, s1_s1, s1_s2   UGR-SAC on dev30 only (5 buildings, excluding b8) -- Data Scaling S1
    hbde_sN, wu_sN        UGR-SAC on the hbd_e / wu bases (dev30)
    wusac_sN              plain SAC on wu, same config as wu_sN without the UGR flags

    python -u -m rlstudy.dir1_runner --stages m1_s0,m2_s0 --n-envs 4 --eval-workers 4
    python -u -m rlstudy.dir1_runner --report-only
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from rlstudy import core

PY = sys.executable
OUT = core.ROOT / "runs" / "rlstudy" / "dir1_ugr"


def stage_spec(name: str, steps: int, n_envs: int):
    kind, s_str = name.rsplit("_s", 1)
    seed = int(s_str)
    base_args = [
        "--base", "pid", "--algo", "sac", "--steps", str(steps), "--n-envs", str(n_envs),
        "--seed", str(seed), "--ckpts", "4", "--resample-days", "5", "--prefill", "1000",
        "--context-v2", "--hold-b8",
    ]
    if kind == "m1":
        return dict(
            name=name, group="M1_ctx_sac", label="M1: SAC + ContextV2 (5d, 16k)",
            seed=seed, ugr=False, n_bldgs=21, base="pid",
            out=OUT / f"m1_ctx_sac_s{seed}",
            args=base_args + ["--train-sets", "dev30,gen_train", "--note", "dir1_m1_ctx_sac"],
        )
    if kind == "m2":
        return dict(
            name=name, group="M2_ugr_sac", label="M2: UGR-SAC (21 bldgs)",
            seed=seed, ugr=True, n_bldgs=21, base="pid",
            out=OUT / f"m2_ugr_sac_s{seed}",
            args=base_args + [
                "--train-sets", "dev30,gen_train", "--ugr",
                "--n-critics", "5", "--beta-actor", "1.0", "--beta-target", "1.0",
                "--huber-beta", "5.0", "--init-log-std", "-1.5", "--init-ent", "0.1",
                "--note", "dir1_m2_ugr_sac",
            ],
        )
    if kind == "s1":
        return dict(
            name=name, group="S1_ugr_5bldg", label="S1: UGR-SAC (5 bldgs)",
            seed=seed, ugr=True, n_bldgs=5, base="pid",
            out=OUT / f"s1_ugr_5bldg_s{seed}",
            args=base_args + [
                "--train-sets", "dev30", "--ugr",
                "--n-critics", "5", "--beta-actor", "1.0", "--beta-target", "1.0",
                "--huber-beta", "5.0", "--init-log-std", "-1.5", "--init-ent", "0.1",
                "--note", "dir1_s1_ugr_5bldg",
            ],
        )
    if kind == "hbde":
        h_args = [
            "--base", "hbd_e", "--algo", "sac", "--steps", str(steps), "--n-envs", str(n_envs),
            "--seed", str(seed), "--ckpts", "4", "--resample-days", "5", "--prefill", "1000",
            "--context-v2", "--hold-b8", "--train-sets", "dev30", "--ugr",
            "--n-critics", "5", "--beta-actor", "1.0", "--beta-target", "1.0",
            "--huber-beta", "1.0", "--init-log-std", "-1.5", "--init-ent", "0.05",
            "--note", "dir1_hbde_ugr_sac",
        ]
        return dict(
            name=name, group="hbde_ugr", label="UGR-SAC on sb13 (hbd_e)",
            seed=seed, ugr=True, n_bldgs=5, base="hbd_e",
            out=OUT / f"hbde_ugr_s{seed}",
            args=h_args,
        )
    if kind == "wu":
        w_args = [
            "--base", "wu", "--algo", "sac", "--steps", str(steps), "--n-envs", str(n_envs),
            "--seed", str(seed), "--ckpts", "4", "--resample-days", "5", "--prefill", "1000",
            "--context-v2", "--hold-b8", "--train-sets", "dev30", "--ugr",
            "--n-critics", "5", "--beta-actor", "1.0", "--beta-target", "1.0",
            "--huber-beta", "1.0", "--init-log-std", "-1.5", "--init-ent", "0.05",
            "--note", "dir1_wu_ugr_sac",
        ]
        return dict(
            name=name, group="wu_ugr", label="UGR-SAC on Wu (TransferPolicy)",
            seed=seed, ugr=True, n_bldgs=5, base="wu",
            out=OUT / f"wu_ugr_s{seed}",
            args=w_args,
        )
    if kind == "wusac":
        # plain-SAC control for wu_sN: identical config minus every UGR flag (K critics, LCB, zero-init, gate)
        ws_args = [
            "--base", "wu", "--algo", "sac", "--steps", str(steps), "--n-envs", str(n_envs),
            "--seed", str(seed), "--ckpts", "4", "--resample-days", "5", "--prefill", "1000",
            "--context-v2", "--hold-b8", "--train-sets", "dev30",
            "--note", "dir1_wu_plain_sac",
        ]
        return dict(
            name=name, group="wu_sac", label="Plain SAC on Wu (TransferPolicy)",
            seed=seed, ugr=False, n_bldgs=5, base="wu",
            out=OUT / f"wu_sac_s{seed}",
            args=ws_args,
        )
    raise ValueError(f"unknown stage {name!r}; expected m1_sN, m2_sN, s1_sN, hbde_sN, wu_sN, or wusac_sN")


def _run_cmd(cmd: list[str], log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[dir1] > {' '.join(cmd[2:])}", flush=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} > {' '.join(cmd)} ===\n")
        lf.flush()
        p = subprocess.Popen(cmd, cwd=str(core.ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"command exited with code {rc}: {' '.join(cmd)}")


def run_stage(spec: dict, eval_workers: int, eval_days: int):
    run_dir: Path = spec["out"]
    rel_out = str(run_dir.relative_to(core.ROOT))
    if not (run_dir / "done.json").exists():
        cmd = [PY, "-u", "-m", "rlstudy.train_sb3"] + spec["args"] + ["--out", rel_out]
        _run_cmd(cmd, run_dir / "train.log")
    else:
        print(f"[dir1] SKIP train {spec['name']} (done.json exists)", flush=True)

    # Evaluate on both EVAL6 and b8
    etas = (0.0, 1.0) if spec["ugr"] else (None,)
    for bench in ("eval6", "b8"):
        for eta in etas:
            sfx = ("" if bench == "eval6" else f"_{bench}") + ("" if eta is None else f"_eta{str(eta).replace('.', 'p')}")
            if (run_dir / f"eval_done_d{eval_days}{sfx}.json").exists():
                print(f"[dir1] SKIP eval {spec['name']} {bench} eta={eta}", flush=True)
                continue
            cmd = [
                PY, "-u", "-m", "rlstudy.evaluate", "ckpts",
                "--run", rel_out, "--set", bench, "--workers", str(eval_workers), "--days", str(eval_days),
            ]
            if eta is not None:
                cmd += ["--eta", str(eta)]
            _run_cmd(cmd, run_dir / f"eval{sfx}.log")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def build_report(eval_days: int = 7):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    curves = {}

    # Reference Ch4 seed 0 for direct comparison on EVAL6
    ch4_path = core.ROOT / "runs" / "rlstudy" / "story" / "ch4_prefill" / "sac_s0" / f"evals_d{eval_days}.jsonl"
    ch4_ev = _read_jsonl(ch4_path)
    if ch4_ev:
        last = ch4_ev[-1]
        curves["Ch4: prefill (8k, s0)"] = [(r["steps"], r["pct"]) for r in ch4_ev]
        rows.append(dict(
            run="ch4_prefill_s0", base="pid", group="M0_ch4", seed=0, n_bldgs=21, eta="none",
            steps=last["steps"], eval6_pct=last["pct"], eval6_score=last["score"], eval6_ref=last["ref_score"],
            b8_pct="", b8_score="", b8_ref="", eval6_wins=sum(v > 0 for v in last["per_scenario"].values()),
            b8_wins="", sigma_q_e6="", gate_e6="", sigma_q_b8="", gate_b8="",
        ))

    def _agg_diag(ev_row):
        rs = ev_row.get("rows", [])
        sigs = [r["sigma_q_mean"] for r in rs if "sigma_q_mean" in r]
        gates = [r["gate_mean"] for r in rs if "gate_mean" in r]
        return (float(np.mean(sigs)) if sigs else "", float(np.mean(gates)) if gates else "")

    for d in sorted(OUT.iterdir()):
        if not d.is_dir() or not (d / "config.json").exists():
            continue
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        base = str(cfg.get("base", "pid"))
        is_ugr = bool(cfg.get("ugr", False))
        seed = int(cfg.get("seed", 0))
        n_bldgs = 5 if cfg.get("train_sets") == "dev30" else 21
        group = d.name.rsplit("_s", 1)[0]
        etas = (0.0, 1.0) if is_ugr else (None,)
        for eta in etas:
            esfx = "" if eta is None else f"_eta{str(eta).replace('.', 'p')}"
            e6 = _read_jsonl(d / f"evals_d{eval_days}{esfx}.jsonl")
            b8 = _read_jsonl(d / f"evals_d{eval_days}_b8{esfx}.jsonl")
            if not e6:
                continue
            l6 = e6[-1]
            lb = b8[-1] if b8 else None
            sig6, g6 = _agg_diag(l6)
            sigb, gb = _agg_diag(lb) if lb else ("", "")
            lbl = f"{d.name}" + ("" if eta is None else f" (eta={eta:g})")
            if base == "pid":
                curves[lbl] = [(r["steps"], r["pct"]) for r in e6]
            rows.append(dict(
                run=d.name, base=base, group=group, seed=seed, n_bldgs=n_bldgs,
                eta="none" if eta is None else f"{eta:g}",
                steps=l6["steps"], eval6_pct=l6["pct"], eval6_score=l6["score"], eval6_ref=l6["ref_score"],
                b8_pct=lb["pct"] if lb else "", b8_score=lb["score"] if lb else "", b8_ref=lb["ref_score"] if lb else "",
                eval6_wins=sum(v > 0 for v in l6["per_scenario"].values()),
                b8_wins=sum(v > 0 for v in lb["per_scenario"].values()) if lb else "",
                sigma_q_e6=sig6, gate_e6=g6, sigma_q_b8=sigb, gate_b8=gb,
                per_e6=l6["per_scenario"], per_b8=lb["per_scenario"] if lb else {},
            ))

    if not rows:
        print("[dir1] no finished evaluations to report yet", flush=True)
        return

    csv_fields = ["run", "base", "group", "seed", "n_bldgs", "eta", "steps", "eval6_pct", "eval6_score", "eval6_ref",
                  "b8_pct", "b8_score", "b8_ref", "eval6_wins", "b8_wins", "sigma_q_e6", "gate_e6", "sigma_q_b8", "gate_b8"]
    sum_csv = OUT / "summary.csv"
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in csv_fields})

    # Plot main comparison figure (pid_water runs only, so bars stay on one base scale)
    pid_rows = [r for r in rows if r["base"] == "pid"]
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.9))

    # Panel A: EVAL6 learning curves across checkpoints
    for lbl, pts in curves.items():
        pts = sorted(pts)
        ax1.plot([p[0] / 1000.0 for p in pts], [p[1] for p in pts], "-o", markersize=4.5, linewidth=1.7, label=lbl)
    ax1.axhline(0.0, color="black", linestyle="--", linewidth=1.0, label="pid_water base (0%)")
    ax1.set_xlabel("Training decisions (×1000 hours)")
    ax1.set_ylabel("EVAL6 gain vs pid_water (%)")
    ax1.set_title("A. Held-out learning curve (EVAL6)")
    ax1.legend(fontsize=7.0, loc="lower right")
    ax1.grid(alpha=0.3)

    # Panel B: Final EVAL6 vs b8 bar comparison (aggregated by group + eta for multi-seed clarity)
    agg_order = [
        ("M0_ch4", "none", "Ch4\n(8k)"),
        ("m1_ctx_sac", "none", "M1\nCtx-SAC"),
        ("m2_ugr_sac", "0", "M2\nUGR-21\nη=0"),
        ("m2_ugr_sac", "1", "M2\nUGR-21\nη=1"),
        ("s1_ugr_5bldg", "0", "S1\nUGR-5\nη=0"),
        ("s1_ugr_5bldg", "1", "S1\nUGR-5\nη=1"),
    ]
    agg_items = []
    for grp, et, lbl in agg_order:
        sub = [r for r in pid_rows if r["group"] == grp and r["eta"] == et]
        if not sub:
            continue
        e6s = [float(r["eval6_pct"]) for r in sub]
        b8s = [float(r["b8_pct"]) for r in sub if r["b8_pct"] != ""]
        agg_items.append((lbl, e6s, b8s))
    xs = np.arange(len(agg_items))
    w = 0.36
    e6_m = [float(np.mean(x[1])) for x in agg_items]
    b8_m = [float(np.mean(x[2])) if x[2] else np.nan for x in agg_items]
    b1 = ax2.bar(xs - w / 2, e6_m, width=w, label="EVAL6 (6 scen)", color="#1f77b4")
    b2 = ax2.bar(xs + w / 2, np.nan_to_num(b8_m, nan=0.0), width=w, label="b8 (5 scen)", color="#ff7f0e")
    for i, (_, e6s, b8s) in enumerate(agg_items):
        if len(e6s) > 1:
            ax2.scatter([xs[i] - w / 2] * len(e6s), e6s, color="black", s=18, zorder=5)
        if len(b8s) > 1:
            ax2.scatter([xs[i] + w / 2] * len(b8s), b8s, color="black", s=18, zorder=5)
    ax2.axhline(0.0, color="black", linewidth=0.9)
    for bar, val, (_, e6s, _) in zip(b1, e6_m, agg_items):
        y_top = max([val] + e6s) if val >= 0 else min([val] + e6s)
        ax2.annotate(f"{val:+.1f}%", (bar.get_x() + bar.get_width() / 2, y_top),
                     textcoords="offset points", xytext=(0, 4 if val >= 0 else -11), ha="center", fontsize=7.5)
    for bar, val, (_, _, b8s) in zip(b2, b8_m, agg_items):
        if np.isfinite(val):
            y_top = max([val] + b8s) if val >= 0 else min([val] + b8s)
            ax2.annotate(f"{val:+.1f}%", (bar.get_x() + bar.get_width() / 2, y_top),
                         textcoords="offset points", xytext=(0, 4 if val >= 0 else -11), ha="center", fontsize=7.5)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([x[0] for x in agg_items], fontsize=7.8)
    all_pts = [v for _, e6s, b8s in agg_items for v in (e6s + b8s)]
    ax2.set_ylim(min(min(all_pts), 0.0) - 10.0, max(max(all_pts), 10.0) + 12.0)
    ax2.set_ylabel("Final gain vs pid_water (%)")
    ax2.set_title("B. Final held-out gain: EVAL6 vs b8 (dots = seeds)")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(axis="y", alpha=0.3)

    # Panel C: Per-scenario gain of best UGR-SAC run (S1 eta=1 if present, else best M2)
    s1_rows = [r for r in pid_rows if r["group"] == "s1_ugr_5bldg" and r["eta"] == "1"]
    m2_rows = [r for r in pid_rows if r["group"] == "m2_ugr_sac"]
    best_r = s1_rows[0] if s1_rows else (max(m2_rows, key=lambda r: float(r["eval6_pct"])) if m2_rows else pid_rows[-1])
    per_items = []
    for sid, v in sorted(best_r.get("per_e6", {}).items()):
        b, wt = sid.split("/")
        per_items.append((f"{b.replace('building_hold_', 'h')}/{wt}", v))
    for sid, v in sorted(best_r.get("per_b8", {}).items()):
        b, wt = sid.split("/")
        per_items.append((f"{b.replace('building_train_', 'b')}/{wt}", v))
    if per_items:
        ys = np.arange(len(per_items))
        vals = [p[1] for p in per_items]
        cols = ["#2ca02c" if v > 0 else "#d62728" for v in vals]
        ax3.barh(ys, vals, color=cols, edgecolor="black", linewidth=0.5)
        ax3.axvline(0.0, color="black", linewidth=0.8)
        for y, v in zip(ys, vals):
            ax3.annotate(f"{v:+.1f}%", (v, y), textcoords="offset points", xytext=(4 if v >= 0 else -4, 0),
                         va="center", ha="left" if v >= 0 else "right", fontsize=8)
        ax3.set_yticks(ys)
        ax3.set_yticklabels([p[0] for p in per_items], fontsize=8)
        ax3.invert_yaxis()
        ax3.set_xlim(min(min(vals), 0.0) - 18.0, max(max(vals), 0.0) + 18.0)
        ax3.set_xlabel("% gain vs pid_water")
        ax3.set_title(f"C. Per-scenario: {best_r['run']} (η={best_r['eta']})")
        ax3.grid(axis="x", alpha=0.3)

    fig.suptitle("Direction 1: Contextual Uncertainty-Gated Residual SAC (UGR-SAC) vs pid_water", fontsize=11)
    fig.tight_layout()
    png_path = OUT / "fig_dir1_ablation.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    # Second figure: Mechanism of the uncertainty gate (Observation 1) (OOD uncertainty gating + component breakdown)
    m2_dir = OUT / "m2_ugr_sac_s0"
    if (m2_dir / f"evals_d{eval_days}_eta0p0.jsonl").exists() and (m2_dir / f"evals_d{eval_days}_eta1p0.jsonl").exists():
        e0 = _read_jsonl(m2_dir / f"evals_d{eval_days}_eta0p0.jsonl")
        e1 = _read_jsonl(m2_dir / f"evals_d{eval_days}_eta1p0.jsonl")
        b1 = _read_jsonl(m2_dir / f"evals_d{eval_days}_b8_eta1p0.jsonl")
        mech_rows = []
        for r in e1[-1]["rows"]:
            mech_rows.append(dict(set="EVAL6", sid=r["sid"], sigma_q=r["sigma_q_mean"], gate=r["gate_mean"],
                                  pct=e1[-1]["per_scenario"][r["sid"]]))
        if b1:
            for r in b1[-1]["rows"]:
                mech_rows.append(dict(set="b8", sid=r["sid"], sigma_q=r["sigma_q_mean"], gate=r["gate_mean"],
                                      pct=b1[-1]["per_scenario"][r["sid"]]))
        mech_csv = OUT / "mechanism_ood.csv"
        with open(mech_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["set", "sid", "sigma_q", "gate", "pct"])
            w.writeheader()
            w.writerows(mech_rows)

        fig, (mx1, mx2, mx3) = plt.subplots(1, 3, figsize=(15.5, 4.7))
        # (a) Gating effect across M2 checkpoints
        stps = [r["steps"] / 1000.0 for r in e0]
        mx1.plot(stps, [r["pct"] for r in e0], "--s", color="#d62728", linewidth=1.8, label="M2 UGR-SAC (η=0, no gate)")
        mx1.plot(stps, [r["pct"] for r in e1], "-o", color="#2ca02c", linewidth=2.0, label="M2 UGR-SAC (η=1, OOD gate)")
        mx1.fill_between(stps, [r["pct"] for r in e0], [r["pct"] for r in e1], color="#2ca02c", alpha=0.14, label="gain from the gate")
        mx1.axhline(0.0, color="black", linestyle=":", linewidth=1.0)
        mx1.set_xlabel("Training decisions (×1000 hours)")
        mx1.set_ylabel("EVAL6 gain vs pid_water (%)")
        mx1.set_title("(a) OOD gate effect across training (M2)")
        mx1.legend(fontsize=8, loc="lower right")
        mx1.grid(alpha=0.3)

        # (b) Per-scenario sigma_Q vs gate delta(s) on M2 @ 16k
        mlabs = [r["sid"].replace("building_hold_", "h").replace("building_train_", "b") for r in mech_rows]
        ys = np.arange(len(mech_rows))
        mx2.barh(ys, [r["sigma_q"] for r in mech_rows], color=["#1f77b4" if r["set"] == "EVAL6" else "#ff7f0e" for r in mech_rows], alpha=0.85)
        mx2.set_yticks(ys)
        mx2.set_yticklabels(mlabs, fontsize=7.8)
        mx2.invert_yaxis()
        mx2.set_xlabel("Mean epistemic std σ_Q(s, μ(s))")
        mx2.set_title("(b) Epistemic uncertainty & gate δ(s)")
        for y, r in zip(ys, mech_rows):
            mx2.annotate(f"δ={r['gate']:.2f}", (r["sigma_q"], y), textcoords="offset points", xytext=(4, 0), va="center", fontsize=7.5)
        mx2.set_xlim(0, max(r["sigma_q"] for r in mech_rows) * 1.28)
        mx2.grid(axis="x", alpha=0.3)

        # (c) EVAL6 Comfort / Energy / Carbon breakdown vs pid_water
        comp_items = [("pid_water", e1[-1]["ref_comfort"], e1[-1]["ref_energy"], e1[-1]["ref_carbon"])]
        for tag, pth in (
            ("Ch4", ch4_path),
            ("M1\nCtx-SAC", OUT / "m1_ctx_sac_s0" / f"evals_d{eval_days}.jsonl"),
            ("M2\nUGR(21)", m2_dir / f"evals_d{eval_days}_eta1p0.jsonl"),
            ("S1\nUGR(5)", OUT / "s1_ugr_5bldg_s0" / f"evals_d{eval_days}_eta1p0.jsonl"),
        ):
            ev_l = _read_jsonl(pth)
            if ev_l:
                r = ev_l[-1]
                comp_items.append((tag, r["comfort"], r["energy"], r["carbon"]))
        cxs = np.arange(len(comp_items))
        cw = 0.25
        mx3.bar(cxs - cw, [-x[1] * 1e3 for x in comp_items], width=cw, label="Comfort", color="#d62728")
        mx3.bar(cxs, [-x[2] * 1e3 for x in comp_items], width=cw, label="Energy", color="#1f77b4")
        mx3.bar(cxs + cw, [-x[3] * 1e3 for x in comp_items], width=cw, label="Carbon", color="#2ca02c")
        mx3.set_xticks(cxs)
        mx3.set_xticklabels([x[0] for x in comp_items], fontsize=8)
        mx3.set_ylabel("EVAL6 cost per step (×1e-3, lower = better)")
        mx3.set_title("(c) EVAL6 component breakdown (comfort slashed)")
        mx3.legend(fontsize=8)
        mx3.grid(axis="y", alpha=0.3)

        fig.suptitle("UGR-SAC mechanism: uncertainty gate and comfort/energy/carbon breakdown", fontsize=11)
        fig.tight_layout()
        mech_png = OUT / "fig_dir1_mechanism.png"
        fig.savefig(mech_png, dpi=150)
        plt.close(fig)
        print(f"wrote {mech_csv}, {mech_png}", flush=True)

    # Third figure: Same UGR-SAC algorithm across base strength ladder (pid -> wu -> hbd_e)
    ladder_bases = [("pid", "s1_ugr_5bldg", "pid_water\n(weak)"), ("wu", "wu_ugr", "Wu\n(medium)"), ("hbd_e", "hbde_ugr", "sb13 / hbd_e\n(strongest)")]
    ladder_rows = []
    for base, grp, blbl in ladder_bases:
        for eta in ("0", "1"):
            sub = [r for r in rows if r["base"] == base and r["group"] == grp and r["eta"] == eta]
            if not sub:
                continue
            ladder_rows.append(dict(
                base=base, label=blbl, eta=eta, n_seeds=len(sub),
                eval6_ref=float(np.mean([float(r["eval6_ref"]) for r in sub])),
                b8_ref=float(np.mean([float(r["b8_ref"]) for r in sub if r["b8_ref"] != ""])),
                eval6_pct=float(np.mean([float(r["eval6_pct"]) for r in sub])),
                b8_pct=float(np.mean([float(r["b8_pct"]) for r in sub if r["b8_pct"] != ""])),
            ))
    if len({r["base"] for r in ladder_rows}) >= 2:
        lad_csv = OUT / "base_ladder.csv"
        with open(lad_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ladder_rows[0].keys()))
            w.writeheader()
            w.writerows(ladder_rows)
        fig, (lx1, lx2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
        for ax, et, ttl in ((lx1, "0", "A. UGR-SAC (η=0, LCB only)"), (lx2, "1", "B. UGR-SAC (η=1, LCB + OOD gate)")):
            sub = [r for r in ladder_rows if r["eta"] == et]
            xs = np.arange(len(sub))
            w = 0.34
            e6v = [r["eval6_pct"] for r in sub]
            b8v = [r["b8_pct"] for r in sub]
            b1 = ax.bar(xs - w / 2, e6v, width=w, label="EVAL6 (6 scen)", color="#1f77b4")
            b2 = ax.bar(xs + w / 2, b8v, width=w, label="b8 (5 scen)", color="#ff7f0e")
            ax.axhline(0.0, color="black", linewidth=0.9)
            for bar, val in zip(b1, e6v):
                ax.annotate(f"{val:+.2f}%", (bar.get_x() + bar.get_width() / 2, val),
                            textcoords="offset points", xytext=(0, 3 if val >= 0 else -10), ha="center", fontsize=8)
            for bar, val in zip(b2, b8v):
                ax.annotate(f"{val:+.2f}%", (bar.get_x() + bar.get_width() / 2, val),
                            textcoords="offset points", xytext=(0, 3 if val >= 0 else -10), ha="center", fontsize=8)
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{r['label']}\n(E6={r['eval6_ref']:.4f})" for r in sub], fontsize=8.5)
            ax.set_ylabel("UGR-SAC gain vs own base (%)")
            ax.set_title(ttl)
            ax.legend(fontsize=8)
            ax.grid(axis="y", alpha=0.3)
        fig.suptitle("Same RL algorithm (UGR-SAC, dev30, 16k) across increasing base controller strength", fontsize=11)
        fig.tight_layout()
        lad_png = OUT / "fig_dir1_base_ladder.png"
        fig.savefig(lad_png, dpi=150)
        plt.close(fig)
        print(f"wrote {lad_csv}, {lad_png}", flush=True)

    print("\n=== DIRECTION 1 SUMMARY ===")
    for r in rows:
        b8s = f"{float(r['b8_pct']):+.2f}% (w={r['b8_wins']}/5)" if r["b8_pct"] != "" else "n/a"
        print(f"  {r['run']:<18} base={r['base']:<5} eta={r['eta']:<4} nB={r['n_bldgs']:<2} | EVAL6 {float(r['eval6_pct']):+.2f}% (w={r['eval6_wins']}/6) | b8 {b8s}")
    print(f"wrote {sum_csv}, {png_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="m1_s0,m2_s0")
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--eval-workers", type=int, default=4)
    ap.add_argument("--eval-days", type=int, default=7)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()

    if not a.report_only:
        for st in [x.strip() for x in a.stages.split(",") if x.strip()]:
            spec = stage_spec(st, a.steps, a.n_envs)
            run_stage(spec, a.eval_workers, a.eval_days)
            build_report(a.eval_days)
    else:
        build_report(a.eval_days)


if __name__ == "__main__":
    main()
