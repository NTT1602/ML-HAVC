"""Held-out evaluation for the RL study (deterministic policies, no exploration noise).

Bench: the 6 held-out scenarios rlstudy.core.EVAL6 (buildings and weather never seen in
training), from day 0 for --days days, exactly as the competition starts an episode. Every
policy is compared with its own base controller (u = 0) on the same scenarios:

    % better = (score_base - score_policy) / score_base * 100,  scores pooled over all steps

    python -m rlstudy.evaluate ckpts --run runs/rlstudy/zoo_pid/sac_s0 --base pid --workers 6
    python -m rlstudy.evaluate spec  --base pid --tag rule_preheat --spec "{\"kind\":\"rule\",\"name\":\"preheat\"}"

Results: <run>/evals.jsonl (one row per checkpoint), <run>/trace_last.json (hourly u, features,
reward of the last checkpoint, for the "what did it learn" figures); references are cached in
runs/rlstudy/ref/<base>_d<days>.json, fixed specs in runs/rlstudy/fixed/.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback

import numpy as np

from rlstudy import core

REF_DIR = core.ROOT / "runs" / "rlstudy" / "ref"
FIX_DIR = core.ROOT / "runs" / "rlstudy" / "fixed"


def _task(t):
    try:
        from rlstudy.agents import make_agent
        ag = make_agent(t["spec"])
        r = core.run_episode(t["base"], t["sid"], t["days"], ag, 0, record=t.get("record", False),
                             context=core.normalize_context(t["spec"].get("context", False)))
        if hasattr(ag, "diag") and ag.diag:
            sigs = [d["sigma_q"] for d in ag.diag]
            gates = [d["gate"] for d in ag.diag]
            r["sigma_q_mean"] = float(np.mean(sigs))
            r["sigma_q_p90"] = float(np.percentile(sigs, 90))
            r["gate_mean"] = float(np.mean(gates))
            r["gate_min"] = float(np.min(gates))
            if t.get("record", False) and "hours" in r:
                for h, d in zip(r["hours"], ag.diag):
                    h["sigma_q"] = d["sigma_q"]
                    h["gate"] = d["gate"]
        r["key"] = t["key"]
        return r
    except Exception:  # noqa: BLE001
        return dict(key=t["key"], sid=t["sid"], error=traceback.format_exc())


def run_specs(base, specs, days, workers, record_keys=(), scenarios=None):
    """specs: {key: spec}. Returns {key: [per-scenario results]} over EVAL6 (or `scenarios`)."""
    from multiprocessing import get_context

    scenarios = tuple(scenarios or core.EVAL6)
    tasks = [dict(key=k, base=base, sid=sid, days=days, spec=s, record=k in record_keys)
             for k, s in specs.items() for sid in scenarios]
    out = {k: [] for k in specs}
    t0 = time.time()
    with get_context("spawn").Pool(min(workers, len(tasks)), initializer=core.init_sim, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(_task, tasks):
            if "error" in r:
                print(f"[eval] {r['key']} {r['sid']} FAILED\n{r['error']}", flush=True)
                continue
            out[r["key"]].append(r)
            print(f"[eval] {r['key']:>14} {r['sid']:<34} score {r['score']:.5f}  ({r['wall']:.0f}s)", flush=True)
    print(f"[eval] {len(tasks)} runs in {(time.time() - t0) / 60:.1f} min", flush=True)
    return out


def pooled(rows):
    n = sum(r["steps"] for r in rows)
    return dict(score=-sum(r["reward"] for r in rows) / max(n, 1),
                comfort=sum(r["comfort"] for r in rows) / max(n, 1),
                energy=sum(r["energy"] for r in rows) / max(n, 1),
                carbon=sum(r["carbon"] for r in rows) / max(n, 1), steps=n, n=len(rows))


def _suffix(bench):
    return "" if bench == "eval6" else f"_{bench}"


def reference(base, days, workers, bench="eval6"):
    f = REF_DIR / f"{base}_d{days}{_suffix(bench)}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    REF_DIR.mkdir(parents=True, exist_ok=True)
    scen = core.EVAL_SETS[bench]
    rows = run_specs(base, {"zero": {"kind": "zero"}}, days, workers, record_keys=("zero",), scenarios=scen)["zero"]
    if len(rows) != len(scen):
        raise RuntimeError(f"reference for {base} incomplete")
    ref = dict(base=base, days=days, rows=rows, **pooled(rows))
    f.write_text(json.dumps(ref), encoding="utf-8")
    return ref


def compare(rows, ref):
    by = {r["sid"]: r for r in ref["rows"]}
    common = [r for r in rows if r["sid"] in by]
    p, q = pooled(common), pooled([by[r["sid"]] for r in common])
    per = {r["sid"]: (by[r["sid"]]["score"] - r["score"]) / by[r["sid"]]["score"] * 100 if by[r["sid"]]["score"] > 0 else 0.0
           for r in common}
    return dict(pct=(q["score"] - p["score"]) / q["score"] * 100, score=p["score"], ref_score=q["score"],
                comfort=p["comfort"], energy=p["energy"], carbon=p["carbon"],
                ref_comfort=q["comfort"], ref_energy=q["energy"], ref_carbon=q["carbon"],
                per_scenario=per, n=len(common))


def cmd_ckpts(a):
    run = core.ROOT / a.run
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    base = a.base or cfg["base"]
    bench = getattr(a, "set", "eval6")
    if bench == "b8" and not cfg.get("hold_b8"):
        raise SystemExit(f"{run.name} trained on building_train_8; b8 is not held-out for it (train with --hold-b8)")
    scen = core.EVAL_SETS[bench]
    eta = getattr(a, "eta", None)
    eta_sfx = "" if eta is None else f"_eta{str(eta).replace('.', 'p')}"
    sfx = _suffix(bench) + eta_sfx
    ref = reference(base, a.days, a.workers, bench)
    ckpts = json.loads((run / "checkpoints.json").read_text(encoding="utf-8"))
    done = set()
    ev = run / f"evals_d{a.days}{sfx}.jsonl"
    if ev.exists():
        done = {json.loads(l)["steps"] for l in ev.read_text(encoding="utf-8").splitlines() if l.strip()}
    specs, meta = {}, {}
    ctx_val = core.normalize_context(cfg.get("context", False))
    is_ugr = bool(cfg.get("ugr", False))
    for i, c in enumerate(ckpts):
        # --every 2: only every 2nd checkpoint (50%, 100% of 4) -- the rest can be filled in later
        if c["steps"] in done or ((len(ckpts) - 1 - i) % a.every):
            continue
        key = f"s{c['steps']}"
        if "spec" in c:
            specs[key] = c["spec"]
        else:
            sp = {"kind": "sb3", "algo": "ugr_sac" if is_ugr else cfg["algo"],
                  "path": str(core.ROOT / c["path"]), "context": ctx_val}
            if is_ugr:
                sp["ugr"] = True
                sp["eta"] = float(eta) if eta is not None else 0.0
            specs[key] = sp
        meta[key] = c
    if not specs:
        print(f"[eval] {run.name}: all checkpoints evaluated", flush=True)
        return
    last = max(meta, key=lambda k: meta[k]["steps"])
    res = run_specs(base, specs, a.days, a.workers, record_keys=(last,), scenarios=scen)
    with open(ev, "a", encoding="utf-8") as f:
        for key in sorted(res, key=lambda k: meta[k]["steps"]):
            rows = res[key]
            if not rows:
                continue
            cmp_ = compare(rows, ref)
            f.write(json.dumps(dict(steps=meta[key]["steps"], minutes=meta[key].get("minutes"), **cmp_,
                                    rows=[{k: v for k, v in r.items() if k != "hours"} for r in rows])) + "\n")
            print(f"[eval] {run.name} @ {meta[key]['steps']} decisions: {cmp_['pct']:+.2f}% vs base {base} "
                  f"(score {cmp_['score']:.5f} vs {cmp_['ref_score']:.5f})", flush=True)
    if res.get(last):
        (run / f"trace_last_d{a.days}{sfx}.json").write_text(json.dumps(res[last]), encoding="utf-8")
        if len(res[last]) == len(scen) and meta[last]["steps"] == max(c["steps"] for c in ckpts):
            (run / f"eval_done_d{a.days}{sfx}.json").write_text(json.dumps(dict(steps=meta[last]["steps"])), encoding="utf-8")


def cmd_spec(a):
    # "rule:preheat" shorthand: Windows PowerShell 5.1 strips the quotes of a JSON argument
    spec = json.loads(a.spec) if a.spec.lstrip().startswith("{") else dict(zip(("kind", "name"), a.spec.split(":", 1)))
    ref = reference(a.base, a.days, a.workers)
    rows = run_specs(a.base, {a.tag: spec}, a.days, a.workers, record_keys=(a.tag,))[a.tag]
    cmp_ = compare(rows, ref)
    FIX_DIR.mkdir(parents=True, exist_ok=True)
    (FIX_DIR / f"{a.base}_{a.tag}_d{a.days}.json").write_text(json.dumps(dict(spec=spec, **cmp_, rows=rows)), encoding="utf-8")
    print(f"[eval] {a.tag} on {a.base}: {cmp_['pct']:+.2f}% vs base (score {cmp_['score']:.5f} vs {cmp_['ref_score']:.5f})", flush=True)


def cmd_ref(a):
    for base in a.bases.split(","):
        r = reference(base, a.days, a.workers)
        print(f"[eval] reference {base} d{a.days}: score {r['score']:.5f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ckpts")
    p.add_argument("--run", required=True)
    p.add_argument("--base", default=None)
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--set", default="eval6", choices=sorted(core.EVAL_SETS),
                   help="bench: eval6 (default) or b8 (only for runs trained with --hold-b8)")
    p.add_argument("--eta", type=float, default=None,
                   help="UGR-SAC test-time OOD gating strength eta (e.g. 0.0 for LCB only, 1.0 for LCB+gate)")
    p = sub.add_parser("spec")
    p.add_argument("--base", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--tag", required=True)
    p = sub.add_parser("ref")
    p.add_argument("--bases", default="pid")
    for p in sub.choices.values():
        p.add_argument("--days", type=int, default=7)
        p.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"ckpts": cmd_ckpts, "spec": cmd_spec, "ref": cmd_ref}[a.cmd](a)


if __name__ == "__main__":
    main()
