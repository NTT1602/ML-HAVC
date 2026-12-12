"""Chapter 7 follow-up: per-building headroom of the HBD knob interface (no RL).

For each scenario, CMA-ES searches ONE constant knob setting u in [-1, 1]^3 (the same u every hour; see
rlstudy.core._HBDKnobs: comfort price, comfort margin, pre-heat lead) that minimises the score of the first
`--opt-days` days on base "hbd" (sb13). The best u is then re-run for `--eval-days` days, paired with u = 0, and
the gain is split into the optimised days and the later days (a temporal hold-out).

Reading (pre-registered in rlstudy/CH7_KE_HOACH.md, section 6): if no building gains >= 1% on the later days, the
knob interface has no per-building headroom on sb13 and chapter 7's result is a property of the interface, not of
SAC. If some building gains >= 1% and chapter 7's RL did not, RL missed headroom that exists.

    python -u -m rlstudy.knob_oracle --workers 2 --pop 8 --gens 10 --tag night1 \
        --runs building_train_8/fairbanks_8,building_hold_000/minneapolis_g1,building_train_8/phoenix_4

Outputs: runs/rlstudy/knob_oracle/<scenario>/{log.jsonl,best.json,eval.json,done.json} and
runs/rlstudy/knob_oracle/summary_<tag>.json
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import get_context

import numpy as np

from rlstudy import core
from rlstudy.oracle import _eval_task, _split_days

OUT_ROOT = core.ROOT / "runs" / "rlstudy" / "knob_oracle"
BASE = "hbd"


def _tiled(u3):
    return np.tile(np.clip(np.asarray(u3, dtype=float), -1.0, 1.0), 24).tolist()


def run_one(sid, pop, gens, sigma, workers, seed, opt_days, eval_days):
    import cma

    slug = sid.replace("/", "__")
    out = OUT_ROOT / slug
    if (out / "done.json").exists():
        print(f"[knob-oracle] SKIP {slug} (done)", flush=True)
        return json.loads((out / "done.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(sid=sid, base=BASE, pop=pop, gens=gens, sigma=sigma, seed=seed,
                                                     opt_days=opt_days, eval_days=eval_days), indent=1), encoding="utf-8")
    t0 = time.time()
    with get_context("spawn").Pool(workers, initializer=core.init_sim, maxtasksperchild=6) as pool:
        ref = pool.apply(_eval_task, (dict(cand="ref", base=BASE, sid=sid, days=opt_days, theta=None),))
        if "error" in ref:
            raise RuntimeError(ref["error"])
        ref_score = float(ref["score"])
        print(f"[knob-oracle] {slug}: base {opt_days}d score {ref_score:.6f}", flush=True)
        es = cma.CMAEvolutionStrategy(np.zeros(core.N_ACT), sigma,
                                      {"popsize": pop, "seed": seed + 1, "bounds": [-1.0, 1.0], "verbose": -9})
        best_u, best = np.zeros(core.N_ACT), ref_score
        with open(out / "log.jsonl", "w", encoding="utf-8") as logf:
            for g in range(gens):
                xs = [np.asarray(x, dtype=float) for x in es.ask()]
                tasks = [dict(cand=k, base=BASE, sid=sid, days=opt_days, theta=_tiled(x)) for k, x in enumerate(xs)]
                res = {r["cand"]: r for r in pool.imap_unordered(_eval_task, tasks)}
                bad = [k for k, r in res.items() if "error" in r]
                if bad:
                    raise RuntimeError(res[bad[0]]["error"])
                sc = np.array([float(res[k]["score"]) for k in range(len(xs))])
                es.tell(xs, list(sc / ref_score - 1.0))
                k = int(np.argmin(sc))
                if sc[k] < best:
                    best, best_u = float(sc[k]), xs[k].copy()
                row = dict(gen=g, best_gain_pct=100 * (ref_score - best) / ref_score,
                           gen_best_gain_pct=100 * (ref_score - sc[k]) / ref_score,
                           mean_u=[float(v) for v in es.mean], best_u=[float(v) for v in best_u])
                logf.write(json.dumps(row) + "\n")
                logf.flush()
                print(f"[knob-oracle] {slug} gen {g + 1}/{gens}: best {row['best_gain_pct']:+.2f}% "
                      f"u={np.round(best_u, 2).tolist()}", flush=True)
                (out / "best.json").write_text(json.dumps(dict(gen=g, score=best, ref=ref_score, u=row["best_u"],
                                                               gain_pct=row["best_gain_pct"]), indent=1), encoding="utf-8")
        ev = {r["cand"]: r for r in pool.imap_unordered(_eval_task, [
            dict(cand="base", base=BASE, sid=sid, days=eval_days, theta=None, record=True),
            dict(cand="oracle", base=BASE, sid=sid, days=eval_days, theta=_tiled(best_u), record=True)])}
    for k in ("base", "oracle"):
        if "error" in ev[k]:
            raise RuntimeError(ev[k]["error"])
    sb, so = _split_days(ev["base"]), _split_days(ev["oracle"])

    def gain(part):
        b, o = sb[part]["score"], so[part]["score"]
        return 100 * (b - o) / b if b > 0 else 0.0

    summary = dict(sid=sid, u=[float(v) for v in best_u], gain_opt_pct=gain("days1_3"), gain_later_pct=gain("days4_7"),
                   gain_all_pct=gain("all7"), base7=sb["all7"]["score"], oracle7=so["all7"]["score"],
                   minutes=(time.time() - t0) / 60)
    (out / "eval.json").write_text(json.dumps(dict(base=sb, oracle=so), indent=1), encoding="utf-8")
    (out / "done.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[knob-oracle] DONE {slug}: u={np.round(best_u, 2).tolist()} gain days 1-{opt_days} {summary['gain_opt_pct']:+.2f}%, "
          f"later days {summary['gain_later_pct']:+.2f}%, all {summary['gain_all_pct']:+.2f}% ({summary['minutes']:.0f} min)", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma-separated scenario ids")
    ap.add_argument("--pop", type=int, default=8)
    ap.add_argument("--gens", type=int, default=10)
    ap.add_argument("--sigma", type=float, default=0.4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opt-days", type=int, default=3)
    ap.add_argument("--eval-days", type=int, default=7)
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()
    rows = [run_one(sid.strip(), a.pop, a.gens, a.sigma, a.workers, a.seed, a.opt_days, a.eval_days)
            for sid in a.runs.split(",") if sid.strip()]
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / f"summary_{a.tag}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("[knob-oracle] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
