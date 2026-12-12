"""Black-box policy search on the same residual interface: CMA-ES (sep-CMA, diagonal) or random
search over the linear policy u = tanh(W f + b) (57 numbers, theta = 0 is the base controller).

Unlike ARS (rlstudy.train_sb3 --algo ars), every candidate of a generation is run on the SAME
training window as the base controller (common random numbers), and its fitness is its score
relative to the base on that window. This removes the building/weather variance from the
ranking -- the design that made the earlier CMA-ES run on ApexCrown (rl/es_apex.py) work at all.

    python -m rlstudy.es --base pid --mode cma --steps 15000 --workers 6 --out runs/rlstudy/zoo_pid/cma_s0

Budget is in hourly decisions, counted like the SB3 runs (base reference runs included).
Outputs: config.json, log.jsonl (one row per generation), checkpoints.json (linear specs).
"""
from __future__ import annotations

import argparse
import json
import time
import traceback

import numpy as np

from rlstudy import core
from rlstudy.agents import N_LIN


def _run(task):
    try:
        from rlstudy.agents import make_agent
        r = core.run_episode(task["base"], task["sid"], task["days"], make_agent(task["spec"]), task["offset"])
        r["cand"] = task["cand"]
        return r
    except Exception:  # noqa: BLE001
        return dict(cand=task["cand"], error=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="pid", choices=core.BASES)
    ap.add_argument("--mode", default="cma", choices=("cma", "rs"))
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--pop", type=int, default=7, help="candidates per generation besides the base")
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpts", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import cma
    from multiprocessing import get_context

    out = core.ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1), encoding="utf-8")
    pop = a.pop
    rng = np.random.default_rng(a.seed)
    held = set(core.EVAL6) | {s for s, _ in core.scenario_paths("gen_hold")}
    scen = [s for s, _ in core.scenario_paths(core.TRAIN_SETS) if s not in held]
    if a.mode == "cma":
        es = cma.CMAEvolutionStrategy(np.zeros(N_LIN), a.sigma, {"popsize": pop, "seed": a.seed + 1, "CMA_diagonal": True,
                                                                 "bounds": [-5.0, 5.0], "verbose": -9})
    best = np.zeros(N_LIN)  # random search: (1 + lambda) around the incumbent
    best_fit = 0.0
    marks = [int(round(a.steps * (i + 1) / a.ckpts)) for i in range(a.ckpts)]
    ckpts, used, gen, t0 = [], 0, 0, time.time()
    log = open(out / "log.jsonl", "a", encoding="utf-8")
    print(f"[es] {a.mode} on base {a.base}: {a.steps} decisions, pop {pop} + base, {a.workers} workers -> {out}", flush=True)
    with get_context("spawn").Pool(a.workers, initializer=core.init_sim, maxtasksperchild=6) as pool:
        while used < a.steps:
            tg = time.time()
            sid = scen[int(rng.integers(len(scen)))]
            off = int(rng.integers(0, 30 - a.days))
            if a.mode == "cma":
                xs = [np.asarray(x, float) for x in es.ask()]
            else:
                xs = [best + a.sigma * rng.standard_normal(N_LIN) for _ in range(pop)]
            cands = [np.zeros(N_LIN)] + xs
            tasks = [dict(cand=k, base=a.base, sid=sid, offset=off, days=a.days,
                          spec={"kind": "linear", "theta": [float(v) for v in x]} if k else {"kind": "zero"})
                     for k, x in enumerate(cands)]
            res = {r["cand"]: r for r in pool.imap_unordered(_run, tasks)}
            bad = [k for k, r in res.items() if "error" in r]
            for k in bad:
                print(f"[es] gen {gen} cand {k} FAILED\n{res[k]['error']}", flush=True)
            if 0 in bad or len(res) < len(cands):
                continue
            ref = res[0]["score"]
            fit = np.array([res[k]["score"] / ref - 1.0 if k not in bad and ref > 0 else 0.0 for k in range(1, len(cands))])
            used += sum(int(res[k].get("steps", 0)) // core.DECISION_STEPS for k in res if "error" not in res[k])
            if a.mode == "cma":
                es.tell(xs, list(fit))
                mean = np.asarray(es.mean, float)
            else:
                k = int(np.argmin(fit))
                # accept only a clear win on this window; random search keeps the incumbent otherwise
                if fit[k] < -0.002:
                    best = xs[k]
                    best_fit = float(fit[k])
                mean = best
            row = dict(gen=gen, sid=sid, offset=off, ref_score=ref, fits=[float(x) for x in fit],
                       best_fit=float(fit.min()), used=used, minutes=(time.time() - t0) / 60,
                       gen_minutes=(time.time() - tg) / 60, mean_norm=float(np.linalg.norm(mean)))
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(f"[es] gen {gen}: {sid} +{off}d  base score {ref:.5f}  best cand {-fit.min() * 100:+.2f}% vs base  "
                  f"|mean| {np.linalg.norm(mean):.2f}  {used}/{a.steps} decisions  {(time.time() - tg) / 60:.1f} min", flush=True)
            gen += 1
            while marks and used >= marks[0]:
                marks.pop(0)
                spec = {"kind": "linear", "theta": [float(v) for v in mean]}
                ckpts.append(dict(spec=spec, steps=used, minutes=(time.time() - t0) / 60, gen=gen))
                (out / "checkpoints.json").write_text(json.dumps(ckpts, indent=1), encoding="utf-8")
                print(f"[es] checkpoint at {used} decisions", flush=True)
    log.close()
    (out / "done.json").write_text(json.dumps(dict(minutes=(time.time() - t0) / 60, steps=used, gens=gen)), encoding="utf-8")
    print(f"[es] done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
