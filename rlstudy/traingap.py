"""Diagnostic (not pre-registered): score a trained run on the TRAINING distribution, paired with the base.

The held-out bench says how a policy transfers to unseen buildings/climates. This asks the other
question: on the very windows the agent trains on (the 24 two-day windows of `story calibrate`,
same sampling as the v2 environment), is it better or worse than its own base?

  - worse than the base on train too  -> SAC did not even solve its training problem (objective /
                                          optimisation, H2-like);
  - about equal or better on train     -> it solved the training problem; the held-out loss is a
                                          transfer gap (the held-out winters differ from train).

    python -m rlstudy.traingap --runs runs/rlstudy/story/ch2_data/sac_s0 runs/rlstudy/zoo_pid/sac_s0 --workers 1

Base rows come from runs/rlstudy/story/calib_pid_v2.json (no base re-run). Output: <run>/traingap.json.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback

import numpy as np

from rlstudy import core
from rlstudy.story import CALIB, _climate


def _task(t):
    try:
        from rlstudy.agents import make_agent
        r = core.run_episode(t["base"], t["sid"], t["days"], make_agent(t["spec"]), t["offset"], record=True,
                             context=bool(t["spec"].get("context", False)))
        hrs = r.pop("hours")
        r["u_mean"] = np.mean([h["u"] for h in hrs], axis=0).tolist() if hrs else [0.0, 0.0, 0.0]
        r["run"] = t["run"]
        return r
    except Exception:  # noqa: BLE001
        return dict(run=t["run"], sid=t["sid"], offset=t["offset"], error=traceback.format_exc())


def _summary(rows, base_rows):
    by = {(b["sid"], b["offset"]): b for b in base_rows}
    common = [r for r in rows if (r["sid"], r["offset"]) in by]
    n = sum(r["steps"] for r in common)
    nb = sum(by[(r["sid"], r["offset"])]["steps"] for r in common)

    def per_step(rs, key, steps):
        return -sum(r[key] for r in rs) / max(steps, 1)

    bs = [by[(r["sid"], r["offset"])] for r in common]
    out = dict(windows=len(common),
               score=per_step(common, "reward", n) if "reward" in common[0] else float(np.mean([r["score"] for r in common])),
               base_score=sum(b["score"] * b["steps"] for b in bs) / max(nb, 1),
               comfort=per_step(common, "comfort", n), base_comfort=per_step(bs, "comfort", nb),
               energy=per_step(common, "energy", n), base_energy=per_step(bs, "energy", nb),
               carbon=per_step(common, "carbon", n), base_carbon=per_step(bs, "carbon", nb))
    out["pct"] = (out["base_score"] - out["score"]) / out["base_score"] * 100
    clim = {}
    for r in common:
        b = by[(r["sid"], r["offset"])]
        c = clim.setdefault(_climate(r["sid"]), [0.0, 0.0, 0])
        c[0] += r["score"] * r["steps"]
        c[1] += b["score"] * b["steps"]
        c[2] += 1
    out["by_climate"] = {k: dict(windows=v[2], pct=(v[1] - v[0]) / v[1] * 100 if v[1] > 0 else 0.0)
                         for k, v in sorted(clim.items())}
    out["u_mean"] = np.mean([r["u_mean"] for r in common], axis=0).tolist()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    calib = json.loads(CALIB.read_text(encoding="utf-8"))
    base_rows = calib["rows"]
    tasks = []
    for rel in a.runs:
        run = core.ROOT / rel
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        ck = max(json.loads((run / "checkpoints.json").read_text(encoding="utf-8")), key=lambda c: c["steps"])
        spec = ck["spec"] if "spec" in ck else {"kind": "sb3", "algo": cfg["algo"], "path": str(core.ROOT / ck["path"]),
                                                "context": bool(cfg.get("context", False))}
        tasks += [dict(run=rel, base=cfg["base"], sid=b["sid"], offset=b["offset"], days=calib["days"], spec=spec)
                  for b in base_rows]
    from multiprocessing import get_context

    res = {rel: [] for rel in a.runs}
    t0 = time.time()
    with get_context("spawn").Pool(min(a.workers, len(tasks)), initializer=core.init_sim, maxtasksperchild=4) as pool:
        for r in pool.imap(_task, tasks):
            if "error" in r:
                print(f"[gap] {r['run']} {r['sid']} FAILED\n{r['error']}", flush=True)
                continue
            res[r["run"]].append(r)
            print(f"[gap] {r['run']:<40} {r['sid']:<36} +{r['offset']:>2}d score {r['score']:.5f}  "
                  f"({(time.time() - t0) / 60:.0f} min)", flush=True)
    for rel, rows in res.items():
        if not rows:
            continue
        s = _summary(rows, base_rows)
        s.update(run=rel, rows=rows, note="final checkpoint on the chapter-3 calibration windows (training "
                                          "distribution), paired with the base rows of calib_pid_v2.json")
        (core.ROOT / rel / "traingap.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
        print(f"[gap] {rel}: TRAIN distribution {s['pct']:+.1f}% vs base (score {s['score']:.5f} vs {s['base_score']:.5f}); "
              f"comfort {s['comfort']:.5f} vs {s['base_comfort']:.5f}, energy {s['energy']:.5f} vs {s['base_energy']:.5f}, "
              f"carbon {s['carbon']:.5f} vs {s['base_carbon']:.5f}; by climate "
              + ", ".join(f"{k} {v['pct']:+.0f}% ({v['windows']})" for k, v in s["by_climate"].items()), flush=True)


if __name__ == "__main__":
    main()
