"""Train ApexCrownES (policies/rl_apex_es.py) with CMA-ES: direct policy search on episodic return.

Each generation:
  * draw fresh training windows (dev30, gen_train; never gen_hold), one per station in
    --stations (default the heating climates atlanta, denver, fairbanks; 6 days each)
  * run, on the same windows: ApexCrown (theta = 0, the reference), the current CMA mean,
    and `pop` sampled parameter vectors
  * fitness of a vector = sum of its window scores / sum of ApexCrown's - 1   (score = mean
    |reward| per step, the leaderboard metric; negative fitness = better than ApexCrown)
  * CMA-ES updates its search distribution from the sampled vectors

Fresh windows every generation keep the policy from fitting a fixed set of episodes; pairing
with ApexCrown on the same windows removes the weather/building variance from the ranking.

  python -m rl.es_apex train --out runs/es/apex_r2 --workers 2 --max-hours 6
  python -m rl.es_apex plot  --out runs/es/apex_r2

apex_r1 (5 stations incl. phoenix/singapore, 3-day windows) stayed flat: most windows were too short
for the morning-start model to engage or needed no heating, so every candidate tied with ApexCrown.
apex_r2: heating stations only, 6-day windows (>= 4 working mornings).

Resumable: the CMA state is saved after every generation (es.pkl, log.jsonl).
The learned policy: <out>/best_params.json  (the final CMA mean) -> sbx.evalrun --params.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import traceback
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DAY = 288
N_THETA = 5
THETA_NAMES = ["standby offset", "standby x climate", "safety offset", "safety x climate", "lead (h)"]


def run_window(task):
    try:
        from policies.rl_apex_es import ApexCrownES
        from rl import sbenv

        t0 = time.time()
        env, meta, action_spec, evaluate = sbenv._make_env(task)
        cls = type("ESp", (ApexCrownES,), {"PARAMS": {**ApexCrownES.PARAMS, "es_theta": list(task["theta"])}})
        policy = evaluate.initialize_policy(cls, meta, action_spec)
        obs, _ = env.reset()
        total, n = 0.0, 0
        for _ in range(int(task["steps"])):
            action = evaluate.validate_action(evaluate.get_policy_action(policy, obs), action_spec)
            obs, r, term, trunc, _ = env.step(action)
            total += float(r)
            n += 1
            if term or trunc:
                break
        return dict(cand=task["cand"], win=task["win"], score=-total / max(n, 1), wall=time.time() - t0)
    except Exception:  # noqa: BLE001
        return dict(cand=task["cand"], win=task["win"], error=traceback.format_exc())


def pick_windows(a, gen):
    """One window per station in --stations (cycled), fresh scenario and offset every generation."""
    from rl.mbrl import station_of
    from rl.train_rppo import list_scenarios

    stations = [x for x in a.stations.split(",") if x]
    if not stations:
        from rl.mbrl import make_windows
        return make_windows(a.sets, a.windows, a.days, a.seed * 1000 + gen, a.sim)
    by = {}
    for sid, path in list_scenarios(a.sets, a.sim, False):
        by.setdefault(station_of(sid), []).append((sid, path))
    rng = np.random.default_rng(a.seed * 1000 + gen)
    out = []
    for i in range(a.windows):
        pool = by[stations[i % len(stations)]]
        sid, path = pool[int(rng.integers(len(pool)))]
        out.append((sid, path, int(rng.integers(0, max(1, 30 - a.days)))))
    return out


def cmd_train(a):
    import cma
    from multiprocessing import get_context

    from rl import sbenv
    from rl.mbrl import make_windows

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    tmp = ROOT / "runs" / "es" / "tmp"
    state_f, log_f = out / "es.pkl", out / "log.jsonl"
    if state_f.exists():
        with open(state_f, "rb") as f:
            es, gen = pickle.load(f)
        print(f"[es] resume at generation {gen}", flush=True)
    else:
        es = cma.CMAEvolutionStrategy(np.zeros(N_THETA), a.sigma,
                                      {"popsize": a.pop, "seed": a.seed + 1, "bounds": [-3.0, 3.0], "verbose": -9})
        gen = 0
        (out / "config.json").write_text(json.dumps(vars(a), indent=1), encoding="utf-8")
    t_start, last_gen = time.time(), 0.0
    ctx = get_context("spawn")
    with ctx.Pool(a.workers, initializer=sbenv.init_worker, initargs=(a.sim, True), maxtasksperchild=8) as pool:
        while gen < a.gens:
            elapsed = (time.time() - t_start) / 3600
            if gen > 0 and elapsed + last_gen > a.max_hours:
                print(f"[es] stop: {elapsed:.2f} h used, next generation would pass --max-hours {a.max_hours}", flush=True)
                break
            tg = time.time()
            windows = pick_windows(a, gen)
            sampled = es.ask()
            cands = [np.zeros(N_THETA), np.asarray(es.mean, dtype=float)] + [np.asarray(x) for x in sampled]
            tasks = [dict(cand=k, win=w, theta=[float(v) for v in th], scenario=sid, config_path=path,
                          offset_days=off, steps=a.days * DAY, tmp_dir=str(tmp), seed=w)
                     for k, th in enumerate(cands) for w, (sid, path, off) in enumerate(windows)]
            scores = np.full((len(cands), len(windows)), np.nan)
            for res in pool.imap_unordered(run_window, tasks):
                if "error" in res:
                    print(f"[es] gen {gen} cand {res['cand']} win {res['win']} FAILED\n{res['error']}", flush=True)
                else:
                    scores[res["cand"], res["win"]] = res["score"]
            ok = np.all(np.isfinite(scores), axis=0)  # windows every candidate finished
            if not ok.any():
                print(f"[es] gen {gen}: no complete window, retrying", flush=True)
                continue
            ref = scores[0, ok].sum()
            fit = scores[:, ok].sum(axis=1) / ref - 1.0
            es.tell(sampled, [float(f) for f in fit[2:]])
            last_gen = (time.time() - tg) / 3600
            rec = dict(gen=gen, windows=[(s, o) for s, _, o in windows], ok=ok.tolist(),
                       ref_score=float(ref / ok.sum()), mean_theta=cands[1].tolist(),
                       mean_fit=float(fit[1]), fits=fit[2:].tolist(), thetas=[c.tolist() for c in cands[2:]],
                       per_window_mean=(scores[1] / scores[0]).tolist(), sigma=float(es.sigma), hours=last_gen)
            with open(log_f, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            gen += 1
            with open(state_f, "wb") as f:
                pickle.dump((es, gen), f)
            best = int(np.argmin(fit[2:])) + 2
            print(f"[es] gen {gen - 1}: CMA mean {100 * -fit[1]:+.2f}% vs ApexCrown | best sample "
                  f"{100 * -fit[best]:+.2f}% | sigma {es.sigma:.3f} | {last_gen * 60:.0f} min | "
                  f"mean theta {np.round(cands[1], 2).tolist()}", flush=True)
    write_best(out, es)
    cmd_plot(a)


def write_best(out, es):
    theta = [float(v) for v in es.mean]
    (out / "best_params.json").write_text(json.dumps({"es_theta": theta}), encoding="utf-8")
    print(f"[es] learned policy -> {out / 'best_params.json'}: theta {np.round(theta, 3).tolist()}", flush=True)


def cmd_plot(a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from policies.rl_apex_es import N_THETA as N

    out = ROOT / a.out
    recs = [json.loads(line) for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if not recs:
        return
    g = np.array([r["gen"] for r in recs])
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for r in recs:
        ax[0].scatter(np.full(len(r["fits"]), r["gen"]), -100 * np.array(r["fits"]), s=10, color="tab:grey", alpha=0.6)
    ax[0].plot(g, [-100 * r["mean_fit"] for r in recs], "o-", color="tab:green", label="current policy (CMA mean)")
    ax[0].axhline(0, color="k", lw=0.8, label="ApexCrown (theta = 0)")
    ax[0].set(xlabel="generation", ylabel="% better than ApexCrown (training windows)",
              title="Learning curve (fresh windows each generation)")
    ax[0].legend(fontsize=8)
    th = np.array([r["mean_theta"] for r in recs] + ([json.loads((out / "best_params.json").read_text())["es_theta"]]
                                                       if (out / "best_params.json").exists() else []))
    for i in range(N):
        ax[1].plot(np.arange(len(th)), th[:, i], "o-", ms=3, label=THETA_NAMES[i])
    ax[1].set(xlabel="generation", ylabel="theta", title="Policy parameters (CMA mean)")
    ax[1].legend(fontsize=8)
    t = th[-1]
    z = np.linspace(-3, 3, 61)
    standby = np.clip(262 + 4 * (t[0] + t[1] * z), 255, 290) - 273.15
    safety = np.clip(0.75 * np.exp(0.3 * (t[2] + t[3] * z)), 0.3, 1.5)
    ax[2].plot(10 * z, standby, color="tab:blue", label="standby floor (deg C), learned")
    ax[2].axhline(262 - 273.15, color="tab:blue", ls="--", lw=0.8, label="ApexCrown standby")
    ax[2].set(xlabel="outside temperature, 24 h mean (deg C)", ylabel="standby floor (deg C)",
              title=f"Learned policy (lead {3.5 + t[4]:.2f} h vs 3.5 h)")
    a2 = ax[2].twinx()
    a2.plot(10 * z, safety, color="tab:red", label="start safety, learned")
    a2.axhline(0.75, color="tab:red", ls="--", lw=0.8)
    a2.set_ylabel("morning-start safety factor", color="tab:red")
    ax[2].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "es_learning.png", dpi=120)
    print(f"[es] figure -> {out / 'es_learning.png'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", default="runs/es/apex_r2")
    t.add_argument("--sets", default="dev30,gen_train")
    t.add_argument("--windows", type=int, default=3)
    t.add_argument("--days", type=int, default=6)
    t.add_argument("--stations", default="atlanta,denver,fairbanks",
                   help="heating climates, where the learned settings act; '' = every station")
    t.add_argument("--pop", type=int, default=6)
    t.add_argument("--gens", type=int, default=30)
    t.add_argument("--sigma", type=float, default=0.5)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--sim", default="corrected")
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--max-hours", type=float, default=6.0)
    p = sub.add_parser("plot")
    p.add_argument("--out", default="runs/es/apex_r1")
    a = ap.parse_args()
    {"train": cmd_train, "plot": cmd_plot}[a.cmd](a)


if __name__ == "__main__":
    main()
