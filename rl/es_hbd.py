"""Fine-tune the public Heat-Balance Dispatch controller (policies/ext_hbd.py) with CMA-ES.

Same recipe as rl/es_apex.py: each generation draws fresh training windows, runs the reference constant set
(theta = 0), the current CMA mean and `pop` samples on the same windows, and scores each vector by
    fitness = sum of its window scores / sum of the reference's - 1     (score = mean |reward| per step)
so the weather/building variance cancels in the ranking. Negative fitness = better than the reference.

Training windows come from dev30 + gen_train, *without* building_train_8 (kept as the b8 held-out gate);
gen_hold (genhold6) is never touched. Validation: sbx.evalrun on genhold6 (30 days) and b8.

theta lives in [-3, 3]^N; each coordinate moves one HBD constant around the base value (KNOBS below).
The base is the alifeofavibecoder regime config (--base regime, the default) or nmindui's notebook
constants (--base hbd). The tuned delta is applied to both regime sets ("both").

  python -m rl.es_hbd train --out runs/es/hbd_r1 --workers 7 --max-hours 8
  python -m rl.es_hbd plot  --out runs/es/hbd_r1
  -> <out>/best_params.json, usable as  sbx.evalrun --policy policies.hbd_tune:HBDRegime --params <file>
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
HELD_OUT_PREFIX = ("building_train_8/",)

# (constant, kind, step per unit theta, lower bound, upper bound)
#   kind "mul": value = base * exp(step * theta);  kind "add": value = base + step * theta
KNOBS = [
    ("COMFORT_W_PER_K", "mul", 0.35, 3000.0, 3e5),
    ("ELECTRIC_WEIGHT", "mul", 0.15, 0.8, 5.0),
    ("BASE_MARGIN", "add", 0.04, 0.0, 0.5),
    ("MARGIN_SIGMA", "mul", 0.30, 0.1, 10.0),
    ("MAX_MARGIN", "mul", 0.30, 0.05, 1.5),
    ("SETBACK_COLD", "add", 3.0, 2.0, 30.0),
    ("SETBACK_WARM", "add", 2.0, 2.0, 25.0),
    ("HOT_WATER_ACTIVE", "add", 5.0, 311.0, 349.0),
    ("HOT_WATER_IDLE", "add", 2.0, 310.0, 330.0),
    ("LEAD_BASE_HOURS", "add", 0.25, 0.0, 3.0),
    ("LEAD_HOURS_PER_K", "add", 0.05, 0.0, 0.5),
    ("LEAD_MAX_HOURS", "add", 0.8, 1.0, 8.0),
    ("OCC_RELEASE_COLD", "add", 2.0, 0.5, 15.0),
    ("EMPTY_CONFIRM_HOURS", "mul", 0.4, 0.05, 3.0),
]
N_THETA = len(KNOBS)


def base_constants(base: str) -> dict:
    from policies.ext_hbd import HeatBalanceDispatchPolicy as H
    from policies.ext_hbd_regime import REGIME_PARAMS

    if base == "hbd":
        return {k: float(getattr(H, k)) for k, *_ in KNOBS}
    # regime: the two sets share every knob above except the LEAD_* ones; take the mild values as the base
    mild = REGIME_PARAMS["mild"]
    return {k: float(mild.get(k, getattr(H, k))) for k, *_ in KNOBS}


def theta_to_overrides(theta, base: str) -> dict:
    b = base_constants(base)
    out = {}
    for (k, kind, step, lo, hi), t in zip(KNOBS, theta):
        v = b[k] * float(np.exp(step * t)) if kind == "mul" else b[k] + step * t
        out[k] = float(np.clip(v, lo, hi))
    return out


def theta_to_params(theta, base: str) -> dict:
    """PARAMS for policies.hbd_tune (HBDRegime for base=regime, HBDFlat for base=hbd)."""
    ov = theta_to_overrides(theta, base)
    if base == "hbd":
        return ov
    # LEAD_* differ between the regime sets: move each set by the same delta instead of overwriting
    from policies.ext_hbd_regime import REGIME_PARAMS

    b = base_constants(base)
    lead = {k for k in ov if k.startswith("LEAD_")}
    both = {k: v for k, v in ov.items() if k not in lead}
    params = {"both": both}
    for regime in ("mild", "cold"):
        params[regime] = {}
        for k in lead:
            lo, hi = next((lo, hi) for kk, _, _, lo, hi in KNOBS if kk == k)
            params[regime][k] = float(np.clip(REGIME_PARAMS[regime][k] + (ov[k] - b[k]), lo, hi))
    return params


def policy_class(base: str):
    from policies.hbd_tune import HBDFlat, HBDRegime

    return HBDFlat if base == "hbd" else HBDRegime


def run_window(task):
    try:
        from rl import sbenv

        t0 = time.time()
        env, meta, action_spec, evaluate = sbenv._make_env(task)
        base_cls = policy_class(task["base"])
        cls = type("ESh", (base_cls,), {"PARAMS": theta_to_params(task["theta"], task["base"])})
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
    """One window per station in --stations (cycled); fresh scenario and start day every generation."""
    from rl.mbrl import station_of
    from rl.train_rppo import list_scenarios

    stations = [x for x in a.stations.split(",") if x]
    by = {}
    for sid, path in list_scenarios(a.sets, a.sim, False):
        if sid.startswith(HELD_OUT_PREFIX):
            continue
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

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    tmp = ROOT / "runs" / "es" / "tmp"
    state_f, log_f = out / "es.pkl", out / "log.jsonl"
    if state_f.exists():  # our own state file, written below
        with open(state_f, "rb") as f:
            es, gen = pickle.load(f)
        print(f"[es-hbd] resume at generation {gen}", flush=True)
    else:
        es = cma.CMAEvolutionStrategy(np.zeros(N_THETA), a.sigma,
                                      {"popsize": a.pop, "seed": a.seed + 1, "bounds": [-3.0, 3.0], "verbose": -9})
        gen = 0
        (out / "config.json").write_text(json.dumps({**vars(a), "knobs": KNOBS}, indent=1), encoding="utf-8")
    t_start, last_gen = time.time(), 0.0
    ctx = get_context("spawn")
    with ctx.Pool(a.workers, initializer=sbenv.init_worker, initargs=(a.sim, True), maxtasksperchild=4) as pool:
        while gen < a.gens:
            elapsed = (time.time() - t_start) / 3600
            if gen > 0 and elapsed + last_gen > a.max_hours:
                print(f"[es-hbd] stop: {elapsed:.2f} h used, next generation would pass --max-hours {a.max_hours}",
                      flush=True)
                break
            tg = time.time()
            windows = pick_windows(a, gen)
            sampled = es.ask()
            cands = [np.zeros(N_THETA), np.asarray(es.mean, dtype=float)] + [np.asarray(x) for x in sampled]
            tasks = [dict(cand=k, win=w, theta=[float(v) for v in th], base=a.base, scenario=sid, config_path=path,
                          offset_days=off, steps=a.days * DAY, tmp_dir=str(tmp), seed=w)
                     for w, (sid, path, off) in enumerate(windows) for k, th in enumerate(cands)]
            scores = np.full((len(cands), len(windows)), np.nan)
            for res in pool.imap_unordered(run_window, tasks):
                if "error" in res:
                    print(f"[es-hbd] gen {gen} cand {res['cand']} win {res['win']} FAILED\n{res['error']}", flush=True)
                else:
                    scores[res["cand"], res["win"]] = res["score"]
            ok = np.all(np.isfinite(scores), axis=0)
            if not ok.any():
                print(f"[es-hbd] gen {gen}: no complete window, retrying", flush=True)
                continue
            ref = scores[0, ok].sum()
            fit = scores[:, ok].sum(axis=1) / ref - 1.0
            es.tell(sampled, [float(f) for f in fit[2:]])
            last_gen = (time.time() - tg) / 3600
            rec = dict(gen=gen, windows=[(s, o) for s, _, o in windows], ok=ok.tolist(),
                       ref_score=float(ref / ok.sum()), ref_scores=scores[0].tolist(), mean_theta=cands[1].tolist(),
                       mean_fit=float(fit[1]), fits=fit[2:].tolist(), thetas=[c.tolist() for c in cands[2:]],
                       per_window_mean=(scores[1] / scores[0]).tolist(), sigma=float(es.sigma), hours=last_gen)
            with open(log_f, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            gen += 1
            with open(state_f, "wb") as f:
                pickle.dump((es, gen), f)
            best = int(np.argmin(fit[2:])) + 2
            print(f"[es-hbd] gen {gen - 1}: CMA mean {100 * -fit[1]:+.2f}% vs reference | best sample "
                  f"{100 * -fit[best]:+.2f}% | sigma {es.sigma:.3f} | {last_gen * 60:.0f} min | "
                  f"mean theta {np.round(cands[1], 2).tolist()}", flush=True)
            write_best(out, es, a.base)
    write_best(out, es, a.base)
    cmd_plot(a)


def write_best(out, es, base):
    theta = [float(v) for v in es.mean]
    (out / "best_theta.json").write_text(json.dumps({"theta": theta, "base": base}), encoding="utf-8")
    (out / "best_params.json").write_text(json.dumps(theta_to_params(theta, base), indent=1), encoding="utf-8")


def cmd_params(a):
    """Write PARAMS for an arbitrary theta (e.g. a smoothed mean of the last generations)."""
    theta = json.loads(a.theta)
    print(json.dumps(theta_to_params(theta, a.base), indent=1))


def cmd_plot(a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = ROOT / a.out
    recs = [json.loads(line) for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if not recs:
        return
    g = np.array([r["gen"] for r in recs])
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
    for r in recs:
        ax[0].scatter(np.full(len(r["fits"]), r["gen"]), -100 * np.array(r["fits"]), s=10, color="0.6", alpha=0.6)
    ax[0].plot(g, [-100 * r["mean_fit"] for r in recs], "o-", color="tab:green", label="CMA mean (current policy)")
    ax[0].axhline(0, color="k", lw=0.8, label="reference constants (theta = 0)")
    ax[0].set(xlabel="generation", ylabel="% better than reference (training windows)",
              title="HBD fine-tune: learning curve (fresh windows each generation)")
    ax[0].legend(fontsize=8)
    th = np.array([r["mean_theta"] for r in recs])
    for i, (k, *_r) in enumerate(KNOBS):
        ax[1].plot(g, th[:, i], "o-", ms=3, label=k)
    ax[1].set(xlabel="generation", ylabel="theta (CMA mean)", title="Knobs (0 = reference value)")
    ax[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "es_learning.png", dpi=120)
    print(f"[es-hbd] figure -> {out / 'es_learning.png'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", default="runs/es/hbd_r1")
    t.add_argument("--base", choices=("regime", "hbd"), default="regime")
    t.add_argument("--sets", default="dev30,gen_train")
    t.add_argument("--windows", type=int, default=5)
    t.add_argument("--days", type=int, default=7)
    t.add_argument("--stations", default="fairbanks,denver,atlanta,phoenix,singapore")
    t.add_argument("--pop", type=int, default=8)
    t.add_argument("--gens", type=int, default=40)
    t.add_argument("--sigma", type=float, default=0.6)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--sim", default="corrected")
    t.add_argument("--workers", type=int, default=6)
    t.add_argument("--max-hours", type=float, default=8.0)
    p = sub.add_parser("plot")
    p.add_argument("--out", default="runs/es/hbd_r1")
    q = sub.add_parser("params")
    q.add_argument("--theta", required=True)
    q.add_argument("--base", choices=("regime", "hbd"), default="regime")
    a = ap.parse_args()
    {"train": cmd_train, "plot": cmd_plot, "params": cmd_params}[a.cmd](a)


if __name__ == "__main__":
    main()
