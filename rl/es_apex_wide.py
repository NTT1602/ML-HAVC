"""ES r3 on ApexCrown: direct policy search (CMA-ES) over the settings that actually move the score.

Why r3. r2 (rl/es_apex.py) learned 5 contextual settings (standby floor, start safety, lead) and tied
ApexCrown on held-out (-0.03%): in 5 of 6 generations every candidate tied, because those settings
rarely bind (the coldest zone never reaches the standby floor). r3 changes ONE thing, the search space:
  1. screen  move each of ~19 ApexCrown settings one step up and one step down, alone, on the same
             training windows as ApexCrown itself -> which settings change the score at all, and which way
  2. train   CMA-ES over the settings the screen found (top --k by best one-sided gain), with r2's recipe
             otherwise unchanged: heating stations (atlanta, denver, fairbanks), 3 fresh 6-day windows per
             generation, every candidate paired with ApexCrown on the same windows, fitness = pooled score /
             ApexCrown's pooled score - 1 (pooled = the leaderboard's averaging, so cold windows weigh most)
x = 0 is ApexCrown bit for bit; a setting is  default + step * x, clipped to [lo, hi].

    python -m rl.es_apex_wide screen --out runs/es/apex_wide_r3 --workers 3
    python -m rl.es_apex_wide train  --out runs/es/apex_wide_r3 --workers 3 --max-hours 4
    python -m rl.es_apex_wide plot   --out runs/es/apex_wide_r3
-> <out>/best_params.json is a PARAMS override for policies.ext_apex_crown:ApexCrownPolicy (sbx.evalrun --params).
Resumable: screen keeps finished rows in screen.jsonl; train keeps the CMA state in es.pkl after each generation.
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
# name, step, lo, hi  (default is read from ApexCrownPolicy.PARAMS)
SPACE = [
    ("comfort_margin", 0.04, 0.0, 0.3),
    ("precondition_hours", 0.5, 0.0, 4.0),
    ("comfort_cost", 20000.0, 15000.0, 200000.0),
    ("gas_cost_ratio", 0.1, 0.05, 1.0),
    ("hot_water_target", 3.0, 320.0, 350.0),
    ("response_scale", 0.1, 0.4, 1.2),
    ("heating_response_scale", 0.1, 0.4, 1.2),
    ("disturbance_rate", 0.1, 0.05, 0.8),
    ("residual_alpha", 0.2, 0.0, 1.0),
    ("early_preheat_hours", 0.5, 0.0, 4.0),
    ("preheat_safety", 0.2, 0.4, 2.0),
    ("night_lift_K", 1.0, 0.0, 4.0),
    ("night_lift_lead_hours", 1.0, 1.0, 8.0),
    ("water_floor", 3.0, 315.0, 345.0),
    ("water_ceiling", 3.0, 335.0, 350.0),
    ("water_offpeak_floor", 5.0, 295.0, 325.0),
    ("y_safety", 0.15, 0.3, 1.5),
    ("y_max_lead_hours", 0.5, 1.5, 5.0),
    ("margin_relax_max", 0.02, 0.0, 0.1),
]


def defaults():
    from policies.ext_apex_crown import ApexCrownPolicy
    return {n: float(ApexCrownPolicy.PARAMS[n]) for n, *_ in SPACE}


def to_params(names, x, d=None):
    """step units -> PARAMS override (only the names searched)."""
    d = d or defaults()
    spec = {n: (s, lo, hi) for n, s, lo, hi in SPACE}
    return {n: float(np.clip(d[n] + spec[n][0] * float(v), spec[n][1], spec[n][2])) for n, v in zip(names, x)}


def run_window(task):
    try:
        from policies.ext_apex_crown import ApexCrownPolicy
        from rl import sbenv

        t0 = time.time()
        env, meta, action_spec, evaluate = sbenv._make_env(task)
        cls = type("ApexCrownES3", (ApexCrownPolicy,), {"PARAMS": {**ApexCrownPolicy.PARAMS, **task["params"]}})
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


def _windows(a, gen):
    from rl.es_apex import pick_windows
    return pick_windows(a, gen)


def _run(pool, cands, windows, a, tag):
    """cands: list of PARAMS overrides -> scores [n_cand, n_win] (nan where a run failed)."""
    tmp = ROOT / "runs" / "es" / "tmp"
    tasks = [dict(cand=k, win=w, params=p, scenario=sid, config_path=path, offset_days=off, steps=a.days * DAY,
                  tmp_dir=str(tmp), seed=w)
             for k, p in enumerate(cands) for w, (sid, path, off) in enumerate(windows)]
    scores = np.full((len(cands), len(windows)), np.nan)
    for res in pool.imap_unordered(run_window, tasks):
        if "error" in res:
            print(f"[es3] {tag} cand {res['cand']} win {res['win']} FAILED\n{res['error']}", flush=True)
        else:
            scores[res["cand"], res["win"]] = res["score"]
    return scores


def _pool(a):
    from multiprocessing import get_context

    from rl import sbenv
    return get_context("spawn").Pool(a.workers, initializer=sbenv.init_worker, initargs=(a.sim, True), maxtasksperchild=8)


# --------------------------------------------------------------------------- 1. screen
def cmd_screen(a):
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    f = out / "screen.jsonl"
    done = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()] if f.exists() else []
    have = {(r["round"], r["name"]) for r in done}
    d = defaults()
    with _pool(a) as pool:
        for rnd in range(a.rounds):
            todo = [n for n, *_ in SPACE if (rnd, n) not in have]
            if not todo:
                continue
            windows = _windows(a, 900 + rnd)          # its own windows, never the train generations' (gen < 900)
            cands = [{}]
            for n in todo:
                cands += [to_params([n], [+1.0], d), to_params([n], [-1.0], d)]
            t0 = time.time()
            print(f"[es3] screen round {rnd}: {len(todo)} settings x 2 + ApexCrown on {len(windows)} windows "
                  f"{[(s, o) for s, _, o in windows]}", flush=True)
            sc = _run(pool, cands, windows, a, f"screen{rnd}")
            ok = np.all(np.isfinite(sc), axis=0)
            ref = sc[0, ok].sum()
            for i, n in enumerate(todo):
                up, dn = sc[1 + 2 * i, ok].sum(), sc[2 + 2 * i, ok].sum()
                row = dict(round=rnd, name=n, default=d[n], up_value=cands[1 + 2 * i][n], down_value=cands[2 + 2 * i][n],
                           up_pct=100 * (ref - up) / ref, down_pct=100 * (ref - dn) / ref,
                           up_win=(100 * (sc[0] - sc[1 + 2 * i]) / sc[0]).tolist(),
                           down_win=(100 * (sc[0] - sc[2 + 2 * i]) / sc[0]).tolist(),
                           windows=[(s, o) for s, _, o in windows], ref_score=float(ref / max(ok.sum(), 1)))
                with open(f, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(f"[es3]   {n:<24} {d[n]:>10.4g}  up {row['up_value']:<10.4g} {row['up_pct']:+.3f}%   "
                      f"down {row['down_value']:<10.4g} {row['down_pct']:+.3f}%", flush=True)
            print(f"[es3] screen round {rnd} done in {(time.time() - t0) / 60:.0f} min", flush=True)
    selected(a, verbose=True)


def screen_table(out):
    rows = [json.loads(l) for l in (out / "screen.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    agg = {}
    for r in rows:
        x = agg.setdefault(r["name"], dict(up=[], down=[], default=r["default"], up_value=r["up_value"], down_value=r["down_value"]))
        x["up"].append(r["up_pct"]); x["down"].append(r["down_pct"])
    return {n: dict(v, up=float(np.mean(v["up"])), down=float(np.mean(v["down"]))) for n, v in agg.items()}


def selected(a, verbose=False):
    """Settings for CMA: top --k by best one-sided gain, among those that move the score by > --min-effect %."""
    t = screen_table(ROOT / a.out)
    cand = [(max(v["up"], v["down"]), n) for n, v in t.items()
            if max(abs(v["up"]), abs(v["down"])) > a.min_effect]
    names = [n for _, n in sorted(cand, reverse=True)[: a.k]]
    if verbose:
        print(f"[es3] selected for CMA-ES ({len(names)}): {names}", flush=True)
        dead = [n for n, v in t.items() if max(abs(v['up']), abs(v['down'])) <= a.min_effect]
        print(f"[es3] no effect (|change| <= {a.min_effect}%): {dead}", flush=True)
    return names


# --------------------------------------------------------------------------- 2. train
def cmd_train(a):
    import cma

    out = ROOT / a.out
    state_f, log_f = out / "es.pkl", out / "log.jsonl"
    if state_f.exists():
        with open(state_f, "rb") as f:
            es, gen, names = pickle.load(f)
        print(f"[es3] resume at generation {gen}, settings {names}", flush=True)
    else:
        names = selected(a, verbose=True)
        if not names:
            print("[es3] the screen found no setting that moves the score: nothing to learn", flush=True)
            (out / "best_params.json").write_text("{}", encoding="utf-8")
            return
        es = cma.CMAEvolutionStrategy(np.zeros(len(names)), a.sigma,
                                      {"popsize": a.pop, "seed": a.seed + 1, "bounds": [-4.0, 4.0], "verbose": -9})
        gen = 0
        (out / "config.json").write_text(json.dumps(dict(vars(a), names=names), indent=1), encoding="utf-8")
    d = defaults()
    t_start, last_gen = time.time(), 0.0
    with _pool(a) as pool:
        while gen < a.gens:
            if gen > 0 and (time.time() - t_start) / 3600 + last_gen > a.max_hours:
                print(f"[es3] stop: the next generation would pass --max-hours {a.max_hours}", flush=True)
                break
            tg = time.time()
            windows = _windows(a, gen)
            sampled = es.ask()
            xs = [np.zeros(len(names)), np.asarray(es.mean, float)] + [np.asarray(x) for x in sampled]
            sc = _run(pool, [{}] + [to_params(names, x, d) for x in xs[1:]], windows, a, f"gen{gen}")
            ok = np.all(np.isfinite(sc), axis=0)
            if not ok.any():
                print(f"[es3] gen {gen}: no complete window, retrying", flush=True)
                continue
            fit = sc[:, ok].sum(axis=1) / sc[0, ok].sum() - 1.0
            es.tell(sampled, [float(v) for v in fit[2:]])
            last_gen = (time.time() - tg) / 3600
            rec = dict(gen=gen, names=names, windows=[(s, o) for s, _, o in windows], ok=ok.tolist(),
                       ref_score=float(sc[0, ok].mean()), mean_x=xs[1].tolist(), mean_params=to_params(names, xs[1], d),
                       mean_fit=float(fit[1]), fits=fit[2:].tolist(), xs=[x.tolist() for x in xs[2:]],
                       per_window_mean=(sc[1] / sc[0]).tolist(), sigma=float(es.sigma), hours=last_gen)
            with open(log_f, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            gen += 1
            with open(state_f, "wb") as f:
                pickle.dump((es, gen, names), f)
            print(f"[es3] gen {gen - 1}: CMA mean {100 * -fit[1]:+.2f}% vs ApexCrown | best sample {100 * -fit[2:].min():+.2f}% "
                  f"| sigma {es.sigma:.3f} | {last_gen * 60:.0f} min | {rec['windows']}", flush=True)
    best = to_params(names, np.asarray(es.mean, float), d)
    (out / "best_params.json").write_text(json.dumps(best, indent=1), encoding="utf-8")
    print(f"[es3] learned policy -> {out / 'best_params.json'}: {best}", flush=True)
    cmd_plot(a)


# --------------------------------------------------------------------------- figures
def cmd_plot(a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = ROOT / a.out
    C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    INK, INK2 = "#191919", "#666666"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "legend.frameon": False, "savefig.dpi": 150, "savefig.bbox": "tight"})
    if (out / "screen.jsonl").exists():
        t = screen_table(out)
        names = sorted(t, key=lambda n: max(t[n]["up"], t[n]["down"]))
        fig, ax = plt.subplots(figsize=(8, 0.32 * len(names) + 1.4))
        y = np.arange(len(names))
        ax.barh(y + 0.18, [t[n]["up"] for n in names], 0.34, color=C[1], label="one step up", zorder=2)
        ax.barh(y - 0.18, [t[n]["down"] for n in names], 0.34, color=C[0], label="one step down", zorder=2)
        ax.set_yticks(y, [f"{n} ({t[n]['default']:.4g})" for n in names])
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_xlabel("% better than ApexCrown on the screen windows (pooled; > 0 = better)")
        ax.legend(loc="lower right", fontsize=8)
        ax.set_title("Which ApexCrown settings move the score (one at a time, paired with ApexCrown)", loc="left", fontsize=10)
        fig.savefig(out / "fig_screen.png")
        plt.close(fig)
        print(f"[es3] figure -> {out / 'fig_screen.png'}", flush=True)
    if (out / "log.jsonl").exists():
        recs = [json.loads(l) for l in (out / "log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        if recs:
            names = recs[-1]["names"]
            fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
            g = np.array([r["gen"] for r in recs])
            for r in recs:
                ax[0].scatter(np.full(len(r["fits"]), r["gen"]), -100 * np.array(r["fits"]), s=10, color=INK2, alpha=0.5, lw=0)
            ax[0].plot(g, [-100 * r["mean_fit"] for r in recs], "o-", color=C[2], lw=2, label="learned policy (CMA mean)")
            ax[0].axhline(0, color=INK, lw=0.8)
            ax[0].set(xlabel="generation (fresh training windows each)", ylabel="% better than ApexCrown, same windows")
            ax[0].legend(fontsize=8)
            ax[0].set_title("Learning curve (grey = sampled candidates)", loc="left", fontsize=10)
            X = np.array([r["mean_x"] for r in recs])
            for i, n in enumerate(names):
                ax[1].plot(g, X[:, i], "o-", ms=3, color=C[i % len(C)], label=n)
            ax[1].axhline(0, color=INK, lw=0.8)
            ax[1].set(xlabel="generation", ylabel="setting, in steps from ApexCrown's value")
            ax[1].legend(fontsize=7, ncol=2)
            ax[1].set_title("What it learns", loc="left", fontsize=10)
            fig.savefig(out / "fig_learning.png")
            plt.close(fig)
            print(f"[es3] figure -> {out / 'fig_learning.png'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("screen", "train", "plot"):
        p = sub.add_parser(name)
        p.add_argument("--out", default="runs/es/apex_wide_r3")
        p.add_argument("--sets", default="dev30,gen_train")
        p.add_argument("--windows", type=int, default=3)
        p.add_argument("--days", type=int, default=6)
        p.add_argument("--stations", default="atlanta,denver,fairbanks")
        p.add_argument("--rounds", type=int, default=1, help="screen: independent window sets")
        p.add_argument("--k", type=int, default=8)
        p.add_argument("--min-effect", type=float, default=0.02)
        p.add_argument("--pop", type=int, default=8)
        p.add_argument("--gens", type=int, default=40)
        p.add_argument("--sigma", type=float, default=0.7)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--sim", default="corrected")
        p.add_argument("--workers", type=int, default=3)
        p.add_argument("--max-hours", type=float, default=4.0)
    a = ap.parse_args()
    {"screen": cmd_screen, "train": cmd_train, "plot": cmd_plot}[a.cmd](a)


if __name__ == "__main__":
    main()
