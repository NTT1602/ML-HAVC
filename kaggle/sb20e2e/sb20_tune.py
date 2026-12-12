#!/usr/bin/env python3
"""Rebuild sb20 from sb19, end to end, on the competition's own simulator and training data.

This is the procedure that produced sb20 (report Section 3.2 (4) and 3.3), packaged to run
inside one Kaggle notebook:

  Stage 1  CMA-ES over 7 constants of sb19 (5 generations x 8 candidates, seed 2026) on TRAIN6:
           six 5-day scenarios from buildings 1, 2 and 7, disjoint from the b8 / EVAL6 benches.
           A candidate with more than 5 false occupancy releases is penalised and cannot become
           the incumbent.
  Stage 2  Choose the deep-cold preheat guard for the tuned constants on two 30-day Fairbanks
           scenarios: among the candidates with no false release, the lowest cost.
  Stage 3  (optional) Check the result against sb19 on b8 (one official building, 5 climates, 7 d).

Output (in --out): sb20_params.json (read by the submission notebook), tune_state.json (every
evaluation), report.md.

Runs locally too:  python kaggle/sb20e2e/sb20_tune.py --mount ../../comp_data --out runs/sb20e2e
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# ---------------------------------------------------------------- scenario panels
TRAIN6 = (
    "building_train_1/fairbanks_1",
    "building_train_1/phoenix_5",
    "building_train_1/atlanta_2",
    "building_train_1/singapore_8",
    "building_train_2/denver_8",
    "building_train_7/atlanta_8",
)
COLD30 = (
    "building_train_8/fairbanks_8",
    "building_train_1/fairbanks_1",
)
B8 = (
    "building_train_8/atlanta_1",
    "building_train_8/denver_6",
    "building_train_8/fairbanks_8",
    "building_train_8/phoenix_4",
    "building_train_8/singapore_7",
)

# (name, lo, hi, init = sb19 value, sigma0, log_scale)
SPACE = (
    ("margin_floor",       0.012, 0.050, 0.030,  0.008, False),
    ("MARGIN_SIGMA",       0.70,  2.10,  1.373,  0.25,  False),
    ("COMFORT_W_PER_K",    18000, 58000, 34146,  0.20,  True),
    ("DISTURBANCE_RATE",   0.50,  0.92,  0.847,  0.08,  False),
    ("HOT_WATER_ACTIVE",   312.0, 334.0, 319.85, 4.0,   False),
    ("LEAD_MIN_HOURS",     0.40,  0.95,  0.746,  0.12,  False),
    ("bayes_tier2_p_heat", 0.990, 0.999, 0.995,  0.002, False),
)
FP_ALLOWED = 5          # false releases tolerated on TRAIN6
FP_PENALTY = 0.0002     # added cost per false release above FP_ALLOWED

# Guard candidates for stage 2 (outdoor 24 h mean below out_c AND cold gap above gap_k).
GUARDS = (
    ("guard_off",   {"deep_cold_preheat": False}),
    ("guard_-6_8",  {"deep_cold_preheat": True, "deep_cold_out_c": -6.0,  "deep_cold_gap_k": 8.0}),
    ("guard_-9_10", {"deep_cold_preheat": True, "deep_cold_out_c": -9.0,  "deep_cold_gap_k": 10.0}),
    ("guard_-11_11", {"deep_cold_preheat": True, "deep_cold_out_c": -11.0, "deep_cold_gap_k": 11.0}),
)

_W: dict = {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- simulator (worker side)
def worker_init(mount: str, fast: bool) -> None:
    """Import the competition simulator from the data mount, like the gateway does."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    if not (HERE / "sb20_controller.py").is_file():  # local run from the repo: policies/ holds sb19
        sys.path.insert(0, str(HERE.parents[1] / "policies"))
    root = str(Path(mount).resolve())
    scratch = Path(tempfile.gettempdir()) / "smart_buildings_cache"
    for var, sub in (("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "matplotlib")):
        (scratch / sub).mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(var, str(scratch / sub))
    if root not in sys.path:
        sys.path.insert(0, root)
    os.chdir(root)  # config.gin data paths are relative to the mount
    from smart_buildings import evaluate
    _W.update(mount=root, evaluate=evaluate, patched=())
    if fast:
        try:
            try:
                import fastpatch  # bit-identical speed patch, embedded next to this file in the notebook
            except ImportError:
                sys.path.insert(0, str(HERE.parents[1]))  # local run from the repo: sbx/fastpatch.py
                from sbx import fastpatch
            _W["patched"] = fastpatch.apply(None, dense_air_side=True, exact_zone_means=True)
        except Exception as exc:  # the plain simulator gives the same numbers, only slower
            print(f"[sb20_tune] fastpatch not applied ({type(exc).__name__}: {exc})", flush=True)


def run_one(task: dict) -> dict:
    """One scenario, `days` days from its start, under SB20Policy(params). Cost per step + FP count."""
    try:  # notebook: the single controller file written cell by cell
        from sb20_controller import SB20Policy
    except ImportError:  # local run from the repo
        from sb20_policy import SB20Policy

    ev = _W["evaluate"]
    sid, days, params = task["sid"], int(task["days"]), task["params"]
    config = Path(_W["mount"]) / "smart_buildings" / "training_scenarios" / sid / "config.gin"
    env = ev.load_hybrid_environment(config)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, config.parent)
    spec = env.action_spec()
    pol = SB20Policy(meta, spec, params=params)

    # One wrapper on the reward function: the cost terms of this step and the true occupancy
    # (only used to count false releases, never seen by the policy).
    zone_keys = [z.replace("VAV_", "room_") for z in pol.zones]
    last = {"resp": None, "occ": np.zeros(pol.nz)}
    fn = env.reward_function
    original = fn.compute_reward

    def compute_reward(reward_info):
        zi = reward_info.zone_reward_infos
        occ = np.zeros(pol.nz)
        for i, rk in enumerate(zone_keys):
            if rk in zi:
                occ[i] = float(zi[rk].average_occupancy)
        last["occ"] = occ
        resp = original(reward_info)
        last["resp"] = resp
        return resp

    fn.compute_reward = compute_reward

    obs, _ = env.reset()
    n_steps = days * 288
    tot_r = tot_c = tot_e = tot_k = 0.0
    empty_n = tp = fp = 0
    t0 = time.time()
    n = 0
    for _ in range(n_steps):
        act = ev.validate_action(pol.get_action(obs), spec)
        obs, rew, term, trunc, _ = env.step(act)
        n += 1
        tot_r += float(rew)
        r = last["resp"]
        if r is not None:
            # same signs as rl/sbenv.ComponentTap; each term is reported negated below
            tot_c += float(r.productivity_weight) * float(r.normalized_productivity_regret)
            tot_e += -float(r.energy_cost_weight) * float(r.normalized_energy_cost)
            tot_k += -float(r.carbon_emission_weight) * float(r.normalized_carbon_emission)
        # False releases: afternoon steps (12-19 h) of occupied days, room released while occupied.
        occ = last["occ"]
        hr = int(getattr(pol, "_hour_now", 12.0)) % 24
        if occ.sum() > 0 and 12 <= hr < 19:
            empty = occ <= 0.0
            empty_n += int(empty.sum())
            if pol.OCC_ENABLED and not pol.sense_dead and not pol.day_off and pol.leaving:
                rel = pol.released.copy()
            else:
                rel = np.zeros(pol.nz, dtype=bool)
            if hasattr(pol, "_b_p") and pol.v3.get("bayes_occ", False):
                if getattr(pol, "_hour_now", 0.0) >= getattr(pol, "_b_rel_hr_today", 13.0):
                    pe = pol._b_p[:, 0]
                    rel = rel | (pe >= min(pol.v3["bayes_tier2_p_cool"], pol.v3["bayes_tier2_p_heat"]))
            tp += int((rel & empty).sum())
            fp += int((rel & ~empty).sum())
        if term or trunc:
            break
    return dict(tag=task["tag"], sid=sid, days=days,
                score=-tot_r / n_steps, comfort=-tot_c / n_steps, energy=-tot_e / n_steps,
                carbon=-tot_k / n_steps, recall=tp / max(empty_n, 1), fp=fp, steps=n,
                wall=time.time() - t0)


# ---------------------------------------------------------------- driver side
class Evaluator:
    def __init__(self, mount: str, workers: int, fast: bool, state: dict, state_path: Path):
        self.pool = get_context("spawn").Pool(workers, initializer=worker_init,
                                              initargs=(mount, fast), maxtasksperchild=8)
        self.state = state
        self.state_path = state_path

    def batch(self, label: str, specs: list[tuple[str, dict]], scen: tuple[str, ...], days: int) -> dict:
        tasks = [dict(tag=tag, sid=sid, days=days, params=params) for tag, params in specs for sid in scen]
        by_tag: dict = {tag: [] for tag, _ in specs}
        t0 = time.time()
        for r in self.pool.imap_unordered(run_one, tasks):
            by_tag[r["tag"]].append(r)
            log(f"  [{label}] {r['tag']:<14} {r['sid']:<30} cost={r['score']:.6f} "
                f"(c={r['comfort']:.6f} e={r['energy']:.6f} k={r['carbon']:.6f}) fp={r['fp']} {r['wall']:.0f}s")
        out = {}
        for tag, params in specs:
            rs = sorted(by_tag[tag], key=lambda x: x["sid"])
            out[tag] = dict(
                params=params,
                score=float(np.mean([r["score"] for r in rs])),
                comfort=float(np.mean([r["comfort"] for r in rs])),
                energy=float(np.mean([r["energy"] for r in rs])),
                carbon=float(np.mean([r["carbon"] for r in rs])),
                recall=float(np.mean([r["recall"] for r in rs])),
                fp=int(sum(r["fp"] for r in rs)),
                per_scenario={r["sid"]: {k: r[k] for k in ("score", "comfort", "energy", "carbon", "recall", "fp")}
                              for r in rs},
            )
        log(f"=== {label}: {len(tasks)} runs in {(time.time() - t0) / 60:.1f} min")
        self.state.setdefault("evaluations", {})[label] = out
        self.save()
        return out

    def save(self):
        self.state_path.write_text(json.dumps(self.state, indent=2), encoding="utf-8")

    def close(self):
        self.pool.close()
        self.pool.join()


def from_x(x: np.ndarray) -> dict:
    out = {}
    for i, (k, lo, hi, init, s0, is_log) in enumerate(SPACE):
        v = init * math.exp(float(x[i]) * s0) if is_log else init + float(x[i]) * s0
        out[k] = float(np.clip(v, lo, hi))
    return out


def stage1_cma(E: Evaluator, gens: int, popsize: int, days: int) -> dict:
    """(mu/mu_w, lambda)-CMA-ES in normalised coordinates (x=0 is sb19, unit step = sigma0)."""
    log(f"STAGE 1: CMA-ES over {len(SPACE)} constants, {gens} x {popsize}, TRAIN6 {days} d")
    d = len(SPACE)
    rng = np.random.RandomState(2026)
    base = E.batch("cma_base", [("sb19", {})], TRAIN6, days)["sb19"]
    best_score, best_params = base["score"], {}
    log(f"  sb19 on TRAIN6: {best_score:.6f} (fp={base['fp']})")

    mean, sigma, C = np.zeros(d), 1.0, np.eye(d)
    mu = popsize // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1.0 / np.sum(w ** 2)
    cc = (4.0 + mueff / d) / (d + 4.0 + 2.0 * mueff / d)
    cs = (mueff + 2.0) / (d + mueff + 5.0)
    c1 = 2.0 / ((d + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((d + 2.0) ** 2 + mueff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mueff - 1.0) / (d + 1.0)) - 1.0) + cs
    chi_n = math.sqrt(d) * (1.0 - 1.0 / (4.0 * d) + 1.0 / (21.0 * d * d))
    pc, ps = np.zeros(d), np.zeros(d)
    history = [dict(gen=0, best_score=best_score)]

    for g in range(1, gens + 1):
        eigvals, B = np.linalg.eigh(0.5 * (C + C.T))
        D = np.sqrt(np.maximum(eigvals, 1e-8))
        xs, specs = [], []
        for i in range(popsize):
            x = np.clip(mean + sigma * (B @ (D * rng.randn(d))), -3.0, 3.0)
            xs.append(x)
            specs.append((f"g{g}_p{i}", from_x(x)))
        res = E.batch(f"cma_g{g}", specs, TRAIN6, days)
        fits = [res[f"g{g}_p{i}"]["score"] + FP_PENALTY * max(0, res[f"g{g}_p{i}"]["fp"] - FP_ALLOWED)
                for i in range(popsize)]
        order = np.argsort(fits)
        top = res[f"g{g}_p{int(order[0])}"]
        if top["score"] < best_score - 1e-7 and top["fp"] <= FP_ALLOWED:
            best_score, best_params = top["score"], from_x(xs[int(order[0])])
        log(f"  gen {g}: generation best {top['score']:.6f} (fp={top['fp']}), incumbent {best_score:.6f} "
            f"({(base['score'] - best_score) / base['score'] * 100:+.2f}% vs sb19), sigma={sigma:.3f}")

        old = mean.copy()
        mean = sum(w[j] * xs[int(order[j])] for j in range(mu))
        inv_sqrt_c = B @ np.diag(1.0 / D) @ B.T
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (inv_sqrt_c @ ((mean - old) / sigma))
        hsig = 1.0 if np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * g)) < (1.4 + 2 / (d + 1)) * chi_n else 0.0
        pc = (1 - cc) * pc + hsig * math.sqrt(cc * (2 - cc) * mueff) * ((mean - old) / sigma)
        art = np.array([(xs[int(order[j])] - old) / sigma for j in range(mu)])
        C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
             + cmu * (art.T @ np.diag(w) @ art))
        sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chi_n - 1))
        history.append(dict(gen=g, generation_best=top["score"], best_score=best_score, sigma=sigma,
                            best_params=best_params))
    out = dict(base_score=base["score"], best_score=best_score, best_params=best_params, history=history)
    E.state["stage1"] = out
    E.save()
    return out


def stage2_guard(E: Evaluator, tuned: dict, days: int) -> dict:
    log(f"STAGE 2: preheat guard for the tuned constants, {len(COLD30)} Fairbanks scenarios x {days} d")
    specs = [(name, {**tuned, **g}) for name, g in GUARDS]
    res = E.batch("guard", specs, COLD30, days)
    clean = [(r["score"], name) for name, r in res.items() if r["fp"] == 0]
    if clean:
        chosen = min(clean)[1]
        why = "lowest cold cost among the candidates with no false release"
    else:
        chosen = min((r["fp"], r["score"], name) for name, r in res.items())[2]
        why = "no candidate was free of false releases: fewest false releases, then lowest cost"
    for name, r in res.items():
        log(f"  {name:<13} cold cost {r['score']:.6f}  comfort {r['comfort']:.6f}  fp {r['fp']}"
            + ("   <- chosen" if name == chosen else ""))
    out = dict(results={k: {kk: v[kk] for kk in ("score", "comfort", "fp")} for k, v in res.items()},
               chosen=chosen, why=why)
    E.state["stage2"] = out
    E.save()
    return out


def stage3_validate(E: Evaluator, final: dict, days: int) -> dict:
    log(f"STAGE 3: sb19 vs the result on b8 ({len(B8)} scenarios x {days} d)")
    res = E.batch("validate_b8", [("sb19", {}), ("sb20", final)], B8, days)
    a, b = res["sb19"]["score"], res["sb20"]["score"]
    out = dict(sb19=a, sb20=b, gain_pct=(a - b) / a * 100, fp_sb20=res["sb20"]["fp"])
    log(f"  b8: sb19 {a:.6f} -> sb20 {b:.6f} ({out['gain_pct']:+.2f}%), fp {out['fp_sb20']}")
    E.state["stage3"] = out
    E.save()
    return out


def write_report(state: dict, path: Path) -> None:
    L = ["# sb20 end-to-end tuning report", "", f"Started {state['started']}, finished {state.get('finished', '-')}.", ""]
    s1 = state.get("stage1")
    if s1:
        L += ["## Stage 1: CMA-ES on TRAIN6", "",
              f"sb19 {s1['base_score']:.6f} -> incumbent {s1['best_score']:.6f} "
              f"({(s1['base_score'] - s1['best_score']) / s1['base_score'] * 100:+.2f}%)", "",
              "| gen | generation best | incumbent | sigma |", "|---|---|---|---|"]
        for h in s1["history"][1:]:
            L.append(f"| {h['gen']} | {h['generation_best']:.6f} | {h['best_score']:.6f} | {h['sigma']:.3f} |")
        L += ["", "| constant | sb19 | tuned |", "|---|---|---|"]
        for k, *_rest in SPACE:
            init = _rest[2]
            L.append(f"| {k} | {init} | {s1['best_params'].get(k, init):.6g} |")
        L.append("")
    s2 = state.get("stage2")
    if s2:
        L += ["## Stage 2: preheat guard (30-day Fairbanks)", "", "| guard | cold cost | comfort/step | false releases |",
              "|---|---|---|---|"]
        for k, r in s2["results"].items():
            mark = " **(chosen)**" if k == s2["chosen"] else ""
            L.append(f"| {k}{mark} | {r['score']:.6f} | {r['comfort']:.6f} | {r['fp']} |")
        L += ["", f"Rule: {s2['why']}.", ""]
    s3 = state.get("stage3")
    if s3:
        L += ["## Stage 3: check on b8 (7 days)", "",
              f"sb19 {s3['sb19']:.6f} -> sb20 {s3['sb20']:.6f} ({s3['gain_pct']:+.2f}%), false releases {s3['fp_sb20']}", ""]
    if state.get("final_params"):
        L += ["## Final parameters (sb20_params.json)", "", "```json", json.dumps(state["final_params"], indent=2), "```", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mount", required=True, help="folder that holds smart_buildings/ (the competition data)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--pop", type=int, default=8)
    ap.add_argument("--train-days", type=int, default=5)
    ap.add_argument("--cold-days", type=int, default=30)
    ap.add_argument("--val-days", type=int, default=7, help="0 skips stage 3")
    ap.add_argument("--no-fast", action="store_true", help="plain simulator (same numbers, slower)")
    args = ap.parse_args(argv)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    mount = str(Path(args.mount).resolve())
    state = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), args=vars(args))
    E = Evaluator(mount, args.workers, not args.no_fast, state, out / "tune_state.json")
    t0 = time.time()
    try:
        s1 = stage1_cma(E, args.gens, args.pop, args.train_days)
        tuned = s1["best_params"]
        s2 = stage2_guard(E, tuned, args.cold_days)
        final = {**tuned, **dict(GUARDS)[s2["chosen"]]}
        state["final_params"] = final
        (out / "sb20_params.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
        log(f"wrote {out / 'sb20_params.json'}: {final}")
        if args.val_days > 0:
            stage3_validate(E, final, args.val_days)
    finally:
        E.close()
        state["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        state["wall_hours"] = (time.time() - t0) / 3600
        E.save()
        write_report(state, out / "report.md")
    log(f"done in {(time.time() - t0) / 3600:.2f} h; report {out / 'report.md'}")
    return state


if __name__ == "__main__":
    main()
