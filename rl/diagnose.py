"""Diagnostics for the residual-PPO experiments: why did E1 not beat CtrlX?

    python -m rl.diagnose --out runs/diag --workers 8 --determinism --snr \
        --weights runs/rppo/weights_it0026.json --heldout-baseline runs/rppo/eval_baseline.json

Three questions, each answered by paired simulations (same chunk, same weather, same occupancy):

1. --determinism  Is the simulator deterministic? Two CtrlX runs of one chunk must give the
                  same hourly rewards, and the residual policy with u = 0 must give CtrlX's.
                  (The paired reward of E2 relies on it.)
2. --weights W    Does policy W fail to learn, or learn without generalising? Its improvement
                  over CtrlX on training chunks (from the pool) next to held-out chunks
                  (gen_hold, the same chunks the trainer evaluates on), split by weather station.
3. --snr          How strong is the signal PPO has to find? Constant offsets u = +-snr_u on each
                  dimension, compared with CtrlX hour by hour: the effect of an action next to the
                  hour-to-hour spread of the reward itself, i.e. how much the paired reward
                  shrinks the noise. Also the effect by hour of day.

Writes <out>/diag.json (all numbers) and <out>/diag.md (tables for the report). CtrlX runs
on pool chunks are shared with the trainer through <pool-dir>/ctrlx_hourly.json.
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from policies.ctrl_x_rppo import ACTION_NAMES, N_ACTIONS  # noqa: E402
from rl import pool as P  # noqa: E402
from rl import sbenv  # noqa: E402
from rl.train_rppo import eval_specs, fmt_time, list_scenarios, resolve  # noqa: E402

DAY = P.DAY


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/diag")
    p.add_argument("--sim", default="corrected", choices=("shipped", "corrected"))
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--fast", dest="fast", action="store_true", default=True)
    p.add_argument("--no-fast", dest="fast", action="store_false")
    p.add_argument("--mock", action="store_true")
    # pool (must match the trainer's to share CtrlX runs)
    p.add_argument("--train-sets", default="dev30,gen_train")
    p.add_argument("--pool-dir", default="runs/pool")
    p.add_argument("--pool-per-scenario", type=int, default=P.POOL_DEFAULTS["per_scenario"])
    p.add_argument("--pool-seed", type=int, default=P.POOL_DEFAULTS["seed"])
    p.add_argument("--warmup-days", type=int, default=P.POOL_DEFAULTS["warmup_days"])
    p.add_argument("--chunk-days", type=int, default=P.POOL_DEFAULTS["chunk_days"])
    # held-out chunks (must match the trainer's eval chunks)
    p.add_argument("--eval-set", default="gen_hold")
    p.add_argument("--eval-n", type=int, default=8)
    p.add_argument("--eval-chunk-days", type=int, default=7)
    p.add_argument("--heldout-baseline", default=None, help="eval_baseline.json of a training run")
    # what to run
    p.add_argument("--determinism", action="store_true")
    p.add_argument("--weights", nargs="*", default=[], help="weights_itNNNN.json files to evaluate")
    p.add_argument("--train-n", type=int, default=16, help="pool chunks for the training-set evaluation")
    p.add_argument("--snr", action="store_true")
    p.add_argument("--snr-n", type=int, default=8, help="pool chunks for the constant-offset runs")
    p.add_argument("--snr-u", type=float, default=0.5)
    return p


def _label(path):
    path = Path(path)
    return f"{path.parent.name}/{path.stem}"


def main(argv=None):
    args = build_parser().parse_args(argv)
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp_dir = str(out / "_tmp")
    t0 = time.time()

    train_sc = list_scenarios(args.train_sets, args.sim, args.mock)
    pool_dir = resolve(args.pool_dir)
    pool = P.load_or_build_pool(pool_dir, train_sc, args.pool_per_scenario, args.warmup_days,
                                args.chunk_days, args.pool_seed)
    cache = P.RewardCache(pool_dir / "ctrlx_hourly.json")
    train_specs = P.spread(pool, args.train_n)
    snr_specs = P.spread(train_specs, args.snr_n) if args.snr else []

    eval_sc = list_scenarios(args.eval_set, args.sim, args.mock) if args.eval_n > 0 else []
    if args.mock:
        eval_sc = eval_sc[:4]
    ns = SimpleNamespace(eval_n=args.eval_n, warmup_min_days=args.warmup_days, eval_chunk_days=args.eval_chunk_days)
    held_specs = eval_specs(eval_sc, ns) if (eval_sc and args.weights) else []
    held_base = {}
    if args.heldout_baseline and resolve(args.heldout_baseline).exists():
        held_base = json.loads(resolve(args.heldout_baseline).read_text())

    weights = [(_label(w), json.loads(resolve(w).read_text())) for w in args.weights]

    # ------------------------------------------------------------------ tasks
    tasks = []

    def add(spec, role, mode, **kw):
        tasks.append(dict(spec, role=role, mode=mode, key=P.spec_key(spec), tmp_dir=tmp_dir,
                          weights=kw.pop("weights", None), log_std=None, **kw))

    if args.determinism:
        d = dict(pool[0], warmup_steps=DAY, chunk_steps=DAY)
        add(d, "det_a", "baseline")
        add(d, "det_b", "baseline")
        add(d, "det_zero", "fixed", const_u=[0.0] * N_ACTIONS)
    needed = {P.spec_key(s): s for s in train_specs + snr_specs if weights or s in snr_specs}
    for key, s in needed.items():
        if key not in cache:
            add(s, "pool_base", "baseline")
    for j, (label, w) in enumerate(weights):
        for s in train_specs:
            add(s, f"w{j}|train", "eval", weights=w)
        for s in held_specs:
            add(s, f"w{j}|held", "eval", weights=w)
    for s in held_specs:
        if P.spec_key(s) not in held_base and not any(t["role"] == "held_base" and t["key"] == P.spec_key(s)
                                                       for t in tasks):
            add(s, "held_base", "baseline")
    for s in snr_specs:
        for dim in range(N_ACTIONS):
            for sign in (+1, -1):
                u = [0.0] * N_ACTIONS
                u[dim] = sign * args.snr_u
                add(s, f"snr|{dim}|{sign:+d}", "fixed", const_u=u)
    for t in tasks:
        t.setdefault("seed", 0)
    tasks.sort(key=lambda t: -(t["warmup_steps"] + t["chunk_steps"]))
    print(f"[diag] {len(tasks)} simulations on {args.workers} workers "
          f"(pool {len(pool)} chunks, {len(cache)} CtrlX runs cached)", flush=True)

    try:
        sbenv.init_worker(args.sim, args.fast, None, args.mock)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"[diag] cannot load the simulator in {sys.executable}: {type(exc).__name__}: {exc}") from exc

    results = {}
    with mp.get_context("spawn").Pool(args.workers, initializer=sbenv.init_worker,
                                      initargs=(args.sim, args.fast, None, args.mock)) as workers:
        for n, res in enumerate(workers.imap_unordered(sbenv.run_chunk_safe, tasks), 1):
            if "error" in res:
                print(f"[diag] error on {res['scenario']} ({res['role']}):\n{res['error']}", flush=True)
                continue
            print(f"[diag]   {n}/{len(tasks)} {res['role']:12s} {res['scenario']} off {res['offset_days']}d "
                  f"score {abs(res['chunk_rate']):.5f} ({res['wall']:.0f}s) | {fmt_time(time.time() - t0)}",
                  flush=True)
            if res["role"] == "pool_base":
                cache.put(res["key"], res)
            elif res["role"] == "held_base":
                held_base[res["key"]] = res["chunk_rate"]
            results[(res["role"], res["key"])] = res
    cache.save()

    # ------------------------------------------------------------------ analysis
    report = dict(settings=vars(args), wall_s=round(time.time() - t0))
    md = ["# Chẩn đoán residual PPO", ""]

    if args.determinism:
        key = P.spec_key(dict(pool[0], warmup_steps=DAY, chunk_steps=DAY))
        a, b, z = (results.get((r, key)) for r in ("det_a", "det_b", "det_zero"))
        det = {}
        if a and b:
            det["ctrlx_twice_identical"] = bool(np.array_equal(a["rewards"], b["rewards"]))
            det["ctrlx_twice_max_abs_diff"] = float(np.max(np.abs(np.asarray(a["rewards"]) - b["rewards"])))
        if a and z:
            det["u0_equals_ctrlx"] = bool(np.array_equal(a["rewards"], z["rewards"]))
            det["u0_max_abs_diff"] = float(np.max(np.abs(np.asarray(a["rewards"]) - z["rewards"])))
        report["determinism"] = det
        md += ["## 1. Simulator có tất định không?", "",
               f"- Chạy CtrlX 2 lần trên cùng đoạn `{key}`: "
               f"{'giống hệt nhau' if det.get('ctrlx_twice_identical') else 'KHÁC nhau'} "
               f"(chênh lệch lớn nhất {det.get('ctrlx_twice_max_abs_diff', float('nan')):.3g}).",
               f"- Policy residual với u = 0 so với CtrlX: "
               f"{'giống hệt' if det.get('u0_equals_ctrlx') else 'KHÁC'} "
               f"(chênh lệch lớn nhất {det.get('u0_max_abs_diff', float('nan')):.3g}).", ""]

    if weights:
        report["weights"] = {}
        md += ["## 2. Policy học được nhưng không tổng quát, hay không học được?", "",
               "| Policy | Tập | Số đoạn | CtrlX | Policy | Cải thiện |", "|---|---|---|---|---|---|"]
        for j, (label, _) in enumerate(weights):
            entry = {}
            for part, specs_, base_of in (
                    ("train", train_specs, lambda k: cache.get(k)["chunk_rate"] if k in cache else None),
                    ("held", held_specs, lambda k: held_base.get(k))):
                rows = []
                for s in specs_:
                    k = P.spec_key(s)
                    r = results.get((f"w{j}|{part}", k))
                    b = base_of(k)
                    if r is not None and b is not None:
                        rows.append(dict(key=k, station=P.station_of(s["scenario"]), ctrlx=abs(b),
                                         policy=abs(r["chunk_rate"])))
                if not rows:
                    continue
                imp, se = P.improvement([x["ctrlx"] for x in rows], [x["policy"] for x in rows])
                by_station = {}
                for st in sorted({x["station"] for x in rows}):
                    sub = [x for x in rows if x["station"] == st]
                    by_station[st] = dict(n=len(sub), improvement_pct=P.improvement(
                        [x["ctrlx"] for x in sub], [x["policy"] for x in sub])[0])
                entry[part] = dict(n=len(rows), improvement_pct=imp, stderr_pct=se,
                                   ctrlx=float(np.mean([x["ctrlx"] for x in rows])),
                                   policy=float(np.mean([x["policy"] for x in rows])),
                                   by_station=by_station, chunks=rows)
                name = "train (pool)" if part == "train" else f"held-out ({args.eval_set})"
                md.append(f"| {label} | {name} | {len(rows)} | {entry[part]['ctrlx']:.5f} | "
                          f"{entry[part]['policy']:.5f} | {imp:+.2f}% ± {se:.2f}% |")
            report["weights"][label] = entry
        md.append("")
        for label, entry in report["weights"].items():
            for part, e in entry.items():
                md.append(f"- {label}, {part}: theo trạm thời tiết " + ", ".join(
                    f"{st} {v['improvement_pct']:+.1f}% (n={v['n']})" for st, v in e["by_station"].items()))
        md.append("")

    if snr_specs:
        snr = {}
        base_h = {P.spec_key(s): cache.get(P.spec_key(s)) for s in snr_specs if P.spec_key(s) in cache}
        all_base = np.concatenate([b["rewards"] for b in base_h.values()]) if base_h else np.zeros(0)
        md += ["## 3. Tín hiệu so với nhiễu", "",
               f"Mỗi dòng: giữ u cố định ({args.snr_u:+g} hoặc {-args.snr_u:+g} trên một chiều, các chiều khác 0) "
               f"trên {len(base_h)} đoạn {args.chunk_days} ngày, so từng giờ với CtrlX trên cùng đoạn.", "",
               f"Độ lệch chuẩn của reward theo giờ của chính CtrlX (nhiễu mà reward gốc phải chịu): "
               f"**{np.std(all_base):.2e}**.", "",
               "| Chiều | u | Cải thiện điểm | Hiệu ứng TB mỗi giờ | Độ lệch chuẩn của hiệu số | "
               "Tín hiệu/nhiễu (reward gốc) | Tín hiệu/nhiễu (ghép cặp) | Giảm phương sai |",
               "|---|---|---|---|---|---|---|---|"]
        for dim in range(N_ACTIONS):
            for sign in (+1, -1):
                deltas, b_rates, p_rates, by_hour = [], [], [], [[] for _ in range(24)]
                for k, b in base_h.items():
                    r = results.get((f"snr|{dim}|{sign:+d}", k))
                    if r is None:
                        continue
                    n = min(len(r["rewards"]), len(b["rewards"]))
                    d = np.asarray(r["rewards"][:n]) - b["rewards"][:n]
                    deltas.append(d)
                    b_rates.append(b["chunk_rate"])
                    p_rates.append(r["chunk_rate"])
                    h0 = r.get("start_hour") if r.get("start_hour") is not None else 0.0
                    for i, x in enumerate(d):
                        by_hour[int(round(h0 + i)) % 24].append(float(x))
                if not deltas:
                    continue
                d = np.concatenate(deltas)
                imp, se = P.improvement(b_rates, p_rates)
                mean_d, std_d = float(np.mean(d)), float(np.std(d))
                std_raw = float(np.std(all_base))
                cell = dict(dimension=ACTION_NAMES[dim], u=sign * args.snr_u, improvement_pct=imp, stderr_pct=se,
                            mean_hourly_effect=mean_d, std_hourly_effect=std_d, std_hourly_reward=std_raw,
                            snr_raw=abs(mean_d) / std_raw if std_raw else float("nan"),
                            snr_paired=abs(mean_d) / std_d if std_d else float("nan"),
                            variance_reduction=(std_raw / std_d) ** 2 if std_d else float("nan"),
                            effect_by_hour=[float(np.mean(h)) if h else None for h in by_hour])
                snr[f"{ACTION_NAMES[dim]}{sign:+d}"] = cell
                md.append(f"| {ACTION_NAMES[dim]} | {sign * args.snr_u:+g} | {imp:+.2f}% ± {se:.2f}% | "
                          f"{mean_d:+.2e} | {std_d:.2e} | {cell['snr_raw']:.3f} | {cell['snr_paired']:.3f} | "
                          f"{cell['variance_reduction']:.0f}× |")
        report["snr"] = snr
        md += ["", "Cải thiện điểm > 0 nghĩa là offset cố định đó tốt hơn CtrlX trên các đoạn này. "
                   "\"Giảm phương sai\" = (độ lệch chuẩn reward gốc / độ lệch chuẩn hiệu số)²: "
                   "reward ghép cặp ít nhiễu hơn bao nhiêu lần.", ""]

    md.append(f"_Thời gian chạy: {fmt_time(report['wall_s'])}._")
    (out / "diag.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    (out / "diag.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"[diag] wrote {out / 'diag.json'} and {out / 'diag.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
