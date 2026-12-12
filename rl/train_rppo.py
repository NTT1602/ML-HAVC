"""Train the CtrlX residual with PPO, in parallel simulator workers.

Run from the workspace root (the folder that holds policies/, sbx/, rl/):

    python -m rl.train_rppo --mock --iters 2 --workers 2 --chunks 4 --chunk-days 1   # pipeline test, no simulator
    python -m rl.train_rppo --iters 1 --workers 4 --chunks 4 --chunk-days 1 --eval-n 2 --out runs/rppo_smoke
    python -m rl.train_rppo --iters 40 --workers 6 --out runs/rppo                   # the real run (hours)
    python -m rl.train_rppo --out runs/rppo --resume                                 # continue after a stop
    python -m rl.train_rppo --out runs/rppo --export best                            # write policies/ctrl_x_rppo_weights.py

One iteration:
  1. sample `--chunks` (scenario, start offset, warm-up length) from the training sets;
  2. every worker runs one chunk: CtrlX alone for the warm-up, then CtrlX + residual u ~ N(actor(f), std)
     decided hourly for `--chunk-days`, and returns (features, u, summed reward) per decision;
  3. the learner runs PPO on the batch (rl/ppo.py), then updates the feature normaliser;
  4. every `--eval-every` iterations the *mean* residual is evaluated on fixed chunks of the
     held-out set and compared with CtrlX on the very same chunks (cached once): paired
     difference = improvement estimate, used to keep the best weights.

Everything is written under --out: history.jsonl (one line per iteration), latest.npz
(resume point), eval_baseline.json (cached CtrlX chunks), weights_itNNNN.json (each evaluated
policy) and best.json.

Experiment switches (see rl/README.md):
  --paired              E2: train on a fixed pool of chunks (rl/pool.py) and use the paired reward
                        r_policy - r_CtrlX hour by hour (CtrlX's run on each chunk is simulated once
                        and cached in --pool-dir). Also evaluates the mean policy on --train-eval-n
                        pool chunks, to compare training-set and held-out improvement.
  --action-mask 0,0,1   E3: learn only the unmasked residual dimensions (low, high, water).
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from policies.ctrl_x_rppo import ACTION_NAMES, FEATURE_NAMES, N_ACTIONS, N_FEATURES  # noqa: E402
from rl import sbenv  # noqa: E402
from rl import pool as P  # noqa: E402
from rl.ppo import ResidualPPO  # noqa: E402

DAY = sbenv.STEPS_PER_DAY
EPISODE_DAYS = 30
CRITIC_EXTRA = ("warm_rate_x100",)


# ----------------------------------------------------------------------------- scenarios
def list_scenarios(names, sim, mock):
    if mock:
        return [(f"toy/b{i}", f"toy_{i}") for i in range(8)]
    from sbx import scenarios

    out = []
    for name in [n.strip() for n in names.split(",") if n.strip()]:
        for path in scenarios.config_paths(name, sim=sim):
            out.append((scenarios.scenario_id(Path(path)), str(path)))
    seen, unique = set(), []
    for sid, path in out:
        if sid not in seen:
            seen.add(sid)
            unique.append((sid, path))
    return unique


def make_train_tasks(rng, scenarios, args, weights, log_std, tmp_dir):
    tasks = []
    for _ in range(args.chunks):
        sid, path = scenarios[int(rng.integers(len(scenarios)))]
        warm = int(rng.integers(args.warmup_min_days * DAY, args.warmup_max_days * DAY + 1))
        span_days = math.ceil((warm + args.chunk_days * DAY) / DAY)
        offset = int(rng.integers(0, max(1, EPISODE_DAYS - span_days)))
        tasks.append(dict(scenario=sid, config_path=path, offset_days=offset, warmup_steps=warm,
                          chunk_steps=args.chunk_days * DAY, mode="train", weights=weights,
                          log_std=log_std, seed=int(rng.integers(2**31 - 1)), tmp_dir=tmp_dir))
    return tasks


def eval_specs(scenarios, args):
    """Fixed held-out chunks: spread over the set, staggered start offsets."""
    n = min(args.eval_n, len(scenarios))
    picks = [scenarios[int(i)] for i in np.linspace(0, len(scenarios) - 1, n).round().astype(int)]
    max_off = max(1, EPISODE_DAYS - args.warmup_min_days - args.eval_chunk_days - 1)
    specs = []
    for i, (sid, path) in enumerate(picks):
        specs.append(dict(scenario=sid, config_path=path, offset_days=(i * 5) % max_off,
                          warmup_steps=args.warmup_min_days * DAY, chunk_steps=args.eval_chunk_days * DAY,
                          seed=1000 + i))
    return specs


spec_key = P.spec_key


# ----------------------------------------------------------------------------- helpers
def to_jsonable(weights):
    return {k: ([np.asarray(x).tolist() for x in v] if isinstance(v, list) else np.asarray(v).tolist())
            for k, v in weights.items()}


def export_weights(weights_json, dest, note):
    """Write policies/ctrl_x_rppo_weights.py from a weights dict (lists of floats)."""
    def fmt(x):
        if isinstance(x, list):
            return "[" + ", ".join(fmt(v) for v in x) + "]"
        return repr(float(f"{x:.8g}"))

    # The note lands in a docstring: a Windows path there ("C:\Users\...") is a \U escape -> SyntaxError.
    note = note.replace("\\", "/")
    lines = [
        '"""Trained residual for policies/ctrl_x_rppo.py -- written by rl/train_rppo.py, do not edit.',
        "",
        note,
        '"""',
        "",
        "WEIGHTS = {",
    ]
    for key in ("W", "b"):
        lines.append(f"    {key!r}: [")
        for arr in weights_json[key]:
            lines.append(f"        {fmt(arr)},")
        lines.append("    ],")
    for key in ("obs_mean", "obs_var"):
        lines.append(f"    {key!r}: {fmt(weights_json[key])},")
    lines.append("}")
    Path(dest).write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_checkpoint(out, agent, it, rng, best):
    state = agent.state_dict()
    state["iteration"] = np.array(it)
    state["rng"] = np.frombuffer(json.dumps(rng.bit_generator.state).encode(), dtype=np.uint8)
    state["best"] = np.frombuffer(json.dumps(best).encode(), dtype=np.uint8)
    tmp = out / "latest.tmp.npz"
    np.savez(tmp, **state)
    os.replace(tmp, out / "latest.npz")


def load_checkpoint(out, agent, rng):
    d = dict(np.load(out / "latest.npz"))
    agent.load_state_dict(d)
    rng.bit_generator.state = json.loads(bytes(d["rng"]).decode())
    return int(d["iteration"]) + 1, json.loads(bytes(d["best"]).decode())


def fmt_time(s):
    s = int(s)
    return f"{s // 3600}h{(s % 3600) // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


# ----------------------------------------------------------------------------- main
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/rppo")
    p.add_argument("--sim", default="corrected", choices=("shipped", "corrected"))
    p.add_argument("--train-sets", default="dev30,gen_train")
    p.add_argument("--eval-set", default="gen_hold")
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--chunks", type=int, default=None, help="chunks per iteration (default 2 x workers)")
    p.add_argument("--chunk-days", type=int, default=7)
    p.add_argument("--warmup-min-days", type=int, default=1)
    p.add_argument("--warmup-max-days", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-n", type=int, default=8)
    p.add_argument("--eval-chunk-days", type=int, default=7)
    p.add_argument("--eval-baseline-from", default=None,
                   help="eval_baseline.json of an earlier run with the same held-out chunks (saves 8 simulations)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--fast", dest="fast", action="store_true", default=True)
    p.add_argument("--no-fast", dest="fast", action="store_false")
    p.add_argument("--cenv", default=None, help="passed to cenv.install like evalrun --cenv")
    p.add_argument("--mock", action="store_true", help="toy building instead of the simulator")
    p.add_argument("--maxtasksperchild", type=int, default=None)
    p.add_argument("--max-hours", type=float, default=None,
                   help="time budget for this invocation: the iteration expected to be the last one is "
                        "evaluated, then training stops cleanly (resume later with --resume)")
    # paired reward (E2) / action mask (E3)
    p.add_argument("--paired", action="store_true", help="reward = r_policy - r_CtrlX on the same chunk and hour")
    p.add_argument("--pool-dir", default="runs/pool", help="chunk pool + cached CtrlX hourly rewards")
    p.add_argument("--pool-per-scenario", type=int, default=P.POOL_DEFAULTS["per_scenario"])
    p.add_argument("--pool-seed", type=int, default=P.POOL_DEFAULTS["seed"])
    p.add_argument("--train-eval-n", type=int, default=8,
                   help="--paired: pool chunks on which the mean policy is also evaluated (training-set curve)")
    p.add_argument("--action-mask", default="1,1,1", help="which of (low, high, water) are learned, e.g. 0,0,1")
    # PPO
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--log-std-init", type=float, default=-1.0)
    p.add_argument("--lr-actor", type=float, default=3e-4)
    p.add_argument("--lr-critic", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--gamma", type=float, default=0.97)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--reward-scale", type=float, default=None, help="default 10, or 100 with --paired")
    # export
    p.add_argument("--export", default=None, metavar="best|latest|weights_itNNNN.json",
                   help="only export weights to --export-to and exit")
    p.add_argument("--export-to", default=str(WORKSPACE / "policies" / "ctrl_x_rppo_weights.py"))
    return p


def do_export(args, out):
    if args.export == "latest":
        agent = ResidualPPO(N_FEATURES, N_ACTIONS, len(CRITIC_EXTRA), hidden=args.hidden)
        agent.load_state_dict(dict(np.load(out / "latest.npz")))
        weights, note = to_jsonable(agent.actor_weights()), f"source: {out}/latest.npz"
    else:
        name = args.export
        if name == "best":
            best = json.loads((out / "best.json").read_text()) if (out / "best.json").exists() else {}
            name = best.get("weights_file")
            if not name:
                Path(args.export_to).write_text(
                    '"""No evaluated residual beat CtrlX on the held-out chunks: u = 0, i.e. plain CtrlX."""\n\n'
                    "WEIGHTS = None\n", encoding="utf-8")
                print(f"[rppo] no evaluated policy beat CtrlX; wrote WEIGHTS = None to {args.export_to}")
                return
            note = (f"source: {out}/{name} (iteration {best['iteration']}, held-out paired improvement "
                    f"{best['improvement_pct']:+.2f}% +- {best['stderr_pct']:.2f}% on {best['n']} chunks)")
        else:
            note = f"source: {out}/{name}"
        weights = json.loads((out / name).read_text())
    export_weights(weights, args.export_to, note)
    print(f"[rppo] wrote {args.export_to}\n        {note}")


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else WORKSPACE / path


def main(argv=None):
    args = build_parser().parse_args(argv)
    out = resolve(args.out)
    if args.export:
        do_export(args, out)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    args.chunks = args.chunks or 2 * args.workers
    if args.reward_scale is None:
        args.reward_scale = 100.0 if args.paired else 10.0
    mask = [float(x) for x in args.action_mask.split(",")]
    if len(mask) != N_ACTIONS or not any(mask):
        raise SystemExit(f"--action-mask needs {N_ACTIONS} values (low,high,water), at least one non-zero")
    tmp_dir = str(out / "_tmp")

    train_sc = list_scenarios(args.train_sets, args.sim, args.mock)
    eval_sc = list_scenarios(args.eval_set, args.sim, args.mock) if args.eval_n > 0 else []
    if args.mock:
        eval_sc = eval_sc[:4]
    specs = eval_specs(eval_sc, args) if eval_sc else []

    pool_specs, cache, train_eval_specs = None, None, []
    if args.paired:
        pool_dir = resolve(args.pool_dir)
        pool_specs = P.load_or_build_pool(pool_dir, train_sc, args.pool_per_scenario, args.warmup_min_days,
                                          args.chunk_days, args.pool_seed)
        cache = P.RewardCache(pool_dir / "ctrlx_hourly.json")
        train_eval_specs = P.train_eval_specs(pool_specs, args.train_eval_n)
        print(f"[rppo] paired reward: pool of {len(pool_specs)} chunks in {pool_dir} "
              f"({len(cache)} CtrlX baselines cached)", flush=True)

    agent = ResidualPPO(
        N_FEATURES, N_ACTIONS, len(CRITIC_EXTRA), seed=args.seed, hidden=args.hidden,
        log_std_init=args.log_std_init, lr_actor=args.lr_actor, lr_critic=args.lr_critic,
        epochs=args.epochs, minibatch=args.minibatch, clip=args.clip, gamma=args.gamma, lam=args.lam,
        target_kl=args.target_kl, reward_scale=args.reward_scale, action_mask=mask)
    rng = np.random.default_rng(args.seed)
    # "beat CtrlX on the held-out chunks" is the bar: until something does, best = CtrlX (no weights)
    start_it, best = 0, dict(iteration=None, improvement_pct=0.0, stderr_pct=0.0, n=0, weights_file=None)
    if args.resume and (out / "latest.npz").exists():
        start_it, best = load_checkpoint(out, agent, rng)
        print(f"[rppo] resumed at iteration {start_it} from {out / 'latest.npz'}")
    (out / "config.json").write_text(json.dumps({**vars(args), "features": FEATURE_NAMES,
                                                 "actions": ACTION_NAMES, "critic_extra": CRITIC_EXTRA},
                                                indent=2, default=str))

    base_path = out / "eval_baseline.json"
    baseline = json.loads(base_path.read_text()) if base_path.exists() else {}
    if args.eval_baseline_from and resolve(args.eval_baseline_from).exists():
        for k, v in json.loads(resolve(args.eval_baseline_from).read_text()).items():
            baseline.setdefault(k, v)

    print(f"[rppo] {len(train_sc)} training scenarios ({args.train_sets}), {len(specs)} held-out eval chunks "
          f"({args.eval_set}); workers={args.workers} chunks/iter={args.chunks} chunk={args.chunk_days}d "
          + (f"warm-up={args.warmup_min_days}d (pool) " if args.paired else
             f"warm-up={args.warmup_min_days}-{args.warmup_max_days}d ")
          + f"sim={args.sim} fast={args.fast} "
          f"paired={args.paired} mask={mask} reward_scale={args.reward_scale:g} mock={args.mock} "
          f"cpu_count={os.cpu_count()}", flush=True)

    # Fail fast: a Pool whose initializer raises respawns workers forever (a silent all-night loop).
    try:
        sbenv.init_worker(args.sim, args.fast, args.cenv, args.mock)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"[rppo] cannot load the simulator in this interpreter ({sys.executable}): "
                         f"{type(exc).__name__}: {exc}\n       Run with the venv that has the simulator deps "
                         f"(gin, ...), e.g. ..\\..\\.venv\\Scripts\\python.exe -m rl.train_rppo ...") from exc

    ctx = mp.get_context("spawn")
    started = time.time()
    with ctx.Pool(args.workers, initializer=sbenv.init_worker,
                  initargs=(args.sim, args.fast, args.cenv, args.mock),
                  maxtasksperchild=args.maxtasksperchild) as pool:
        for it in range(start_it, args.iters):
            t_it = time.time()
            last_by_time = False
            if args.max_hours and it > start_it:
                elapsed, budget = t_it - started, args.max_hours * 3600.0
                per_it = elapsed / (it - start_it)
                if elapsed + per_it > budget:
                    print(f"[rppo] --max-hours {args.max_hours:g} reached after {fmt_time(elapsed)}: "
                          f"stopping before iteration {it} (continue later with --resume)", flush=True)
                    break
                last_by_time = elapsed + 2.0 * per_it > budget  # no room for another one after this
            weights = agent.actor_weights()
            log_std = agent.log_std.copy()
            # iteration 0 would evaluate u = 0, which is CtrlX itself: nothing to learn from it
            evaluate_now = it > 0 and (it % args.eval_every == 0 or it == args.iters - 1 or last_by_time)

            # ---- tasks of this round: role says where a result goes
            common = dict(weights=weights, log_std=log_std, tmp_dir=tmp_dir, action_mask=mask)
            if args.paired:
                chosen = rng.choice(len(pool_specs), size=min(args.chunks, len(pool_specs)), replace=False)
                tasks = [dict(pool_specs[int(i)], **common, mode="train", role="train",
                              key=spec_key(pool_specs[int(i)]), seed=int(rng.integers(2**31 - 1)))
                         for i in chosen]
            else:
                tasks = [dict(t, **common, role="train", key=spec_key(t))
                         for t in make_train_tasks(rng, train_sc, args, weights, log_std, tmp_dir)]
            if evaluate_now:
                tasks += [dict(s, **common, mode="eval", role="heldout_eval", key=spec_key(s)) for s in specs]
                tasks += [dict(s, **common, mode="baseline", role="heldout_base", key=spec_key(s))
                          for s in specs if spec_key(s) not in baseline]
                tasks += [dict(s, **common, mode="eval", role="train_eval", key=spec_key(s))
                          for s in train_eval_specs]
            if args.paired:
                need = {t["key"]: t for t in tasks if t["role"] in ("train", "train_eval") and t["key"] not in cache}
                tasks += [dict(t, mode="baseline", role="pool_base", weights=None, log_std=None)
                          for t in need.values()]
            # longest first keeps the pool busy at the end of the round
            tasks.sort(key=lambda t: -(t["warmup_steps"] + t["chunk_steps"]))

            got = {"train": [], "heldout_eval": {}, "train_eval": {}}
            errors = []
            for n_done, res in enumerate(pool.imap_unordered(sbenv.run_chunk_safe, tasks), 1):
                if "error" in res:
                    errors.append(res)
                    print(f"[rppo] worker error on {res['scenario']} ({res['role']}):\n{res['error']}", flush=True)
                    continue
                print(f"[rppo]   it {it} task {n_done}/{len(tasks)} {res['role']:12s} {res['scenario']} "
                      f"off {res['offset_days']}d: {res['warmup_steps'] + res['chunk_steps']} steps, "
                      f"{res['wall']:.0f}s wall, score {abs(res['chunk_rate']):.5f}", flush=True)
                role = res["role"]
                if role == "train":
                    got["train"].append(res)
                elif role == "heldout_base":
                    baseline[res["key"]] = res["chunk_rate"]
                elif role == "pool_base":
                    cache.put(res["key"], res)
                else:
                    got[role][res["key"]] = res["chunk_rate"]
            base_path.write_text(json.dumps(baseline, indent=1))
            if cache is not None:
                cache.save()

            # ---- trajectories (paired: subtract CtrlX's hourly reward on the same chunk)
            trajs, pair_base, pair_pol = [], [], []
            for r in got["train"]:
                n = int(r["n_decisions"])
                rewards = np.asarray(r["rewards"], dtype=float)
                if args.paired:
                    if r["key"] not in cache:
                        print(f"[rppo] no CtrlX baseline for {r['key']}: chunk skipped", flush=True)
                        continue
                    b = cache.get(r["key"])
                    n = min(n, len(b["rewards"]))
                    rewards = rewards[:n] - b["rewards"][:n]
                    pair_base.append(b["chunk_rate"])
                    pair_pol.append(r["chunk_rate"])
                if n == 0:
                    continue
                trajs.append(dict(feats=r["feats"][:n], us=r["us"][:n], rewards=rewards[:n],
                                  boot_feats=r["boot_feats"] if n == r["n_decisions"] else r["feats"][n],
                                  extra=[r["warm_rate"] * 100.0]))
            if not trajs:
                raise RuntimeError(f"iteration {it}: no usable training chunk; see the errors above")

            if agent.updates == 0:
                # untrained actor outputs exactly 0 whatever the normalisation, so fitting the
                # normaliser before the first update changes nothing that was sampled
                agent.obs_rms.update(np.vstack([t["feats"] for t in trajs]))
            batch = agent.build_batch(trajs)
            stats = agent.update(batch)
            agent.obs_rms.update(batch["F"])

            row = dict(iteration=it, wall_s=round(time.time() - t_it, 1), n_chunks=len(got["train"]),
                       n_errors=len(errors), decisions=stats["n"],
                       train_score=float(np.mean([abs(r["chunk_rate"]) for r in got["train"]])),
                       chunk_cpu_s=float(np.mean([r["cpu"] for r in got["train"]])),
                       u_mean=[float(x) for x in batch["U"].mean(axis=0)],
                       u_mean_action=[float(x) for x in agent.mean_action(batch["F"]).mean(axis=0)],
                       u_abs_mean_action=[float(x) for x in np.abs(agent.mean_action(batch["F"])).mean(axis=0)],
                       **{k: v for k, v in stats.items() if k != "n"})
            if pair_base:
                # the *sampled* (noisy) policy against CtrlX on this iteration's own training chunks
                imp, se = P.improvement(pair_base, pair_pol)
                row.update(train_noisy_improvement_pct=imp, train_noisy_stderr_pct=se)

            if evaluate_now:
                wname = f"weights_it{it:04d}.json"
                (out / wname).write_text(json.dumps(to_jsonable(weights)))
                row["weights_file"] = wname
                keys = [k for k in got["heldout_eval"] if k in baseline]
                if keys:
                    base = [baseline[k] for k in keys]
                    pol = [got["heldout_eval"][k] for k in keys]
                    imp, se = P.improvement(base, pol)
                    row.update(eval_n=len(keys), eval_ctrlx=float(np.mean(np.abs(base))),
                               eval_policy=float(np.mean(np.abs(pol))), eval_improvement_pct=imp,
                               eval_stderr_pct=se,
                               eval_detail={k: [abs(b), abs(p)] for k, b, p in zip(keys, base, pol)})
                    if np.isfinite(imp) and imp > best["improvement_pct"]:
                        best = dict(iteration=it, improvement_pct=imp, stderr_pct=se, n=len(keys),
                                    weights_file=wname)
                        (out / "best.json").write_text(json.dumps(best, indent=2))
                keys = [k for k in got["train_eval"] if k in cache]
                if keys:
                    base = [cache.get(k)["chunk_rate"] for k in keys]
                    pol = [got["train_eval"][k] for k in keys]
                    imp, se = P.improvement(base, pol)
                    row.update(train_eval_n=len(keys), train_eval_improvement_pct=imp, train_eval_stderr_pct=se,
                               train_eval_detail={k: [abs(b), abs(p)] for k, b, p in zip(keys, base, pol)})
            with open(out / "history.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            save_checkpoint(out, agent, it, rng, best)

            done = it - start_it + 1
            eta = (time.time() - started) / done * (args.iters - it - 1)
            if args.max_hours:  # the budget stops the run first: show when that happens, not iteration --iters
                eta = min(eta, max(0.0, args.max_hours * 3600.0 - (time.time() - started)))
            msg = (f"[rppo] it {it:3d} | {row['wall_s']:6.0f}s | score(train) {row['train_score']:.5f} | "
                   f"kl {stats['approx_kl']:.4f} clip {stats['clipfrac']:.2f} ev {stats['explained_var']:+.2f} | "
                   f"std {np.round(stats['std'], 3).tolist()} | |mean u| {np.round(row['u_abs_mean_action'], 3).tolist()}")
            if "train_noisy_improvement_pct" in row:
                msg += f" | noisy policy vs CtrlX (train chunks) {row['train_noisy_improvement_pct']:+.2f}%"
            if "eval_improvement_pct" in row:
                msg += (f"\n[rppo]        held-out: CtrlX {row['eval_ctrlx']:.5f} -> policy {row['eval_policy']:.5f} "
                        f"({row['eval_improvement_pct']:+.2f}% +- {row['eval_stderr_pct']:.2f}%), "
                        f"best so far: " + (f"it {best['iteration']} ({best['improvement_pct']:+.2f}%)"
                                            if best["weights_file"] else "CtrlX itself"))
            if "train_eval_improvement_pct" in row:
                msg += (f"\n[rppo]        training chunks: {row['train_eval_improvement_pct']:+.2f}% "
                        f"+- {row['train_eval_stderr_pct']:.2f}% ({row['train_eval_n']} chunks)")
            print(msg + f" | ETA {fmt_time(eta)}", flush=True)

    print(f"[rppo] done in {fmt_time(time.time() - started)}. Best: {best}")
    print(f"[rppo] next: python -m rl.train_rppo --out {args.out} --export best")
    return 0


if __name__ == "__main__":
    sys.exit(main())
