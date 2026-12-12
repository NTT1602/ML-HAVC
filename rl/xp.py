"""Small residual-RL experiments (X1-X6): each runs in ~10-45 minutes and ends in figures.

Why did residual PPO on CtrlX end up *worse* than CtrlX (E1: -6% held-out, and -4% on its own
training chunks per runs/diag)? Each experiment answers one question with paired, deterministic
simulations on a fixed bench of short chunks -- 1 day of CtrlX warm-up, then 2 weekdays with the
residual on -- compared hour by hour with CtrlX alone on the very same chunk:

  X1 landscape  constant u on one dimension, u in {-1, -.5, -.2, +.2, +.5, +1}: where is the
                optimum, how steep / asymmetric is it, which reward component moves, at what hour?
  X2 noise      PPO's own exploration (u = mean + sigma * eps, hourly): what does the noise cost,
                and does noise make a shifted mean (u_high = -0.2) look better than u = 0?
  X3 windows    u = +-0.5 only while occupied / only while unoccupied: is there headroom somewhere
                that the all-hours offset hides?
  X4 learned    the E1 / E2 policies on the bench: what did PPO actually learn (u by hour)?
  X5 headroom   (analysis only) best X1/X3 rule overall / per station / per chunk: the ceiling for
                a residual in this action space.
  X6 holdout    the best X1/X3 rules on held-out gen_hold chunks: does the gain transfer?

    python -m rl.xp run X1      # simulate; resumable (finished runs are kept in runs/xp/results.jsonl)
    python -m rl.xp plot X1     # figures (PNG) + the numbers behind each (CSV) into runs/xp/figs
    python -m rl.xp all         # X4, X1, X2, X3, X5, X6: run + plot each in turn, then summary.md

--workers auto (default) picks the worker count from free RAM (~0.9 GB per worker): a run that
pages to disk is several times slower than one with fewer workers.
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import json
import math
import multiprocessing as mp
import re
import sys
import time
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from policies.ctrl_x_rppo import N_ACTIONS  # noqa: E402
from rl import pool as P  # noqa: E402
from rl import sbenv  # noqa: E402

DAY = P.DAY
WARM_DAYS, EVAL_DAYS = 1, 2
SHORT = ("low", "high", "water")
DIM_VI = {"low": "cận dưới của dải (low_offset)", "high": "cận trên của dải (high_offset)",
          "water": "nhiệt độ nước nóng (water_offset)"}
X1_VALUES = (-1.0, -0.5, -0.2, 0.2, 0.5, 1.0)
# X3: only the energy-saving direction of each band edge (X1: the other direction only costs energy;
# water moves the score by < 0.1 % either way)
X3_RULES = ((0, -0.5), (1, 0.5))
X7_VALUES = (-0.05, 0.05)  # fine grid around 0 for the band offsets (1 unit = 1 K)
COMFORT_MARGIN_K = 0.08  # CtrlX's comfort_margin: how far inside the band it keeps the zones
# X8: CtrlX knobs (default -> two alternatives) a contextual RL could set per building / day instead
X8_PARAMS = (("comfort_margin", 0.08, (0.04, 0.16)), ("arrival_lead_hours", 0.5, (0.0, 1.0)),
             ("night_lift_K", 2.0, (1.0, 3.0)))
# X2, X3, X6, X7, X8 run on 4 of the bench chunks (time: the machine is shared): the heating-heavy
# fairbanks chunk that dominates the score, plus one cooling / humid / mixed climate
SMALL = ("X2", "X3", "X6", "X7", "X8")
SMALL_TRAIN = (0, 1, 2, 7)  # fairbanks_1, phoenix_4, singapore_6, denver_6 in bench('train')
SMALL_HOLD = (0, 1, 2, 3)
# X9: night setback depth (low_offset only while unoccupied), on the heating chunks of both benches
X9_VALUES = (-1.0, -0.75, -0.5, -0.25)
X9_TRAIN = (0, 4)  # fairbanks_1, fairbanks_g4 in bench("train")
X9_HOLD = (1, 2, 4)  # minneapolis_g5, fairbanks_g1, minneapolis_g1 in bench("hold")
PPO_SIGMA = 0.37  # exp(log_std_init = -1): the exploration noise E1/E2 started with
LEARNED = (("E1 it5", "runs/rppo/weights_it0005.json"), ("E1 it26", "runs/rppo/weights_it0026.json"),
           ("E2 it15", "runs/rppo_e2/weights_it0015.json"))
TRAIN_STATIONS = ("fairbanks", "phoenix", "singapore", "atlanta", "fairbanks", "phoenix", "singapore", "denver")
EXPERIMENTS = ("X4", "X1", "X2", "X3", "X7", "X8", "X9", "X10", "X5", "X6")  # X6 last: it reruns the winners of X1/X3/X7


# ============================================================================ bench
def _start_weekday(config_path):
    """Weekday (Mon = 0) of the episode start, from start_timestamp in config.gin."""
    import pandas as pd

    text = Path(config_path).read_text(encoding="utf-8", errors="replace")
    m = re.search(r"^start_timestamp\s*=\s*'([^']*)'", text, flags=re.MULTILINE)
    return pd.Timestamp(m.group(1)).weekday() if m else 6


def _weekday_offset(config_path, week, eval_weekday, mock=False):
    """Offset (days) so the 2 evaluated days start on `eval_weekday` (0 = Mon) in episode week `week`."""
    start = 6 if mock else _start_weekday(config_path)
    first_eval = (eval_weekday - start) % 7 + 7 * week  # episode day the evaluated window starts on
    return max(0, min(first_eval - WARM_DAYS, P.EPISODE_DAYS - WARM_DAYS - EVAL_DAYS - 1))


def _spec(sid, path, week, weekday, mock):
    off = _weekday_offset(path, week, weekday, mock)
    return dict(scenario=sid, config_path=path, offset_days=off, warmup_steps=WARM_DAYS * DAY,
                chunk_steps=EVAL_DAYS * DAY, seed=1000 + sum(map(ord, sid)) + off, env_seed=1000 + sum(map(ord, sid)))


def bench(name, sim, mock=False):
    """Fixed chunks: 'train' = 8 training scenarios over the 5 stations, 'hold' = 6 of gen_hold.

    Evaluated days are weekdays (Mon-Wed starts, so both days are workdays) spread over weeks 1-3."""
    from rl.train_rppo import list_scenarios

    weekdays, weeks = (0, 1, 2), (1, 2, 3, 1, 2, 3, 2, 1)
    if name == "train":
        dev = list_scenarios("dev30", sim, mock)
        gen = list_scenarios("gen_train", sim, mock)
        if mock:
            picks = dev[:8]
        else:
            picks, used = [], {}
            for i, st in enumerate(TRAIN_STATIONS):
                n = used.get(st, 0)
                used[st] = n + 1
                src = dev if n % 2 == 0 else gen
                cands = sorted(s for s in src if P.station_of(s[0]) == st) or \
                    sorted(s for s in dev + gen if P.station_of(s[0]) == st)
                picks.append(cands[(5 * i + 3 * n) % len(cands)])  # spread over buildings, not building 1 only
    else:
        hold = list_scenarios("gen_hold", sim, mock)
        picks = P.spread(sorted(hold), 6)
    return [_spec(sid, path, weeks[i % len(weeks)], weekdays[i % 3], mock) for i, (sid, path) in enumerate(picks)]


# ============================================================================ configs
def _u(dim, val):
    u = [0.0] * N_ACTIONS
    u[dim] = float(val)
    return u


BASE = dict(name="ctrlx", mode="baseline")


def c_const(dim, val):
    return dict(name=f"const|{SHORT[dim]}|{val:+.2f}", mode="rule", mean_u=_u(dim, val))


def c_noise(dims, sigma, mean=None):
    std = [sigma if d in dims else 0.0 for d in range(N_ACTIONS)]
    tag = "all" if len(dims) == N_ACTIONS else "+".join(SHORT[d] for d in dims)
    name = f"noise|{tag}|{sigma:.2f}" + ("" if mean is None else "|mean " + ",".join(f"{x:+.1f}" for x in mean))
    return dict(name=name, mode="rule", mean_u=list(mean or [0.0] * N_ACTIONS), noise_std=std)


def c_window(dim, val, window):
    return dict(name=f"win|{window}|{SHORT[dim]}|{val:+.2f}", mode="rule", mean_u=_u(dim, val), window=window)


def c_weights(label, path):
    return dict(name=f"weights|{label}", mode="eval", weights=json.loads(resolve(path).read_text()))


def configs_for(xp, results=None):
    if xp == "X1":
        return [c_const(d, v) for d in range(N_ACTIONS) for v in X1_VALUES]
    if xp == "X2":
        mean = [0.0, -0.2, 0.0]
        return [c_noise([d], PPO_SIGMA) for d in range(N_ACTIONS)] + \
               [c_noise(list(range(N_ACTIONS)), s) for s in (0.1, PPO_SIGMA)] + \
               [c_noise(list(range(N_ACTIONS)), PPO_SIGMA, mean), c_const(1, -0.2)]
    if xp == "X3":
        return [c_window(d, v, w) for d, v in X3_RULES for w in ("unocc", "occ")]
    if xp == "X4":
        return [c_weights(lbl, p) for lbl, p in LEARNED if resolve(p).exists()]
    if xp == "X6":
        return [rule_config(n) for n in candidates(results or {})]
    if xp == "X7":
        return [c_const(d, v) for d in (0, 1) for v in X7_VALUES]
    if xp == "X8":
        return [c_param(k, v) for k, _, alts in X8_PARAMS for v in alts]
    if xp == "X9":
        return [c_window(0, v, "unocc") for v in X9_VALUES]
    if xp == "X10":  # submission candidates: the night setback without the morning pre-heat, and night_lift_K
        return [c_window(0, v, "night") for v in (-0.5, -1.0)] + [c_param("night_lift_K", 1.0)]
    return []


def c_param(key, val):
    return dict(name=f"param|{key}|{val:g}", mode="baseline", ctrl_params={key: float(val)})


def rule_config(name):
    """Rebuild a const / win config from its name (X6 reruns X1/X3 winners on the held-out bench)."""
    parts = name.split("|")
    if parts[0] == "const":
        return c_const(SHORT.index(parts[1]), float(parts[2]))
    if parts[0] == "win":
        return c_window(SHORT.index(parts[2]), float(parts[3]), parts[1])
    raise ValueError(name)


def bench_of(xp):
    return "hold" if xp == "X6" else "train"


def bench_list(xp, sim, mock=False):
    """[(bench name, specs)] experiment `xp` simulates on."""
    if xp in ("X9", "X10"):  # heating chunks only: the night setback acts where the building is heated
        train, hold = bench("train", sim, mock), bench("hold", sim, mock)
        return [("train", [train[i] for i in X9_TRAIN if i < len(train)]),
                ("hold", [hold[i] for i in X9_HOLD if i < len(hold)])]
    return [(bench_of(xp), bench_specs(xp, sim, mock))]


def bench_specs(xp, sim, mock=False):
    """The chunks experiment `xp` runs on (the 4-chunk subset for the SMALL experiments)."""
    name = bench_of(xp)
    specs = bench(name, sim, mock)
    if xp in SMALL:
        idx = SMALL_HOLD if name == "hold" else SMALL_TRAIN
        specs = [specs[i] for i in idx if i < len(specs)]
    return specs


# ============================================================================ results store
def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else WORKSPACE / p


class Store:
    """runs/xp/results.jsonl: one line per (config, bench, chunk); append-only, so runs resume."""

    def __init__(self, out):
        self.path = Path(out) / "results.jsonl"
        self.rows = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.rows[(r["config"], r["bench"], r["chunk"])] = r

    def has(self, config, bench_name, chunk):
        return (config, bench_name, chunk) in self.rows

    def add(self, row):
        self.rows[(row["config"], row["bench"], row["chunk"])] = row
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def get(self, config, bench_name):
        return {k[2]: r for k, r in self.rows.items() if k[0] == config and k[1] == bench_name}


def _row(cfg, bench_name, res):
    n = int(res["n_decisions"])
    comps = np.asarray(res.get("components", np.zeros((n, 3))), dtype=float).reshape(n, 3)
    us = np.asarray(res.get("us", np.zeros((n, N_ACTIONS))), dtype=float).reshape(n, N_ACTIONS)
    feats = res.get("feats")
    now = [float(x) for x in np.asarray(feats)[:, 3]] if feats is not None and len(feats) else []
    return dict(config=cfg["name"], bench=bench_name, chunk=res["key"], scenario=res["scenario"],
                station=P.station_of(res["scenario"]), start_hour=res.get("start_hour"),
                rate=float(res["chunk_rate"]), rewards=[float(x) for x in res["rewards"]],
                comps=comps.round(9).tolist(), us=us.round(4).tolist(), now=now,
                wall=round(float(res["wall"]), 1), cpu=round(float(res["cpu"]), 1))


# ============================================================================ running
def available_gb():
    try:
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                       [(n, ctypes.c_ulonglong) for n in ("total", "avail", "tpf", "apf", "tv", "av", "aev")]

        m = MemoryStatus()
        m.dwLength = ctypes.sizeof(MemoryStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.avail / 2 ** 30
    except Exception:  # noqa: BLE001 -- not Windows
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30
        except (ValueError, OSError, AttributeError):
            return None


def pick_workers(arg):
    if arg != "auto":
        return max(1, int(arg))
    avail = available_gb()
    cap = max(1, min(7, (os.cpu_count() or 2) // 2))
    if avail is None:
        return cap
    n = max(1, min(cap, int((avail - 0.8) / 0.9)))
    print(f"[xp] {avail:.1f} GB RAM free -> {n} workers (~0.9 GB each; free more RAM for more workers)", flush=True)
    return n


_PARENT_SIM: list = []


def run(xp, args, store):
    benches = bench_list(xp, args.sim, args.mock)  # [(bench name, specs)]
    cfgs = configs_for(xp, store)
    if not cfgs:
        print(f"[xp] {xp}: nothing to simulate")
        return
    tmp_dir = str(Path(args.out) / "_tmp")
    tasks, where = [], {}
    for bench_name, specs in benches:
        for cfg in [BASE] + cfgs:
            for s in specs:
                key = P.spec_key(s)
                if store.has(cfg["name"], bench_name, key):
                    continue
                task = dict(s, key=key, role=cfg["name"], tmp_dir=tmp_dir, components=True,
                            **{k: v for k, v in cfg.items() if k != "name"})
                task.setdefault("weights", None)
                task.setdefault("log_std", None)
                tasks.append((cfg, task))
                where[(cfg["name"], key)] = bench_name
    n_chunks = " + ".join(f"{len(sp)} {b}" for b, sp in benches)
    print(f"[xp] {xp}: {len(cfgs)} configs x ({n_chunks}) chunks ({WARM_DAYS}d warm-up + "
          f"{EVAL_DAYS}d) -> {len(tasks)} runs to do", flush=True)
    if not tasks:
        return
    workers = pick_workers(args.workers)
    if not _PARENT_SIM:  # fail fast instead of a respawn loop; once per process (gin cannot register twice)
        try:
            sbenv.init_worker(args.sim, args.fast, None, args.mock)
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"[xp] cannot load the simulator in {sys.executable}: {type(exc).__name__}: {exc}") from exc
        _PARENT_SIM.append(True)
    by_role = {t["role"]: c for c, t in tasks}
    started = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=sbenv.init_worker, initargs=(args.sim, args.fast, None, args.mock),
                  maxtasksperchild=args.maxtasksperchild) as pool:
        for i, res in enumerate(pool.imap_unordered(sbenv.run_chunk_safe, [t for _, t in tasks]), 1):
            if "error" in res:
                print(f"[xp] ERROR {res.get('role')} {res.get('scenario')}:\n{res['error']}", flush=True)
                continue
            store.add(_row(by_role[res["role"]], where[(res["role"], res["key"])], res))
            el = time.time() - started
            print(f"[xp] {xp} {i}/{len(tasks)} {res['role']:<28s} {res['scenario']:<34s} "
                  f"score {abs(res['chunk_rate']):.5f} | {res['wall']:.0f}s | ETA {fmt(el / i * (len(tasks) - i))}",
                  flush=True)
    print(f"[xp] {xp} simulated in {fmt(time.time() - started)}", flush=True)


def fmt(s):
    s = int(s)
    return f"{s // 3600}h{(s % 3600) // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


# ============================================================================ analysis
_ONLY: set = set()  # when set: compare on these chunks only (all configs of one figure share them)


def paired(store, cfg_name, bench_name):
    """Chunks where both CtrlX and the config ran: (keys, base rows, policy rows)."""
    b, p = store.get("ctrlx", bench_name), store.get(cfg_name, bench_name)
    keys = sorted(k for k in p if k in b and (not _ONLY or k in _ONLY))
    return keys, [b[k] for k in keys], [p[k] for k in keys]


def common_chunks(store, names, bench_name="train"):
    sets = [set(store.get(n, bench_name)) for n in names]
    sets = [s for s in sets if s]
    return set.intersection(*sets) if sets else set()


def scope(xp, store):
    """The chunks every configuration in experiment `xp`'s figures has run on."""
    near0 = [c_const(d, v)["name"] for d in (0, 1) for v in X1_VALUES if abs(v) <= 0.5]
    if xp == "X2":
        return common_chunks(store, [c["name"] for c in configs_for("X2")])
    if xp == "X3":
        return common_chunks(store, [c["name"] for c in configs_for("X3")] + [c_const(d, v)["name"] for d, v in X3_RULES])
    if xp == "X7":
        return common_chunks(store, [c["name"] for c in configs_for("X7")] + near0)
    if xp == "X5":
        return common_chunks(store, rule_names(store))
    if xp == "X8":
        return common_chunks(store, rule_names(store) + [c["name"] for c in configs_for("X8")])
    if xp == "X6":
        return common_chunks(store, rule_names(store)) | set(store.get("ctrlx", "hold"))
    if xp in ("X9", "X10"):  # the chunks X9 itself ran (the -0.5 rule also ran on X3's chunks)
        names = [c["name"] for c in configs_for("X9") if c["mean_u"][0] != -0.5]
        return common_chunks(store, names, "train") | common_chunks(store, names, "hold")
    return set()


def improvement(store, cfg_name, bench_name="train"):
    keys, b, p = paired(store, cfg_name, bench_name)
    if not keys:
        return float("nan"), float("nan"), 0
    imp, se = P.improvement([r["rate"] for r in b], [r["rate"] for r in p])
    return imp, se, len(keys)


def component_deltas(store, cfg_name, bench_name="train"):
    """Change of comfort / energy / carbon, as % of CtrlX's |score| (the three add up to the improvement)."""
    keys, b, p = paired(store, cfg_name, bench_name)
    if not keys:
        return np.full(3, np.nan)
    denom = sum(abs(sum(r["rewards"])) for r in b)
    d = sum(np.asarray(q["comps"]).sum(axis=0) - np.asarray(r["comps"]).sum(axis=0) for r, q in zip(b, p))
    return d / denom * 100.0 if denom > 0 else np.full(3, np.nan)


def per_chunk(store, cfg_name, bench_name="train"):
    """{chunk: % better than CtrlX on that chunk}."""
    keys, b, p = paired(store, cfg_name, bench_name)
    return {k: (abs(r["rate"]) - abs(q["rate"])) / abs(r["rate"]) * 100.0 if abs(r["rate"]) > 0 else 0.0
            for k, r, q in zip(keys, b, p)}


def rule_names(store):
    names = [c["name"] for c in configs_for("X1") + configs_for("X3") + configs_for("X7")]
    return [n for n in names if store.get(n, "train")]


def candidates(store, k=3):
    """X6: the k best X1/X3/X7 rules on the training bench (compared on the chunks they share)."""
    saved = set(_ONLY)
    _ONLY.clear()
    _ONLY.update(common_chunks(store, rule_names(store)))
    try:
        scored = [(improvement(store, n)[0], n) for n in rule_names(store)]
    finally:
        _ONLY.clear()
        _ONLY.update(saved)
    scored = [x for x in scored if np.isfinite(x[0])]
    return [n for _, n in sorted(scored, reverse=True)[:k]]


# ============================================================================ figures
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm  # noqa: E402

# reference categorical palette: only the first three slots (validated all-pairs) are used
SERIES = ["#257de0", "#f47230", "#00b894"]
POS, NEG, MID = "#257de0", "#ec4647", "#efefef"  # diverging: better than CtrlX / worse / no change
TEXT, TEXT2, GRID, CHUNK = "#191919", "#666666", "#e6e6e6", "#c4c4c4"
COMP_VI = ("thoải mái", "năng lượng", "carbon")
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlecolor": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    "axes.axisbelow": True,
})
DIVERGING = LinearSegmentedColormap.from_list("better_worse", [NEG, MID, POS])


def _save(fig, figs, name, header, rows, note=""):
    figs.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.05 if note else 0, 1, 0.94))  # room for the suptitle and the note
    if note:
        fig.text(0.01, 0.005, note, fontsize=7.5, color=TEXT2, ha="left", va="bottom", wrap=True)
    fig.savefig(figs / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    with open(figs / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return f"![{name}](figs/{name}.png)"


def _symlog(ax, lin=2.0):
    ax.set_yscale("symlog", linthresh=lin, linscale=1.0)
    ax.axhline(0, color=TEXT2, lw=1, zorder=1)


def _pct(x):
    return "—" if not np.isfinite(x) else f"{x:+.2f}%"


def _hours(row):
    h0 = row.get("start_hour") or 0.0
    return (np.arange(len(row["rewards"])) + h0) % 24


def _vlabel(ax, x, v, se=0.0, fontsize=7.5):
    """Value label just past the end of a vertical bar and its error bar."""
    if not np.isfinite(v):
        return
    se = float(se) if np.isfinite(se) else 0.0
    ax.text(x, v + se if v >= 0 else v - se, f" {_pct(v)} ", ha="center", va="bottom" if v >= 0 else "top",
            fontsize=fontsize, color=TEXT)


def _hlabel(ax, y, v, se=0.0, fontsize=7.5):
    """Value label just past the end of a horizontal bar and its error bar."""
    if not np.isfinite(v):
        return
    se = float(se) if np.isfinite(se) else 0.0
    ax.text(v + se if v >= 0 else v - se, y, f"  {_pct(v)}  ", va="center", ha="left" if v >= 0 else "right",
            fontsize=fontsize, color=TEXT)


def _pad(ax, axis="y", frac=0.18):
    """Room around the bars for the value labels."""
    lo, hi = ax.get_ylim() if axis == "y" else ax.get_xlim()
    if (ax.get_yscale() if axis == "y" else ax.get_xscale()) == "symlog":  # room is multiplicative there
        new = (lo * 3.0 if lo < -1 else lo - 1.0 if lo < 0 else lo, hi * 3.0 if hi > 1 else hi + 1.0 if hi > 0 else hi)
    else:
        span = (hi - lo) or 1.0
        new = (lo - frac * span if lo < 0 else lo, hi + frac * span if hi > 0 else hi)
    (ax.set_ylim if axis == "y" else ax.set_xlim)(*new)


def _bars_signed(ax, x, vals, errs=None, width=0.6):
    colors = [POS if v >= 0 else NEG for v in vals]
    ax.bar(x, vals, width=width, color=colors, yerr=errs, ecolor=TEXT2, capsize=3, edgecolor="white", linewidth=2)


# ---------------------------------------------------------------------------- X1
def plot_x1(store, figs):
    md = ["## X1 — Bề mặt phần thưởng của offset cố định", ""]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    rows = []
    grid = np.linspace(-1.0, 1.0, 401)
    for d, ax in enumerate(axes):
        xs, ms, ses, chunk_curves = [0.0], [0.0], [0.0], {}
        for v in X1_VALUES:
            name = c_const(d, v)["name"]
            imp, se, n = improvement(store, name)
            xs.append(v), ms.append(imp), ses.append(se)
            for k, val in per_chunk(store, name).items():
                chunk_curves.setdefault(k, {0.0: 0.0})[v] = val
            rows.append([SHORT[d], v, imp, se, n, *component_deltas(store, name)])
        order = np.argsort(xs)
        xs, ms, ses = np.asarray(xs)[order], np.asarray(ms)[order], np.asarray(ses)[order]
        for k, cur in chunk_curves.items():
            vv = sorted(cur)
            ax.plot(vv, [cur[v] for v in vv], color=CHUNK, lw=0.8, zorder=2)
        ax.fill_between(xs, ms - np.nan_to_num(ses), ms + np.nan_to_num(ses), color=SERIES[0], alpha=0.15, lw=0)
        ax.plot(xs, ms, color=SERIES[0], marker="o", ms=5, zorder=4, label="u cố định (trung bình 8 đoạn)")
        # what the PPO objective sees: the same curve averaged under N(mean, 0.37^2) (u is clipped at +-1)
        if np.all(np.isfinite(ms)):
            f = np.interp(np.clip(grid[:, None] + PPO_SIGMA * np.linspace(-3, 3, 121)[None, :], -1, 1), xs, ms)
            wts = np.exp(-0.5 * np.linspace(-3, 3, 121) ** 2)
            smooth = (f * wts).sum(1) / wts.sum()
            ax.plot(grid, smooth, color=SERIES[1], ls="--", lw=1.6, zorder=3,
                    label=f"cùng đường đó khi có nhiễu σ={PPO_SIGMA} (ước lượng)")
            j = int(np.argmax(smooth))
            if np.ptp(smooth) > 0.5:  # a flat curve (water) has no meaningful optimum to mark
                ax.plot(grid[j], smooth[j], marker="v", color=SERIES[1], ms=8, zorder=5)
                ax.annotate(f"tối ưu khi có nhiễu: u={grid[j]:+.2f}", (grid[j], smooth[j]), textcoords="offset points",
                            xytext=(0, 9), ha="center", fontsize=7.5, color=TEXT)
            md.append(f"- {SHORT[d]}: tốt nhất không nhiễu u={xs[int(np.argmax(ms))]:+.1f} ({np.max(ms):+.2f}%); "
                      f"tối ưu của mục tiêu có nhiễu σ={PPO_SIGMA}: u={grid[j]:+.2f}")
        _symlog(ax)
        ax.axvline(0, color=TEXT2, lw=0.8, ls=":")
        ax.set_title(DIM_VI[SHORT[d]])
        ax.set_xlabel("u (giữ cố định cả 2 ngày)")
    axes[0].set_ylabel("% tốt hơn CtrlX (thang symlog)")
    axes[0].legend(loc="lower left", fontsize=7.5)
    fig.suptitle("X1 — Mặt phần thưởng quanh CtrlX: mỗi chiều có một 'vách' một phía", fontweight="bold", color=TEXT)
    md.append(_save(fig, figs, "X1_landscape", ["dim", "u", "improvement_pct", "stderr_pct", "n",
                                                "d_comfort_pct", "d_energy_pct", "d_carbon_pct"], rows,
                    "Mỗi đường xám là một đoạn (1 ngày khởi động + 2 ngày làm việc). Dương = tốt hơn CtrlX. "
                    "Đường đứt = trung bình của đường xanh dưới nhiễu Gauss σ=0.37 (cái PPO thực sự tối ưu)."))

    # components
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    vals = (-0.5, -0.2, 0.2, 0.5)
    crow = []
    for d, ax in enumerate(axes):
        for j, v in enumerate(vals):
            dc = component_deltas(store, c_const(d, v)["name"])
            for c in range(3):
                ax.bar(j + (c - 1) * 0.26, dc[c], width=0.24, color=SERIES[c], edgecolor="white", linewidth=1.5,
                       label=COMP_VI[c] if (d == 0 and j == 0) else None)
            ax.plot(j, np.nansum(dc), marker="D", color=TEXT, ms=5, zorder=5,
                    label="tổng (= % tốt hơn)" if (d == 0 and j == 0) else None)
            crow.append([SHORT[d], v, *dc, np.nansum(dc)])
        _symlog(ax, 1.0)
        ax.set_xticks(range(len(vals)), [f"u={v:+.1f}" for v in vals])
        ax.set_title(DIM_VI[SHORT[d]])
    axes[0].set_ylabel("thay đổi reward, % điểm CtrlX (symlog)")
    axes[0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("X1 — Thành phần nào trả giá: dương = thành phần đó tốt lên so với CtrlX", fontweight="bold", color=TEXT)
    md.append(_save(fig, figs, "X1_components", ["dim", "u", "d_comfort_pct", "d_energy_pct", "d_carbon_pct",
                                                 "total_pct"], crow))

    # when: hour-of-day profile of the paired difference
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=False)
    hrow = []
    for d, ax in enumerate(axes):
        for i, v in enumerate((-0.2, 0.2)):
            keys, b, p = paired(store, c_const(d, v)["name"], "train")
            if not keys:
                continue
            scale = np.mean([np.mean(np.abs(r["rewards"])) for r in b])
            prof, cnt = np.zeros(24), np.zeros(24)
            for r, q in zip(b, p):
                h = _hours(r).astype(int)
                np.add.at(prof, h, np.asarray(q["rewards"]) - np.asarray(r["rewards"]))
                np.add.at(cnt, h, 1)
            prof = prof / np.maximum(cnt, 1) / scale * 100.0
            ax.plot(range(24), prof, color=SERIES[i], marker="o", ms=3.5, label=f"u={v:+.1f}")
            hrow += [[SHORT[d], v, hh, prof[hh]] for hh in range(24)]
        ax.axhline(0, color=TEXT2, lw=1)
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlabel("giờ trong ngày")
        ax.set_title(DIM_VI[SHORT[d]])
        ax.legend(fontsize=7.5)
    axes[0].set_ylabel("Δreward theo giờ, % |reward| TB của CtrlX")
    fig.suptitle("X1 — Khi nào offset được/mất: hiệu reward theo giờ trong ngày (dương = tốt hơn)",
                 fontweight="bold", color=TEXT)
    md.append(_save(fig, figs, "X1_by_hour", ["dim", "u", "hour", "delta_pct_of_mean_abs_reward"], hrow))
    return md


# ---------------------------------------------------------------------------- X2
def plot_x2(store, figs):
    md = ["## X2 — Giá của nhiễu khám phá và vì sao PPO trôi về phía sai", ""]
    cfgs = configs_for("X2")
    labels = {cfgs[0]["name"]: "nhiễu σ=0.37 chỉ trên cận dưới", cfgs[1]["name"]: "nhiễu σ=0.37 chỉ trên cận trên",
              cfgs[2]["name"]: "nhiễu σ=0.37 chỉ trên nước nóng", cfgs[3]["name"]: "nhiễu σ=0.1 cả 3 chiều",
              cfgs[4]["name"]: "nhiễu σ=0.37 cả 3 chiều (như PPO)"}
    names = list(labels)
    vals = [improvement(store, n) for n in names]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    y = np.arange(len(names))[::-1]
    ax.barh(y, [v[0] for v in vals], xerr=[v[1] for v in vals], color=[POS if v[0] >= 0 else NEG for v in vals],
            ecolor=TEXT2, capsize=3, height=0.6, edgecolor="white", linewidth=2)
    ax.set_xscale("symlog", linthresh=2.0)
    for yy, v in zip(y, vals):
        _hlabel(ax, yy, v[0], v[1], fontsize=8)
    _pad(ax, "x")
    ax.set_yticks(y, [labels[n] for n in names])
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_xlabel("% tốt hơn CtrlX (symlog) — mean u = 0, chỉ có nhiễu")
    ax.set_title("X2a — Chỉ riêng nhiễu khám phá đã làm policy tệ đi bao nhiêu")
    md.append(_save(fig, figs, "X2_noise_cost", ["config", "label", "improvement_pct", "stderr_pct", "n"],
                    [[n, labels[n], v[0], v[1], v[2]] for n, v in zip(names, vals)]))
    for n, v in zip(names, vals):
        md.append(f"- {labels[n]}: {_pct(v[0])} ± {v[1]:.2f}%")

    # the drift: 2 x 2 (mean 0 / mean u_high=-0.2) x (no noise / noise 0.37)
    pts = {("0", "no"): (0.0, 0.0), ("0", "noise"): improvement(store, cfgs[4]["name"])[:2],
           ("shift", "no"): improvement(store, cfgs[6]["name"])[:2],
           ("shift", "noise"): improvement(store, cfgs[5]["name"])[:2]}
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, (m, lbl) in enumerate((("0", "mean u = 0 (CtrlX)"), ("shift", "mean u_high = −0.2 (hướng PPO đã trôi tới)"))):
        yv = [pts[(m, "no")][0], pts[(m, "noise")][0]]
        ax.plot([0, 1], yv, color=SERIES[i], marker="o", ms=7, label=lbl)
        for xx, yy in zip((0, 1), yv):  # left labels: one above, one below (the two points nearly coincide)
            ax.annotate(_pct(yy), (xx, yy), textcoords="offset points",
                        xytext=(10, 0) if xx else (-10, 8 if i == 0 else -8),
                        ha="left" if xx else "right", va="center", fontsize=8, color=TEXT)
    ax.set_xticks([0, 1], ["không nhiễu\n(lúc eval / nộp bài)", f"có nhiễu σ={PPO_SIGMA}\n(lúc PPO thu dữ liệu)"])
    ax.set_xlim(-0.6, 1.6)
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set_ylabel("% tốt hơn CtrlX")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.set_title("X2b — Có nhiễu thì dịch mean có lợi, bỏ nhiễu thì lại có hại?")
    md.append(_save(fig, figs, "X2_drift", ["mean", "noise", "improvement_pct", "stderr_pct"],
                    [[m, nz, v[0], v[1]] for (m, nz), v in pts.items()],
                    "Nếu đường cam nằm trên đường xanh ở bên phải nhưng dưới ở bên trái: PPO được thưởng vì dịch mean "
                    "khi có nhiễu, nhưng chính mean đã dịch đó lại thua CtrlX khi eval không nhiễu."))
    md.append(f"- 2×2: không nhiễu (0: 0%, dịch: {_pct(pts[('shift', 'no')][0])}); "
              f"có nhiễu (0: {_pct(pts[('0', 'noise')][0])}, dịch: {_pct(pts[('shift', 'noise')][0])})")
    return md


# ---------------------------------------------------------------------------- X3
def plot_x3(store, figs):
    md = ["## X3 — Offset chỉ trong một khung giờ", ""]
    cols = (("unocc", "chỉ lúc không có người"), ("occ", "chỉ lúc có người"), ("all", "mọi giờ (từ X1)"))
    rlabels, M, rows, detail = [], [], [], {}
    for d, v in X3_RULES:
        rlabels.append(f"{DIM_VI[SHORT[d]].split(' (')[0]}\nu = {v:+.1f} ({v:+.1f} K)")
        line = []
        for j, (w, _) in enumerate(cols):
            name = c_const(d, v)["name"] if w == "all" else c_window(d, v, w)["name"]
            imp, se, n = improvement(store, name)
            dc = component_deltas(store, name)
            line.append(imp)
            detail[(len(M), j)] = dc
            rows.append([SHORT[d], v, w, imp, se, n, *dc])
        M.append(line)
    M = np.asarray(M, dtype=float)
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    lim = max(5.0, float(np.nanmax(np.abs(M))) if np.isfinite(M).any() else 5.0)
    im = ax.imshow(M, cmap=DIVERGING, norm=SymLogNorm(linthresh=1.0, vmin=-lim, vmax=lim), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            dc = detail[(i, j)]
            ax.text(j, i - 0.12, _pct(M[i, j]), ha="center", va="center", fontsize=9, fontweight="bold", color=TEXT)
            ax.text(j, i + 0.2, f"thoải mái {_pct(dc[0])}\nnăng lượng+carbon {_pct(dc[1] + dc[2])}", ha="center",
                    va="center", fontsize=6.5, color=TEXT)
    ax.set_xticks(range(len(cols)), [c[1] for c in cols])
    ax.set_yticks(range(len(rlabels)), rlabels)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rlabels)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("% tốt hơn CtrlX (xanh = tốt hơn, đỏ = tệ hơn)")
    ax.set_title("X3 — Có chỗ nào offset giúp được không, nếu chỉ bật trong một khung giờ?")
    md.append(_save(fig, figs, "X3_windows", ["dim", "u", "window", "improvement_pct", "stderr_pct", "n",
                                              "d_comfort_pct", "d_energy_pct", "d_carbon_pct"], rows))
    best = sorted(((M[i, j], rlabels[i], cols[j][1]) for i in range(M.shape[0]) for j in range(M.shape[1])
                   if np.isfinite(M[i, j])), reverse=True)[:3]
    md += [f"- tốt nhất: {lbl.replace(chr(10), ' ')}, {w}: {_pct(v)}" for v, lbl, w in best]
    return md


# ---------------------------------------------------------------------------- X4
def plot_x4(store, figs):
    md = ["## X4 — PPO (E1/E2) đã học được gì", ""]
    cfgs = configs_for("X4")
    if not cfgs:
        return md + ["(không tìm thấy file weights)"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1, 1.6]))
    rows = []
    for i, c in enumerate(cfgs):
        imp, se, n = improvement(store, c["name"])
        dc = component_deltas(store, c["name"])
        rows.append([c["name"], imp, se, n, *dc])
        axes[0].bar(i, imp, yerr=se, color=POS if imp >= 0 else NEG, width=0.6, ecolor=TEXT2, capsize=3,
                    edgecolor="white", linewidth=2)
        _vlabel(axes[0], i, imp, se, fontsize=8)
        for k in range(3):
            axes[1].bar(i + (k - 1) * 0.26, dc[k], width=0.24, color=SERIES[k], edgecolor="white", linewidth=1.5,
                        label=COMP_VI[k] if i == 0 else None)
        md.append(f"- {c['name'][8:]}: {_pct(imp)} ± {se:.2f}% (thoải mái {_pct(dc[0])}, năng lượng {_pct(dc[1])}, "
                  f"carbon {_pct(dc[2])})")
    lbls = [c["name"][8:] for c in cfgs]
    axes[0].set_xticks(range(len(cfgs)), lbls)
    _pad(axes[0])
    axes[0].axhline(0, color=TEXT2, lw=1)
    axes[0].set_ylabel("% tốt hơn CtrlX")
    axes[0].set_title("Điểm trên bench train")
    axes[1].set_xticks(range(len(cfgs)), lbls)
    axes[1].axhline(0, color=TEXT2, lw=1)
    axes[1].set_ylabel("thay đổi, % điểm CtrlX")
    axes[1].set_title("Thành phần nào kéo điểm xuống")
    axes[1].legend(fontsize=7.5)
    fig.suptitle("X4 — Policy PPO đã học, chạy không nhiễu trên 8 đoạn train", fontweight="bold", color=TEXT)
    md.append(_save(fig, figs, "X4_learned_score", ["config", "improvement_pct", "stderr_pct", "n",
                                                    "d_comfort_pct", "d_energy_pct", "d_carbon_pct"], rows))

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    urow = []
    for i, c in enumerate(cfgs):
        rs = store.get(c["name"], "train").values()
        prof, cnt = np.zeros((24, 3)), np.zeros(24)
        for r in rs:
            h = _hours(r).astype(int)
            np.add.at(prof, h, np.clip(np.asarray(r["us"]), -1, 1))
            np.add.at(cnt, h, 1)
        prof = prof / np.maximum(cnt, 1)[:, None]
        for d, ax in enumerate(axes):
            ax.plot(range(24), prof[:, d], color=SERIES[i], marker="o", ms=3, label=c["name"][8:])
        urow += [[c["name"], hh, *prof[hh]] for hh in range(24)]
    for d, ax in enumerate(axes):
        ax.axhline(0, color=TEXT2, lw=1)
        ax.set_title(DIM_VI[SHORT[d]])
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlabel("giờ trong ngày")
    axes[0].set_ylabel("u trung bình (đã cắt về ±1)")
    axes[0].legend(fontsize=7.5)
    fig.suptitle("X4 — Residual mà PPO chọn theo giờ (0 = giữ nguyên CtrlX)", fontweight="bold", color=TEXT)
    md.append(_save(fig, figs, "X4_learned_u", ["config", "hour", "u_low", "u_high", "u_water"], urow))
    return md


# ---------------------------------------------------------------------------- X5
def headroom(store, names, chunks):
    """Ceiling of a rule family on the training bench: one rule for all chunks, one per station,
    the best per chunk (oracle). CtrlX itself (0 %) is always allowed, so each level is >= 0."""
    base = store.get("ctrlx", "train")
    M = np.array([[per_chunk(store, n).get(k, np.nan) for k in chunks] for n in names])
    w = np.array([abs(base[k]["rate"]) for k in chunks])  # aggregate = ratio of means -> weight by CtrlX score

    def agg(row):
        ok = np.isfinite(row)
        return float(np.sum(row[ok] * w[ok]) / np.sum(w[ok])) if ok.any() else float("nan")

    overall = np.array([agg(M[i]) for i in range(len(names))])
    gbest = int(np.nanargmax(overall))
    glob = max(0.0, overall[gbest])
    per_st, st_pick = np.zeros(len(chunks)), {}
    for st in sorted({P.station_of(base[k]["scenario"]) for k in chunks}):
        idx = [j for j, k in enumerate(chunks) if P.station_of(base[k]["scenario"]) == st]
        sc = [np.sum(np.nan_to_num(M[i, idx]) * w[idx]) for i in range(len(names))]
        b = int(np.argmax(sc))
        st_pick[st] = names[b] if sc[b] > 0 else "ctrlx"
        per_st[idx] = M[b, idx] if sc[b] > 0 else 0.0
    oracle_i = np.nanargmax(np.where(np.isfinite(M), M, -np.inf), axis=0)
    oracle = np.maximum(0.0, np.nan_to_num(M[oracle_i, range(len(chunks))], nan=0.0))
    levels = [("1 luật cho mọi toà nhà", glob), ("1 luật cho mỗi trạm thời tiết", float(np.sum(per_st * w) / w.sum())),
              ("luật tốt nhất cho từng đoạn (oracle)", float(np.sum(oracle * w) / w.sum()))]
    return levels, oracle, oracle_i, st_pick, gbest, overall


def plot_x5(store, figs):
    md = ["## X5 — Trần cải thiện của không gian hành động này", ""]
    names = rule_names(store)
    base = store.get("ctrlx", "train")
    chunks = sorted(k for k in base if not _ONLY or k in _ONLY)
    if not names or not chunks:
        return md + ["(cần chạy X1 và X3 trước)"]
    levels, oracle, oracle_i, st_pick, gbest, overall = headroom(store, names, chunks)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw=dict(width_ratios=[1, 1.8]))
    _bars_signed(axes[0], range(3), [v for _, v in levels])
    for i, (_, v) in enumerate(levels):
        _vlabel(axes[0], i, v, fontsize=8)
    _pad(axes[0], frac=0.25)
    axes[0].set_xticks(range(3), ["1 luật\nchung", "1 luật\n/trạm", "oracle\n/đoạn"])
    axes[0].set_ylabel(f"% tốt hơn CtrlX (gộp {len(chunks)} đoạn)")
    axes[0].set_title("Trần cải thiện nếu biết trước luật tốt nhất")
    lbl = [f"{base[k]['scenario'].split('/')[-1]}\n{base[k]['scenario'].split('/')[0].replace('building_', '')}"
           for k in chunks]
    _bars_signed(axes[1], range(len(chunks)), oracle)
    for j in range(len(chunks)):
        axes[1].text(j, oracle[j], (names[oracle_i[j]].replace("const|", "").replace("win|", "") + "\n")
                     if oracle[j] > 0 else "CtrlX\n", ha="center", va="bottom", fontsize=6.5, color=TEXT)
    axes[1].set_xticks(range(len(chunks)), lbl, fontsize=7)
    _pad(axes[1], frac=0.35)
    axes[1].set_title("Luật tốt nhất trên từng đoạn (nhãn = luật đó)")
    fig.suptitle("X5 — Ngay cả khi biết trước luật tốt nhất, residual này thắng CtrlX được bao nhiêu?",
                 fontweight="bold", color=TEXT)
    rows = [["level", name, v, ""] for name, v in levels] + \
           [["chunk", base[k]["scenario"], oracle[j], names[oracle_i[j]] if oracle[j] > 0 else "ctrlx"]
            for j, k in enumerate(chunks)] + [["station", st, "", n] for st, n in st_pick.items()]
    md.append(_save(fig, figs, "X5_headroom", ["kind", "name", "improvement_pct", "rule"], rows,
                    "Luật = một offset cố định (X1) hoặc offset trong một khung giờ (X3). CtrlX (u = 0) luôn là một lựa chọn, "
                    "nên trần ≥ 0. Đây là cận trên lạc quan: chọn và đo trên cùng dữ liệu."))
    md += [f"- {n}: {_pct(v)}" for n, v in levels]
    md.append(f"- luật chung tốt nhất: {names[gbest]} ({_pct(overall[gbest])}); theo trạm: "
              + ", ".join(f"{s}: {n}" for s, n in st_pick.items()))
    return md


# ---------------------------------------------------------------------------- X6
def plot_x6(store, figs):
    md = ["## X6 — Luật tốt nhất có giữ được trên held-out không", ""]
    names = [c["name"] for c in configs_for("X6", store)]
    if not names:
        return md + ["(cần chạy X1, X3 trước)"]
    tr = [improvement(store, n, "train") for n in names]
    ho = [improvement(store, n, "hold") for n in names]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(names))
    for i, (vals, lbl) in enumerate(((tr, "bench train (chọn luật ở đây)"), (ho, "bench held-out (gen_hold)"))):
        ax.bar(x + (i - 0.5) * 0.36, [v[0] for v in vals], yerr=[v[1] for v in vals], width=0.34, color=SERIES[i],
               ecolor=TEXT2, capsize=3, edgecolor="white", linewidth=2, label=lbl)
        for xx, v in zip(x, vals):
            _vlabel(ax, xx + (i - 0.5) * 0.36, v[0], v[1])
    ax.set_xticks(x, [n.replace("const|", "mọi giờ: ").replace("win|unocc|", "không người: ")
                      .replace("win|occ|", "có người: ") for n in names], fontsize=8)
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set_ylabel("% tốt hơn CtrlX")
    _pad(ax, frac=0.25)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    ax.set_title("X6 — 3 luật tốt nhất của X1/X3/X7: train so với held-out")
    md.append(_save(fig, figs, "X6_holdout", ["config", "train_pct", "train_se", "hold_pct", "hold_se", "hold_n"],
                    [[n, a[0], a[1], b[0], b[1], b[2]] for n, a, b in zip(names, tr, ho)]))
    md += [f"- {n}: train {_pct(a[0])}, held-out {_pct(b[0])} ± {b[1]:.2f}% (n={b[2]})" for n, a, b in zip(names, tr, ho)]
    return md


# ---------------------------------------------------------------------------- X7
def plot_x7(store, figs):
    md = ["## X7 — Phóng to quanh u = 0: CtrlX đứng ngay trên một điểm gãy?", ""]
    vals = sorted({0.0, *X7_VALUES, *(v for v in X1_VALUES if abs(v) <= 0.5)})
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True)
    rows = []
    for col, d in enumerate((0, 1)):
        top, bot = axes[0, col], axes[1, col]
        xs, ms, ses, comf, cost = [], [], [], [], []
        chunk_curves = {}
        for v in vals:
            if v == 0.0:
                imp, se, dc = 0.0, 0.0, np.zeros(3)
            else:
                name = c_const(d, v)["name"]
                imp, se, _ = improvement(store, name)
                dc = component_deltas(store, name)
                for k, val in per_chunk(store, name).items():
                    chunk_curves.setdefault(k, {0.0: 0.0})[v] = val
            if not np.isfinite(imp):
                continue
            xs.append(v), ms.append(imp), ses.append(se), comf.append(dc[0]), cost.append(dc[1] + dc[2])
            rows.append([SHORT[d], v, imp, se, dc[0], dc[1], dc[2]])
        if not xs:
            continue
        for cur in chunk_curves.values():
            vv = sorted(cur)
            top.plot(vv, [cur[v] for v in vv], color=CHUNK, lw=0.8, zorder=2)
        top.fill_between(xs, np.subtract(ms, ses), np.add(ms, ses), color=SERIES[0], alpha=0.15, lw=0)
        top.plot(xs, ms, color=SERIES[0], marker="o", ms=5, zorder=4, label="tổng: % tốt hơn CtrlX")
        bot.plot(xs, comf, color=SERIES[1], marker="o", ms=4, label="phần thoải mái")
        bot.plot(xs, cost, color=SERIES[2], marker="s", ms=4, label="phần năng lượng + carbon")
        for ax in (top, bot):
            _symlog(ax, 0.5)
            for s in (-1, 1):
                ax.axvline(s * COMFORT_MARGIN_K, color=TEXT2, lw=0.8, ls=":")
        top.text(COMFORT_MARGIN_K, top.get_ylim()[1], f" ±{COMFORT_MARGIN_K} K = comfort_margin\n của CtrlX",
                 fontsize=7, color=TEXT2, va="top")
        top.set_title(DIM_VI[SHORT[d]])
        bot.set_xlabel("u (1 đơn vị = 1 K dịch dải)")
        j = int(np.argmax(ms))
        md.append(f"- {SHORT[d]}: tốt nhất u={xs[j]:+.2f} ({ms[j]:+.2f}%); "
                  + "; ".join(f"u={x:+.2f}: {m:+.2f}% (thoải mái {c:+.2f}, năng lượng+carbon {e:+.2f})"
                              for x, m, c, e in zip(xs, ms, comf, cost) if x != 0))
    axes[0, 0].set_ylabel("% tốt hơn CtrlX (symlog)")
    axes[1, 0].set_ylabel("thay đổi theo thành phần, % điểm CtrlX")
    axes[0, 0].legend(fontsize=7.5, loc="lower left")
    axes[1, 0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("X7 — Quanh u = 0: một phía mất thoải mái ngay, phía kia tốn năng lượng", fontweight="bold", color=TEXT)
    md.append(_save(fig, figs, "X7_kink", ["dim", "u", "improvement_pct", "stderr_pct", "d_comfort_pct",
                                           "d_energy_pct", "d_carbon_pct"], rows,
                    "Gộp X1 (|u| ≥ 0.2) và X7 (|u| ≤ 0.1). Nhiễu khám phá của PPO lúc đầu là σ = 0.37, "
                    "lớn hơn khoảng 4.6 lần biên comfort_margin này."))
    return md


# ---------------------------------------------------------------------------- X8
def plot_x8(store, figs):
    md = ["## X8 — Nếu RL chọn tham số của CtrlX thay vì cộng offset", ""]
    base = store.get("ctrlx", "train")
    chunks = sorted(k for k in base if not _ONLY or k in _ONLY)
    pnames = [c["name"] for c in configs_for("X8") if store.get(c["name"], "train")]
    rnames = rule_names(store)
    if not pnames or not chunks:
        return md + ["(cần chạy X8 trước)"]
    vals = [improvement(store, n) for n in pnames]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw=dict(width_ratios=[1.3, 1]))
    y = np.arange(len(pnames))[::-1]
    axes[0].barh(y, [v[0] for v in vals], xerr=[v[1] for v in vals], color=[POS if v[0] >= 0 else NEG for v in vals],
                 ecolor=TEXT2, capsize=3, height=0.6, edgecolor="white", linewidth=2)
    defaults = {k: d for k, d, _ in X8_PARAMS}
    axes[0].set_yticks(y, [f"{n.split('|')[1]} = {n.split('|')[2]} (mặc định {defaults[n.split('|')[1]]:g})"
                           for n in pnames], fontsize=7.5)
    axes[0].axvline(0, color=TEXT2, lw=1)
    axes[0].set_xscale("symlog", linthresh=1.0)
    for yy, v in zip(y, vals):
        _hlabel(axes[0], yy, v[0], v[1])
    _pad(axes[0], "x")
    axes[0].set_xlabel("% tốt hơn CtrlX (một tham số đổi, cho mọi đoạn)")
    axes[0].set_title("Đổi một tham số của CtrlX")
    lv_p = headroom(store, pnames, chunks)[0]
    lv_r = headroom(store, rnames, chunks)[0] if rnames else [(n, np.nan) for n, _ in lv_p]
    x = np.arange(3)
    for i, (lv, lbl) in enumerate(((lv_r, "residual u (X1/X3/X7)"), (lv_p, "tham số CtrlX (X8)"))):
        axes[1].bar(x + (i - 0.5) * 0.36, [v for _, v in lv], width=0.34, color=SERIES[i], edgecolor="white",
                    linewidth=2, label=lbl)
        for xx, (_, v) in zip(x, lv):
            _vlabel(axes[1], xx + (i - 0.5) * 0.36, v)
    _pad(axes[1], frac=0.25)
    axes[1].set_xticks(x, ["1 lựa chọn\nchung", "1 lựa chọn\n/trạm", "oracle\n/đoạn"])
    axes[1].axhline(0, color=TEXT2, lw=1)
    axes[1].set_ylabel(f"% tốt hơn CtrlX (gộp {len(chunks)} đoạn)")
    axes[1].set_title("Trần: residual hiện tại so với chọn tham số")
    axes[1].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.suptitle("X8 — Chọn tham số CtrlX theo ngữ cảnh có nhiều dư địa hơn residual không?", fontweight="bold",
                 color=TEXT)
    rows = [["param", n, v[0], v[1], v[2]] for n, v in zip(pnames, vals)] + \
           [["level_residual", n, v, "", ""] for n, v in lv_r] + [["level_params", n, v, "", ""] for n, v in lv_p]
    md.append(_save(fig, figs, "X8_params", ["kind", "name", "improvement_pct", "stderr_pct", "n"], rows,
                    f"Trần = biết trước lựa chọn tốt nhất (cận trên lạc quan, chọn và đo trên cùng {len(chunks)} đoạn). "
                    "Một RL ngữ cảnh chỉ có thể tiến tới trần này nếu đoán được lựa chọn từ quan sát."))
    md += [f"- {n}: {_pct(v[0])} ± {v[1]:.2f}%" for n, v in zip(pnames, vals)]
    md += [f"- trần residual / tham số — {a[0]}: {_pct(a[1])} / {_pct(b[1])}" for a, b in zip(lv_r, lv_p)]
    return md


# ---------------------------------------------------------------------------- X9
def plot_x9(store, figs):
    md = ["## X9 — Hạ dải ban đêm (chỉ lúc không có người) sâu bao nhiêu thì lợi?", ""]
    xs = [0.0] + sorted(X9_VALUES, reverse=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
    rows = []
    for i, (bench_name, lbl, ls) in enumerate((("train", "đoạn lạnh của tập train", "--"),
                                               ("hold", "đoạn lạnh held-out (gen_hold)", "-"))):
        ms, ses, gain, loss, n = [0.0], [0.0], [0.0], [0.0], 0
        curves = {}
        for v in xs[1:]:
            name = c_window(0, v, "unocc")["name"]
            imp, se, n = improvement(store, name, bench_name)
            dc = component_deltas(store, name, bench_name)
            ms.append(imp), ses.append(se), gain.append(dc[1] + dc[2]), loss.append(dc[0])
            rows.append([bench_name, v, imp, se, n, *dc])
            for k, val in per_chunk(store, name, bench_name).items():
                curves.setdefault(k, {0.0: 0.0})[v] = val
        for cur in curves.values():
            vv = sorted(cur)
            axes[0].plot(vv, [cur[v] for v in vv], color=CHUNK, lw=0.8, ls=ls, zorder=2)
        axes[0].plot(xs, ms, color=SERIES[i], marker="o", ms=5, ls=ls, zorder=4, label=f"{lbl} (n={n})")
        axes[0].fill_between(xs, np.subtract(ms, np.nan_to_num(ses)), np.add(ms, np.nan_to_num(ses)),
                             color=SERIES[i], alpha=0.12, lw=0)
        axes[1].plot(xs, gain, color=SERIES[2], marker="o", ms=4, ls=ls,
                     label=f"năng lượng + carbon, {bench_name}")
        axes[1].plot(xs, loss, color=SERIES[1], marker="s", ms=4, ls=ls, label=f"thoải mái, {bench_name}")
        j = int(np.nanargmax(ms))
        md.append(f"- {lbl}: tốt nhất {xs[j]:+.2f} K → {_pct(ms[j])}; "
                  + "; ".join(f"{x:+.2f} K: {_pct(m)}" for x, m in zip(xs[1:], ms[1:])))
    for ax in axes:
        ax.axhline(0, color=TEXT2, lw=1)
        ax.set_xlabel("dịch cận dưới lúc không có người (K)")
    axes[0].set_ylabel("% tốt hơn CtrlX")
    axes[0].set_title("Tổng điểm")
    axes[0].legend(fontsize=7.5, loc="lower left")
    axes[1].set_ylabel("thay đổi, % điểm CtrlX")
    axes[1].set_title("Đánh đổi: tiết kiệm ban đêm và mất thoải mái buổi sáng")
    axes[1].legend(fontsize=7, loc="lower left")
    fig.suptitle("X9 — Hạ cận dưới lúc vắng người: đánh đổi trơn, lời trên train nhưng lỗ trên held-out",
                 fontweight="bold", color=TEXT)
    md.append(_save(fig, figs, "X9_night_setback", ["bench", "low_offset_unocc_K", "improvement_pct", "stderr_pct",
                                                    "n", "d_comfort_pct", "d_energy_pct", "d_carbon_pct"], rows,
                    "Chỉ các đoạn có sưởi (fairbanks, minneapolis): ở khí hậu nóng cận dưới ban đêm không bao giờ chạm. "
                    "Nét đứt = train, nét liền = held-out. u bị cắt ở −1 K (ACTION_SCALE)."))
    return md


# ---------------------------------------------------------------------------- X10
X10_LABELS = (("win|unocc|low|-0.50", "hạ 0.5 K mọi lúc vắng người"),
              ("win|unocc|low|-1.00", "hạ 1 K mọi lúc vắng người"),
              ("win|night|low|-0.50", "hạ 0.5 K ban đêm, trừ lúc làm ấm sáng"),
              ("win|night|low|-1.00", "hạ 1 K ban đêm, trừ lúc làm ấm sáng"),
              ("param|night_lift_K|1", "tham số CtrlX night_lift_K = 1 (mặc định 2)"))


def plot_x10(store, figs):
    md = ["## X10 — Ứng viên nộp bài: so trên các đoạn lạnh, train và held-out", ""]
    names = [(n, lbl) for n, lbl in X10_LABELS if store.get(n, "train") or store.get(n, "hold")]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    y = np.arange(len(names))[::-1]
    rows = []
    for i, (bench_name, lbl) in enumerate((("train", "đoạn lạnh tập train"), ("hold", "đoạn lạnh held-out"))):
        vals = [improvement(store, n, bench_name) for n, _ in names]
        ax.barh(y + (0.5 - i) * 0.38, [v[0] for v in vals], xerr=[v[1] for v in vals], height=0.36,
                color=SERIES[i], ecolor=TEXT2, capsize=3, edgecolor="white", linewidth=1.5, label=f"{lbl}")
        for yy, v in zip(y, vals):
            _hlabel(ax, yy + (0.5 - i) * 0.38, v[0], v[1], fontsize=7)
        for (n, nl), v in zip(names, vals):
            rows.append([bench_name, n, nl, v[0], v[1], v[2], *component_deltas(store, n, bench_name)])
            md.append(f"- {nl} — {bench_name}: {_pct(v[0])} ± {v[1]:.2f}% (n={v[2]})")
    ax.set_yticks(y, [lbl for _, lbl in names], fontsize=8)
    ax.axvline(0, color=TEXT2, lw=1)
    _pad(ax, "x", 0.3)
    ax.set_xlabel("% tốt hơn CtrlX (2 ngày làm việc sau 1 ngày khởi động)")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.set_title("X10 — Ứng viên nộp bài trên các đoạn có sưởi")
    md.insert(2, _save(fig, figs, "X10_candidates", ["bench", "config", "label", "improvement_pct", "stderr_pct", "n",
                                                     "d_comfort_pct", "d_energy_pct", "d_carbon_pct"], rows,
                       "Khí hậu nóng không đổi gì (cận dưới ban đêm không chạm), nên chỉ so trên đoạn có sưởi. "
                       "Bước kiểm chứng thật là chạy đủ 30 ngày (run_night_submit.ps1)."))
    return md


PLOTS = dict(X1=plot_x1, X2=plot_x2, X3=plot_x3, X4=plot_x4, X5=plot_x5, X6=plot_x6, X7=plot_x7, X8=plot_x8,
             X9=plot_x9, X10=plot_x10)


def plot(xp, store, out):
    figs = Path(out) / "figs"
    _ONLY.clear()
    _ONLY.update(scope(xp, store))
    try:
        md = PLOTS[xp](store, figs)
    finally:
        _ONLY.clear()
    (figs / f"{xp}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return md


def write_summary(out):
    figs = Path(out) / "figs"
    parts = ["# Thí nghiệm nhỏ: vì sao residual PPO thua CtrlX", "",
             f"Bench: đoạn = {WARM_DAYS} ngày CtrlX khởi động + {EVAL_DAYS} ngày làm việc có residual; so từng giờ với "
             "CtrlX trên cùng đoạn (simulator tất định). % tốt hơn = (điểm CtrlX − điểm policy) / điểm CtrlX, gộp các đoạn.",
             ""]
    for xp in EXPERIMENTS:
        f = figs / f"{xp}.md"
        if f.exists():
            parts += [f.read_text(encoding="utf-8"), ""]
    (Path(out) / "summary.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"[xp] wrote {Path(out) / 'summary.md'}")


# ============================================================================ main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("run", "plot", "all", "bench"))
    p.add_argument("xp", nargs="*", default=[], help=f"experiments ({', '.join(EXPERIMENTS)}); 'all' takes none")
    p.add_argument("--out", default="runs/xp")
    p.add_argument("--sim", default="corrected", choices=("shipped", "corrected"))
    p.add_argument("--workers", default="auto", help="'auto' (from free RAM) or a number")
    p.add_argument("--maxtasksperchild", type=int, default=4, help="recycle workers (bounds memory growth)")
    p.add_argument("--fast", dest="fast", action="store_true", default=True)
    p.add_argument("--no-fast", dest="fast", action="store_false")
    p.add_argument("--mock", action="store_true", help="toy building (pipeline test only)")
    args = p.parse_args(argv)
    args.out = str(resolve(args.out))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.action == "bench":
        for name in ("train", "hold"):
            for s in bench(name, args.sim, args.mock):
                print(name, s["scenario"], "offset", s["offset_days"])
        return 0
    xps = list(EXPERIMENTS) if args.action == "all" else [x.upper() for x in args.xp]
    bad = [x for x in xps if x not in EXPERIMENTS]
    if bad or not xps:
        p.error(f"choose from {EXPERIMENTS}")
    store = Store(args.out)
    for xp in xps:
        if args.action in ("run", "all") and xp != "X5":
            run(xp, args, store)
        if args.action in ("plot", "all"):
            plot(xp, store, args.out)
    if args.action in ("plot", "all"):
        write_summary(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
