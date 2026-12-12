"""Fixed pool of training chunks + cached CtrlX hourly rewards on each chunk.

Used by the paired-reward trainer (`train_rppo --paired`) and by `rl.diagnose`:

* a chunk = (scenario, start offset, warm-up length, chunk length). The pool picks
  `per_scenario` chunks per training scenario once, with a fixed seed, and stores them in
  <pool_dir>/pool.json, so every run that uses the same pool sees the same chunks;
* <pool_dir>/ctrlx_hourly.json caches what CtrlX alone (u = 0) earns on each chunk, hour by
  hour. A chunk's baseline is simulated once, the first time some run needs it.

Paired reward: r'_h = r_policy,h - r_CtrlX,h on the same chunk and hour. Weather and occupancy
are the same in both runs (the simulator is deterministic: `rl.diagnose --determinism`
checks it), so they cancel; what is left is the effect of the residual. The subtracted term
does not depend on the policy's actions, so the policy gradient stays unbiased (it is a
baseline in the REINFORCE sense) -- only its variance changes.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

DAY = 288
EPISODE_DAYS = 30

# pool defaults shared by train_rppo and diagnose, so both land on the same pool
POOL_DEFAULTS = dict(per_scenario=1, warmup_days=1, chunk_days=7, seed=123)


def spec_key(s):
    return f"{s['scenario']}|off{s['offset_days']}|w{s['warmup_steps']}|c{s['chunk_steps']}"


def station_of(scenario_id):
    """'building_gen_003/minneapolis_g1' -> 'minneapolis'."""
    weather = scenario_id.rsplit("/", 1)[-1]
    return weather.split("_", 1)[0]


def improvement(base, pol):
    """% better than CtrlX on the mean |score| (paired by chunk), and its standard error.

    Ratio of means, not mean of ratios: a chunk with nobody in the building can score 0."""
    base = np.abs(np.asarray(base, dtype=float))
    pol = np.abs(np.asarray(pol, dtype=float))
    if len(base) == 0 or base.mean() <= 0:
        return float("nan"), float("nan")
    diff = base - pol
    scale = 100.0 / base.mean()
    se = float(np.std(diff, ddof=1) / math.sqrt(len(diff)) * scale) if len(diff) > 1 else float("nan")
    return float(diff.mean() * scale), se


def build_pool(scenarios, per_scenario, warmup_days, chunk_days, seed):
    rng = np.random.default_rng(seed)
    max_off = max(1, EPISODE_DAYS - warmup_days - chunk_days)
    specs = []
    for sid, _ in sorted(scenarios):
        offsets = rng.choice(max_off, size=min(per_scenario, max_off), replace=False)
        for off in sorted(int(o) for o in offsets):
            specs.append(dict(scenario=sid, offset_days=off, warmup_steps=warmup_days * DAY,
                              chunk_steps=chunk_days * DAY, env_seed=int(rng.integers(2**31 - 1))))
    return specs


def load_or_build_pool(pool_dir, scenarios, per_scenario, warmup_days, chunk_days, seed):
    pool_dir = Path(pool_dir)
    pool_dir.mkdir(parents=True, exist_ok=True)
    params = dict(per_scenario=int(per_scenario), warmup_days=int(warmup_days), chunk_days=int(chunk_days),
                  seed=int(seed), scenarios=sorted(sid for sid, _ in scenarios))
    path = pool_dir / "pool.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["params"] != params:
            raise SystemExit(f"[pool] {path} was built with other settings ({saved['params']} vs {params}); "
                             "use another --pool-dir or the same settings")
        specs = saved["specs"]
    else:
        specs = build_pool(scenarios, per_scenario, warmup_days, chunk_days, seed)
        path.write_text(json.dumps(dict(params=params, specs=specs), indent=1), encoding="utf-8")
    paths = dict(scenarios)
    out = []
    for s in specs:
        s = dict(s, config_path=paths[s["scenario"]])
        s.setdefault("seed", s["env_seed"])
        out.append(s)
    return out


def spread(items, n):
    """n items spread evenly over a list (deterministic)."""
    n = min(int(n), len(items))
    if n <= 0:
        return []
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[int(i)] for i in idx]


def train_eval_specs(pool, n, diag_n=16):
    """The training chunks the trainer evaluates on: a subset of the `diag_n` chunks rl.diagnose
    uses (its default --train-n), so their CtrlX runs are shared."""
    return spread(spread(pool, diag_n), n)


class RewardCache:
    """spec_key -> CtrlX run on that chunk: hourly rewards, chunk_rate, warm_rate, start_hour."""

    def __init__(self, path):
        self.path = Path(path)
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def __contains__(self, key):
        return key in self.data

    def __len__(self):
        return len(self.data)

    def get(self, key):
        d = self.data[key]
        return dict(d, rewards=np.asarray(d["rewards"], dtype=float))

    def put(self, key, res):
        self.data[key] = dict(rewards=[float(x) for x in res["rewards"]], chunk_rate=float(res["chunk_rate"]),
                              warm_rate=float(res["warm_rate"]), start_hour=res.get("start_hour"))

    def save(self):
        tmp = self.path.with_name(self.path.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.data), encoding="utf-8")
        os.replace(tmp, self.path)
