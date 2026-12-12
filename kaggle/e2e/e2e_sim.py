"""Simulator side of the end-to-end trainer: training buildings built exactly like the gateway.

Used only inside the trainer's worker processes, never by the scoring policy. The simulator
is the competition's own copy on the data mount: `setup(mount)` puts the mount root on
sys.path and chdirs there (config.gin data paths are relative to it), the same as the
gateway's `_load_environment`; numba / matplotlib caches go to a writable scratch dir, the
same as the gateway's `_redirect_caches_to_scratch`.

Training data = the competition's published `smart_buildings/training_scenarios` (30
building x weather pairs). Never `evaluation_scenarios`, which is what gets scored.

v2 sampling (story chapter 2, rlstudy/env.py with resample_days=2): every 2 simulated days a
fresh (scenario, start offset 0..27 days) window, cut into 24-decision episodes (truncation,
so SAC bootstraps across the cut).
"""
from __future__ import annotations

import os
import re
import sys
import tempfile
import time
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

import e2e_core as core

REWARD_SCALE = 100.0
EP_HOURS = 24
_STATE: dict = {}


def setup(mount: str, fast: bool = False) -> None:
    """Import the competition simulator from `mount` (the folder holding smart_buildings/)."""
    if _STATE.get("mount"):
        return
    root = str(Path(mount).resolve())
    scratch = Path(tempfile.gettempdir()) / "smart_buildings_cache"
    for var, sub in (("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "matplotlib")):
        (scratch / sub).mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(var, str(scratch / sub))
    if root not in sys.path:
        sys.path.insert(0, root)
    os.chdir(root)
    from smart_buildings import evaluate  # noqa: F401  (import cost paid once per worker)
    _STATE.update(mount=root, evaluate=evaluate, patched=())
    if fast:
        try:
            import fastpatch  # optional, our bit-identical speed patch (sbx/fastpatch.py)
            _STATE["patched"] = fastpatch.apply(None)
        except Exception as exc:  # the plain simulator is always correct, just slower
            print(f"[e2e_sim] fastpatch not applied ({type(exc).__name__}: {exc}); plain simulator", flush=True)


def training_scenarios(mount: str) -> list[Path]:
    root = Path(mount) / "smart_buildings" / "training_scenarios"
    return sorted(root.glob("*/*/config.gin"))


def scenario_id(config: Path) -> str:
    return f"{config.parent.parent.name}/{config.parent.name}"


def shifted_config(config: Path, offset_days: int, out_dir: Path) -> Path:
    """config.gin with start_timestamp moved `offset_days` later (port of sbx.evalrun._shifted_config)."""
    import pandas as pd

    text = config.read_text()
    m = re.search(r"^start_timestamp\s*=\s*'([^']*)'", text, flags=re.MULTILINE)
    if not m:
        raise ValueError(f"{config} has no start_timestamp line to shift")
    start = pd.Timestamp(m.group(1)) + pd.Timedelta(days=int(offset_days))
    text = text[: m.start()] + f"start_timestamp = '{start.strftime('%Y-%m-%d %H:%M')}'" + text[m.end():]
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{config.parent.parent.name}__{config.parent.name}__off{int(offset_days)}.gin"
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, dest)
    return dest


def make_env(config: Path, offset_days: int, tmp_dir: Path):
    """(env, meta, action_spec) built like the gateway's _load_environment."""
    ev = _STATE["evaluate"]
    scenario_dir = config.parent
    if offset_days:
        config = shifted_config(config, offset_days, tmp_dir / str(os.getpid()))
    env = ev.load_hybrid_environment(config)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, scenario_dir)
    return env, meta, env.action_spec()


class ComponentTap:
    """comfort / energy / carbon of each step's own reward computation (no extra query)."""

    def __init__(self, env):
        self.last = None
        fn = env.reward_function
        original = fn.compute_reward

        def compute_reward(reward_info):
            response = original(reward_info)
            self.last = response
            return response

        fn.compute_reward = compute_reward

    def read(self):
        r = self.last
        if r is None:
            return 0.0, 0.0, 0.0
        return (float(r.productivity_weight) * float(r.normalized_productivity_regret),
                -float(r.energy_cost_weight) * float(r.normalized_energy_cost),
                -float(r.carbon_emission_weight) * float(r.normalized_carbon_emission))


class Building:
    """One scenario window + pid_water with the residual, advanced one decision (1 h) at a time."""

    def __init__(self, config: Path, offset_days: int, tmp_dir: Path):
        t0 = time.time()
        ev = _STATE["evaluate"]
        self.sid = scenario_id(config) + (f"+{offset_days}d" if offset_days else "")
        self.env, self.meta, self.spec = make_env(config, offset_days, tmp_dir)
        self.policy = core.PIDResidual(self.meta, self.spec)
        self.tap = ComponentTap(self.env)
        self.feat = core.Featurizer(self.meta)
        self.ev = ev
        self.obs, _ = self.env.reset()
        self.t = 0
        self.done = False
        self.prev_u = np.zeros(core.N_ACT)
        self.load_s = time.time() - t0

    def features(self):
        return self.feat(self.obs, self.prev_u)

    def hour(self, u):
        u = np.clip(np.nan_to_num(np.asarray(u, dtype=float).reshape(-1)[:core.N_ACT]), -1.0, 1.0)
        self.policy.set_u(u)
        self.prev_u = u
        R = C = E = K = 0.0
        n = 0
        for _ in range(core.DECISION_STEPS):
            act = self.ev.validate_action(self.policy.get_action(self.obs), self.spec)
            self.obs, r, term, trunc, _ = self.env.step(act)
            c, e, k = self.tap.read()
            R += float(r); C += c; E += e; K += k
            n += 1
            self.t += 1
            if term or trunc or self.t >= core.EPISODE_STEPS:
                self.done = True
                break
        return R, C, E, K, n


class TrainEnv:
    """v2 training environment (rlstudy.env.ResidualEnv with resample_days), gym-style API
    without the gymnasium dependency."""

    def __init__(self, mount: str, seed: int, tmp_dir: str, resample_days: int = 2,
                 ep_hours: int = EP_HOURS, scenarios: list[str] | None = None):
        self.configs = training_scenarios(mount)
        if scenarios:
            keep = set(scenarios)
            self.configs = [c for c in self.configs if scenario_id(c) in keep]
        if not self.configs:
            raise RuntimeError(f"no training scenarios under {mount}/smart_buildings/training_scenarios")
        self.rng = np.random.default_rng(seed)
        self.resample_days = int(resample_days) if resample_days else None
        self.ep_hours = int(ep_hours)
        self.tmp_dir = Path(tmp_dir)
        self.b = None
        self.k = 0
        self.loads = 0
        self.load_s = 0.0

    def _new_building(self):
        for _attempt in range(5):
            config = self.configs[int(self.rng.integers(len(self.configs)))]
            off = int(self.rng.integers(0, 30 - self.resample_days)) if self.resample_days else 0
            try:
                self.b = Building(config, off, self.tmp_dir)
            except Exception as exc:  # one bad window must not end the run
                print(f"[e2e_sim] could not load {scenario_id(config)}+{off}d: {type(exc).__name__}: {exc}", flush=True)
                continue
            self.loads += 1
            self.load_s += self.b.load_s
            return
        raise RuntimeError("5 training windows in a row failed to load")

    def _used_up(self):
        if self.b is None or self.b.done or self.b.t > core.EPISODE_STEPS - core.DECISION_STEPS:
            return True
        return bool(self.resample_days) and self.b.t >= self.resample_days * core.DAY

    def reset(self):
        if self._used_up():
            self._new_building()
        self.k = 0
        return self.b.features()

    def step(self, u):
        R, C, E, K, n = self.b.hour(u)
        self.k += 1
        obs = self.b.features()
        reward = REWARD_SCALE * R / max(n, 1)
        truncated = self.k >= self.ep_hours or self._used_up()
        info = {"raw_reward": R, "comfort": C, "energy": E, "carbon": K, "steps": n, "sid": self.b.sid}
        return obs, float(reward), bool(truncated), info
