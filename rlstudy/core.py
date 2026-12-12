"""Shared pieces of the RL study: scenario lists, base controllers that accept a residual,
the building-independent feature vector, and one hour-by-hour episode runner.

Every experiment in rlstudy/ uses the same *interface* between an RL agent and the building:

    once per hour the agent sees 18 features f (FEATURE_NAMES) and outputs u in [-1, 1]^3
        u[0] * LOW_K    -> added to the lower edge of the comfort band the base controller heats to
        u[1] * HIGH_K   -> added to the upper edge (kept >= lower + MIN_GAP_K)
        u[2] * WATER_K  -> added to the base's hot-water setpoint while the base runs the boiler
    the base controller turns that into all ~100 actuator commands for the next 12 steps (1 h).

u = 0 is the base controller, step for step. The same interface is put on four bases of very
different strength, so "what RL adds" can be measured against each of them:

    pid    starter-kit `pid_water` (PIDWaterResetPolicy), the competition's own baseline
    wu     Daniel Wu's adaptive-physics controller (policies.wu_core.TransferPolicy)
    ctrlx  CtrlX (policies.ctrl_x.CtrlX)
    apex   ApexCrown (policies.ext_apex_crown.ApexCrownPolicy)

Nothing here changes a base controller; the residual is applied through the band / water hooks.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SIM = "corrected"
DAY = 288                 # 5-minute steps per day
DECISION_STEPS = 12       # one RL decision per hour
EPISODE_STEPS = 30 * DAY  # a competition episode
TMP = ROOT / "runs" / "rlstudy" / "tmp"

LOW_K, HIGH_K, WATER_K = 4.0, 4.0, 10.0
SCALE = np.array([LOW_K, HIGH_K, WATER_K])
MIN_GAP_K = 0.5
WATER_IDLE_K = 310.0

FEATURE_NAMES = (
    "hour_sin", "hour_cos", "workday", "comfort_now", "comfort_soon", "to_start_frac",
    "occupied", "outside_T", "gap_low_mean", "gap_low_min", "gap_high_mean", "gap_high_max",
    "frac_below_low", "frac_above_high", "water_T", "prev_u_low", "prev_u_high", "prev_u_water",
)
N_FEAT = len(FEATURE_NAMES)
N_ACT = 3

# Chapter 7, HBD knobs (opt-in, context=True): 3 extra features that summarise what this building has shown
# so far -- an online identification of "how hard is this building to keep warm". Default off, so
# every earlier chapter sees exactly the 18 features above.
CTX_NAMES = ("ctx_conf", "ctx_deficit", "ctx_loss")
N_CTX = len(CTX_NAMES)
CTX_V2_NAMES = ("ctx_conf", "ctx_cold_def", "ctx_warm_exc", "ctx_loss", "ctx_boiler")
N_CTX_V2 = len(CTX_V2_NAMES)


def normalize_context(context) -> str | bool:
    if context in ("v2", "V2"):
        return "v2"
    if context in (False, None, "", "none", "off", 0):
        return False
    return True


def n_obs(context=False) -> int:
    c = normalize_context(context)
    if c == "v2":
        return N_FEAT + N_CTX_V2
    return N_FEAT + (N_CTX if c else 0)

# the 6 held-out scenarios every earlier bench used (runs/ctrly/compare.py, results/*genhold6)
EVAL6 = (
    "building_hold_003/fairbanks_g1", "building_hold_000/fairbanks_g1",
    "building_hold_003/minneapolis_g1", "building_hold_000/minneapolis_g1",
    "building_hold_007/singapore_g1", "building_hold_003/phoenix_g5",
)
TRAIN_SETS = "dev30,gen_train"   # never gen_hold

# b8: Alex Chilton's held-out building x 5 weathers. It sits inside TRAIN_SETS, so a run that wants b8 as a
# held-out gate must train with hold_b8=True (chapter 7, HBD knobs). EVAL_SETS names the benches rlstudy.evaluate knows.
B8 = ("building_train_8/atlanta_1", "building_train_8/denver_6", "building_train_8/fairbanks_8",
      "building_train_8/phoenix_4", "building_train_8/singapore_7")
EVAL_SETS = {"eval6": EVAL6, "b8": B8}

BASES = ("pid", "wu", "ctrlx", "apex", "hbd", "hbd_e")

# Chapter 7 (HBD knobs): base "hbd" = sb13, i.e. the public Heat-Balance Dispatch controller (nmindui) with the weather
# regime layer (elreyleon) and our CMA-ES constants (runs/es/hbd_r1/final_params.json). The RL action does not
# shift a comfort band there; it re-weights the controller's own optimiser every hour (HBD_KNOBS).
HBD_PARAMS = ROOT / "runs" / "es" / "hbd_r1" / "final_params.json"

# --------------------------------------------------------------------------- simulator
_READY = {"sim": False}


def init_sim():
    """Load the round-2 simulator + exact speed patch once per process."""
    if not _READY["sim"]:
        from rl import sbenv
        sbenv.init_worker(SIM, True)
        _READY["sim"] = True


def scenario_paths(names: str) -> list[tuple[str, str]]:
    from rl.train_rppo import list_scenarios
    return list_scenarios(names, SIM, False)


def config_path(sid: str) -> str:
    from sbx import scenarios
    return str(scenarios.config_path(SIM, sid))


def make_env(sid: str, offset_days: int = 0):
    """(env, meta, action_spec, evaluate) exactly like evaluate.py (see rl/sbenv.py)."""
    init_sim()
    from rl import sbenv
    TMP.mkdir(parents=True, exist_ok=True)
    return sbenv._make_env(dict(config_path=config_path(sid), offset_days=int(offset_days),
                                tmp_dir=str(TMP), seed=0))


# --------------------------------------------------------------------------- bases
class _WuResidual:
    """Mixin for the Wu family (TransferPolicy, CtrlX, ApexCrown): same hooks as
    policies/ctrl_x_rppo.py, generalised to any class with Wu's `_band`."""

    def set_u(self, u):
        self._rs_delta = SCALE * np.clip(np.nan_to_num(np.asarray(u, dtype=float)), -1.0, 1.0)

    def _band(self, obs, temperature):
        low, high, now = super()._band(obs, temperature)
        d = getattr(self, "_rs_delta", None)
        if d is not None and (d[0] != 0.0 or d[1] != 0.0):
            low = low + d[0]
            high = np.maximum(high + d[1], low + MIN_GAP_K)
            if hasattr(self, "_last_low"):  # CtrlX heats towards the low it records here
                self._last_low = np.array(low, dtype=float, copy=True)
        return low, high, now

    def get_action(self, obs):
        action = super().get_action(obs)
        d = getattr(self, "_rs_delta", None)
        if d is not None and d[2] != 0.0 and self.water_indices:
            c = action["continuous_action"]
            i = self.water_indices[0]
            cur = 310.0 + (float(c[i]) + 1.0) * 20.0  # action metadata: 310-350 K <-> -1..1
            if cur > WATER_IDLE_K + 1e-3:  # only while the base runs the plant
                tgt = float(np.clip(cur + d[2], WATER_IDLE_K, 350.0))
                c[i] = np.float32(np.clip((tgt - 310.0) / 20.0 - 1.0, -1.0, 1.0))
        return action


def _pid_residual_class():
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy

    class PIDResidual(PIDWaterResetPolicy):
        """Starter-kit pid_water with the residual on its schedule band and water reset."""

        def set_u(self, u):
            self._rs_delta = SCALE * np.clip(np.nan_to_num(np.asarray(u, dtype=float)), -1.0, 1.0)

        def get_action(self, obs):
            d = getattr(self, "_rs_delta", None)
            if d is None or not np.any(d):
                return super().get_action(obs)
            cw, ew = tuple(self.comfort_temp_window), tuple(self.eco_temp_window)

            def shift(w):
                lo = float(w[0]) + d[0]
                return (lo, max(float(w[1]) + d[1], lo + MIN_GAP_K))

            self.comfort_temp_window, self.eco_temp_window = shift(cw), shift(ew)
            try:
                action = super().get_action(obs)
            finally:
                self.comfort_temp_window, self.eco_temp_window = cw, ew
            if d[2] != 0.0 and self.water_temp_idx is not None:
                c = action["continuous_action"]
                i = self.water_temp_idx
                if c[i] > -1.0 + 1e-6:  # boiler loop in use
                    native = 310.0 + (float(c[i]) + 1.0) * 20.0 + d[2]
                    c[i] = np.float32(np.clip((np.clip(native, 310.0, 350.0) - 310.0) / 20.0 - 1.0, -1.0, 1.0))
            return action

    return PIDResidual


class _HBDKnobs:
    """Hourly RL residual on the *knobs* of HBD's optimiser (chapter 7), not on the actuators:

        u[0] -> COMFORT_W_PER_K x exp(0.7 u[0])          comfort-vs-energy price in the dispatch cost (x0.5..x2)
        u[1] -> BASE_MARGIN + 0.25 u[1] K, in [0, MAX]    safety margin inside the comfort band
        u[2] -> LEAD_BASE_HOURS + 1.0 u[2] h, >= 0        how early the morning pre-heat starts

    Values are applied on top of the current regime's constants before every step, so u = 0 sets each knob
    to exactly its regime value (bit-identical to sb13; checked by rlstudy/check_hbd_identity.py). On the
    rare step where the regime layer switches mild <-> cold, that step runs with the new regime's plain values.
    """

    def set_u(self, u):
        self._u = np.clip(np.asarray(u, dtype=float).reshape(-1)[:N_ACT], -1.0, 1.0)

    def _decide(self, obs):
        u = getattr(self, "_u", None)
        if u is not None:
            base = self.sets[self.regime]
            self.COMFORT_W_PER_K = base["COMFORT_W_PER_K"] * math.exp(0.7 * u[0])
            self.BASE_MARGIN = float(np.clip(base["BASE_MARGIN"] + 0.25 * u[1], 0.0, base["MAX_MARGIN"]))
            self.LEAD_BASE_HOURS = max(0.0, base["LEAD_BASE_HOURS"] + 1.0 * u[2])
        return super()._decide(obs)


class _HBDEnergyKnobs:
    """Chapter 8: the same hourly residual, on the *energy-side* knobs of HBD (one change vs chapter 7):

        u[0] -> ELECTRIC_WEIGHT x exp(0.5 u[0])                price of 1 W electricity vs 1 W gas (x0.61..x1.65)
        u[1] -> HOT_WATER_ACTIVE + 6 u[1] K, >= idle value     boiler supply temperature while heating
        u[2] -> HOT_WATER_IDLE + 3 u[2] K, in [310, 350]       boiler standby temperature when no zone heats

    Motivation (paper, I4): about 99% of sb13's remaining cost is energy + carbon. u = 0 gives the regime values
    exactly (checked by rlstudy/check_hbd_identity.py --base hbd_e). The first design had u[2] on SETBACK_COLD
    (+-4 K, then x exp(1.2 u)); it changed no action in 2-day probes on four buildings, because sb13's 14 K night
    setback is never reached, so it was replaced before training (runs/rlstudy/ch8_energyknobs/knob_activity.log).
    """

    def set_u(self, u):
        self._u = np.clip(np.asarray(u, dtype=float).reshape(-1)[:N_ACT], -1.0, 1.0)

    def _decide(self, obs):
        u = getattr(self, "_u", None)
        if u is not None:
            base = self.sets[self.regime]
            self.ELECTRIC_WEIGHT = base["ELECTRIC_WEIGHT"] * math.exp(0.5 * u[0])
            self.HOT_WATER_IDLE = float(np.clip(base["HOT_WATER_IDLE"] + 3.0 * u[2], 310.0, 350.0))
            self.HOT_WATER_ACTIVE = max(self.HOT_WATER_IDLE, base["HOT_WATER_ACTIVE"] + 6.0 * u[1])
        return super()._decide(obs)


def _hbd_residual_class(knobs=None, name="HBDKnobResidual"):
    import json as _json

    from policies.hbd_tune import HBDRegime
    params = _json.loads(HBD_PARAMS.read_text(encoding="utf-8"))
    return type(name, (knobs or _HBDKnobs, HBDRegime), {"PARAMS": params})


def base_class(name: str):
    if name == "pid":
        return _pid_residual_class()
    if name == "hbd":
        return _hbd_residual_class()
    if name == "hbd_e":
        return _hbd_residual_class(_HBDEnergyKnobs, "HBDEnergyKnobResidual")
    if name == "wu":
        from policies.wu_core import TransferPolicy as B
    elif name == "ctrlx":
        from policies.ctrl_x import CtrlX as B
    elif name == "apex":
        from policies.ext_apex_crown import ApexCrownPolicy as B
    else:
        raise ValueError(f"unknown base {name!r}; one of {BASES}")
    return type(f"{B.__name__}Residual", (_WuResidual, B), {})


# --------------------------------------------------------------------------- features
class Featurizer:
    """The 18 building-size-independent features (same list as policies/ctrl_x_rppo.py),
    read straight from the observation so they do not depend on the base controller."""

    def __init__(self, meta):
        names = [str(x) for x in meta["observation_field_names"]]
        idx = {n: i for i, n in enumerate(names)}
        self.norm = meta.get("observation_normalization_metadata", {}) or {}
        self.i_hs, self.i_hc = idx.get("hod_sin_000"), idx.get("hod_cos_000")
        self.i_ds, self.i_dc = idx.get("dow_sin_000"), idx.get("dow_cos_000")
        self.i_now, self.i_soon = idx.get("comfort_mode_now"), idx.get("comfort_mode_soon")
        self.i_occ = idx.get("num_occupants")
        self.i_out = [i for n, i in idx.items() if n.endswith("outside_air_temperature_sensor")]
        self.i_water = idx.get("hws_supply_water_temperature_sensor")
        self.i_zone = np.array([i for n, i in idx.items() if n.endswith("_zone_air_temperature_sensor")], dtype=int)
        self.low, self.high = map(float, meta["comfort_temp_window"])
        self.start = float(meta.get("morning_start_hour", 6))
        z = self.norm.get("zone_air_temperature_sensor", {})
        self.z_mean = float(z.get("sample_mean", 0.0))
        self.z_std = float(z.get("sample_std", math.sqrt(z.get("sample_variance", 1.0))))

    def _native(self, value, kind, fallback):
        value = float(value)
        if 150.0 < value < 450.0:
            return value
        n = self.norm.get(kind, {})
        mean = float(n.get("sample_mean", fallback))
        std = float(n.get("sample_std", math.sqrt(n.get("sample_variance", 1.0))))
        v = value * std + mean
        return v if np.isfinite(v) and 150.0 < v < 450.0 else fallback

    def zone_T(self, o):
        t = o[self.i_zone].astype(float)
        return np.where((t > 150) & (t < 450), t, t * self.z_std + self.z_mean)

    def hour(self, o):
        if self.i_hs is None:
            return 12.0
        return (math.atan2(float(o[self.i_hs]), float(o[self.i_hc])) / (2 * math.pi) * 24.0) % 24.0

    def __call__(self, obs, prev_u):
        o = np.asarray(obs, dtype=float).reshape(-1)
        h = self.hour(o)
        a = 2.0 * math.pi * h / 24.0
        if self.i_ds is not None:
            day = int(math.floor((math.atan2(float(o[self.i_ds]), float(o[self.i_dc])) / (2 * math.pi) * 7.0) % 7.0)) % 7  # as pid.py
        else:
            day = 0
        workday = 0.0 if day >= 5 else 1.0
        now = float(o[self.i_now] > 0.5) if self.i_now is not None else 0.0
        soon = float(o[self.i_soon] > 0.5) if self.i_soon is not None else 0.0
        occ = float(o[self.i_occ] > 0.0) if self.i_occ is not None else now
        out = float(np.mean([self._native(o[i], "outside_air_temperature_sensor", 290.0) for i in self.i_out])) if self.i_out else 290.0
        t = self.zone_T(o)
        gl, gh = t - self.low, t - self.high
        water = self._native(o[self.i_water], "supply_water_temperature_sensor", 340.0) if self.i_water is not None else 340.0
        f = np.array([
            math.sin(a), math.cos(a), workday, now, soon, ((self.start - h) % 24.0) / 24.0, occ,
            (out - 283.15) / 15.0,
            float(np.mean(gl)) / 3.0, float(np.min(gl)) / 3.0, float(np.mean(gh)) / 3.0, float(np.max(gh)) / 3.0,
            float(np.mean(gl < 0.0)), float(np.mean(gh > 0.0)), (water - 330.0) / 20.0,
            *np.asarray(prev_u, dtype=float),
        ], dtype=np.float32)
        return np.nan_to_num(np.clip(f, -20.0, 20.0)).astype(np.float32)


# --------------------------------------------------------------------------- building context (chapter 7, HBD knobs)
class Context:
    """Online summary of the building, updated once per hour from the 18 features only.

    ctx_conf     min(1, hours seen / 48): how much history the two estimates below rest on
    ctx_deficit  EMA over occupied hours of the worst zone's shortfall below the comfort band (K).
                 H3: in the held-out cold buildings the base itself falls short (comfort penalty
                 4.3-6.5 x100/step) while every cold training building stays comfortable (< 1.5).
    ctx_loss     EMA over consecutive unoccupied hours of the indoor temperature drop per hour,
                 divided by the indoor-outdoor difference (1/h, x20): a heat-loss rate.
    Both EMAs use weight 1/12 and start at 0. Features are a function of the observation history
    only (no simulator internals), so the same estimator could run in a submission.
    """

    ALPHA = 1.0 / 12.0

    def __init__(self, comfort_low_K: float):
        self.low = float(comfort_low_K)
        self.n = 0
        self.deficit = 0.0
        self.loss = 0.0
        self.prev = None  # (indoor mean K, occupied flag)

    def update(self, f):
        f = np.asarray(f, dtype=float)
        occupied = f[3] > 0.5                    # comfort_now
        t_in = self.low + 3.0 * f[8]             # gap_low_mean * 3 K + band low
        t_out = 283.15 + 15.0 * f[7]
        if occupied:
            short = max(0.0, -3.0 * f[9])        # worst zone below the band, K
            self.deficit += self.ALPHA * (short - self.deficit)
        elif self.prev is not None and not self.prev[1]:
            drop = (self.prev[0] - t_in) / max(self.prev[0] - t_out, 5.0)
            self.loss += self.ALPHA * (float(np.clip(drop, -0.2, 0.2)) - self.loss)
        self.prev = (t_in, occupied)
        self.n += 1

    def vector(self):
        return np.array([min(1.0, self.n / 48.0), self.deficit, 20.0 * self.loss], dtype=np.float32)


class ContextV2:
    """Richer online building-ID context (Direction 1, opt-in via context='v2'): 5 features from
    observation history only (no simulator internals, Kaggle-deployable).

    ctx_conf      min(1, hours_seen / 24): converges after 1 day (fits well inside 5-day windows)
    ctx_cold_def  EMA (alpha=1/12) during comfort hours of worst zone shortfall below band (/3 K)
    ctx_warm_exc  EMA (alpha=1/12) during comfort hours of worst zone excess above band (/3 K)
    ctx_loss      EMA (alpha=1/12) during consecutive unoccupied hours of heat-loss rate (1/h, x20)
    ctx_boiler    EMA (alpha=1/12) of normalized hot-water supply temperature ((Tw - 310) / 40)
    """

    ALPHA = 1.0 / 12.0

    def __init__(self, comfort_low_K: float, comfort_high_K: float):
        self.low = float(comfort_low_K)
        self.high = float(comfort_high_K)
        self.n = 0
        self.cold_def = 0.0
        self.warm_exc = 0.0
        self.loss = 0.0
        self.boiler = 0.0
        self.prev = None  # (indoor mean K, occupied flag)

    def update(self, f):
        f = np.asarray(f, dtype=float)
        occupied = f[3] > 0.5
        t_in = self.low + 3.0 * f[8]
        t_out = 283.15 + 15.0 * f[7]
        if occupied:
            cold_s = max(0.0, -f[9])   # worst zone below comfort_low, in 3 K units
            warm_e = max(0.0, f[11])   # worst zone above comfort_high, in 3 K units
            self.cold_def += self.ALPHA * (float(np.clip(cold_s, 0.0, 5.0)) - self.cold_def)
            self.warm_exc += self.ALPHA * (float(np.clip(warm_e, 0.0, 5.0)) - self.warm_exc)
        elif self.prev is not None and not self.prev[1]:
            denom = max(abs(self.prev[0] - t_out), 5.0)
            drop = (self.prev[0] - t_in) / denom
            self.loss += self.ALPHA * (float(np.clip(drop, -0.2, 0.2)) - self.loss)
        w_load = float(np.clip((f[14] + 1.0) / 2.0, 0.0, 1.0))  # f[14]=(water-330)/20 -> (water-310)/40
        self.boiler += self.ALPHA * (w_load - self.boiler)
        self.prev = (t_in, occupied)
        self.n += 1

    def vector(self):
        return np.array(
            [min(1.0, self.n / 24.0), self.cold_def, self.warm_exc, 20.0 * self.loss, self.boiler],
            dtype=np.float32,
        )


# --------------------------------------------------------------------------- one building
class Building:
    """One scenario + base controller, advanced one RL decision (1 hour) at a time."""

    def __init__(self, base: str, sid: str, offset_days: int = 0, context=False):
        t0 = time.time()
        from rl.sbenv import ComponentTap

        self.base, self.sid, self.offset = base, sid, int(offset_days)
        self.env, self.meta, self.spec, self.ev = make_env(sid, offset_days)
        self.policy = self.ev.initialize_policy(base_class(base), self.meta, self.spec)
        self.tap = ComponentTap(self.env)
        self.feat = Featurizer(self.meta)
        self.obs, _ = self.env.reset()
        self.t = 0
        self.done = False
        self.prev_u = np.zeros(N_ACT)
        cmode = normalize_context(context)
        if cmode == "v2":
            self.ctx = ContextV2(self.feat.low, self.feat.high)
        elif cmode:
            self.ctx = Context(self.feat.low)
        else:
            self.ctx = None
        self.load_s = time.time() - t0

    def features(self):
        f = self.feat(self.obs, self.prev_u)
        if self.ctx is None:
            return f
        return np.nan_to_num(np.clip(np.concatenate([f, self.ctx.vector()]), -20.0, 20.0)).astype(np.float32)

    def hour(self, u, max_steps: int | None = None):
        """Hold u for DECISION_STEPS steps. Returns (sum reward, sum comfort, energy, carbon, n)."""
        u = np.clip(np.nan_to_num(np.asarray(u, dtype=float).reshape(-1)[:N_ACT]), -1.0, 1.0)
        self.policy.set_u(u)
        self.prev_u = u
        R = C = E = K = 0.0
        n = 0
        steps = DECISION_STEPS if max_steps is None else min(DECISION_STEPS, max_steps)
        for _ in range(steps):
            act = self.ev.validate_action(self.ev.get_policy_action(self.policy, self.obs), self.spec)
            self.obs, r, term, trunc, _ = self.env.step(act)
            c, e, k = self.tap.read()
            R += float(r); C += c; E += e; K += k
            n += 1
            self.t += 1
            if term or trunc or self.t >= EPISODE_STEPS:
                self.done = True
                break
        if self.ctx is not None:
            self.ctx.update(self.feat(self.obs, self.prev_u))
        return R, C, E, K, n


def run_episode(base, sid, days, agent, offset_days=0, record=False, context=False):
    """Deterministic rollout of `agent(features) -> u` for `days` days. Returns totals
    (and, with record=True, hourly u / reward / features for the interpretability figures).
    context=True appends the chapter-8 building context (CTX_NAMES) to the features."""
    b = Building(base, sid, offset_days, context=context)
    t0 = time.time()
    left = int(days * DAY)
    tot = np.zeros(4)
    n = 0
    hours = []
    while left > 0 and not b.done:
        f = b.features()
        u = np.zeros(N_ACT) if agent is None else np.asarray(agent(f), dtype=float).reshape(-1)[:N_ACT]
        R, C, E, K, m = b.hour(u, max_steps=left)
        tot += (R, C, E, K)
        n += m
        left -= m
        if record:
            hours.append(dict(f=[float(x) for x in f], u=[float(x) for x in np.clip(u, -1, 1)], r=R, c=C, e=E, k=K, n=m))
    out = dict(base=base, sid=sid, offset=offset_days, days=days, steps=n, reward=float(tot[0]),
               comfort=float(tot[1]), energy=float(tot[2]), carbon=float(tot[3]),
               score=float(-tot[0] / max(n, 1)), wall=time.time() - t0, load=b.load_s)
    if record:
        out["hours"] = hours
    return out
