"""HBDKnobsRL -- sb13 (Heat-Balance Dispatch + weather regime + our CMA-ES constants) with an hourly RL residual
on the *knobs of its optimiser* (rlstudy chapters 7 and 8), for a self-contained submission notebook.

Credits: Heat-Balance Dispatch controller by nmindui (policies/ext_hbd.py, unmodified); weather-regime layer by
elreyleon (kaggle.com/code/elreyleon/alifeofavibecoder, policies/ext_hbd_regime.py, unmodified); constants from
our CMA-ES run (runs/es/hbd_r1/final_params.json). HBD and CMA-ES are not RL. The RL part is only the actor below.

Once per hour (12 steps) a small SAC actor (numpy, weights in rl_hbd_knobs_weights.py) reads 18 building-size-
independent features + 3 building-context features and outputs u in [-1, 1]^3, which re-weights HBD's own
optimiser for that hour (HBD still computes every actuator command itself):

    knobs "comfort" (chapter 7):  COMFORT_W_PER_K x exp(0.7 u0) | BASE_MARGIN + 0.25 u1 K | LEAD_BASE_HOURS + 1.0 u2 h
    knobs "energy"  (chapter 8):  ELECTRIC_WEIGHT x exp(0.5 u0) | HOT_WATER_ACTIVE + 6 u1 K | HOT_WATER_IDLE + 3 u2 K

Featurizer and Context are byte-for-byte copies of rlstudy/core.py (the training code), and the hour boundaries
match rlstudy.core.Building: features from the observation the hour starts with, context updated once per hour.
WEIGHTS = None means u = 0, i.e. plain sb13. If the actor ever fails, the policy falls back to u = 0.
"""
from __future__ import annotations

import math

import numpy as np

try:  # packaged notebook: the embedded modules are top-level names
    from hbd_tune import HBDRegime
    from rl_hbd_knobs_weights import WEIGHTS
except ImportError:  # workspace: policies/ is a package
    from .hbd_tune import HBDRegime
    from .rl_hbd_knobs_weights import WEIGHTS

DECISION_STEPS = 12
N_ACT = 3

# sb13 constants (runs/es/hbd_r1/final_params.json)
SB13_PARAMS = {
    "both": {
        "COMFORT_W_PER_K": 27498.092774226814,
        "ELECTRIC_WEIGHT": 2.383707363659835,
        "BASE_MARGIN": 0.028231864638397244,
        "MARGIN_SIGMA": 1.4179317860474059,
        "MAX_MARGIN": 0.33209946214943314,
        "SETBACK_COLD": 14.055531344092792,
        "SETBACK_WARM": 12.837046045189586,
        "HOT_WATER_ACTIVE": 319.24757956964356,
        "HOT_WATER_IDLE": 313.0911306937517,
        "OCC_RELEASE_COLD": 7.867354981047619,
        "EMPTY_CONFIRM_HOURS": 0.15725899612774027,
    },
    "mild": {
        "LEAD_HOURS_PER_K": 0.006761015322297634,
        "LEAD_BASE_HOURS": 0.01861503397127079,
        "LEAD_MAX_HOURS": 4.299820817758785,
    },
    "cold": {
        "LEAD_HOURS_PER_K": 0.11676101532229763,
        "LEAD_BASE_HOURS": 0.08077500865501394,
        "LEAD_MAX_HOURS": 3.1719500190548997,
    },
}


# ----- copied verbatim from rlstudy/core.py (Featurizer, Context) -----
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


class Actor:
    """Deterministic SAC actor u = tanh(mu(f)): two ReLU layers, weights (out, in) like torch.nn.Linear."""

    KEYS = ("w0", "b0", "w1", "b1", "w_mu", "b_mu")

    def __init__(self, weights):
        self.p = {k: np.asarray(weights[k], dtype=np.float64) for k in self.KEYS}
        self.n_in = self.p["w0"].shape[1]
        if self.p["w_mu"].shape[0] != N_ACT or not all(np.all(np.isfinite(v)) for v in self.p.values()):
            raise ValueError("bad actor weights")

    def __call__(self, f):
        p = self.p
        h = np.maximum(p["w0"] @ np.asarray(f, dtype=np.float64) + p["b0"], 0.0)
        h = np.maximum(p["w1"] @ h + p["b1"], 0.0)
        return np.tanh(p["w_mu"] @ h + p["b_mu"])


class HBDKnobsRL(HBDRegime):
    PARAMS = SB13_PARAMS

    def __init__(self, building_meta_data, action_spec=None):
        super().__init__(building_meta_data, action_spec)
        self.actor = Actor(WEIGHTS) if WEIGHTS else None
        self.knobs = (WEIGHTS or {}).get("knobs", "comfort")
        self.context = bool((WEIGHTS or {}).get("context", False))
        self.feat = Featurizer(building_meta_data)
        self._rl_reset()

    def reset(self):
        super().reset()
        if hasattr(self, "feat"):
            self._rl_reset()

    def _rl_reset(self):
        self.t_rl = 0
        self.prev_u = np.zeros(N_ACT)
        self._u = None
        self.ctx = Context(self.feat.low) if self.context else None
        self.rl_failures = 0

    def _features(self, obs):
        f = self.feat(obs, self.prev_u)
        if self.ctx is None:
            return f
        return np.nan_to_num(np.clip(np.concatenate([f, self.ctx.vector()]), -20.0, 20.0)).astype(np.float32)

    def _hourly(self, obs):
        if self.actor is None:
            return
        try:
            if self.ctx is not None and self.t_rl > 0:  # end of the previous hour, as rlstudy.core.Building.hour
                self.ctx.update(self.feat(obs, self.prev_u))
            u = np.asarray(self.actor(self._features(obs)), dtype=float).reshape(-1)[:N_ACT]
            u = np.clip(np.nan_to_num(u), -1.0, 1.0)
        except Exception:
            self.rl_failures += 1
            u = np.zeros(N_ACT)
        self._u = u
        self.prev_u = u

    def get_action(self, obs):
        if self.t_rl % DECISION_STEPS == 0:
            self._hourly(obs)
        self.t_rl += 1
        return super().get_action(obs)

    def _decide(self, obs):
        u = self._u
        if u is not None:
            base = self.sets[self.regime]
            if self.knobs == "energy":  # chapter 8 (rlstudy.core._HBDEnergyKnobs)
                self.ELECTRIC_WEIGHT = base["ELECTRIC_WEIGHT"] * math.exp(0.5 * u[0])
                self.HOT_WATER_IDLE = float(np.clip(base["HOT_WATER_IDLE"] + 3.0 * u[2], 310.0, 350.0))
                self.HOT_WATER_ACTIVE = max(self.HOT_WATER_IDLE, base["HOT_WATER_ACTIVE"] + 6.0 * u[1])
            else:  # chapter 7 (rlstudy.core._HBDKnobs)
                self.COMFORT_W_PER_K = base["COMFORT_W_PER_K"] * math.exp(0.7 * u[0])
                self.BASE_MARGIN = float(np.clip(base["BASE_MARGIN"] + 0.25 * u[1], 0.0, base["MAX_MARGIN"]))
                self.LEAD_BASE_HOURS = max(0.0, base["LEAD_BASE_HOURS"] + 1.0 * u[2])
        return super()._decide(obs)

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(), "rl_failures": getattr(self, "rl_failures", 0)}


__all__ = ["HBDKnobsRL"]
