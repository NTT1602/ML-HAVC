"""Shared pieces of the end-to-end (train-on-Kaggle) submission. No simulator import here.

The interface is the one of the RL story (rlstudy/core.py), copied so the notebook needs
nothing from the repo:

    once per hour the agent sees 18 features f (FEATURE_NAMES) and outputs u in [-1, 1]^3
        u[0] * 4 K   -> added to the lower edge of the comfort band pid_water heats to
        u[1] * 4 K   -> added to the upper edge (kept >= lower + 0.5 K)
        u[2] * 10 K  -> added to pid_water's hot-water setpoint while the boiler loop runs
    pid_water turns that into every actuator command for the next 12 steps (1 h).

u = 0 is the starter kit's PIDWaterResetPolicy, step for step. The base is the starter
kit's own file (sb_pid.py / sb_pid_plus.py, embedded byte-for-byte except one import
line), so training and scoring use the same controller.

The trained actor is stored as plain numpy arrays (npz): the scoring side needs no torch.
"""
from __future__ import annotations

import math

import numpy as np

from sb_pid_plus import PIDWaterResetPolicy

DAY = 288                 # 5-minute steps per day
DECISION_STEPS = 12       # one RL decision per hour
EPISODE_STEPS = 30 * DAY  # a competition episode

LOW_K, HIGH_K, WATER_K = 4.0, 4.0, 10.0
SCALE = np.array([LOW_K, HIGH_K, WATER_K])
MIN_GAP_K = 0.5

FEATURE_NAMES = (
    "hour_sin", "hour_cos", "workday", "comfort_now", "comfort_soon", "to_start_frac",
    "occupied", "outside_T", "gap_low_mean", "gap_low_min", "gap_high_mean", "gap_high_max",
    "frac_below_low", "frac_above_high", "water_T", "prev_u_low", "prev_u_high", "prev_u_water",
)
N_FEAT = len(FEATURE_NAMES)
N_ACT = 3


class PIDResidual(PIDWaterResetPolicy):
    """Starter-kit pid_water with the residual on its schedule band and water reset
    (identical to rlstudy.core._pid_residual_class)."""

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


class Featurizer:
    """The 18 building-size-independent features (identical to rlstudy.core.Featurizer),
    read straight from the observation."""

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
            day = int(math.floor((math.atan2(float(o[self.i_ds]), float(o[self.i_dc])) / (2 * math.pi) * 7.0) % 7.0)) % 7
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


# --------------------------------------------------------------------------- numpy actor
ACTOR_KEYS = ("w0", "b0", "w1", "b1", "w_mu", "b_mu")


class NumpyActor:
    """Deterministic SAC actor, u = tanh(mu(f)), from an npz written by e2e_sac.export_actor.
    Weights are (out, in) like torch.nn.Linear."""

    def __init__(self, params):
        self.p = {k: np.asarray(params[k], dtype=np.float64) for k in ACTOR_KEYS}
        if self.p["w0"].shape[1] != N_FEAT or self.p["w_mu"].shape[0] != N_ACT:
            raise ValueError(f"actor shapes {[self.p[k].shape for k in ACTOR_KEYS]} do not fit {N_FEAT}->{N_ACT}")
        if not all(np.all(np.isfinite(v)) for v in self.p.values()):
            raise ValueError("actor weights are not finite")

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls({k: z[k] for k in ACTOR_KEYS})

    def __call__(self, f):
        p = self.p
        h = np.maximum(p["w0"] @ np.asarray(f, dtype=np.float64) + p["b0"], 0.0)
        h = np.maximum(p["w1"] @ h + p["b1"], 0.0)
        return np.tanh(p["w_mu"] @ h + p["b_mu"])


class ResidualController:
    """pid_water + an hourly residual from `agent(features) -> u` (None: u = 0, pure pid_water).

    The same object runs in training (one per training building) and in the submission, so the
    hour boundaries, the features and the band shift are the same code in both."""

    def __init__(self, meta, action_spec, agent=None):
        self.base = PIDResidual(meta, action_spec)
        self.feat = Featurizer(meta)
        self.agent = agent
        self.t = 0
        self.prev_u = np.zeros(N_ACT)

    def decide(self, obs):
        u = np.zeros(N_ACT)
        if self.agent is not None:
            u = np.asarray(self.agent(self.feat(obs, self.prev_u)), dtype=float).reshape(-1)[:N_ACT]
        u = np.clip(np.nan_to_num(u), -1.0, 1.0)
        self.base.set_u(u)
        self.prev_u = u
        return u

    def get_action(self, obs):
        if self.t % DECISION_STEPS == 0:
            self.decide(obs)
        self.t += 1
        return self.base.get_action(obs)
