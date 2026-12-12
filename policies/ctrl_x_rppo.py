"""CtrlXResidual -- CtrlX plus a supervisory residual learned with PPO.

Base controller: CtrlX (Semyon Morev, sb26-stop-heating, Apache-2.0), itself a supervisory
layer over Daniel Wu's adaptive-physics controller. Nothing of CtrlX is changed.

Where the residual acts (and why not on the raw actuator commands)
-----------------------------------------------------------------
Wu's model learns each zone's thermal response from the damper / valve / supply
temperature it *believes* it commanded (`history[-1]`). Adding a learned delta to those
commands after the fact would feed that model the wrong inputs. The residual therefore acts
one level up, on the targets CtrlX plans against, and CtrlX computes every command itself:

    u in [-1, 1]^3, chosen once per DECISION_STEPS (12 steps = 1 hour), held in between
    u[0] * 1.0 K  -> added to the lower bound of the band CtrlX keeps each zone in
    u[1] * 1.0 K  -> added to the upper bound (kept >= lower + MIN_BAND_GAP_K)
    u[2] * 8.0 K  -> added to CtrlX's hot-water setpoint while the plant is active (clip 310-350 K)

With u = 0 (no weights, or `controller = None`) the policy is CtrlX, step for step.

The decision is a small MLP (numpy only, so it can be embedded in a submission notebook) on
18 building-size-independent features (FEATURE_NAMES). Weights live in
`ctrl_x_rppo_weights.py`, written by `rl/train_rppo.py`; `WEIGHTS = None` there means u = 0.
"""
from __future__ import annotations

import math

import numpy as np

try:  # packaged notebook: the embedded modules are top-level names
    from ctrl_x import CtrlX
    from ctrl_x_rppo_weights import WEIGHTS
except ImportError:  # workspace: policies/ is a package
    from .ctrl_x import CtrlX
    from .ctrl_x_rppo_weights import WEIGHTS

FEATURE_NAMES = (
    "hour_sin", "hour_cos", "workday", "comfort_now", "comfort_soon", "to_start_frac",
    "occupied", "outside_T", "gap_low_mean", "gap_low_min", "gap_high_mean", "gap_high_max",
    "frac_below_low", "frac_above_high", "water_T", "prev_u_low", "prev_u_high", "prev_u_water",
)
ACTION_NAMES = ("low_offset", "high_offset", "water_offset")
N_FEATURES = len(FEATURE_NAMES)
N_ACTIONS = len(ACTION_NAMES)
OBS_CLIP = 10.0


def mlp_forward(Ws, bs, x):
    """tanh MLP, linear output. `x` is (n_features,) or (batch, n_features)."""
    h = np.asarray(x, dtype=np.float64)
    last = len(Ws) - 1
    for i, (W, b) in enumerate(zip(Ws, bs)):
        h = h @ W + b
        if i < last:
            h = np.tanh(h)
    return h


def normalize(features, mean, var):
    return np.clip((np.asarray(features, dtype=np.float64) - mean) / np.sqrt(var + 1e-8), -OBS_CLIP, OBS_CLIP)


def actor_from_weights(weights):
    """`WEIGHTS` dict -> deterministic controller f(features) -> u (the Gaussian's mean)."""
    if not weights:
        return None
    Ws = [np.asarray(w, dtype=np.float64) for w in weights["W"]]
    bs = [np.asarray(b, dtype=np.float64) for b in weights["b"]]
    mean = np.asarray(weights["obs_mean"], dtype=np.float64)
    var = np.asarray(weights["obs_var"], dtype=np.float64)
    if Ws[0].shape[0] != N_FEATURES or Ws[-1].shape[1] != N_ACTIONS:
        raise ValueError("ctrl_x_rppo_weights does not match the feature/action layout")
    return lambda f: mlp_forward(Ws, bs, normalize(f, mean, var))


class CtrlXResidual(CtrlX):
    """CtrlX with a learned hourly offset on its comfort band and hot-water setpoint."""

    name = "ctrl_x_rppo"
    DECISION_STEPS = 12
    ACTION_SCALE = np.array([1.0, 1.0, 8.0])
    MIN_BAND_GAP_K = 0.5
    WATER_IDLE_K = 310.0

    def __init__(self, building_meta_data, action_spec=None):
        # controller: f(features) -> u (unclipped). The trainer replaces it with a sampler.
        self.controller = None
        self.residual_enabled = True
        self.record_decisions = False
        super().__init__(building_meta_data, action_spec)
        self.controller = actor_from_weights(WEIGHTS)

    def reset(self):
        super().reset()
        self._delta = np.zeros(N_ACTIONS)
        self._prev_u = np.zeros(N_ACTIONS)
        self._steps_enabled = 0
        self.decision_log = []

    # ------------------------------------------------------------ features
    def features(self, obs):
        o = np.asarray(obs, dtype=float).reshape(-1)
        hour = self._hour(o)
        angle = 2.0 * math.pi * hour / 24.0
        weekday = self._weekday(o)
        workday = 0.0 if (weekday is not None and weekday >= 5) else 1.0
        now = float(o[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else 0.0
        soon = float(o[self.comfort_soon_index] > 0.5) if self.comfort_soon_index is not None else 0.0
        to_start = ((self.start_hour - hour) % 24.0) / 24.0
        occupied = float(self._occupied(o))
        if self.outside_obs:
            outside = float(np.mean([self._temperature(o, i, "outside_air_temperature_sensor", 290.0)
                                     for i in self.outside_obs]))
        else:
            outside = 290.0
        temperature = self._zone_temperatures(o)
        low, high = self.comfort_band
        gap_low = temperature - low
        gap_high = temperature - high
        water = self._temperature(o, self.water_sensor, "supply_water_temperature_sensor", 340.0)
        f = np.array([
            math.sin(angle), math.cos(angle), workday, now, soon, to_start, occupied,
            (outside - 283.15) / 15.0,
            float(np.mean(gap_low)) / 3.0, float(np.min(gap_low)) / 3.0,
            float(np.mean(gap_high)) / 3.0, float(np.max(gap_high)) / 3.0,
            float(np.mean(gap_low < 0.0)), float(np.mean(gap_high > 0.0)),
            (water - 330.0) / 20.0,
            *self._prev_u,
        ], dtype=np.float64)
        return np.nan_to_num(np.clip(f, -20.0, 20.0))

    # --------------------------------------------------------------- hooks
    def _band(self, obs, temperature):
        low, high, now = super()._band(obs, temperature)
        d_low, d_high = float(self._delta[0]), float(self._delta[1])
        if d_low != 0.0 or d_high != 0.0:
            low = low + d_low
            high = np.maximum(high + d_high, low + self.MIN_BAND_GAP_K)
            # CtrlX records the low it heats towards (heating-gain choice next step): use the shifted one
            self._last_low = np.array(low, dtype=float, copy=True)
        return low, high, now

    def get_action(self, obs):
        if self.residual_enabled and self.controller is not None:
            if self._steps_enabled % self.DECISION_STEPS == 0:
                feats = self.features(obs)
                u = np.asarray(self.controller(feats), dtype=np.float64).reshape(-1)[:N_ACTIONS]
                if self.record_decisions:
                    self.decision_log.append((feats, u.copy()))
                clipped = np.clip(np.nan_to_num(u), -1.0, 1.0)
                self._delta = self.ACTION_SCALE * clipped
                self._prev_u = clipped
            self._steps_enabled += 1
        else:
            self._delta = np.zeros(N_ACTIONS)
        action = super().get_action(obs)
        d_water = float(self._delta[2])
        if d_water != 0.0 and self.water_indices:
            continuous = action["continuous_action"]
            index = self.water_indices[0]
            current = float(self._native_value("supply_water_temperature_setpoint", continuous[index], 310.0, 350.0))
            if current > self.WATER_IDLE_K + 1e-3:  # only while CtrlX runs the plant
                target = float(np.clip(current + d_water, self.WATER_IDLE_K, 350.0))
                continuous[index] = float(np.clip(
                    self._native_action("supply_water_temperature_setpoint", target, 310.0, 350.0), -1.0, 1.0))
        return action
