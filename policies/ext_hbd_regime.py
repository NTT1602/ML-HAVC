"""THIRD-PARTY CODE, unmodified: the weather-regime layer and safety wrapper from the Kaggle public notebook
by elreyleon (kaggle.com/code/elreyleon/alifeofavibecoder, "Smart Buildings submission: HeatBalanceDispatchPolicy with two tuned constant sets
(23 mild, 23 cold), switched at -16 C + safety layer"). It wraps nmindui's Heat-Balance Dispatch controller
(policies/ext_hbd.py). Copied verbatim for local benchmarking; only this docstring and the import below were added.
"""

import numpy as np

try:  # packaged notebook: sibling module on sys.path
    from ext_hbd import HeatBalanceDispatchPolicy
except ImportError:
    from .ext_hbd import HeatBalanceDispatchPolicy

# ---------------------------------------------------------------------------------------------------------------
# Weather regime (ours): sbx/controller/hbd_regime.py. Two sets of the notebook's own constants,
# tuned by CMA-ES (sbx/tune.py), chosen by a 24 h average of the outdoor temperature.
# ---------------------------------------------------------------------------------------------------------------
from typing import Any, Mapping  # noqa: E402

BASE = HeatBalanceDispatchPolicy
PARAMS = ["BASE_MARGIN", "COMFORT_W_PER_K", "DISTURBANCE_RATE", "ELECTRIC_WEIGHT", "EMPTY_CONFIRM_HOURS", "GAIN_RATE", "GAIN_STEP_W_PER_M2", "HOT_WATER_ACTIVE", "HOT_WATER_BOOST", "HOT_WATER_IDLE", "LEAD_BASE_HOURS", "LEAD_HOURS_PER_K", "LEAD_MAX_HOURS", "LEAD_MIN_HOURS", "MARGIN_SIGMA", "MASS_RATE", "MASS_W_PER_M2K", "MAX_MARGIN", "OCC_RELEASE_COLD", "OCC_RELEASE_WARM", "SETBACK_COLD", "SETBACK_WARM", "ZONE_J_PER_M2K"]
DEFAULTS = {k: float(getattr(BASE, k)) for k in PARAMS}


REGIME_KEYS = {"mild", "cold", "threshold_c", "tau_hours", "hysteresis_k"}


def _checked(params: Mapping[str, float] | None, which: str) -> dict[str, float]:
    p = dict(params or {})
    unknown = set(p) - set(PARAMS)
    if unknown:
        raise ValueError(f"Unknown {which} parameters: {sorted(unknown)}")
    return {**DEFAULTS, **{k: float(v) for k, v in p.items()}}


class RegimeHBD(BASE):
    """HeatBalanceDispatchPolicy switching between a `mild` and a `cold` constant set by the outdoor temperature."""

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None,
                 params: Mapping[str, Any] | None = None) -> None:
        cfg = dict(params or {})
        unknown = set(cfg) - REGIME_KEYS
        if unknown:
            raise ValueError(f"Unknown regime keys: {sorted(unknown)} (expected {sorted(REGIME_KEYS)})")
        self.sets = {"mild": _checked(cfg.get("mild"), "mild"), "cold": _checked(cfg.get("cold"), "cold")}
        self.threshold_k = 273.15 + float(cfg.get("threshold_c", -12.0))
        self.hysteresis_k = float(cfg.get("hysteresis_k", 4.0))
        self.alpha = 1.0 / max(1.0, float(cfg.get("tau_hours", 24.0)) * 12.0)
        self.regime = "mild"
        self._set_constants(self.sets["mild"])
        super().__init__(building_meta_data, action_spec)

    def reset(self):
        super().reset()
        self.outside_ema = None
        self.regime_steps = {"mild": 0, "cold": 0}
        self.switches = 0

    def _set_constants(self, values: Mapping[str, float]) -> None:
        for k, v in values.items():
            if v != DEFAULTS[k]:
                setattr(self, k, v)
            elif k in vars(self):
                delattr(self, k)  # back to the class (notebook) value

    def _switch(self, regime: str) -> None:
        old_zone_j = self.ZONE_J_PER_M2K
        self._set_constants(self.sets[regime])
        self.regime = regime
        self.switches += 1
        ratio = old_zone_j / self.ZONE_J_PER_M2K
        self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)
        self.gain = np.clip(self.gain * ratio, 0.35 * self.gain0, 3.0 * self.gain0)
        self.coupling = self.MASS_W_PER_M2K * self.area

    def _decide(self, obs):
        arr = np.asarray(obs, dtype=float).reshape(-1)
        temps = [self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan) for c in self.outside_col if c is not None]
        temps = [t for t in temps if np.isfinite(t)]
        if temps:
            now = float(np.mean(temps))
            first = self.outside_ema is None
            self.outside_ema = now if first else self.outside_ema + self.alpha * (now - self.outside_ema)
            half = 0.5 * self.hysteresis_k
            if first:
                target = "cold" if self.outside_ema < self.threshold_k else "mild"
            elif self.regime == "mild" and self.outside_ema < self.threshold_k - half:
                target = "cold"
            elif self.regime == "cold" and self.outside_ema > self.threshold_k + half:
                target = "mild"
            else:
                target = self.regime
            if target != self.regime:
                self._switch(target)
        self.regime_steps[self.regime] += 1
        return super()._decide(obs)

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(), "regime_cold_share":
                self.regime_steps["cold"] / max(1, sum(self.regime_steps.values())), "regime_switches": self.switches}


REGIME_PARAMS = {
    "cold": {
        "BASE_MARGIN": 0.0,
        "COMFORT_W_PER_K": 34146.45207138393,
        "DISTURBANCE_RATE": 0.8470960704817884,
        "ELECTRIC_WEIGHT": 2.2324403158352517,
        "EMPTY_CONFIRM_HOURS": 0.25,
        "GAIN_RATE": 0.043431718316063114,
        "GAIN_STEP_W_PER_M2": 6.289992966766509,
        "HOT_WATER_ACTIVE": 319.85197276668424,
        "HOT_WATER_BOOST": 350.0,
        "HOT_WATER_IDLE": 313.5136189691242,
        "LEAD_BASE_HOURS": 0.2,
        "LEAD_HOURS_PER_K": 0.11,
        "LEAD_MAX_HOURS": 3.0,
        "LEAD_MIN_HOURS": 0.5,
        "MARGIN_SIGMA": 1.3727398620470603,
        "MASS_RATE": 0.025952373733113678,
        "MASS_W_PER_M2K": 12.469445627915878,
        "MAX_MARGIN": 0.36608535682345944,
        "OCC_RELEASE_COLD": 7.1495120412468705,
        "OCC_RELEASE_WARM": 10.46399271245116,
        "SETBACK_COLD": 13.196069061652349,
        "SETBACK_WARM": 12.41439924287902,
        "ZONE_J_PER_M2K": 3892.270160151098
    },
    "hysteresis_k": 4.0,
    "mild": {
        "BASE_MARGIN": 0.0,
        "COMFORT_W_PER_K": 34146.45207138393,
        "DISTURBANCE_RATE": 0.8470960704817884,
        "ELECTRIC_WEIGHT": 2.2324403158352517,
        "EMPTY_CONFIRM_HOURS": 0.25,
        "GAIN_RATE": 0.043431718316063114,
        "GAIN_STEP_W_PER_M2": 6.289992966766509,
        "HOT_WATER_ACTIVE": 319.85197276668424,
        "HOT_WATER_BOOST": 350.0,
        "HOT_WATER_IDLE": 313.5136189691242,
        "LEAD_BASE_HOURS": 0.13784002531625686,
        "LEAD_HOURS_PER_K": 0.0,
        "LEAD_MAX_HOURS": 4.127870798703885,
        "LEAD_MIN_HOURS": 0.7457654240881219,
        "MARGIN_SIGMA": 1.3727398620470603,
        "MASS_RATE": 0.025952373733113678,
        "MASS_W_PER_M2K": 12.469445627915878,
        "MAX_MARGIN": 0.36608535682345944,
        "OCC_RELEASE_COLD": 7.1495120412468705,
        "OCC_RELEASE_WARM": 10.46399271245116,
        "SETBACK_COLD": 13.196069061652349,
        "SETBACK_WARM": 12.41439924287902,
        "ZONE_J_PER_M2K": 3892.270160151098
    },
    "tau_hours": 24.0,
    "threshold_c": -16.0
}


class TunedPolicy(RegimeHBD):
    def __init__(self, building_meta_data, action_spec=None):
        super().__init__(building_meta_data, action_spec, REGIME_PARAMS)


# ---------------------------------------------------------------------------------------------------------------
# Submission safety layer (ours). One invalid action fails the whole submission, so every action goes through
# Sanitizer, and an exception inside the controller repeats the last valid action instead of propagating.
# ---------------------------------------------------------------------------------------------------------------
from dataclasses import dataclass, field  # noqa: E402
from typing import Any  # noqa: E402

@dataclass
class Sanitizer:
    """Makes any policy output a valid action: finite, clipped to the spec, right dtype and shape.

    One invalid action fails the whole Kaggle submission, so this sits in front of every rollout.
    `fixes` counts how often it had to change something (should stay 0 for a correct policy).
    """

    spec: Any
    fixes: dict[str, int] = field(default_factory=lambda: {"nonfinite": 0, "clipped": 0, "shape": 0})

    def __call__(self, action: dict) -> dict:
        out = {}
        for key, dtype in (("continuous_action", np.float32), ("discrete_action", np.int32)):
            box = self.spec[key]
            a = np.asarray(action[key], dtype=np.float64).reshape(-1)
            if a.shape != tuple(box.shape):
                self.fixes["shape"] += 1
                a = np.resize(a, box.shape) if a.size else np.zeros(box.shape)
            bad = ~np.isfinite(a)
            if bad.any():
                self.fixes["nonfinite"] += 1
                a = np.where(bad, 0.0, a)
            if key == "discrete_action":
                a = np.rint(a)
            clipped = np.clip(a, box.low, box.high)
            if np.any(clipped != a):
                self.fixes["clipped"] += 1
            out[key] = clipped.astype(dtype)
        return out

class SafePolicy(TunedPolicy):
    """TunedPolicy behind the sanitizer, with a last-valid-action fallback."""

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self._sanitize = Sanitizer(action_spec)
        self._last_action = None
        self.controller_errors = 0

    def _neutral_action(self):
        spec = self._sanitize.spec
        return {k: (np.asarray(spec[k].low, np.float64) + np.asarray(spec[k].high, np.float64)) / 2.0
                for k in ("continuous_action", "discrete_action")}

    def get_action(self, obs):
        try:
            action = super().get_action(obs)
        except Exception:
            self.controller_errors += 1
            action = self._last_action if self._last_action is not None else self._neutral_action()
        action = self._sanitize(action)
        self._last_action = action
        return action


