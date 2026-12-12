"""Tunable wrappers around the public Heat-Balance Dispatch controller (policies/ext_hbd.py, by nmindui).

The controller keeps all of its tuning as class constants. These wrappers let ``sbx.evalrun --params`` (which
sets ``cls.PARAMS``) override them per run, so a search can score constant sets without editing the
third-party file.

* ``HBDFlat``    -- one constant set: ``{"COMFORT_W_PER_K": 30000, ...}``.
* ``HBDRegime``  -- the weather-regime layer of elreyleon's notebook kaggle.com/code/elreyleon/alifeofavibecoder (policies/ext_hbd_regime.py) with its
                    ``{"mild": {...}, "cold": {...}, "threshold_c": .., "tau_hours": .., "hysteresis_k": ..}``
                    config taken from PARAMS; keys not given fall back to that notebook's REGIME_PARAMS.
"""

from __future__ import annotations

import copy

import numpy as np

try:  # packaged notebook: sibling modules on sys.path
    from ext_hbd import HeatBalanceDispatchPolicy
    from ext_hbd_regime import PARAMS as TUNABLE, REGIME_PARAMS, RegimeHBD
except ImportError:
    from .ext_hbd import HeatBalanceDispatchPolicy
    from .ext_hbd_regime import PARAMS as TUNABLE, REGIME_PARAMS, RegimeHBD

ARRAY_KEYS = ("PRESSURES", "SETPOINTS", "RECIRCULATIONS")
EXTRA_KEYS = ("OCC_ENABLED", "OCC_ONE", "OCC_TWO_TOLERANCE", "OCC_GRAY", "OCC_MIN_SAMPLES")


def _apply(obj, overrides: dict) -> None:
    for k, v in overrides.items():
        if not hasattr(HeatBalanceDispatchPolicy, k):
            raise ValueError(f"unknown HBD constant {k!r}")
        if k in ARRAY_KEYS:
            v = np.asarray(v, dtype=float)
        elif isinstance(v, list):
            v = tuple(v)
        setattr(obj, k, v)


class HBDFlat(HeatBalanceDispatchPolicy):
    PARAMS: dict = {}

    def __init__(self, building_meta_data, action_spec=None):
        _apply(self, dict(type(self).PARAMS or {}))
        super().__init__(building_meta_data, action_spec)


class HBDRegime(RegimeHBD):
    """RegimeHBD whose config is REGIME_PARAMS updated by PARAMS (mild/cold dicts merged key by key).

    Constants outside RegimeHBD's 23 tunables (e.g. OCC_*, grids) go in PARAMS["extra"] and apply in both regimes.
    """

    PARAMS: dict = {}

    def __init__(self, building_meta_data, action_spec=None):
        p = copy.deepcopy(dict(type(self).PARAMS or {}))
        extra = p.pop("extra", {})
        cfg = copy.deepcopy(REGIME_PARAMS)
        for k, v in p.items():
            if k in ("mild", "cold"):
                cfg[k] = {**cfg[k], **v}
            elif k == "both":  # same override in both regimes
                cfg["mild"] = {**cfg["mild"], **v}
                cfg["cold"] = {**cfg["cold"], **v}
            else:
                cfg[k] = v
        _apply(self, extra)
        super().__init__(building_meta_data, action_spec, cfg)


__all__ = ["HBDFlat", "HBDRegime", "TUNABLE"]
