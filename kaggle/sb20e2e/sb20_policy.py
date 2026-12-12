"""SB20Policy: the sb19 controller (HBDSuperV3) with the sb20 knobs read from a params dict.

The end-to-end pipeline does not ship sb20's numbers. The tuning notebook finds them
(sb20_tune.py) and writes them to sb20_params.json; the submission notebook reads that file and
builds this class from it. With params == {} this is exactly sb19 (HBDSuperV3 defaults).

params keys (all optional):
  margin_floor          -> HBDSuper FLAGS            (minimum comfort margin, K)
  bayes_tier2_p_heat    -> HBDSuperV3 V3_FLAGS       (posterior emptiness for a heating setback)
  deep_cold_preheat, deep_cold_out_c, deep_cold_gap_k -> HBDSuperV2 V2_FLAGS (preheat guard)
  MARGIN_SIGMA, COMFORT_W_PER_K, DISTURBANCE_RATE, HOT_WATER_ACTIVE, LEAD_MIN_HOURS
                        -> HBD constants, re-applied after every regime switch (_set_constants)

Same mechanics as policies/hbd_super_v4_final.py (HBDSuperV4Final), which is sb20 with these
values hard-coded; kaggle/sb20e2e/check_equivalence.py checks the two act bit for bit.
"""
from __future__ import annotations

try:
    from hbd_super_v3 import HBDSuperV3
except ImportError:
    from .hbd_super_v3 import HBDSuperV3

FLAG_KEYS = ("margin_floor",)
V2_KEYS = ("deep_cold_preheat", "deep_cold_out_c", "deep_cold_gap_k")
V3_KEYS = ("bayes_tier2_p_heat",)
CONST_KEYS = ("MARGIN_SIGMA", "COMFORT_W_PER_K", "DISTURBANCE_RATE", "HOT_WATER_ACTIVE", "LEAD_MIN_HOURS")
ALL_KEYS = FLAG_KEYS + V2_KEYS + V3_KEYS + CONST_KEYS


class SB20Policy(HBDSuperV3):
    name = "sb20_policy"
    PARAMS: dict = {}  # class-level default; the submission notebook sets it from sb20_params.json

    def __init__(self, building_meta_data, action_spec=None, params=None):
        p = {**self.PARAMS, **(params or {})}
        unknown = set(p) - set(ALL_KEYS)
        if unknown:
            raise KeyError(f"unknown sb20 params: {sorted(unknown)}")
        self._sb20_consts = {k: float(p[k]) for k in CONST_KEYS if k in p}
        super().__init__(
            building_meta_data,
            action_spec,
            flags={k: p[k] for k in FLAG_KEYS if k in p},
            v2_flags={k: p[k] for k in V2_KEYS if k in p},
            v3_flags={k: p[k] for k in V3_KEYS if k in p},
        )
        self._apply_sb20_consts()

    def _apply_sb20_consts(self):
        for k, v in getattr(self, "_sb20_consts", {}).items():
            setattr(self, k, v)

    def _set_constants(self, values):
        super()._set_constants(values)
        self._apply_sb20_consts()
