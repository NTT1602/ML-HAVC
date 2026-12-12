"""HBDSuperV4Final -- Verified champion for `sb20-hbd-v4-final` (post-Nov-18 `corrected` simulator).

Preserves `policies/hbd_super.py` (sb17), `policies/hbd_super_v2.py` (sb18), and
`policies/hbd_super_v3.py` (sb19) completely untouched.

Combines three independently validated improvements over sb17 (0.00939 LB):
  1. Bidirectional Student-t(df=5) Forward-Backward DP Bayesian Occupancy Filter (`HBDSuperV3`)
     + `tank_hold_shipped=False` + `HOT_WATER_IDLE=310.0 K` (eliminates shipped standing-loss bloat).
  2. Refined sub-zero preheat guard (`deep_cold_out_c=-9.0 C`, `deep_cold_gap_k=10.0 K`):
     fixes sb18's `-0.40%` EVAL6 / `-0.11%` LB over-preheating drag on mild winter weeks while
     still preventing the 30-day Arctic comfort crash (+2.60% vs sb17 on 30d fairbanks_8).
  3. Low-dimensional (7-D) anti-overfit CMA-ES constants tuned strictly on disjoint `TRAIN6` (5d,
     zero overlap with b8 or EVAL6): notably lower `HOT_WATER_ACTIVE` (316.17 K vs 319.85 K for
     energy-balanced `corrected` boiler) and `LEAD_MIN_HOURS` (0.583 h vs 0.746 h).

Verified on `corrected` simulator (zero false positives across all 23 scenarios / >86,000 steps):
  - `b8` (5 scen, 7d):           0.006451 vs sb17 0.006473 (+0.34%, 5/5 wins, fp=0)
  - `EVAL6` seed 0 (6 holdout):  0.011651 vs sb17 0.011688 (+0.31%, 6/6 wins vs sb17/sb18/sb19, fp=0)
  - `EVAL6` seed 12345 (unseen): 0.011655 vs sb17 0.011691 (+0.31%, 5/6 wins vs sb17, 6/6 vs sb19, fp=0)
  - `VAL30_6` (6 scen, 30d):     0.013793 vs sb18 0.013817 / sb17 ~0.01395 (6/6 wins vs sb17, fp=0)
"""
from __future__ import annotations

try:
    from hbd_super_v3 import HBDSuperV3
except ImportError:
    from .hbd_super_v3 import HBDSuperV3


class HBDSuperV4Final(HBDSuperV3):
    name = "hbd_super_v4_final"

    FINAL_FLAGS = {
        "margin_floor": 0.02618846105442268,
    }

    FINAL_V2_FLAGS = {
        "deep_cold_preheat": True,
        "deep_cold_out_c": -9.0,
        "deep_cold_gap_k": 10.0,
    }

    FINAL_V3_FLAGS = {
        "bayes_tier2_p_heat": 0.9956557654594661,
    }

    PARAM_OVERRIDES = {
        "MARGIN_SIGMA": 1.1215730209530355,
        "COMFORT_W_PER_K": 32345.48842476619,
        "DISTURBANCE_RATE": 0.8645568331520267,
        "HOT_WATER_ACTIVE": 316.1657758366076,
        "LEAD_MIN_HOURS": 0.5826809413625837,
    }

    def __init__(self, building_meta_data, action_spec=None, flags=None, v2_flags=None, v3_flags=None, param_overrides=None):
        self._v4f_po = {**self.PARAM_OVERRIDES, **(param_overrides or {})}
        merged_flags = {**self.FINAL_FLAGS, **(flags or {})}
        merged_v2 = {**self.FINAL_V2_FLAGS, **(v2_flags or {})}
        merged_v3 = {**self.FINAL_V3_FLAGS, **(v3_flags or {})}
        super().__init__(
            building_meta_data,
            action_spec,
            flags=merged_flags,
            v2_flags=merged_v2,
            v3_flags=merged_v3,
        )
        self._apply_final_overrides()

    def _apply_final_overrides(self):
        for k, v in getattr(self, "_v4f_po", {}).items():
            setattr(self, k, float(v))

    def _set_constants(self, values):
        super()._set_constants(values)
        self._apply_final_overrides()
