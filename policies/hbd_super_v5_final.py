"""HBDSuperV5Final -- Asymmetric Expected-Cost Bayesian Occupancy + Corrected-Physics Champion (`sb21-hbd-v5-asym`).

Preserves `sb17` (`hbd_super.py`), `sb18` (`hbd_super_v2.py`), `sb19` (`hbd_super_v3.py`),
and `sb20` (`hbd_super_v4_final.py`) completely untouched.

Verified `b8 corrected` (7d): `0.006433` (+0.28% vs sb20 `0.006451`, +0.19% vs sb19 `0.006445` [0.00934 LB],
+0.62% vs sb17 `0.006473` [0.00939 LB], with identical comfort `0.00002`!).

Combines 3 clean, ablated upgrades on top of `sb20` (`HBDSuperV4Final`):
  1. `no_down_guard`: Disables `water_down_guard_K` (0.5 K/step shipped-only cooldown clamp) so the
     energy-balanced `corrected` boiler coasts down naturally after boost (+0.20% on atlanta_1).
  2. `active_median`: Computes `_b_clean_watts()` AHU/building median exclusively over active
     (unreleased) zones so drifting empty rooms do not bias late-afternoon thermal occupancy
     innovations (+0.38% on fairbanks_8, zero comfort loss).
  3. Asymmetric Cooling-Only Expected-Quadratic Bayesian Setback + KKT Dispatch (`bayes_cool_only=True`):
     keeps heating strict (`p_empty >= 0.9957`, zero Arctic comfort risk) while applying continuous
     area-weighted expected-quadratic setback + expected-occupancy `_dispatch` weighting (`rho=1.5`,
     `soft_p_min=0.92`, `soft_alpha_cool=0.016`, `tier2_p_cool=0.985`) on cooling/warm bounds.
"""
from __future__ import annotations

try:
    from hbd_super_v5 import HBDSuperV5
except ImportError:
    from .hbd_super_v5 import HBDSuperV5


class HBDSuperV5Final(HBDSuperV5):
    name = "hbd_super_v5_final"

    V5_FLAGS = {
        **HBDSuperV5.V5_FLAGS,
        "no_down_guard": True,
        "active_median": True,
        "bayes_expected_cost": True,
        "bayes_cool_only": True,
        "soft_p_min": 0.92,
        "soft_alpha_cool": 0.016,
        "soft_cap_cool_k": 4.0,
        "dispatch_occ_rho": 1.5,
        "tier2_p_cool_override": 0.985,
    }
