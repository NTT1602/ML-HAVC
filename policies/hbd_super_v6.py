"""HBDSuperV6 -- candidate for `sb22`: the sb20/sb21 HBDSuper stack on elreyleon's retuned weather-regime constants.

Preserves every earlier file untouched (`ext_hbd.py`, `ext_hbd_regime.py`, `hbd_super*.py`).

What changes vs sb21 (`hbd_super_v5_final.py`): only the two regime constant sets the HBD core starts from.
`ext_hbd_regime.REGIME_PARAMS` (alifeofavibecoder, 2026-12-07) is replaced by the `REGIME_PARAMS` published in
elreyleon's later notebook "une-vie-viber" (kaggle.com/code/elreyleon/une-vie-viber, run 2026-12-10). In that
notebook the `cold` set is unchanged and the `mild` set is re-tuned; the regime switch code is byte-identical to
`ext_hbd_regime.RegimeHBD`. That notebook also wraps the controller in `MarkerHBD`, a leaderboard probe that adds a
known fan cost on Saturday nights in large buildings; the probe is NOT copied here, only the constants.

Credits: Heat-Balance Dispatch core (nmindui), regime layer and both constant sets (elreyleon), HBDSuper upgrades
(sb17-sb21, this team), parameter values below copied verbatim from the une-vie-viber notebook.
"""
from __future__ import annotations

try:
    from ext_hbd_regime import TunedPolicy, _checked
    from hbd_super_v5 import HBDSuperV5
    from hbd_super_v5_final import HBDSuperV5Final
except ImportError:
    from .ext_hbd_regime import TunedPolicy, _checked
    from .hbd_super_v5 import HBDSuperV5
    from .hbd_super_v5_final import HBDSuperV5Final


VIBER_REGIME_PARAMS = {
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
        "ZONE_J_PER_M2K": 3892.270160151098,
    },
    "mild": {
        "BASE_MARGIN": 0.03352344075714655,
        "COMFORT_W_PER_K": 22267.832256011687,
        "DISTURBANCE_RATE": 0.9,
        "ELECTRIC_WEIGHT": 2.166454871978498,
        "EMPTY_CONFIRM_HOURS": 0.25,
        "GAIN_RATE": 0.008392531360651647,
        "GAIN_STEP_W_PER_M2": 8.315128089838183,
        "HOT_WATER_ACTIVE": 320.29590406739175,
        "HOT_WATER_BOOST": 350.0,
        "HOT_WATER_IDLE": 314.0788008954194,
        "LEAD_BASE_HOURS": 0.11728666154540417,
        "LEAD_HOURS_PER_K": 0.0,
        "LEAD_MAX_HOURS": 5.155940450426034,
        "LEAD_MIN_HOURS": 0.8295463262533156,
        "MARGIN_SIGMA": 0.0,
        "MASS_RATE": 0.023169262990708716,
        "MASS_W_PER_M2K": 11.067091598692572,
        "MAX_MARGIN": 0.491238045042086,
        "OCC_RELEASE_COLD": 6.635192342922891,
        "OCC_RELEASE_WARM": 9.460884594589265,
        "SETBACK_COLD": 15.119873286803367,
        "SETBACK_WARM": 11.084937298057588,
        "ZONE_J_PER_M2K": 3703.086442223085,
    },
}
# threshold_c (-16), tau_hours (24) and hysteresis_k (4) are the same in both notebooks.
VIBER_SETS = {k: _checked(VIBER_REGIME_PARAMS[k], k) for k in ("mild", "cold")}


class _ViberSets:
    """Mixin: whatever constant sets RegimeHBD.__init__ assigns to `self.sets`, keep the une-vie-viber ones.

    `sets` is a data descriptor, so RegimeHBD's `self.sets = {...}` goes through the setter; RegimeHBD then calls
    `self._set_constants(self.sets["mild"])` before the HBD core is built, so the core starts from these values.
    """

    @property
    def sets(self):
        return self._v6_sets

    @sets.setter
    def sets(self, value):
        self._v6_sets = {k: dict(v) for k, v in VIBER_SETS.items()}


class ViberRegime(_ViberSets, TunedPolicy):
    """Base HBD + regime with the une-vie-viber constants (no probe, no HBDSuper upgrades)."""
    name = "hbd_viber_regime"


class HBDSuperV6(_ViberSets, HBDSuperV5):
    """HBDSuperV5 on the une-vie-viber constants. `po_keys` keeps only these sb20 CMA-ES overrides (None = all)."""
    name = "hbd_super_v6"

    def __init__(self, building_meta_data, action_spec=None, v5_flags=None, po_keys=None, param_overrides=None):
        if po_keys is not None:
            self.PARAM_OVERRIDES = {k: v for k, v in HBDSuperV5.PARAM_OVERRIDES.items() if k in set(po_keys)}
        super().__init__(building_meta_data, action_spec, v5_flags=v5_flags, param_overrides=param_overrides)


class HBDSuperV6Asym(_ViberSets, HBDSuperV5Final):
    """sb21 exactly (HBDSuperV5Final flags), on the une-vie-viber constants."""
    name = "hbd_super_v6_asym"

    def __init__(self, building_meta_data, action_spec=None, po_keys=None):
        if po_keys is not None:
            self.PARAM_OVERRIDES = {k: v for k, v in HBDSuperV5.PARAM_OVERRIDES.items() if k in set(po_keys)}
        super().__init__(building_meta_data, action_spec)
