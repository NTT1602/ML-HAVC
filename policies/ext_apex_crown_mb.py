"""ApexCrownMB -- ApexCrown (third-party, policies/ext_apex_crown.py) with a refit dynamics model.

One change only: the residual ensemble used by the planner (Wu's round-1 members) is swapped for
members trained by rl/mbrl.py on round-2 transitions, exactly as CtrlXMB does for CtrlX.
Everything else (standby 262 K, SAT / economizer grids, CtrlY optimum start) is ApexCrown's.

PARAMS
  mb_model_dir   directory with member_0.npz, member_1.npz (relative to the repository root);
                 "" = Wu's original members, i.e. ApexCrown step for step
"""
from __future__ import annotations

try:  # packaged notebook
    from ext_apex_crown import ApexCrownPolicy
    from ctrl_x_mb import load_ensemble
except ImportError:
    from .ext_apex_crown import ApexCrownPolicy
    from .ctrl_x_mb import load_ensemble


class ApexCrownMB(ApexCrownPolicy):
    name = "ext_apex_crown_mb"
    PARAMS = {**ApexCrownPolicy.PARAMS, "mb_model_dir": ""}

    def __init__(self, building_meta_data, action_spec=None):
        model_dir = str(self.PARAMS.get("mb_model_dir") or "")
        super().__init__(building_meta_data, action_spec)
        if model_dir:
            self.ensemble = load_ensemble(model_dir)
