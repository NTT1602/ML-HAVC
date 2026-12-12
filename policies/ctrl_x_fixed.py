"""CtrlXFixed -- CtrlX plus ONE fixed residual, chosen from the small experiments in rl/xp.py.

Base controller: CtrlX (Semyon Morev, sb26-stop-heating, Apache-2.0) through CtrlXResidual
(policies/ctrl_x_rppo.py), which shifts the comfort band CtrlX plans against and its hot-water
setpoint, and lets CtrlX compute every actuator command itself.

Why a fixed residual instead of the PPO one (figures in runs/xp/figs):
  * while the building is occupied CtrlX sits on a kink of the reward: moving either edge of its
    band by 0.05 K already loses (X1, X7), and PPO's exploration noise turned that into a learned
    "narrow the band" policy that loses 3-6 % (X2, X4);
  * the residuals that did not lose on the training chunks were re-run on held-out chunks (X6):
    lowering the hot-water setpoint while CtrlX runs the plant held up there; the night setback
    on the lower comfort bound did not.

PARAMS (each submitted version changes exactly one of them; all 0 = CtrlX step for step):
  fixed_low_K    shift of the lower comfort bound, K
  fixed_high_K   shift of the upper comfort bound, K
  fixed_water_K  shift of CtrlX's hot-water setpoint while the plant is active, K (clipped 310-350 K)
  fixed_window   'all' (every hour), 'unocc' (comfort_now off), 'night' (comfort_now and comfort_soon off)
`sbx.evalrun --params` and `kaggle/build_notebook.py --param` set them.
"""
from __future__ import annotations

import numpy as np

try:  # packaged notebook: the embedded modules are top-level names
    from ctrl_x_rppo import N_ACTIONS, CtrlXResidual
except ImportError:  # workspace: policies/ is a package
    from .ctrl_x_rppo import N_ACTIONS, CtrlXResidual

COMFORT_NOW, COMFORT_SOON = 3, 4  # indices in CtrlXResidual.features()


class CtrlXFixed(CtrlXResidual):
    """CtrlX + a fixed offset on its band and / or hot-water setpoint, optionally in a time window."""

    name = "ctrl_x_fixed"
    PARAMS = {**CtrlXResidual.PARAMS, "fixed_low_K": 0.0, "fixed_high_K": 0.0, "fixed_water_K": 0.0,
              "fixed_window": "all"}

    def __init__(self, building_meta_data, action_spec=None):
        super().__init__(building_meta_data, action_spec)
        params = dict(self.PARAMS)
        shift = np.array([params["fixed_low_K"], params["fixed_high_K"], params["fixed_water_K"]], dtype=float)
        u = np.clip(shift / self.ACTION_SCALE, -1.0, 1.0)
        window = str(params["fixed_window"])
        if window not in ("all", "unocc", "night"):
            raise ValueError(f"fixed_window must be all, unocc or night, not {window!r}")
        zero = np.zeros(N_ACTIONS)

        def rule(features):
            now, soon = features[COMFORT_NOW] > 0.5, features[COMFORT_SOON] > 0.5
            if window == "all" or (window == "unocc" and not now) or (window == "night" and not now and not soon):
                return u
            return zero

        self.controller = rule if np.any(u != 0.0) else None  # all zero: plain CtrlX, no residual bookkeeping
