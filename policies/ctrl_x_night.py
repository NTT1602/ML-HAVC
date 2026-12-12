"""CtrlXNight -- CtrlX with a deeper night setback: the one residual rl/xp.py found that pays.

Base controller: CtrlX (Semyon Morev, sb26-stop-heating, Apache-2.0) through CtrlXResidual
(policies/ctrl_x_rppo.py), which lets a residual shift the comfort band CtrlX plans against.

Why this residual and no other (rl/xp.py, figures in runs/xp/figs):
  * while the building is occupied CtrlX sits exactly on a kink of the reward (X1, X7): moving
    either edge of its band by as little as 0.05 K loses, through comfort on one side and energy
    on the other. That is also why residual PPO lost (X2, X4);
  * while nobody is in, comfort is not scored, so there is no kink: lowering the band's lower
    bound saves heating at night in cold climates and costs a little comfort at the morning
    recovery (X3, X9). In warm climates the lower bound never binds at night and nothing changes.

The residual: lower bound += night_low_offset_K whenever comfort_now is off (and, with
night_skip_soon, comfort_soon too -- i.e. not during CtrlX's morning pre-heat). Decided hourly
like CtrlXResidual; during occupancy it is exactly 0, so the policy is CtrlX there.
Both knobs are PARAMS, so `sbx.evalrun --params` and `kaggle/build_notebook.py --param` set them.
"""
from __future__ import annotations

import numpy as np

try:  # packaged notebook: the embedded modules are top-level names
    from ctrl_x_rppo import N_ACTIONS, CtrlXResidual
except ImportError:  # workspace: policies/ is a package
    from .ctrl_x_rppo import N_ACTIONS, CtrlXResidual

COMFORT_NOW, COMFORT_SOON = 3, 4  # indices in CtrlXResidual.features()


class CtrlXNight(CtrlXResidual):
    """CtrlX + a fixed night setback on the lower comfort bound."""

    name = "ctrl_x_night"
    PARAMS = {**CtrlXResidual.PARAMS, "night_low_offset_K": -0.5, "night_skip_soon": False}

    def __init__(self, building_meta_data, action_spec=None):
        super().__init__(building_meta_data, action_spec)
        params = dict(self.PARAMS)
        u_night = np.zeros(N_ACTIONS)
        u_night[0] = float(params["night_low_offset_K"]) / float(self.ACTION_SCALE[0])
        skip_soon = bool(params["night_skip_soon"])
        zero = np.zeros(N_ACTIONS)

        def rule(features):
            if features[COMFORT_NOW] > 0.5 or (skip_soon and features[COMFORT_SOON] > 0.5):
                return zero
            return u_night

        self.controller = rule
