"""ApexCrownES -- a contextual policy on top of ApexCrown, trained by RL (evolution strategy, rl/es_apex.py).

ApexCrown (third-party, policies/ext_apex_crown.py, Rishabh Bafna, Apache-2.0) uses fixed
strategy settings for every building and climate: night/weekend standby floor 262 K, morning
start safety factor 0.75, maximum pre-heat lead 3.5 h. Here those three settings become the
output of a small policy that reads the weather the building is in:

    z         = (outside temperature, 24 h exponential mean, in deg C) / 10, clipped to [-3, 3]
    standby   = clip(262 K + 4 K * (theta0 + theta1 * z), 255 K, 290 K)
    safety    = clip(0.75 * exp(0.3 * (theta2 + theta3 * z)), 0.3, 1.5)
    lead      = clip(3.5 h + theta4, 1 h, 6 h)      (the start window moves with it)

theta (5 numbers) is learned by CMA-ES on episodic return: rl/es_apex.py runs the policy on training scenarios (dev30, gen_train; never gen_hold) and
keeps the parameter vectors whose episodes score better. theta = 0 is ApexCrown step for step,
so any difference from ApexCrown is the RL contribution.

PARAMS
  es_theta       list of 5 floats (missing entries = 0)
  es_tau_hours   time constant of the outside-temperature mean
"""
from __future__ import annotations

import numpy as np

try:  # packaged notebook
    from ext_apex_crown import ApexCrownPolicy
except ImportError:
    from .ext_apex_crown import ApexCrownPolicy

N_THETA = 5


class ApexCrownES(ApexCrownPolicy):
    name = "apex_crown_es"
    PARAMS = {**ApexCrownPolicy.PARAMS, "es_theta": [0.0] * N_THETA, "es_tau_hours": 24.0}

    def __init__(self, building_meta_data, action_spec=None):
        super().__init__(building_meta_data, action_spec)
        theta = np.zeros(N_THETA)
        given = np.asarray(self.PARAMS.get("es_theta") or [], dtype=float).reshape(-1)[:N_THETA]
        theta[:given.size] = given
        self.es_theta = theta
        self._es_alpha = 1.0 / max(1.0, float(self.PARAMS.get("es_tau_hours", 24.0)) * 12.0)
        self._es_base = dict(standby=float(self.parameters["standby_minimum"]), safety=float(self.y_safety),
                             lead=float(self.y_max_lead_hours), window=float(self.y_window_hours))
        self._es_out = None
        self.es_last = None

    def reset(self):
        parent = getattr(super(), "reset", None)
        if parent is not None:
            parent()
        self._es_out = None

    def _es_context(self, flat):
        if self.outside_obs:
            out = float(np.mean([self._temperature(flat, j, "outside_air_temperature_sensor", 290.0)
                                 for j in self.outside_obs]))
        else:
            out = 280.0
        if not np.isfinite(out):
            out = 280.0 if self._es_out is None else self._es_out
        self._es_out = out if self._es_out is None else self._es_out + self._es_alpha * (out - self._es_out)
        return float(np.clip((self._es_out - 273.15) / 10.0, -3.0, 3.0))

    def _es_apply(self, z):
        t, b = self.es_theta, self._es_base
        standby = float(np.clip(b["standby"] + 4.0 * (t[0] + t[1] * z), 255.0, 290.0))
        safety = float(np.clip(b["safety"] * np.exp(0.3 * (t[2] + t[3] * z)), 0.3, 1.5))
        lead = float(np.clip(b["lead"] + t[4], 1.0, 6.0))
        self.parameters["standby_minimum"] = standby
        self.y_safety = safety
        self.y_max_lead_hours = lead
        self.y_window_hours = b["window"] + (lead - b["lead"])
        self.es_last = (z, standby, safety, lead)

    def get_action(self, obs):
        flat = np.asarray(obs, dtype=float).reshape(-1)
        self._es_apply(self._es_context(flat))
        return super().get_action(obs)
