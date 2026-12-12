"""CtrlY -- CtrlX with a per-AHU-group thermal model identified online for the morning start.

Original step on top of CtrlX (MorS1337, Apache-2.0), the "charge scheduling with the
identified model" direction left open in docs/ctrlx_experiments.md.

Model (per AHU group g, area-weighted group mean air temperature Tg, group outside air To):

* Free-float cooling, fitted only on clean excitation: steps on which every zone of the
  group received (almost) no heat or cooling from the plant for two consecutive steps,
  outside comfort/pre-comfort hours, building empty.  RLS on

      dTg = c_g - k_g * (Tg - To) / 20          (K per 5-min step)

  This is open-loop data (plant off), so it avoids the closed-loop bias of CtrlW2's fit.
* Recovery rate, fitted on demand-saturated steps: the group's mean requested lower bound
  was at least `y_sat_K` above its temperature on this and the previous step (the plant
  was asked for more than one step's worth), and heat was delivered.  RLS on

      dTg = h0_g - h1_g * (Tg - To) / 20

  i.e. the achieved rise falls as the losses to outside grow.

Uses (each falls back to plain CtrlX until the group has `y_min_cool` / `y_min_heat`
samples):

1. Morning start (replaces CtrlX mechanism 9's fixed 6 K gap gate and CtrlW2's ramps):
   - mode "gate": a group late-starts (CtrlX's standby + Wu's last-hour ramp) when its
     predicted recovery lead from the temperature it will have at the late call is
     within `y_gate_hours`; otherwise it keeps the CtrlW/CtrlW2 ramps.
   - mode "start": optimum start.  Each step in the window the group's lead to
     comfort-low is predicted by integrating the recovery model from the current
     temperature (and the cooling model for the time until the call); the group is
     called (full comfort-low target with Wu's recovery clamp, latched) when the
     remaining time falls to `y_safety * lead + y_slack_hours`.  CtrlW2's ramps are not
     used for model-ready groups.  Wu's own last-hour ramp is kept (`y_keep_wu_ramp`).
2. Night lift sized by the cooling model (`y_lift_model`): in the 4 h lift window, zones
   at the floor are lifted by the free-float drop the model predicts until the call
   (clipped to [y_lift_min, y_lift_max]) instead of CtrlX's 1 K / 2 K rule.

Nothing here reads a building or weather identifier, the occupancy seed or the future.
"""

from __future__ import annotations

import numpy as np

try:  # packaged notebook
    from ctrl_x import CtrlX
except ImportError:
    from .ctrl_x import CtrlX

SPH = 12.0  # steps per hour


class CtrlY(CtrlX):
    name = "ctrl_y"

    PARAMS = {
        **CtrlX.PARAMS,
        "y_mode": "start",          # "start" | "gate" | "off"
        "y_lift_model": False,
        "y_forget": 0.995,
        "y_min_cool": 36,
        "y_min_heat": 12,
        "y_sat_K": 0.5,
        "y_free_kW": 0.3,
        "y_safety": 1.0,
        "y_slack_hours": 0.25,
        "y_window_hours": 4.0,
        "y_max_lead_hours": 3.0,
        "y_gate_hours": 1.0,
        "y_keep_wu_ramp": True,
        "y_target_margin_K": 0.0,
        "y_lift_min": 0.0,
        "y_lift_max": 3.0,
        "y_lift_gain": 1.0,
        "y_post": "full",           # after the call: "full" comfort-low or a linear "ramp" to it
        "y_w2_fallback": True,
        # PNNL Smart Building Start (Bengea, Katipamula et al., Energy & Buildings 2023) variant
        "sbs_tol_K": 0.3,
        "sbs_min_days": 2,
        "sbs_memory_days": 3,
        "sbs_slack_hours": 0.0,
        "sbs_max_hours": 3.0,
        "sbs_lift": False,
        "sbs_post": "full",   # "full": setpoint step at the call (SBS); "ramp": linear air trajectory to it
        "sbs_safety": 1.0,
        "y_debug": False,
    }

    def __init__(self, building_meta_data, action_spec=None):
        p = dict(self.PARAMS)
        self.y_mode = str(p["y_mode"])
        self.y_lift_model = bool(p["y_lift_model"])
        self.y_forget = float(np.clip(p["y_forget"], 0.9, 1.0))
        self.y_min_cool = int(p["y_min_cool"])
        self.y_min_heat = int(p["y_min_heat"])
        self.y_sat_K = float(p["y_sat_K"])
        self.y_free_kW = float(p["y_free_kW"])
        self.y_safety = float(p["y_safety"])
        self.y_slack_hours = float(p["y_slack_hours"])
        self.y_window_hours = float(p["y_window_hours"])
        self.y_max_lead_hours = float(p["y_max_lead_hours"])
        self.y_gate_hours = float(p["y_gate_hours"])
        self.y_keep_wu_ramp = bool(p["y_keep_wu_ramp"])
        self.y_target_margin_K = float(p["y_target_margin_K"])
        self.y_lift_min = float(p["y_lift_min"])
        self.y_lift_max = float(p["y_lift_max"])
        self.y_lift_gain = float(p["y_lift_gain"])
        self.y_debug = bool(p["y_debug"])
        self.y_post = str(p["y_post"])
        self.y_w2_fallback = bool(p["y_w2_fallback"])
        self.sbs_tol_K = float(p["sbs_tol_K"])
        self.sbs_min_days = int(p["sbs_min_days"])
        self.sbs_memory_days = int(p["sbs_memory_days"])
        self.sbs_slack_hours = float(p["sbs_slack_hours"])
        self.sbs_max_hours = float(p["sbs_max_hours"])
        self.sbs_lift = bool(p["sbs_lift"])
        self.sbs_post = str(p["sbs_post"])
        self.sbs_safety = float(p["sbs_safety"])
        super().__init__(building_meta_data, action_spec)

    # ------------------------------------------------------------------ state
    def reset(self):
        super().reset()
        G = len(self.groups)
        self._gw = []
        for group in self.groups:
            a = np.asarray(self.zone_area, dtype=float)[group] if group.size else np.ones(0)
            self._gw.append(a / max(a.sum(), 1e-9))
        # cooling: [c, k] ; heating: [h0, h1]
        self._cool_w = np.tile(np.array([0.0, 0.1]), (G, 1))
        self._cool_P = np.tile(np.diag([0.25, 1.0]), (G, 1, 1))
        self._heat_w = np.tile(np.array([0.5, 0.0]), (G, 1))
        self._heat_P = np.tile(np.diag([1.0, 1.0]), (G, 1, 1))
        self._n_cool = np.zeros(G, dtype=int)
        self._n_heat = np.zeros(G, dtype=int)
        self._free_prev = np.zeros(G, dtype=bool)
        self._sat_prev = np.zeros(G, dtype=bool)
        self._lows = []
        self._y_started = None
        self._y_gate = None
        self.y_log = []
        n = self.n_zones
        self._sbs_day = [np.zeros(n), np.zeros(n), np.zeros(n)]      # sum xy, sum xx, count (warm-up, today)
        self._sbs_hist = []                                           # past days: (xy, xx, count)
        self._sbs_alpha = np.full(n, np.nan)
        self._sbs_days = np.zeros(n, dtype=int)
        self._sbs_night = [np.zeros(n), np.zeros(n), np.zeros(n)]
        self._sbs_nhist = []
        self._sbs_beta = np.full(n, np.nan)
        self._sbs_window_prev = False
        self._sbs_free_prev = np.zeros(n, dtype=bool)
        self._sbs_called = None
        self._sbs_was_window = False

    def _gmean(self, values, i):
        group = self.groups[i]
        return float(np.dot(self._gw[i], values[group])) if group.size else 0.0

    @staticmethod
    def _rls(w, P, x, y, lam):
        Px = P @ x
        denom = lam + float(x @ Px)
        k = Px / max(denom, 1e-12)
        w = w + k * (y - float(x @ w))
        P = (P - np.outer(k, Px)) / lam
        P = 0.5 * (P + P.T)
        return w, np.clip(P, -1e3, 1e3)

    # -------------------------------------------------------- identification
    def _learn(self, observed):
        if self.y_mode == "sbs":
            self._sbs_learn(observed)
        delay = int(self.parameters["observation_delay"])
        if (self.y_mode not in ("off", "sbs") or self.y_lift_model) and self.previous_observed is not None \
                and len(self.history) > delay and len(self._lows) > delay:
            applied = list(self.history)[-(delay + 1)]
            asked = self._lows[-(delay + 1)]
            old = self.previous_observed
            x = (np.asarray(applied["conductance"]) * (np.asarray(applied["supply"]) - old)
                 + np.asarray(applied["reheat"])) / 1000.0
            out = np.asarray(applied["outside"], dtype=float)
            mode = bool(applied["mode"])
            for i, group in enumerate(self.groups):
                if not group.size:
                    continue
                tg0 = self._gmean(old, i)
                tg1 = self._gmean(observed, i)
                to = float(np.mean(out[group]))
                y = float(np.clip(tg1 - tg0, -5.0, 5.0))
                u = np.array([1.0, (tg0 - to) / 20.0])
                free = (not mode) and bool(np.all(np.abs(x[group]) < self.y_free_kW)) and asked is not None \
                    and not asked[1]
                if free and self._free_prev[i]:
                    w, P = self._rls(self._cool_w[i], self._cool_P[i], np.array([1.0, -u[1]]), y, self.y_forget)
                    self._cool_w[i], self._cool_P[i] = w, P
                    self._n_cool[i] += 1
                self._free_prev[i] = free
                sat = asked is not None and (self._gmean(asked[0], i) - tg0) >= self.y_sat_K \
                    and float(np.mean(x[group])) > 0.5
                if sat and self._sat_prev[i]:
                    w, P = self._rls(self._heat_w[i], self._heat_P[i], np.array([1.0, -u[1]]), y, self.y_forget)
                    self._heat_w[i], self._heat_P[i] = w, P
                    self._n_heat[i] += 1
                self._sat_prev[i] = sat
        super()._learn(observed)

    # ------------------------------------------------------------ prediction
    def _cool_rate(self, i, tg, to):
        c, k = self._cool_w[i]
        k = max(k, 0.0)
        return float(np.clip(c - k * (tg - to) / 20.0, -1.0, 0.2))

    def _heat_rate(self, i, tg, to):
        h0, h1 = self._heat_w[i]
        return float(np.clip(h0 - max(h1, 0.0) * (tg - to) / 20.0, 0.02, 3.0))

    def _ready(self, i):
        return self._n_heat[i] >= self.y_min_heat

    def _lead_steps(self, i, tg, to, target, cap):
        t, n = tg, 0
        while t < target and n < cap:
            t += self._heat_rate(i, t, to)
            n += 1
        return n if t >= target else cap

    def _group_outside(self, obs):
        if not self.outside_obs:
            return np.full(len(self.groups), 280.0)
        out_ahu = np.array([self._temperature(obs, j, "outside_air_temperature_sensor", 290.0)
                            for j in self.outside_obs])
        out = out_ahu[self.zone_ahu]
        return np.array([float(np.mean(out[g])) if g.size else 280.0 for g in self.groups])

    # ------------------------------------------------------------------ band
    def _band(self, obs, temperature):
        low, high, now = super()._band(obs, temperature)
        self._lows.append((low.copy(), bool(now) or self._soon(obs)))
        if len(self._lows) > 4:
            self._lows.pop(0)
        if self.y_debug and self.step_count % 288 == 287:
            self._dump()
        return low, high, now

    def _soon(self, obs):
        return bool(obs[self.comfort_soon_index] > 0.5) if self.comfort_soon_index is not None else False

    def _night_lift(self, obs, low, temperature):
        if not self.y_lift_model:
            return super()._night_lift(obs, low, temperature)
        remaining = (self.start_hour - self._hour(obs)) % 24.0
        if remaining > self.night_lift_lead_hours or remaining <= 0.0 or not self._comfort_day(obs, False):
            return super()._night_lift(obs, low, temperature)
        out = self._group_outside(obs)
        saved = self.night_lift_K
        lifted = low.copy()
        for i, group in enumerate(self.groups):
            if not group.size:
                continue
            if self._n_cool[i] < self.y_min_cool:
                continue
            tg = self._gmean(temperature, i)
            # free-float drop the model predicts from now until the call
            t = tg
            for _ in range(int(remaining * SPH)):
                t += self._cool_rate(i, t, out[i])
            drop = max(tg - t, 0.0)
            self.night_lift_K = float(np.clip(self.y_lift_gain * drop, self.y_lift_min, self.y_lift_max))
            lifted[group] = super()._night_lift(obs, low, temperature)[group]
        self.night_lift_K = saved
        ready = np.zeros(self.n_zones, dtype=bool)
        for i, group in enumerate(self.groups):
            if group.size and self._n_cool[i] >= self.y_min_cool:
                ready[group] = True
        return np.where(ready, lifted, super()._night_lift(obs, low, temperature))

    def _lead_band(self, obs, low, temperature):
        if self.y_mode == "off":
            return super()._lead_band(obs, low, temperature)
        if self.y_mode == "sbs":
            return self._sbs_band(obs, low, temperature)
        remaining = (self.start_hour - self._hour(obs)) % 24.0
        out = self._group_outside(obs)
        margin = float(self.parameters["comfort_margin"])
        target = self.comfort_band[0] + margin + self.y_target_margin_K
        cap = int(self.y_max_lead_hours * SPH) + 1
        if self.y_mode == "gate":
            # model-based replacement of CtrlX's 6 K mean-gap latch
            if (remaining <= self.late_start_window_hours and self._comfort_day(obs, False)
                    and self._late_start is None):
                gap = self.comfort_band[0] - temperature
                latch = np.zeros(self.n_zones, dtype=bool)
                for i, group in enumerate(self.groups):
                    if not group.size:
                        continue
                    tg = self._gmean(temperature, i)
                    t = tg
                    if self._n_cool[i] >= self.y_min_cool:
                        for _ in range(max(int((remaining - 1.0) * SPH), 0)):
                            t += self._cool_rate(i, t, out[i])
                    if self._ready(i):
                        lead = self._lead_steps(i, t, out[i], target, cap) / SPH
                    else:
                        plan = self._lead_rate(temperature + (t - tg), obs) if self.y_w2_fallback else None
                        if plan is None or self._n_cool[i] < self.y_min_cool:
                            latch[group] = float(np.mean(gap[group])) <= self.late_start_gap_K
                            continue
                        lead = float(np.dot(self._gw[i], plan[0][group]))
                    latch[group] = lead <= self.y_gate_hours
                    if self.y_debug:
                        self.y_log.append((self.step_count, i, tg, out[i], t, lead, float(np.mean(gap[group]))))
                self._late_start = latch
            return super()._lead_band(obs, low, temperature)
        ctrlx = super()._lead_band(obs, low, temperature)
        window = max(self.y_window_hours, self.late_start_window_hours)
        if remaining > window or not self._comfort_day(obs, False):
            self._y_started = None
            return ctrlx
        if self._y_started is None:
            self._y_started = np.zeros(len(self.groups), dtype=bool)
            self._y_t0 = np.zeros(len(self.groups))
            self._y_h = np.zeros(len(self.groups))
        full = self.comfort_band[0] + margin * self._size_w_margin
        recovery = max(1.0, float(self.parameters["recovery_steps"]))
        clamp = np.minimum(full, temperature + np.maximum((full - temperature) / recovery, 0.0))
        soon = self._soon(obs)
        base = self._night_lift(obs, self._standby_band(temperature)[0], temperature)
        result = ctrlx.copy()
        for i, group in enumerate(self.groups):
            if not group.size or not self._ready(i):
                continue
            tg = self._gmean(temperature, i)
            if not self._y_started[i]:
                lead = self._lead_steps(i, tg, out[i], target, cap) / SPH
                if remaining <= self.y_safety * lead + self.y_slack_hours:
                    self._y_started[i] = True
                    self._y_t0[i] = tg
                    self._y_h[i] = max(remaining - self.arrival_lead_hours, 1.0 / SPH)
                if self.y_debug:
                    self.y_log.append((self.step_count, i, tg, out[i], lead, int(self._y_started[i])))
            r = base[group]
            if self._y_started[i]:
                if self.y_post == "ramp":
                    prog = float(np.clip(1.0 - (remaining - self.arrival_lead_hours) / self._y_h[i], 0.0, 1.0))
                    want = self._y_t0[i] + prog * (full[group] - self._y_t0[i])
                    want = np.minimum(want, temperature[group] + np.maximum((want - temperature[group]) / recovery, 0.0))
                    r = np.maximum(r, want)
                else:
                    r = np.maximum(r, clamp[group])
            if soon and self.y_keep_wu_ramp:
                r = np.maximum(r, ctrlx[group])
            lead_zone = remaining <= self.arrival_lead_hours * self._size_w_lead[group]
            result[group] = np.where(lead_zone, np.maximum(r, clamp[group]), r)
        return result

    def _dump(self):
        import json
        import os
        path = os.environ.get("Y_DEBUG_FILE")
        if not path:
            return
        with open(path, "w") as f:
            json.dump(dict(step=int(self.step_count), cool=self._cool_w.tolist(), heat=self._heat_w.tolist(),
                           n_cool=self._n_cool.tolist(), n_heat=self._n_heat.tolist(),
                           log=[[float(v) for v in r] for r in self.y_log]), f)

    # ----------------------------------------------- PNNL Smart Building Start
    def _sbs_target(self):
        return self.comfort_band[0] + float(self.parameters["comfort_margin"]) * self._size_w_margin

    def _sbs_learn(self, observed):
        """Batch least squares of the one-parameter first-order models, refit once per day.

        Warm-up: e_i = alpha * (e_{i-1} + r_i - r_{i-1}), e = r - T, r = comfort-low (constant
        during warm-up, so x_i = e_{i-1}); samples while the zone has been called and is still
        short (e_{i-1} > tol), from the call until one hour after comfort start.
        Night: (T - To)_i = beta * (T - To)_{i-1} on empty, plant-off steps.
        """
        old = self.previous_observed
        delay = int(self.parameters["observation_delay"])
        if old is None or len(self.history) <= delay:
            return
        applied = list(self.history)[-(delay + 1)]
        hour_now = self._hour(self._r2_obs) if getattr(self, "_r2_obs", None) is not None else 0.0
        since = (hour_now - self.start_hour) % 24.0
        in_window = since >= 24.0 - self.sbs_max_hours or since <= 1.0
        if in_window:
            r = self._sbs_target()
            e0, e1 = r - old, r - observed
            # zones under warm-up: called by SBS, or asked by the fallback (CtrlX) band to heat
            called = self._sbs_called if self._sbs_called is not None else np.zeros(self.n_zones, dtype=bool)
            if len(self._lows) > delay:
                called = called | (self._lows[-(delay + 1)][0] > old + 0.1)
            use = called & (e0 > self.sbs_tol_K)
            d = self._sbs_day
            d[0] += np.where(use, e0 * e1, 0.0)
            d[1] += np.where(use, e0 * e0, 0.0)
            d[2] += use
        # end of the warm-up window: close the day, refit
        if self._sbs_was_window and not in_window:
            self._sbs_hist.append(tuple(v.copy() for v in self._sbs_day))
            self._sbs_hist = self._sbs_hist[-self.sbs_memory_days:]
            self._sbs_day = [np.zeros(self.n_zones) for _ in range(3)]
            xy = sum(h[0] for h in self._sbs_hist)
            xx = sum(h[1] for h in self._sbs_hist)
            days = sum((h[2] >= 3).astype(int) for h in self._sbs_hist)
            with np.errstate(divide="ignore", invalid="ignore"):
                alpha = np.where(xx > 1e-9, xy / xx, np.nan)
            self._sbs_alpha = np.where(np.isfinite(alpha), np.clip(alpha, 0.05, 0.995), np.nan)
            self._sbs_days = days
            # night fit
            self._sbs_nhist.append(tuple(v.copy() for v in self._sbs_night))
            self._sbs_nhist = self._sbs_nhist[-self.sbs_memory_days:]
            self._sbs_night = [np.zeros(self.n_zones) for _ in range(3)]
            nxy = sum(h[0] for h in self._sbs_nhist)
            nxx = sum(h[1] for h in self._sbs_nhist)
            with np.errstate(divide="ignore", invalid="ignore"):
                beta = np.where(nxx > 1e-9, nxy / nxx, np.nan)
            self._sbs_beta = np.where(np.isfinite(beta), np.clip(beta, 0.9, 1.0), np.nan)
        self._sbs_was_window = in_window
        # night free-float samples
        x = (np.asarray(applied["conductance"]) * (np.asarray(applied["supply"]) - old)
             + np.asarray(applied["reheat"])) / 1000.0
        out = np.asarray(applied["outside"], dtype=float)
        free = (not bool(applied["mode"])) and not in_window
        free_z = free & (np.abs(x) < self.y_free_kW)
        use = free_z & self._sbs_free_prev & (np.abs(old - out) > 2.0)
        n = self._sbs_night
        n[0] += np.where(use, (old - out) * (observed - out), 0.0)
        n[1] += np.where(use, (old - out) ** 2, 0.0)
        n[2] += use
        self._sbs_free_prev = free_z

    def _sbs_lead_steps(self, temperature):
        e0 = self._sbs_target() - temperature
        a = np.where(np.isfinite(self._sbs_alpha), self._sbs_alpha, 0.5)
        with np.errstate(divide="ignore", invalid="ignore"):
            n = np.log(self.sbs_tol_K / np.maximum(e0, 1e-6)) / np.log(a)
        return np.where(e0 > self.sbs_tol_K, np.ceil(np.maximum(n, 0.0)), 0.0)

    def _sbs_band(self, obs, low, temperature):
        ctrlx = super()._lead_band(obs, low, temperature)
        remaining = (self.start_hour - self._hour(obs)) % 24.0
        if remaining > self.sbs_max_hours or not self._comfort_day(obs, False):
            self._sbs_called = None
            return ctrlx
        if self._sbs_called is None:
            self._sbs_called = np.zeros(self.n_zones, dtype=bool)
        ready = (self._sbs_days >= self.sbs_min_days) & np.isfinite(self._sbs_alpha)
        lead = self._sbs_lead_steps(temperature) / SPH
        # SBS: each zone is called at the latest time that still gets it to the setpoint at occupancy;
        # the AHU group (central plant) runs from the first call of its slowest zone.
        due = remaining <= np.minimum(self.sbs_safety * lead + self.sbs_slack_hours, self.sbs_max_hours)
        new = ready & due & ~self._sbs_called
        if new.any():
            self._sbs_t0 = np.where(new, temperature, getattr(self, "_sbs_t0", temperature))
            self._sbs_h = np.where(new, max(remaining - self.arrival_lead_hours, 1.0 / SPH),
                                   getattr(self, "_sbs_h", np.ones(self.n_zones)))
        self._sbs_called |= ready & due
        target = self._sbs_target()
        recovery = max(1.0, float(self.parameters["recovery_steps"]))
        clamp = np.minimum(target, temperature + np.maximum((target - temperature) / recovery, 0.0))
        base = self._night_lift(obs, self._standby_band(temperature)[0], temperature)
        if self.sbs_post == "ramp" and np.any(self._sbs_called):
            prog = np.clip(1.0 - (remaining - self.arrival_lead_hours) / self._sbs_h, 0.0, 1.0)
            want = self._sbs_t0 + prog * (target - self._sbs_t0)
            want = np.minimum(want, temperature + np.maximum((want - temperature) / recovery, 0.0))
            mine = np.where(self._sbs_called, np.maximum(base, want), base)
        else:
            mine = np.where(self._sbs_called, np.maximum(base, clamp), base)
        if self._soon(obs) and self.y_keep_wu_ramp:
            mine = np.maximum(mine, ctrlx)
        lead_zone = remaining <= self.arrival_lead_hours * self._size_w_lead
        mine = np.where(lead_zone, np.maximum(mine, clamp), mine)
        if self.y_debug and self.step_count % 6 == 0:
            self.y_log.append((self.step_count, remaining, float(np.nanmean(self._sbs_alpha)) if np.any(ready) else -1,
                               float(np.nanmean(self._sbs_beta)) if np.any(np.isfinite(self._sbs_beta)) else -1,
                               float(lead.max()), float(self._sbs_called.mean()), float(ready.mean())))
        return np.where(ready, mine, ctrlx)
