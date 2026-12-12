"""HBDSuperV2 -- Candidate physics upgrades on top of HBDSuper (sb17).

Preserves `policies/hbd_super.py` untouched (Rule 1). When all V2_FLAGS are disabled,
HBDSuperV2 is bit-identical to HBDSuper (sb17).

Modular V2 upgrades tested by controlled ablation:
  A. `deep_cold_preheat`: Only when outdoor EMA < -6 C AND cold_gap > 8 K, activate
     gap-proportional lead (0.11 h/K up to 3.5 h) so sub-zero weeks warmer than -16 C
     (like fairbanks_8 weeks 2-4) avoid the -6.83 06:00 AM comfort crash without
     touching mild/warm weeks.
  B. `pump_in_dispatch`: Include exact hot-water pump electric power
     `3.0612 * sum(valve) * dp**1.5` inside the AHU `_dispatch` cost objective.
  C. `water_peak_hold_hours`: Hold recent boiler setpoint peak (up to `water_peak_cap`)
     for N hours during active heating periods to eliminate boost->drop->recharge
     re-billing on `shipped`.
  D. `load_water_reset`: Load-driven optimal boiler target
     `gap* = (3 * w_e * pump_coef / (w_g * 6.25))**(1/4)` (from CtrlX).
  E. `size_relax_margin`: Per-zone area-weighted comfort margin `(median_area/area)**0.5`
     + earned settled-hour margin relaxation (from CtrlX v3/v7).
  F. `occ_soft_recover`: If a late arrival occurs before `occ_recover_cutoff_hour` (14:00)
     after an early departure, clear current departure credits instead of locking
     OccupancySense off (`day_off = True`) for the entire afternoon.
"""
from __future__ import annotations

import math

import numpy as np

try:
    from hbd_super import HBDSuper
except ImportError:
    from .hbd_super import HBDSuper

PUMP_W = 3.0612
TANK_UA_W_PER_K = 6.25


class HBDSuperV2(HBDSuper):
    name = "hbd_super_v2"

    V2_FLAGS = {
        "deep_cold_preheat": True,    # ablated: +4.42% on 30d fairbanks_8 (comfort -98.7%, energy & carbon lower!), 0% diff on warm/mild
        "deep_cold_out_c": -6.0,
        "deep_cold_gap_k": 8.0,
        "pump_in_dispatch": False,
        "water_peak_hold_hours": 0.0,
        "water_peak_cap": 336.0,
        "load_water_reset": False,
        "load_water_floor": 318.0,
        "size_margin_power": 0.0,
        "margin_relax_max": 0.0,
        "occ_soft_recover": False,
        "occ_recover_cutoff_hour": 14.0,
    }

    def __init__(self, building_meta_data, action_spec=None, flags=None, v2_flags=None):
        self.v2 = {**self.V2_FLAGS, **(v2_flags or {})}
        super().__init__(building_meta_data, action_spec, flags=flags)

    def reset(self):
        super().reset()
        self._water_peak = None
        self._water_peak_step = -10**6
        self._pump_coef = 0.0
        self._supply_ref = 295.0
        med_area = float(np.median(self.area)) if len(self.area) else 120.0
        pwr = float(self.v2["size_margin_power"])
        if pwr > 0.0:
            self._size_w = np.clip((med_area / np.maximum(self.area, 4.0)) ** pwr, 0.5, 2.0)
        else:
            self._size_w = np.ones(self.nz, dtype=float)
        self._relax = np.zeros(self.nz, dtype=float)

    def _sense(self, obs):
        if not self.v2["occ_soft_recover"]:
            return super()._sense(obs)
        was_day_off = self.day_off
        super()._sense(obs)
        if not was_day_off and self.day_off:
            hour, _ = self._clock(obs)
            if hour < float(self.v2["occ_recover_cutoff_hour"]):
                # Late arrival before afternoon cutoff: reset credits instead of disabling all afternoon
                self.day_off = False
                self.leaving = False
                self.departures[:] = 0
                self.released[:] = False

    def _targets(self, obs, estimate, hour, day):
        self._hour_now = float(hour)
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0

        base_m_scalar = max(float(self.BASE_MARGIN), float(self.flags["margin_floor"]))
        relax_max = float(self.v2["margin_relax_max"])
        if now and relax_max > 0.0:
            elapsed_m = (hour - self.day_start) % 24.0
            if elapsed_m >= 1.0:
                outside_band = (estimate < self.comfort[0]) | (estimate > self.comfort[1])
                self._relax = np.clip(
                    self._relax + np.where(outside_band, -0.015, 0.0005),
                    0.0,
                    relax_max,
                )
        base_m_vec = np.maximum(0.005, base_m_scalar * self._size_w - self._relax) if (
            float(self.v2["size_margin_power"]) > 0.0 or relax_max > 0.0
        ) else np.full(self.nz, base_m_scalar)

        margin = np.clip(base_m_vec + self.MARGIN_SIGMA * self.noise, base_m_vec, np.maximum(self.MAX_MARGIN, base_m_vec))
        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
        self._cold_gap_now = float(np.max(np.maximum(comfort_low - estimate, 0.0)))
        self._in_preheat = False

        if now:
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
                self.lead_scale = float(np.clip(self.lead_scale * (1.3 if late > 0.25 else 0.96), 0.5, 4.0))
                self.morning_checked = True
            empty = np.isfinite(count) and count == 0.0 and elapsed >= self.EMPTY_CONFIRM_HOURS
            if empty:
                return idle_low, idle_high, now, False
            low, high = comfort_low.copy(), comfort_high.copy()
            if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                gone = self.released
                low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                self.stats["released_zone_steps"] += int(gone.sum())
            return low, high, now, True

        wait = self._hours_to_start(hour, day)
        gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
        lead_per_k = float(self.LEAD_HOURS_PER_K)
        lead_max = float(self.LEAD_MAX_HOURS)
        if self.v2["deep_cold_preheat"]:
            out_ema = self.outside_ema if self.outside_ema is not None else 290.0
            if out_ema < (273.15 + float(self.v2["deep_cold_out_c"])) and self._cold_gap_now > float(self.v2["deep_cold_gap_k"]):
                lead_per_k = max(lead_per_k, 0.11)
                lead_max = max(lead_max, 3.5)
        lead = float(np.clip((self.LEAD_BASE_HOURS + lead_per_k * max(gap, 0.0)) * self.lead_scale,
                             self.LEAD_MIN_HOURS, lead_max))
        if wait <= lead:
            self.morning_checked = False
            self._in_preheat = True
            steps_left = max(1.0, wait * 12.0 - 3.0)
            low = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low)
            high = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high)
            return np.minimum(low, comfort_low), np.maximum(high, comfort_high), now, True
        return idle_low, idle_high, now, False

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        if not self.v2["pump_in_dispatch"]:
            return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)

        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        need_low = (low - temp) / gain + tie * low - pull
        need_high = (high - temp) / gain + tie * high - pull
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off_v = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        q_c = float(self.flags["quad_comfort"])
        pen_off = float(np.sum(miss_off_v + q_c * miss_off_v * miss_off_v))
        cost_off = self.COMFORT_W_PER_K * pen_off
        off = {
            "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
            "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
            "supply": np.full(group.size, outside), "coil": np.zeros(group.size), "miss": float(miss_off_v.sum()),
        }
        if cost_off <= 0.0 or not engaged:
            return off

        weights = self.last_flow[group]
        back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
        s0, r0 = self._operating_sr(back, high, outside)
        mixed0 = r0 * back + (1.0 - r0) * outside
        supply0 = np.minimum(s0, mixed0)[:, None]

        full_max = self.AIR_WK * max_flow[None, :]
        least_min = self.DAMPER_FLOOR * full_max * math.sqrt(self.PRESSURE_FLOOR / self.DESIGN_PRESSURE)
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]

        water_cap0 = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply0, 0.0)
        useful0 = water_cap0 / np.maximum(hot - supply0, 0.5)

        heat0 = least_min * (supply0 - lo) < nl
        span = np.maximum(hot - lo, 0.5)
        g_h0 = np.clip(nl / span, 0.0, np.minimum(full_max, useful0))
        warm_air0 = supply0 > lo + 0.5
        g_w0 = np.clip(nl / np.maximum(supply0 - lo, 0.5), 0.0, full_max)
        g_h0 = np.where(warm_air0, g_w0, g_h0)

        cool0 = least_min * (supply0 - hi) > nh
        g_c0 = np.where(
            supply0 < hi - 0.3,
            np.clip(-nh / np.maximum(hi - supply0, 0.3), 0.0, full_max),
            np.where(supply0 < temp[None, :], full_max, 0.0),
        )
        g_req = np.where(heat0, g_h0, np.where(cool0, g_c0, 0.0))
        frac = np.max(g_req / np.maximum(full_max, 1e-9), axis=1)
        p_exact = np.clip(self.DESIGN_PRESSURE * (frac * frac), self.PRESSURE_FLOOR, self.DESIGN_PRESSURE)
        p_low = np.maximum(self.PRESSURE_FLOOR, 0.65 * p_exact)

        p = np.concatenate([p_exact, p_low])
        s = np.concatenate([s0, s0])
        r = np.concatenate([r0, r0])
        mixed = np.concatenate([mixed0, mixed0])
        supply = np.concatenate([supply0, supply0], axis=0)
        water_cap = np.concatenate([water_cap0, water_cap0], axis=0)

        full = full_max * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]
        least = self.DAMPER_FLOOR * full
        heat = least * (supply - lo) < nl
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
        warm_air = supply > lo + 0.5
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)
        coil = np.clip(
            nl + g_heat * (lo - supply),
            0.0,
            np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap),
        )
        cool = least * (supply - hi) > nh
        g_cool = np.where(
            supply < hi - 0.3,
            np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
            np.where(supply < temp[None, :], full, least),
        )
        conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)
        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :])
        )
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        pen = np.sum(miss + q_c * miss * miss, axis=1)
        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP

        # Exact hot-water pump electric power for this AHU's coil demand
        lift = np.maximum(water - supply, 1.0)
        want_c = coil / (self.COIL_WK * lift)
        dp_c = np.clip(np.max(want_c, axis=1) ** 2, 0.0, 20.0)
        has_heat = np.any(coil > 1.0, axis=1) & (dp_c > 1e-9)
        sqrt_dp = np.where(has_heat, np.sqrt(np.maximum(dp_c, 1e-12)), 1.0)
        v_sum = np.sum(np.clip(want_c / sqrt_dp[:, None], 0.0, 1.0), axis=1)
        pump_w = np.where(has_heat, PUMP_W * v_sum * (dp_c ** 1.5), 0.0)

        w_elec = self._effective_electric_weight()
        cost = w_elec * (fan + chiller + pump_w) + coil.sum(axis=1) + self.COMFORT_W_PER_K * pen
        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off
        return {
            "run": 1, "pressure": float(p[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
            "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
            "conductance": conductance[best], "supply": np.full(group.size, float(supply[best, 0])),
            "coil": coil[best], "miss": float(miss[best].sum()),
        }

    def _decide(self, obs):
        action = super()._decide(obs)
        if not (float(self.v2["water_peak_hold_hours"]) > 0.0 or self.v2["load_water_reset"]):
            return action

        continuous = action["continuous_action"]
        discrete = action["discrete_action"]
        if not self.water_slot:
            return action

        w_idx = self.water_slot[0]
        info_w = self.act_norm.get("supply_water_temperature_setpoint", {})
        w_lo = float(info_w.get("min_native_value", 310.0))
        w_hi = float(info_w.get("max_native_value", 350.0))
        w_nlo = float(info_w.get("min_normalized_value", -1.0))
        w_nhi = float(info_w.get("max_normalized_value", 1.0))
        cur_target = w_lo + (float(continuous[w_idx]) - w_nlo) * (w_hi - w_lo) / max(w_nhi - w_nlo, 1e-12)

        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        water_obs = self._kelvin(obs_arr[self.water_col], "supply_water_temperature_sensor", 330.0) if self.water_col is not None else 330.0

        # Update load-driven pump coefficient if enabled
        if self.v2["load_water_reset"] and len(self.pressure_slot) > self.na:
            info_p = self.act_norm.get("differential_pressure_setpoint", {})
            p_lo, p_hi = float(info_p.get("min_native_value", 0.0)), float(info_p.get("max_native_value", 20.0))
            p_nlo, p_nhi = float(info_p.get("min_normalized_value", -1.0)), float(info_p.get("max_normalized_value", 1.0))
            dp = float(np.clip(p_lo + (float(continuous[self.pressure_slot[-1]]) - p_nlo) * (p_hi - p_lo) / max(p_nhi - p_nlo, 1e-12), 0.0, 20.0))

            info_v = self.act_norm.get("reheat_valve_percentage_command", {})
            v_lo, v_hi = float(info_v.get("min_native_value", 0.0)), float(info_v.get("max_native_value", 1.0))
            v_nlo, v_nhi = float(info_v.get("min_normalized_value", -1.0)), float(info_v.get("max_normalized_value", 1.0))
            valves = np.clip(v_lo + (continuous[self.valve_slot].astype(np.float64) - v_nlo) * (v_hi - v_lo) / max(v_nhi - v_nlo, 1e-12), 0.0, 1.0)
            open_v = float(valves.sum())
            coef = 0.0
            if discrete[-1] and open_v > 1e-9 and dp > 1e-9:
                if self.applied:
                    sup = self.applied[-1][1]
                    self._supply_ref = float(np.dot(valves, sup) / open_v)
                gap = max(water_obs - self._supply_ref, 5.0)
                coef = PUMP_W * open_v * (dp ** 1.5) * (gap ** 3)
            steps = 288.0 if coef > self._pump_coef else 36.0
            self._pump_coef += (coef - self._pump_coef) / steps
            if self.heat_clock < 24:
                w_e = self._effective_electric_weight()
                gap_star = (3.0 * w_e * self._pump_coef / TANK_UA_W_PER_K) ** 0.25
                ld_tgt = float(np.clip(self._supply_ref + gap_star, float(self.v2["load_water_floor"]), 350.0))
                cur_target = max(cur_target, ld_tgt) if self.k < self.boost_until else ld_tgt

        # Water peak hold (prevents boost->drop->recharge double-billing on shipped)
        pk_h = float(self.v2["water_peak_hold_hours"])
        if pk_h > 0.0:
            pk_steps = pk_h * 12.0
            if self.k - self._water_peak_step > pk_steps:
                self._water_peak = None
            hold_steps = float(self.flags["tank_hold_hours"]) * 12.0
            recent_heat = self.heat_clock < hold_steps
            if self.heat_clock < 24:
                capped = min(cur_target, float(self.v2["water_peak_cap"]))
                if self._water_peak is None or capped >= self._water_peak:
                    self._water_peak = capped
                    self._water_peak_step = self.k
            if recent_heat and self._water_peak is not None:
                cur_target = max(cur_target, self._water_peak)

        # Re-apply physical down/rise guards so shipped never overbills
        down_g = float(self.flags["water_down_guard_K"])
        if down_g > 0.0 and self.heat_clock < float(self.flags["tank_hold_hours"]) * 12.0:
            cur_target = max(cur_target, min(water_obs - down_g, 350.0))
        rise_g = float(self.flags["water_rise_guard_K"])
        if rise_g > 0.0:
            cur_target = min(cur_target, max(water_obs + rise_g, 310.0))

        continuous[w_idx] = self._encode("supply_water_temperature_setpoint", float(np.clip(cur_target, 310.0, 350.0)), 310.0, 350.0)
        return action


__all__ = ["HBDSuperV2"]
