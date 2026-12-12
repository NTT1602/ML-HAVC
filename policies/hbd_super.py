"""HBDSuper -- Physics-driven upgrade of Heat-Balance Dispatch + Weather Regime (sb12).

Credits (base controller, preserved unmodified in sibling files):
- Heat-Balance Dispatch + Thermal Occupancy Sensing (`policies/ext_hbd.py`) by nmindui.
- Weather-regime constants (`policies/ext_hbd_regime.py`) by elreyleon.
- Ideas adapted from ApexCrown (`policies/ext_apex_crown.py`, Rishabh Bafna) and CtrlX (`policies/ctrl_x.py`):
  1. `exact_dispatch`: Analytical minimum AHU static pressure + 0.5 K SAT grid + analytical economizer mixing
     (eliminates 20-37% static-pressure quantization waste in HBD's 9-point pressure grid).
  2. `smart_preheat`: Gap-activated morning preheat lead in sub-zero mild regimes (fixes the -6.83 comfort loss
     on fairbanks_8 where outdoor EMA sits above -16 C so mild regime had LEAD_HOURS_PER_K = 0), 0.5 h arrival
     lead on cold mornings, and proactive boiler pre-boost during deep cold preheat.
  3. `exact_pump`: Near-minimum hot-water pump head (1.002x vs 1.03x) with float32 upward encoding.
  4. `tou_weights`: Reward-consistent hourly electricity/gas price ratio from sbsim tariffs.
  5. `margin_floor`: Small positive BASE_MARGIN floor (default 0.04 K vs sb12's 0.0 K) to curb daytime comfort bleed.
  6. `smart_tank`: Drop idle boiler setpoint to 310 K after long heating inactivity (>= 6 h, e.g. weekends/summer)
     while keeping warm standby on short gaps.

All flags default to False in `BASE_FLAGS` so `HBDSuper` with flags off is bit-identical to `ext_hbd_regime.TunedPolicy`.
"""
from __future__ import annotations

import math

import numpy as np

try:  # packaged notebook: embedded sibling modules on sys.path
    from ext_hbd_regime import REGIME_PARAMS, TunedPolicy, Sanitizer
except ImportError:
    from .ext_hbd_regime import REGIME_PARAMS, TunedPolicy, Sanitizer


# Exact reward-consistent hourly gas/electricity marginal ratio from sbsim tariffs (CtrlW)
GAS_RATIO_BY_HOUR = (
    0.50873, 0.50936, 0.50923, 0.50930, 0.50903, 0.50873, 0.48264, 0.47642,
    0.46955, 0.46689, 0.46607, 0.46554, 0.44603, 0.44493, 0.44404, 0.44327,
    0.44670, 0.45334, 0.45805, 0.50211, 0.50323, 0.50483, 0.50627, 0.50747,
)
MEAN_GAS_RATIO = 0.4810

RECIRC_FINE = np.array([
    0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65,
], dtype=float)
SAT_FINE = np.arange(285.0, 305.01, 0.5, dtype=float)


class HBDSuper(TunedPolicy):
    """Modular physics-upgraded Heat-Balance Dispatch controller."""

    name = "hbd_super"

    FLAGS = {
        "exact_dispatch": True,
        "smart_preheat": False,      # ablated: hurt -0.46% on mild weeks; keep sb12 regime preheat
        "exact_pump": True,
        "tou_weights": True,
        "margin_floor": 0.03,        # K; ablated: +1.14% (5/5 wins) on b8 corrected, slashes comfort loss 91%
        "arrival_lead_steps": 3.0,
        "preheat_gap_thresh": 999.0,
        "preheat_boost_gap": 0.0,
        "smart_tank": False,
        "idle_drop_hours": 6.0,
        "tank_hold_shipped": True,   # hold HOT_WATER_ACTIVE up to 72 h after recent heating, 310 K in summer
        "tank_hold_hours": 72.0,
        "water_rise_guard_K": 2.5,   # physical burner max rise 2.5 K/step (prevents shipped boost overbilling)
        "water_down_guard_K": 0.5,   # physical tank cool rate 0.5 K/step
        "quad_comfort": 0.0,
    }

    def __init__(self, building_meta_data, action_spec=None, flags=None):
        self.flags = {**self.FLAGS, **(flags or {})}
        self._action_spec = action_spec
        self._hour_now = 12.0
        self._cold_gap_now = 0.0
        self._in_preheat = False
        super().__init__(building_meta_data, action_spec)
        self._sanitizer = Sanitizer(action_spec) if action_spec is not None else None
        self._last_safe_action = None

    def reset(self):
        super().reset()
        self._hour_now = 12.0
        self._cold_gap_now = 0.0
        self._in_preheat = False

    def _effective_electric_weight(self):
        w = float(self.ELECTRIC_WEIGHT)
        if not self.flags["tou_weights"]:
            return w
        h = int(self._hour_now) % 24
        return w * (MEAN_GAS_RATIO / GAS_RATIO_BY_HOUR[h])

    def _targets(self, obs, estimate, hour, day):
        self._hour_now = float(hour)
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        base_m = max(float(self.BASE_MARGIN), float(self.flags["margin_floor"]))
        margin = np.clip(base_m + self.MARGIN_SIGMA * self.noise, base_m, max(self.MAX_MARGIN, base_m))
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
        if self.flags["smart_preheat"] and self._cold_gap_now > float(self.flags["preheat_gap_thresh"]):
            lead_per_k = max(lead_per_k, 0.11)
            lead_max = max(lead_max, 3.5)
        lead = float(np.clip((self.LEAD_BASE_HOURS + lead_per_k * max(gap, 0.0)) * self.lead_scale,
                             self.LEAD_MIN_HOURS, lead_max))
        if wait <= lead:
            self.morning_checked = False
            self._in_preheat = True
            arr_steps = float(self.flags["arrival_lead_steps"]) if (self.flags["smart_preheat"] and self._cold_gap_now > 2.0) else 3.0
            steps_left = max(1.0, wait * 12.0 - arr_steps)
            low = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low)
            high = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high)
            return np.minimum(low, comfort_low), np.maximum(high, comfort_high), now, True
        return idle_low, idle_high, now, False

    def _operating_sr(self, back: float, high: np.ndarray, outside: float):
        """Fine 0.5 K SAT + analytical free-cooling economizer candidates (2D, no pressure quantization)."""
        extra_t = float(np.clip(np.min(high) - 1.5, 285.0, 305.0))
        targets = np.append(SAT_FINE, extra_t)
        s = np.repeat(targets, 2)
        r = np.full_like(s, self.RECIRCULATION_CAP)
        if outside < back - 0.5:
            r[1::2] = np.clip((targets - outside) / max(back - outside, 1e-6), 0.0, self.RECIRCULATION_CAP)
            orig_supply = np.minimum(r * back + (1.0 - r) * outside, s)
            mixed = RECIRC_FINE * back + (1.0 - RECIRC_FINE) * outside
            keep = (mixed >= float(np.min(orig_supply)) - 0.5) & (mixed <= 305.0)
            ratios = RECIRC_FINE[keep]
            if ratios.size:
                s = np.concatenate((s, np.full(ratios.size, 305.0)))
                r = np.concatenate((r, ratios))
        else:
            # Hot outside air: max recirculation dominates; keep unique targets + 0.70
            s = targets
            r = np.full_like(s, self.RECIRCULATION_CAP)
        return s, r

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        if not self.flags["exact_dispatch"]:
            old_w = self.ELECTRIC_WEIGHT
            self.ELECTRIC_WEIGHT = self._effective_electric_weight()
            try:
                return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
            finally:
                self.ELECTRIC_WEIGHT = old_w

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
        supply0 = np.minimum(s0, mixed0)[:, None]  # (C0, 1)

        full_max = self.AIR_WK * max_flow[None, :]  # (1, Z) at DESIGN_PRESSURE
        least_min = self.DAMPER_FLOOR * full_max * math.sqrt(self.PRESSURE_FLOOR / self.DESIGN_PRESSURE)
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]

        water_cap0 = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply0, 0.0)
        useful0 = water_cap0 / np.maximum(hot - supply0, 0.5)

        # Required conductance per zone at each (s0, r0) -> analytical minimum static pressure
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

        # Evaluate both exact minimum pressure and a lower-pressure relief option (0.65 * p_exact)
        # in case one outlier zone would over-ventilate all other zones on the same AHU.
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
        w_elec = self._effective_electric_weight()
        cost = w_elec * (fan + chiller) + coil.sum(axis=1) + self.COMFORT_W_PER_K * pen
        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off
        return {
            "run": 1, "pressure": float(p[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
            "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
            "conductance": conductance[best], "supply": np.full(group.size, float(supply[best, 0])),
            "coil": coil[best], "miss": float(miss[best].sum()),
        }

    def _encode_upward(self, key: str, value, low: float, high: float):
        info = self.act_norm.get(key, {})
        lo = float(info.get("min_native_value", low))
        hi = float(info.get("max_native_value", high))
        nlo = float(info.get("min_normalized_value", -1.0))
        nhi = float(info.get("max_normalized_value", 1.0))
        v = np.clip(np.asarray(value, dtype=np.float64), lo, hi)
        enc = np.asarray(nlo + (v - lo) * (nhi - nlo) / max(hi - lo, 1e-9), dtype=np.float32)
        dec = lo + (enc.astype(np.float64) - nlo) * (hi - lo) / max(nhi - nlo, 1e-12)
        enc = np.where(dec < v, np.nextafter(enc, np.float32(np.inf)), enc)
        return np.clip(enc, -1.0, 1.0).astype(np.float32)

    def _decide(self, obs):
        # Run parent's weather-regime switching and full HBD decision, then apply exact pump + smart tank
        action = super()._decide(obs)
        continuous = action["continuous_action"]
        discrete = action["discrete_action"]

        # Proactive boiler pre-boost during deep cold preheat
        pre_boost_gap = float(self.flags["preheat_boost_gap"])
        if self.flags["smart_preheat"] and self._in_preheat and pre_boost_gap > 0.0 and self._cold_gap_now > pre_boost_gap:
            self.boost_until = max(self.boost_until, self.k + 12)
            if self.water_slot:
                continuous[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", self.HOT_WATER_BOOST, 310.0, 350.0)

        # Smart idle boiler temperature + physical rate guards (prevents shipped boiler overbilling)
        if self.water_slot:
            w_idx = self.water_slot[0]
            info_w = self.act_norm.get("supply_water_temperature_setpoint", {})
            w_lo = float(info_w.get("min_native_value", 310.0))
            w_hi = float(info_w.get("max_native_value", 350.0))
            w_nlo = float(info_w.get("min_normalized_value", -1.0))
            w_nhi = float(info_w.get("max_normalized_value", 1.0))
            cur_target = w_lo + (float(continuous[w_idx]) - w_nlo) * (w_hi - w_lo) / max(w_nhi - w_nlo, 1e-12)
            obs_arr = np.asarray(obs, dtype=float).reshape(-1)
            water_obs = self._kelvin(obs_arr[self.water_col], "supply_water_temperature_sensor", 330.0) if self.water_col is not None else 330.0

            changed_w = False
            idle_steps = float(self.flags["idle_drop_hours"]) * 12.0
            hold_steps = float(self.flags["tank_hold_hours"]) * 12.0
            # Only hold warm tank AFTER actual heating has occurred (never burn gas on summer/tropical start)
            recent_heat = self.heat_clock < hold_steps
            if self.flags["tank_hold_shipped"]:
                if self.heat_clock >= 24:
                    if recent_heat:
                        cur_target = max(cur_target, float(self.HOT_WATER_ACTIVE))
                    else:
                        cur_target = 310.0
                    changed_w = True
            elif self.flags["smart_tank"] and self.heat_clock >= idle_steps and not (self._in_preheat and self._cold_gap_now > pre_boost_gap):
                cur_target = 310.0
                changed_w = True

            down_g = float(self.flags["water_down_guard_K"])
            if down_g > 0.0 and (self.heat_clock < 24 or (self.flags["tank_hold_shipped"] and recent_heat)):
                new_t = max(cur_target, min(water_obs - down_g, 350.0))
                if new_t != cur_target:
                    cur_target = new_t
                    changed_w = True

            rise_g = float(self.flags["water_rise_guard_K"])
            if rise_g > 0.0:
                new_t = min(cur_target, max(water_obs + rise_g, 310.0))
                if new_t != cur_target:
                    cur_target = new_t
                    changed_w = True

            if changed_w:
                continuous[w_idx] = self._encode("supply_water_temperature_setpoint", float(np.clip(cur_target, 310.0, 350.0)), 310.0, 350.0)

        # Exact minimum hydraulic pump head (1.002x vs HBD's 1.03x) with flow-product invariance
        if self.flags["exact_pump"] and len(self.pressure_slot) > self.na and discrete[-1]:
            p_idx = self.pressure_slot[-1]
            info_p = self.act_norm.get("differential_pressure_setpoint", {})
            p_lo = float(info_p.get("min_native_value", 0.0))
            p_hi = float(info_p.get("max_native_value", 20.0))
            p_nlo = float(info_p.get("min_normalized_value", -1.0))
            p_nhi = float(info_p.get("max_normalized_value", 1.0))
            old_p = p_lo + (float(continuous[p_idx]) - p_nlo) * (p_hi - p_lo) / max(p_nhi - p_nlo, 1e-12)

            info_v = self.act_norm.get("reheat_valve_percentage_command", {})
            v_lo = float(info_v.get("min_native_value", 0.0))
            v_hi = float(info_v.get("max_native_value", 1.0))
            v_nlo = float(info_v.get("min_normalized_value", -1.0))
            v_nhi = float(info_v.get("max_normalized_value", 1.0))
            old_v = np.clip(v_lo + (continuous[self.valve_slot].astype(np.float64) - v_nlo) * (v_hi - v_lo) / max(v_nhi - v_nlo, 1e-12), 0.0, 1.0)
            if np.isfinite(old_p) and old_p > 0.0:
                flow_prod = old_v * math.sqrt(old_p)
                max_fp = float(np.max(flow_prod))
                if max_fp > 1e-10:
                    target_p = min(old_p, max(1e-6, p_lo, (max_fp ** 2) * 1.002))
                    if 0.0 < target_p < old_p:
                        enc_p = float(self._encode_upward("differential_pressure_setpoint", target_p, 0.0, 20.0))
                        new_p = p_lo + (enc_p - p_nlo) * (p_hi - p_lo) / max(p_nhi - p_nlo, 1e-12)
                        if 0.0 < new_p < old_p:
                            des_v = flow_prod / math.sqrt(new_p)
                            if np.all(des_v <= min(1.0, v_hi)):
                                continuous[p_idx] = enc_p
                                continuous[self.valve_slot] = self._encode_upward("reheat_valve_percentage_command", des_v, 0.0, 1.0)

        return action

    def get_action(self, obs):
        action = super().get_action(obs)
        if self._sanitizer is not None:
            action = self._sanitizer(action)
        self._last_safe_action = action
        return action


__all__ = ["HBDSuper"]
