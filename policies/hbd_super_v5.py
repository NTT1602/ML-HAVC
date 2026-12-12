"""HBDSuperV5 -- Next-generation Bayesian Expected-Cost & Corrected-Physics upgrades on sb20 (HBDSuperV4Final).

Preserves `sb17`, `sb18`, `sb19`, and `sb20` (`hbd_super_v4_final.py`) completely untouched.
When all V5_FLAGS are disabled, HBDSuperV5 is bit-identical (0.00e+00) to HBDSuperV4Final (sb20).

Modular V5 upgrades tested by clean ablation on `corrected`:
  1. `no_down_guard`: Disable `water_down_guard_K` (0.5 K/step shipped-boiler guard) so the
     energy-balanced `corrected` boiler coasts passively from 350 K down to 316 K without
     firing the burner during cooldown.
  2. `noon_release`: Open Bayesian occupancy release as soon as `self._b_leaving and not self.day_off`
     (unlocks the 12:00-13:00 departure hour while preserving full late-arrival safety), PLUS
     zero-risk morning margin stripping (`p_empty >= morning_strip_p` strips extra margin while
     staying strictly inside `[comfort[0], comfort[1]]`).
  3. `active_median`: Compute `_b_clean_watts()` AHU/building median exclusively over active
     (unreleased) zones so drifting empty rooms do not bias late-afternoon thermal innovations.
  4. `bayes_expected_cost`: Exact Expected-Quadratic Continuous Bayesian Setback
     `dT*_z = clip(alpha * (area_z / 100) / (1 - p_empty_z), 0, max_setback)` for uncertain rooms
     (`p_empty >= soft_p_min`) + Bayesian expected-occupancy weighting `w_occ = clip(rho*(1-p_empty), 0, 1)`
     inside `_dispatch` (lets AHUs drop static pressure or shut off early when only likely-empty rooms remain).
  5. `active_water_k`: Optional cleaner `HOT_WATER_ACTIVE` target for `corrected` boiler.
"""
from __future__ import annotations

import math

import numpy as np

try:
    from hbd_super_v4_final import HBDSuperV4Final
except ImportError:
    from .hbd_super_v4_final import HBDSuperV4Final


class HBDSuperV5(HBDSuperV4Final):
    name = "hbd_super_v5"

    V5_FLAGS = {
        "no_down_guard": False,
        "noon_release": False,
        "morning_strip_p": 0.92,
        "active_median": False,
        "bayes_expected_cost": False,
        "bayes_cool_only": False,
        "soft_p_min": 0.92,
        "soft_alpha_heat": 0.006,       # K at area=100 m2, P_occ=1.0 -> 0.12 K at P_occ=0.05, 0.30 K at P_occ=0.02
        "soft_alpha_cool": 0.012,       # K at area=100 m2, P_occ=1.0 -> 0.24 K at P_occ=0.05, 0.60 K at P_occ=0.02
        "soft_cap_heat_k": 2.5,         # cap uncertain heating setback to prevent quadratic blowup
        "soft_cap_cool_k": 4.0,         # cap uncertain cooling setback
        "dispatch_occ_rho": 2.0,        # risk-aversion multiplier on (1 - p_empty) in _dispatch comfort penalty
        "tier2_p_cool_override": None,
        "tier2_p_heat_override": None,
        "active_water_k_override": None,
        "deep_release_cold_override": None,
    }

    def __init__(self, building_meta_data, action_spec=None, flags=None, v2_flags=None, v3_flags=None, param_overrides=None, v5_flags=None):
        self.v5 = {**self.V5_FLAGS, **(v5_flags or {})}
        merged_flags = dict(flags or {})
        merged_v3 = dict(v3_flags or {})
        merged_po = dict(param_overrides or {})

        if self.v5["no_down_guard"]:
            merged_flags["water_down_guard_K"] = 0.0
        if self.v5["tier2_p_cool_override"] is not None:
            merged_v3["bayes_tier2_p_cool"] = float(self.v5["tier2_p_cool_override"])
        if self.v5["tier2_p_heat_override"] is not None:
            merged_v3["bayes_tier2_p_heat"] = float(self.v5["tier2_p_heat_override"])
        if self.v5["deep_release_cold_override"] is not None:
            merged_v3["occ_release_cold"] = float(self.v5["deep_release_cold_override"])
        if self.v5["active_water_k_override"] is not None:
            merged_po["HOT_WATER_ACTIVE"] = float(self.v5["active_water_k_override"])

        super().__init__(
            building_meta_data,
            action_spec,
            flags=merged_flags,
            v2_flags=v2_flags,
            v3_flags=merged_v3,
            param_overrides=merged_po,
        )

    def reset(self):
        super().reset()
        self._v5_w_occ = np.ones(self.nz, dtype=float)
        self._v5_release_open = False

    def _is_release_open(self, hour: float) -> bool:
        if hour >= self._b_rel_hr_today:
            return True
        if self.v5["noon_release"] and self._b_leaving and not self.day_off:
            return True
        return False

    def _b_clean_watts(self):
        if not self.v5["active_median"]:
            return super()._b_clean_watts()
        watts = self.innovation / np.maximum(self.sensitivity, 1e-9)
        # Exclude already-released zones from the baseline median when enough active zones exist
        active = np.ones(self.nz, dtype=bool)
        if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving:
            active &= ~self.released
        if self._v5_release_open and hasattr(self, "_b_p"):
            active &= self._b_p[:, 0] < min(float(self.v3["bayes_tier2_p_cool"]), float(self.v3["bayes_tier2_p_heat"]))
        glob_med = float(np.median(watts[active])) if int(active.sum()) >= 4 else float(np.median(watts))
        clean = watts - glob_med
        for group in self.members:
            if group.size >= 4:
                g_act = group[active[group]]
                g_med = float(np.median(watts[g_act])) if g_act.size >= 4 else float(np.median(watts[group]))
                clean[group] = watts[group] - g_med
        return clean

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        self._v5_w_occ = np.ones(self.nz, dtype=float)
        self._v5_release_open = False

        if not (self.v3["bayes_occ"] and now and engaged and not self._b_dead):
            return low, high, now, engaged

        p_empty = self._b_p[:, 0]
        rel_open = self._is_release_open(float(hour))
        self._v5_release_open = rel_open

        # Zero-risk morning margin strip BEFORE afternoon release opens (stays strictly in true comfort band)
        if self.v5["noon_release"] and not rel_open:
            ms_p = float(self.v5["morning_strip_p"])
            if ms_p < 1.0:
                m_strip = p_empty >= ms_p
                if np.any(m_strip):
                    low = np.where(m_strip, np.minimum(low, self.comfort[0]), low)
                    high = np.where(m_strip, np.maximum(high, self.comfort[1]), high)

        if not rel_open:
            return low, high, now, engaged

        # If noon_release opened earlier than _b_rel_hr_today, apply standard Tier 1 & Tier 2 releases now
        if float(hour) < self._b_rel_hr_today:
            rel_cold = float(self.v3["occ_release_cold"])
            rel_warm = float(self.v3["occ_release_warm"])
            t1 = p_empty >= float(self.v3["bayes_tier1_p"])
            if np.any(t1):
                low = np.where(t1, np.minimum(low, self.comfort[0]), low)
                high = np.where(t1, np.maximum(high, self.comfort[1]), high)
            t2_c = p_empty >= float(self.v3["bayes_tier2_p_cool"])
            if np.any(t2_c):
                high = np.where(t2_c, np.maximum(high, self.comfort[1] + rel_warm), high)
            t2_h = p_empty >= float(self.v3["bayes_tier2_p_heat"])
            if np.any(t2_h):
                low = np.where(t2_h, np.minimum(low, self.comfort[0] - rel_cold), low)

        # Exact Expected-Quadratic Continuous Bayesian Setback + Expected-Occupancy Dispatch Weight
        if self.v5["bayes_expected_cost"]:
            p_occ = np.maximum(1.0 - p_empty, 1e-4)
            area_scale = np.clip(self.area / 100.0, 0.35, 3.0)
            soft_mask = p_empty >= float(self.v5["soft_p_min"])
            cool_only = bool(self.v5["bayes_cool_only"])
            if np.any(soft_mask):
                if not cool_only:
                    dt_h = np.clip(float(self.v5["soft_alpha_heat"]) * area_scale / p_occ, 0.0, float(self.v5["soft_cap_heat_k"]))
                    low = np.where(soft_mask, np.minimum(low, self.comfort[0] - dt_h), low)
                dt_c = np.clip(float(self.v5["soft_alpha_cool"]) * area_scale / p_occ, 0.0, float(self.v5["soft_cap_cool_k"]))
                high = np.where(soft_mask, np.maximum(high, self.comfort[1] + dt_c), high)

            rho = float(self.v5["dispatch_occ_rho"])
            w_occ = np.clip(rho * (1.0 - p_empty), 0.0, 1.0)
            if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                w_occ = np.where(self.released, 0.0, w_occ)
            self._v5_w_occ = w_occ

        return low, high, now, engaged

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        if not self.v5["bayes_expected_cost"] or not self._v5_release_open or not self.flags["exact_dispatch"]:
            return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)

        w_occ = self._v5_w_occ[group]
        if float(np.min(w_occ)) >= 0.999:
            return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)

        cool_only = bool(self.v5["bayes_cool_only"])
        w_heat = np.ones_like(w_occ) if cool_only else w_occ
        w_cool = w_occ

        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        need_low = (low - temp) / gain + tie * low - pull
        need_high = (high - temp) / gain + tie * high - pull
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_lo_off = np.maximum(low - floating, 0.0)
        miss_hi_off = np.maximum(floating - high, 0.0)
        miss_off_v = miss_lo_off + miss_hi_off
        q_c = float(self.flags["quad_comfort"])
        pen_off = float(np.sum(
            w_heat * (miss_lo_off + q_c * miss_lo_off * miss_lo_off)
            + w_cool * (miss_hi_off + q_c * miss_hi_off * miss_hi_off)
        ))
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
        wh_row = w_heat[None, :]
        wc_row = w_cool[None, :]

        water_cap0 = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply0, 0.0)
        useful0 = water_cap0 / np.maximum(hot - supply0, 0.5)

        # Zone-wise Bayesian KKT worthiness: drop economically unprofitable high-P_empty zones
        sens0 = gain[None, :] / (1.0 + gain[None, :] * (least_min + tie[None, :]))
        w_elec = self._effective_electric_weight()
        worth_h0 = np.ones_like(sens0, dtype=bool) if cool_only else ((wh_row * self.COMFORT_W_PER_K * sens0) > 1.0)
        cool_c0 = np.where(supply0 < mixed0[:, None] - 0.1, w_elec / self.COOLING_COP + 0.10, 0.15)
        worth_c0 = (wc_row * self.COMFORT_W_PER_K * sens0) > cool_c0

        heat0 = (least_min * (supply0 - lo) < nl) & (worth_h0 | (supply0 > lo + 0.5))
        span = np.maximum(hot - lo, 0.5)
        g_h0 = np.clip(nl / span, 0.0, np.minimum(full_max, useful0))
        warm_air0 = supply0 > lo + 0.5
        g_w0 = np.clip(nl / np.maximum(supply0 - lo, 0.5), 0.0, full_max)
        g_h0 = np.where(warm_air0, g_w0, g_h0)

        cool0 = (least_min * (supply0 - hi) > nh) & worth_c0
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
        sens = gain[None, :] / (1.0 + gain[None, :] * (least + tie[None, :]))
        worth_h = np.ones_like(sens, dtype=bool) if cool_only else ((wh_row * self.COMFORT_W_PER_K * sens) > 1.0)
        cool_c = np.where(supply < mixed[:, None] - 0.1, w_elec / self.COOLING_COP + 0.10, 0.15)
        worth_c = (wc_row * self.COMFORT_W_PER_K * sens) > cool_c

        heat = (least * (supply - lo) < nl) & (worth_h | (supply > lo + 0.5))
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
        coil = np.where(worth_h, coil, 0.0)
        cool = (least * (supply - hi) > nh) & worth_c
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
        miss_lo = np.maximum(lo - after, 0.0)
        miss_hi = np.maximum(after - hi, 0.0)
        miss = miss_lo + miss_hi
        pen = np.sum(
            wh_row * (miss_lo + q_c * miss_lo * miss_lo)
            + wc_row * (miss_hi + q_c * miss_hi * miss_hi),
            axis=1,
        )
        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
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
