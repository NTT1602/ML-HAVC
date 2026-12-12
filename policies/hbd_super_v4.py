"""HBDSuperV4 -- Candidate breakthroughs on top of HBDSuperV3 (sb19) for the `corrected` simulator.

Preserves `policies/hbd_super.py` (sb17), `policies/hbd_super_v2.py` (sb18), and
`policies/hbd_super_v3.py` (sb19) untouched (Rule 1).
When all V4_FLAGS are False, HBDSuperV4 is bit-identical to HBDSuperV3 (sb19).

Modular V4 mechanisms to be strictly ablated overnight on `corrected` (b8 + EVAL6 + 30d):
  M1. `two_step_occ` + `ext_detrend`:
      - 2-step permanent load-shift estimator `(w[t] + w[t+1]) / (2 - DISTURBANCE_RATE)`
        when no occupancy event occurs on step t+1: attenuates 1-step coil/damper/convection
        glitches by 7.5x while preserving 100% of permanent +-70 W occupancy steps.
      - Exterior-wall perimeter extraction from `zone_map` + robust interior/exterior
        detrending of `w_clean` so outdoor temperature ramps don't bias exterior rooms.
  M2. `deep_release`:
      - Deepen cold/warm release (`20 K / 20 K`) ONLY for HBD-verified or ultra-certain
        (`p >= 0.998`) empty rooms.
  M3. `earned_size_margin`:
      - Per-zone earned margin relaxation (after 1st comfort hour, settled zones relax
        `margin_floor` toward `0.005 K`; any exceedance snaps back fast) + gentle
        size-aware weighting `(median_area / area)^size_power` (adapted from CtrlX #9 & #13).
  M4. `load_water_corr`:
      - Energy-balanced load-driven hot-water reset on `corrected`:
        `gap* = (3 w_e c / (w_g * 6.25))^(1/4)` with off-peak floor `310 K` and morning floor
        `water_morning_floor`, ceiling `350 K` (harvests initial tank heat + minimizes standing loss).
  M5. `smart_cool_lead`:
      - Avoid wasteful 45-min early pre-cooling in hot nights (when outside >= comfort_high - 2 K
        and no heating needed, use `cool_lead_min_h` = 0.35 h instead of 0.75 h).
  M6. `kkt_elec_dispatch`:
      - Exact reward-consistent base `ELECTRIC_WEIGHT = 2.079` (with TOU modulation),
        3-tier pressure shaving `(1.0, 0.72, 0.50)`, and analytical KKT reheat trim.
"""
from __future__ import annotations

import math
import re

import numpy as np

try:
    from hbd_super import GAS_RATIO_BY_HOUR, MEAN_GAS_RATIO
    from hbd_super_v3 import HBDSuperV3
except ImportError:
    from .hbd_super import GAS_RATIO_BY_HOUR, MEAN_GAS_RATIO
    from .hbd_super_v3 import HBDSuperV3

PUMP_W = 3.0612
TANK_UA_W_PER_K = 6.25


class HBDSuperV4(HBDSuperV3):
    name = "hbd_super_v4"

    V4_FLAGS = {
        "two_step_occ": False,
        "ext_detrend": False,
        "deep_release": False,
        "deep_release_p": 0.998,
        "deep_release_cold": 20.0,
        "deep_release_warm": 20.0,
        "earned_size_margin": False,
        "margin_relax_max": 0.025,
        "margin_relax_up": 0.0005,
        "margin_relax_down": 0.015,
        "size_margin_power": 0.35,
        "load_water_corr": False,
        "water_morning_floor": 322.0,
        "water_offpeak_floor": 310.0,
        "smart_cool_lead": False,
        "cool_lead_min_h": 0.35,
        "kkt_elec_dispatch": False,
        "elec_weight_override": 2.079,
        "reheat_kkt": True,
        "param_overrides": None,  # optional dict of HBD/V3 scalar overrides for CMA-ES Stage 4
    }

    def __init__(self, building_meta_data, action_spec=None, flags=None, v2_flags=None, v3_flags=None, v4_flags=None):
        self.v4 = {**self.V4_FLAGS, **(v4_flags or {})}
        merged_v3 = dict(v3_flags or {})
        merged_flags = dict(flags or {})
        po = self.v4.get("param_overrides") or {}
        for k, v in po.items():
            if k in HBDSuperV3.V3_FLAGS:
                merged_v3[k] = v
            elif k in HBDSuperV3.FLAGS:
                merged_flags[k] = v
        super().__init__(building_meta_data, action_spec, flags=merged_flags, v2_flags=v2_flags, v3_flags=merged_v3)
        self._ext_perim = self._extract_ext_perimeter(building_meta_data.get("zone_map"))
        self._apply_param_overrides()

    def _apply_param_overrides(self):
        po = self.v4.get("param_overrides") or {}
        for k, v in po.items():
            if k in ("COMFORT_W_PER_K", "ELECTRIC_WEIGHT", "MARGIN_SIGMA", "HOT_WATER_ACTIVE",
                     "LEAD_MIN_HOURS", "LEAD_BASE_HOURS", "DISTURBANCE_RATE", "MAX_MARGIN"):
                setattr(self, k, float(v))

    def _set_constants(self, values):
        super()._set_constants(values)
        if getattr(self, "v4", None):
            self._apply_param_overrides()

    def _extract_ext_perimeter(self, zone_map) -> np.ndarray:
        """Count exterior-wall boundary pixels per zone from public 2D zone_map."""
        fallback = np.zeros(self.nz, dtype=float)
        if zone_map is None:
            return fallback
        try:
            grid = np.asarray(zone_map)
            if grid.ndim != 2 or grid.size > 6_000_000:
                return fallback
            interior = grid == 0
            # Exterior space is value 1 or border outside the wall band (non-zero non-interior-wall)
            # In floor_plan/zone_map, exterior is reachable from image border without crossing interior=0
            rows, cols = grid.shape
            label = np.zeros(grid.shape, dtype=np.int32)
            ext_counts = []
            # Exterior space has the border pixel's code (2.0 in sbsim, never 0=interior or 1=wall)
            border_val = grid[0, 0]
            ext_mask = (grid == border_val) if border_val != 0 else None
            for start in np.flatnonzero(interior.ravel()):
                r0, c0 = divmod(int(start), cols)
                if label[r0, c0]:
                    continue
                tag = len(ext_counts) + 1
                label[r0, c0] = tag
                stack = [(r0, c0)]
                perim = 0
                while stack:
                    r, c = stack.pop()
                    # Exterior wall is 1-2 cells thick, so check 2-3 cells out for exterior space
                    for dr, dc in ((-2, 0), (2, 0), (0, -2), (0, 2), (-3, 0), (3, 0), (0, -3), (0, 3)):
                        rr, cc = r + dr, c + dc
                        if rr < 0 or rr >= rows or cc < 0 or cc >= cols:
                            perim += 1
                        elif ext_mask is not None and ext_mask[rr, cc]:
                            perim += 1
                    for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                        if 0 <= rr < rows and 0 <= cc < cols and interior[rr, cc] and not label[rr, cc]:
                            label[rr, cc] = tag
                            stack.append((rr, cc))
                ext_counts.append(float(perim))
            if len(ext_counts) != self.nz:
                return fallback
            out = np.zeros(self.nz, dtype=float)
            for i, zone in enumerate(self.zones):
                found = re.search(r"(\d+)$", zone)
                number = int(found.group(1)) - 1 if found else i
                if 0 <= number < len(ext_counts):
                    out[i] = ext_counts[number]
            return out
        except Exception:
            return fallback

    def reset(self):
        super().reset()
        self._v4_pending = None          # (change, w_clean, previous_count) for 2-step permanent load shift
        self._v4_relax = np.zeros(self.nz, dtype=float)
        med_area = float(np.median(self.area)) if len(self.area) else 120.0
        pwr = float(self.v4.get("size_margin_power", 0.35))
        self._v4_size_w = np.clip((med_area / np.maximum(self.area, 4.0)) ** pwr, 0.55, 1.8)
        self._v4_pump_coef = 0.0
        self._v4_supply_ref = 295.0

    # ------------------------------------------------- M1: detrended & 2-step Bayes occupancy
    def _b_clean_watts(self):
        clean = super()._b_clean_watts()
        if not self.v4["ext_detrend"]:
            return clean
        ext = getattr(self, "_ext_perim", None)
        if ext is None or np.max(ext) <= 0.0:
            return clean
        # Separate interior rooms (ext == 0) vs exterior rooms (ext > 0) and remove group bias
        is_ext = ext > 0.0
        n_ext = int(np.sum(is_ext))
        n_int = self.nz - n_ext
        if n_ext >= 4 and n_int >= 4:
            med_ext = float(np.median(clean[is_ext]))
            med_int = float(np.median(clean[~is_ext]))
            clean = clean.copy()
            clean[is_ext] -= med_ext
            clean[~is_ext] -= med_int
        return clean

    def _sense(self, obs):
        if not self.v4["two_step_occ"]:
            return super()._sense(obs)

        # Run original HBD _sense first
        super(HBDSuperV3, self)._sense(obs)
        if not self.v3["bayes_occ"] or self._b_dead or self.count_col is None:
            return

        count = float(obs[self.count_col])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self._b_dead = True
            return
        count = float(round(count))
        hour, _ = self._clock(obs)
        self._b_hour = float(hour)
        now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)

        previous, older = self._b_count_1, self._b_count_2
        self._b_count_2, self._b_count_1 = previous, count

        if not self._b_initialized_day:
            self._b_reset_day(count_now=count)
            self._v4_pending = None
            self._b_prev_mode = now_flag
            return

        if previous is None:
            self._b_prev_mode = now_flag
            return

        if count == 0.0 and previous == 0.0:
            self._v4_pending = None
            if self._b_day_peak > 0.0:
                self._b_reset_day(count_now=0.0)
            else:
                self._b_p[:, 0] = 1.0
                self._b_p[:, 1:] = 0.0
                self._b_leaving = False
            self._b_prev_mode = now_flag
            return

        self._b_day_peak = max(self._b_day_peak, count)
        if older is None or self.innovation is None or self.sensitivity is None:
            self._b_prev_mode = now_flag
            return

        w_clean = self._b_clean_watts()
        change = previous - older
        mode_changed = (self._b_prev_mode is not None and self._b_prev_mode != now_flag) or (
            len(self.applied) >= 3 and self.applied[-3][3] != self.applied[-2][3]
        )
        self._b_prev_mode = now_flag

        # Resolve any pending 1-step-old occupancy event using 2-step permanent load shift!
        just_resolved = self._v4_pending is not None
        if self._v4_pending is not None:
            p_change, p_w, p_prev = self._v4_pending
            self._v4_pending = None
            if change == 0.0 and not mode_changed:
                # True permanent step adds (2 - alpha) * 70 W while 1-step glitch cancels by (1 - alpha)!
                alpha = float(self.DISTURBANCE_RATE)
                denom = max(2.0 - alpha, 0.5)
                w_perm = (p_w + w_clean) / denom
                self._b_bayes_step(w_perm, p_change, p_prev)
            else:
                # Adjacent event or mode change: flush pending with clean 1-step observation
                self._b_bayes_step(p_w, p_change, p_prev)

        if change == 0.0:
            if now_flag and not mode_changed and not just_resolved:
                self._b_mad_w = 0.94 * self._b_mad_w + 0.06 * np.minimum(np.abs(w_clean), 150.0)
            return

        if change < 0.0:
            self._b_leaving = True
        elif change > 0.0 and self._b_hour >= self._b_rel_hr_today - 0.1:
            self._b_rel_hr_today = max(self._b_rel_hr_today, self._b_hour + 0.5)

        if not now_flag and count == 0.0:
            return
        # Hold for 1 step so step t+1 can cancel transient coil/damper/convection glitches
        self._v4_pending = (change, w_clean.copy(), previous)

    # ------------------------------------------------- M2, M3, M5: targets
    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)

        # M3: Earned settled-hour margin relaxation + size-aware margin (corrected-safe)
        if self.v4["earned_size_margin"] and now and engaged:
            elapsed = (hour - self.day_start) % 24.0
            occ_z = (high - low) < 4.5  # do not disturb released zones
            if elapsed >= 1.0:
                outside_band = (estimate < self.comfort[0]) | (estimate > self.comfort[1])
                # Only update relaxation on zones still actively controlled (not released)
                delta_r = np.where(
                    occ_z,
                    np.where(outside_band, -float(self.v4["margin_relax_down"]), float(self.v4["margin_relax_up"])),
                    0.0,
                )
                self._v4_relax = np.clip(self._v4_relax + delta_r, 0.0, float(self.v4["margin_relax_max"]))
            base_m = max(float(self.BASE_MARGIN), float(self.flags["margin_floor"]))
            eff_m = np.maximum(0.004, base_m * self._v4_size_w - self._v4_relax)
            # Recompute margin ONLY on occupied (unreleased) zones
            new_m = np.clip(eff_m + self.MARGIN_SIGMA * self.noise, eff_m, np.maximum(self.MAX_MARGIN, eff_m))
            # Respect Tier 1 margin strip (if low already == comfort[0], keep it!)
            low = np.where(occ_z & (low > self.comfort[0] + 1e-6), self.comfort[0] + new_m, low)
            high = np.where(occ_z & (high < self.comfort[1] - 1e-6), self.comfort[1] - new_m, high)

        # M2: Deeper release ONLY on HBD-verified or ultra-certain (p >= 0.998) rooms
        if self.v4["deep_release"] and now and engaged and not self._b_dead:
            rc = float(self.v4["deep_release_cold"])
            rw = float(self.v4["deep_release_warm"])
            if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                low = np.where(self.released, np.minimum(low, self.comfort[0] - rc), low)
                high = np.where(self.released, np.maximum(high, self.comfort[1] + rw), high)
            if hour >= self._b_rel_hr_today:
                ultra = self._b_p[:, 0] >= float(self.v4["deep_release_p"])
                if np.any(ultra):
                    low = np.where(ultra, np.minimum(low, self.comfort[0] - rc), low)
                    high = np.where(ultra, np.maximum(high, self.comfort[1] + rw), high)

        # M5: Avoid wasteful 45-min early pre-cooling in hot nights (no free economizer)
        if self.v4["smart_cool_lead"] and not now and engaged:
            wait = self._hours_to_start(hour, day)
            out_ema = self.outside_ema if self.outside_ema is not None else 290.0
            # Pure cooling morning with hot outdoor air (cannot free-cool with economizer)
            if self._cold_gap_now < 0.2 and out_ema > self.comfort[1] - 2.0:
                if wait > float(self.v4["cool_lead_min_h"]):
                    idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
                    idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                    self._in_preheat = False
                    return idle_low, idle_high, now, False

        return low, high, now, engaged

    # ------------------------------------------------- M6: KKT + exact elec weight + 3-tier P
    def _effective_electric_weight(self):
        if not self.v4["kkt_elec_dispatch"]:
            return super()._effective_electric_weight()
        w = float(self.v4["elec_weight_override"])
        if not self.flags["tou_weights"]:
            return w
        h = int(self._hour_now) % 24
        return w * (MEAN_GAS_RATIO / GAS_RATIO_BY_HOUR[h])

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        if not self.v4["kkt_elec_dispatch"] or not self.flags["exact_dispatch"]:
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

        # 3-level pressure shaving: exact, 0.72x, 0.50x
        p_mid = np.maximum(self.PRESSURE_FLOOR, 0.72 * p_exact)
        p_low = np.maximum(self.PRESSURE_FLOOR, 0.50 * p_exact)
        p = np.concatenate([p_exact, p_mid, p_low])
        s = np.concatenate([s0, s0, s0])
        r = np.concatenate([r0, r0, r0])
        mixed = np.concatenate([mixed0, mixed0, mixed0])
        supply = np.concatenate([supply0, supply0, supply0], axis=0)
        water_cap = np.concatenate([water_cap0, water_cap0, water_cap0], axis=0)

        full = full_max * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]
        least = self.DAMPER_FLOOR * full
        heat = least * (supply - lo) < nl
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
        warm_air = supply > lo + 0.5
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)
        wanted_coil = np.maximum(nl + g_heat * (lo - supply), 0.0)
        # Analytical KKT reheat: if d(cost)/d(coil) = 1 > COMFORT_W_PER_K * sensitivity_z, coil=0 is optimal
        if self.v4["reheat_kkt"]:
            sens_z = gain[None, :] / (1.0 + gain[None, :] * (g_heat + tie[None, :]))
            worth_heat = (self.COMFORT_W_PER_K * sens_z) > 1.0
            wanted_coil = np.where(worth_heat, wanted_coil, 0.0)
        coil = np.clip(wanted_coil, 0.0, np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap))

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

    # ------------------------------------------------- M4: load-driven water reset on corrected
    def _decide(self, obs):
        action = super()._decide(obs)
        if not self.v4["load_water_corr"] or not self.water_slot or len(self.pressure_slot) <= self.na:
            return action

        continuous = action["continuous_action"]
        discrete = action["discrete_action"]
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        water_obs = self._kelvin(obs_arr[self.water_col], "supply_water_temperature_sensor", 330.0) if self.water_col is not None else 330.0

        # Decode active valves and pump dp
        info_p = self.act_norm.get("differential_pressure_setpoint", {})
        p_lo, p_hi = float(info_p.get("min_native_value", 0.0)), float(info_p.get("max_native_value", 20.0))
        p_nlo, p_nhi = float(info_p.get("min_normalized_value", -1.0)), float(info_p.get("max_normalized_value", 1.0))
        dp = p_lo + (float(continuous[self.pressure_slot[-1]]) - p_nlo) * (p_hi - p_lo) / max(p_nhi - p_nlo, 1e-12)
        dp = float(np.clip(dp, 0.0, 20.0)) if discrete[-1] else 0.0

        info_v = self.act_norm.get("reheat_valve_percentage_command", {})
        v_lo, v_hi = float(info_v.get("min_native_value", 0.0)), float(info_v.get("max_native_value", 1.0))
        v_nlo, v_nhi = float(info_v.get("min_normalized_value", -1.0)), float(info_v.get("max_normalized_value", 1.0))
        valves = np.clip(v_lo + (continuous[self.valve_slot].astype(float) - v_nlo) * (v_hi - v_lo) / max(v_nhi - v_nlo, 1e-12), 0.0, 1.0)

        open_v = float(valves.sum())
        coef = 0.0
        if open_v > 1e-9 and dp > 1e-9 and self.applied:
            sup = self.applied[-1][1]
            self._v4_supply_ref = float(np.dot(valves, sup) / open_v)
            gap = max(water_obs - self._v4_supply_ref, 5.0)
            coef = PUMP_W * open_v * (dp ** 1.5) * (gap ** 3)
        tau = 288.0 if coef > self._v4_pump_coef else 36.0
        self._v4_pump_coef += (coef - self._v4_pump_coef) / tau

        w_idx = self.water_slot[0]
        if self.heat_clock >= 24:
            # Idle: drop cleanly to 310 K on corrected
            target = float(self.v4["water_offpeak_floor"])
        else:
            w_elec = self._effective_electric_weight()
            gap_star = (3.0 * w_elec * self._v4_pump_coef / max(TANK_UA_W_PER_K, 1e-9)) ** 0.25
            hour, day = self._clock(obs_arr)
            since_start = (hour - self.day_start) % 24.0
            is_wkday = (day is None) or (day <= 4)
            morning = is_wkday and (since_start <= 1.5 or since_start >= 22.0)
            floor_k = float(self.v4["water_morning_floor"]) if morning else float(self.v4["water_offpeak_floor"])
            target = float(np.clip(max(self._v4_supply_ref + gap_star, floor_k), 310.0, 350.0))
            # Saturation override: if pump dp > 12, allow immediate boost toward 350 K
            if dp > 12.0:
                target = max(target, 348.0)

        # Keep physical rise/down guard (harmless on corrected, protective on shipped)
        rise_g = float(self.flags["water_rise_guard_K"])
        down_g = float(self.flags["water_down_guard_K"])
        if rise_g > 0.0:
            target = min(target, max(water_obs + rise_g, 310.0))
        if down_g > 0.0:
            target = max(target, min(water_obs - down_g, 350.0))
        continuous[w_idx] = self._encode("supply_water_temperature_setpoint", target, 310.0, 350.0)
        return action
