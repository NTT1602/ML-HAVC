"""HBDSuperV3 -- Bidirectional Bayesian Occupancy + Corrected-Simulator Physics on HBDSuperV2 (sb18).

Preserves `policies/hbd_super.py` (sb17) and `policies/hbd_super_v2.py` (sb18) untouched (Rule 1).
When all V3_FLAGS are disabled (and tank_hold_shipped kept at True), HBDSuperV3 is bit-identical to sb18.

Key upgrades built from empirical diagnosis on the post-Nov-18 `corrected` simulator:
  1. `tank_hold_shipped=False`: Disables the 72h shipped-only boiler hold that added standing loss
     on the energy-balanced `corrected` boiler (+0.15% on b8, +1.1% on atlanta_1).
  2. `bayes_occ`: Exact Forward-Backward DP Student-t Bidirectional Bayesian Occupancy Filter
     built directly on HBD's clean `ZoneObserver` thermal innovation:
       - Tracks BOTH morning arrivals (+70 W, change > 0) AND afternoon departures (-70 W, change < 0),
         fixing the "phantom 2nd occupant" bug (~17% of rooms only receive 1 occupant in the 06-12h
         window and ~1% receive 0, which hard cap=2 HBD never released all afternoon!).
       - Exact combinatorial factorized prior (comb(cap-c, m) / comb(c, m)) + Student-t(df=5)
         per-zone noise model (robust to coil/damper outliers) + exact Forward-Backward log-space DP
         for simultaneous multi-person events (k >= 2) so one noisy zone never aborts clean zones.
       - Shrinkage toward physical 70 W prior so Day 1 releases immediately instead of waiting for 8 samples.
       - Tiered posterior release after arrival window closes (hour >= 13.0 or leaving):
           * Tier 1 (P_empty >= 0.85): strip extra comfort margin (zero comfort risk, stays inside true band).
           * Tier 2 (P_empty >= 0.99): deep release (-25 K / +20 K) + OR with original HBD provable release.
           * Tier 3 (0.95 <= P_empty < 0.99, heating): gentle setback (-1.5 K).
  3. `airflow_mixing`: 2-pass fixed-point airflow-weighted return air inside `_dispatch`
     (matches post-Nov-18 `corrected` simulator exact enthalpy mixing).
  4. Optional modular flags (`per_ahu_lead`, `tou_precool`, `reheat_kkt`) for clean ablation.
"""
from __future__ import annotations

import math

import numpy as np

try:
    from hbd_super_v2 import HBDSuperV2
except ImportError:
    from .hbd_super_v2 import HBDSuperV2


def _logsumexp_pair(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class HBDSuperV3(HBDSuperV2):
    name = "hbd_super_v3"

    V3_FLAGS = {
        "disable_shipped_tank_hold": True,
        "bayes_occ": True,
        "bayes_df": 5.0,               # Student-t(df=5) tails: sharp 70W spikes -> P>0.995, outliers rejected
        "bayes_min_sigma": 0.14,       # min noise std in person-units (~10 W)
        "bayes_max_spread": 0.35,      # above this building-wide spread, pure combinatorial prior (0 FP!)
        "bayes_prior_n": 3.0,          # shrinkage pseudo-count toward physical 70 W prior
        "bayes_tier1_p": 0.88,         # strip comfort margin (stays strictly in true band, zero risk)
        "bayes_tier2_p_cool": 0.992,   # cooling release (86.4% tropical recall, 100.0% prec, fp=0!)
        "bayes_tier2_p_heat": 0.995,   # ultra-safe heating release (52.4% Arctic recall, 100.0% prec, fp=0!)
        "bayes_tier3_p_heat": 1.01,    # disabled (any FP heating setback hurts 300:1)
        "bayes_tier3_heat_k": 0.0,
        "occ_release_cold": 7.15,      # match sb12 safe setback (avoids quadratic comfort blowup on rare FP)
        "occ_release_warm": 12.0,
        "bayes_release_hour": 13.0,    # arrival window closes at 13:00 (auto-pushes if late arrival seen)
        "idle_water_310": True,        # drop HOT_WATER_IDLE from 313.51 K -> 310.0 K on corrected
        "airflow_mixing": False,       # ablated: -0.08% on b8 corrected; keep off
        "per_ahu_lead": False,         # ablated: -0.20% on b8 corrected; keep off
        "tou_precool": False,          # ablated: -6.15% on b8 corrected; keep off
    }

    def __init__(self, building_meta_data, action_spec=None, flags=None, v2_flags=None, v3_flags=None):
        self.v3 = {**self.V3_FLAGS, **(v3_flags or {})}
        merged_flags = dict(flags or {})
        if self.v3["disable_shipped_tank_hold"] and "tank_hold_shipped" not in merged_flags:
            merged_flags["tank_hold_shipped"] = False
        super().__init__(building_meta_data, action_spec, flags=merged_flags, v2_flags=v2_flags)

    def _set_constants(self, values):
        super()._set_constants(values)
        if getattr(self, "v3", None) and self.v3.get("idle_water_310", False):
            self.HOT_WATER_IDLE = 310.0

    def reset(self):
        super().reset()
        n = self.nz
        self._b_cap = 2
        self._b_cap_locked_days = 0
        self._b_day_peak = 0.0
        self._b_p = np.zeros((n, self._b_cap + 1), dtype=float)
        self._b_p[:, 0] = 1.0
        self._b_mad_w = np.full(n, 14.0, dtype=float)  # initial robust MAD in Watts
        self._b_sig_samples = []                       # clean single-person steps in Watts
        self._b_prev_mode = None
        self._b_initialized_day = False
        self._b_dead = False
        self._b_count_1 = None
        self._b_count_2 = None
        self._b_hour = 12.0
        self._b_leaving = False
        self._b_rel_hr_today = max(float(self.v3["bayes_release_hour"]), self.day_start + 7.0)
        self._b_updates = 0
        self._b_fallback_resets = 0
        self._ahu_engaged = None

    def _b_reset_day(self, count_now: float = 0.0):
        # Adapt cap down to 1 only if we completed a workday with day_peak in [0.5*nz, nz]
        if self._b_day_peak > 0.5 * self.nz and self._b_day_peak <= self.nz and self._b_cap > 1 and self._b_cap_locked_days == 0:
            self._b_cap = 1
        elif self._b_day_peak > self.nz:
            self._b_cap = max(self._b_cap, int(math.ceil(self._b_day_peak / max(1, self.nz) - 1e-9)))
            self._b_cap_locked_days += 1
        self._b_day_peak = 0.0
        self._b_leaving = False
        self._b_rel_hr_today = max(float(self.v3["bayes_release_hour"]), self.day_start + 7.0)
        self._b_p = np.zeros((self.nz, self._b_cap + 1), dtype=float)
        if count_now <= 0.5:
            self._b_p[:, 0] = 1.0
        else:
            # Conservative mid-day episode start: assume occupied so we never falsely release
            self._b_p[:, self._b_cap] = 1.0
        self._b_initialized_day = True

    def _b_ensure_cap(self, new_cap: int):
        if new_cap <= self._b_cap:
            return
        pad = np.zeros((self.nz, new_cap - self._b_cap), dtype=float)
        self._b_p = np.concatenate([self._b_p, pad], axis=1)
        self._b_cap = new_cap

    def _b_clean_watts(self):
        """Signed unmodeled heat step in Watts per zone, minus AHU-group median."""
        watts = self.innovation / np.maximum(self.sensitivity, 1e-9)
        clean = watts - float(np.median(watts))
        for group in self.members:
            if group.size >= 4:
                clean[group] = watts[group] - float(np.median(watts[group]))
        return clean

    def _b_sig_watts(self) -> float:
        prior_w = float(self.PERSON_W)
        prior_n = float(self.v3["bayes_prior_n"])
        if not self._b_sig_samples:
            return prior_w
        med = float(np.median(self._b_sig_samples))
        n = float(len(self._b_sig_samples))
        w = (prior_n * prior_w + n * med) / (prior_n + n)
        return float(np.clip(w, 45.0, 110.0))

    def _b_bayes_step(self, w_clean: np.ndarray, change: float, current_count: float):
        """Exact Forward-Backward DP Student-t Bayes update for k simultaneous arrivals or departures."""
        sign = 1 if change > 0.0 else -1
        k = int(round(abs(change)))
        if k <= 0:
            return
        if sign > 0 and current_count > self._b_cap * self.nz:
            self._b_ensure_cap(int(math.ceil(current_count / max(1, self.nz) - 1e-9)))

        sig_w = self._b_sig_watts()
        y = sign * w_clean / sig_w  # +1 per moving person in zone
        step_spread = 1.4826 * float(np.median(np.abs(y)))

        # Collect clean single-person thermal signature samples (same strict criteria as HBD)
        if k == 1 and self.nz >= 3:
            order = np.argsort(y)
            best, second = float(y[order[-1]]), float(y[order[-2]])
            raw_best_w = best * sig_w
            if (
                35.0 < raw_best_w < 160.0
                and best > 7.0 * max(step_spread, 1e-4)
                and best > 2.8 * max(second, 0.0)
            ):
                self._b_sig_samples.append(raw_best_w)
                if len(self._b_sig_samples) > 400:
                    del self._b_sig_samples[0]
                sig_w = self._b_sig_watts()
                y = sign * w_clean / sig_w
                step_spread = 1.4826 * float(np.median(np.abs(y)))

        # Per-zone effective noise in person-units; inflated smoothly if whole building disturbed
        min_sig = float(self.v3["bayes_min_sigma"])
        sig_z = np.maximum(1.4826 * self._b_mad_w / sig_w, min_sig)
        if step_spread > 0.15:
            sig_z = np.maximum(sig_z, step_spread)

        cap = self._b_cap
        nz = self.nz
        max_m = min(k, cap)
        df = float(self.v3["bayes_df"])

        # Precompute binomial coefficients comb(a, b) for a, b <= cap
        comb = np.zeros((cap + 1, cap + 1), dtype=float)
        for a in range(cap + 1):
            for b in range(a + 1):
                comb[a, b] = float(math.comb(a, b))

        def _run_dp(P_mat: np.ndarray):
            # Combinatorial prior_m[z, m] for m = 0..max_m
            prior_m = np.zeros((nz, max_m + 1), dtype=float)
            for m in range(max_m + 1):
                if sign > 0:
                    # Arrival: sum_{c=0}^{cap-m} P[z, c] * comb(cap - c, m)
                    for c in range(cap - m + 1):
                        prior_m[:, m] += P_mat[:, c] * comb[cap - c, m]
                else:
                    # Departure: sum_{c=m}^{cap} P[z, c] * comb(c, m)
                    for c in range(m, cap + 1):
                        prior_m[:, m] += P_mat[:, c] * comb[c, m]

            # Log potential = log(prior_m) + Student-t log-likelihood (or pure prior if building disturbed)
            use_obs = step_spread <= float(self.v3.get("bayes_max_spread", 0.35))
            log_phi = np.full((nz, max_m + 1), -math.inf, dtype=float)
            for m in range(max_m + 1):
                valid = prior_m[:, m] > 1e-15
                if use_obs:
                    r2 = ((y - float(m)) / sig_z) ** 2
                    ll = -0.5 * (df + 1.0) * np.log1p(r2 / df)
                    log_phi[valid, m] = np.log(prior_m[valid, m]) + ll[valid]
                else:
                    log_phi[valid, m] = np.log(prior_m[valid, m])

            # Forward DP: fwd[z, u] = log sum of products over zones 0..z-1 summing to u
            fwd = np.full((nz + 1, k + 1), -math.inf, dtype=float)
            fwd[0, 0] = 0.0
            for z in range(nz):
                fz = fwd[z]
                lpz = log_phi[z]
                nxt = np.full(k + 1, -math.inf, dtype=float)
                for m in range(max_m + 1):
                    val_m = float(lpz[m])
                    if val_m == -math.inf:
                        continue
                    # Shift fz right by m
                    src = fz[: k + 1 - m] + val_m
                    dst = nxt[m:]
                    # Vectorized logaddexp
                    nxt[m:] = np.logaddexp(dst, src)
                fwd[z + 1] = nxt

            log_z = float(fwd[nz, k])
            if not math.isfinite(log_z):
                return None, None

            # Backward DP: bwd[z, u] = log sum of products over zones z..nz-1 summing to u
            bwd = np.full((nz + 1, k + 1), -math.inf, dtype=float)
            bwd[nz, 0] = 0.0
            for z in range(nz - 1, -1, -1):
                bz1 = bwd[z + 1]
                lpz = log_phi[z]
                cur = np.full(k + 1, -math.inf, dtype=float)
                for m in range(max_m + 1):
                    val_m = float(lpz[m])
                    if val_m == -math.inf:
                        continue
                    src = bz1[: k + 1 - m] + val_m
                    cur[m:] = np.logaddexp(cur[m:], src)
                bwd[z] = cur

            # Exact posterior marginal q[z, m] = P(m_z = m | y, sum m_z = k)
            q = np.zeros((nz, max_m + 1), dtype=float)
            for z in range(nz):
                fz = fwd[z]
                bz1 = bwd[z + 1]
                lpz = log_phi[z]
                for m in range(max_m + 1):
                    val_m = float(lpz[m])
                    if val_m == -math.inf:
                        continue
                    rem = k - m
                    # logsumexp_{u=0..rem} (fz[u] + bz1[rem - u])
                    terms = fz[: rem + 1] + bz1[rem::-1]
                    tmax = float(np.max(terms))
                    if math.isfinite(tmax):
                        lse = tmax + math.log(float(np.sum(np.exp(terms - tmax))))
                        q[z, m] = math.exp(min(0.0, val_m + lse - log_z))
                row_s = float(q[z].sum())
                if row_s > 0.0:
                    q[z] /= row_s
                else:
                    q[z, 0] = 1.0
            return q, prior_m

        P_use = self._b_p
        q, prior_m = _run_dp(P_use)
        if q is None:
            # Rare inconsistency guard: soften P slightly so DP is always feasible
            self._b_fallback_resets += 1
            P_use = 0.95 * self._b_p + 0.05 / (cap + 1)
            q, prior_m = _run_dp(P_use)
            if q is None:
                return

        # Exact posterior state update
        P_new = np.zeros_like(P_use)
        for m in range(max_m + 1):
            pm = np.maximum(prior_m[:, m], 1e-15)
            qm = q[:, m]
            if sign > 0:
                for c in range(cap - m + 1):
                    P_new[:, c + m] += qm * (P_use[:, c] * comb[cap - c, m] / pm)
            else:
                for c in range(m, cap + 1):
                    P_new[:, c - m] += qm * (P_use[:, c] * comb[c, m] / pm)

        row_sum = np.sum(P_new, axis=1, keepdims=True)
        P_new = np.where(row_sum > 1e-12, P_new / np.maximum(row_sum, 1e-12), P_use)
        self._b_p = P_new
        self._b_updates += 1

    def _sense(self, obs):
        # Always run original HBD _sense as well (keeps baseline provable release & stats intact)
        super()._sense(obs)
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
            self._b_prev_mode = now_flag
            return

        if previous is None:
            self._b_prev_mode = now_flag
            return

        # Overnight empty reset
        if count == 0.0 and previous == 0.0:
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

        if change == 0.0:
            # Update per-zone quiet innovation noise EMA (only during steady occupied/comfort hours)
            if now_flag and not mode_changed:
                self._b_mad_w = 0.94 * self._b_mad_w + 0.06 * np.minimum(np.abs(w_clean), 150.0)
            return

        if change < 0.0:
            self._b_leaving = True
        elif change > 0.0 and self._b_hour >= self._b_rel_hr_today - 0.1:
            # Generalization guard: if a hidden scenario has arrivals after 13:00, push release cutoff!
            self._b_rel_hr_today = max(self._b_rel_hr_today, self._b_hour + 0.5)
        if not now_flag and count == 0.0:
            return
        self._b_bayes_step(w_clean, change, previous)

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)

        # Optional per-AHU pre-conditioning lead (unoccupied pre-arrival)
        if self.v3["per_ahu_lead"] and not now:
            wait = self._hours_to_start(hour, day)
            base_m = max(float(self.BASE_MARGIN), float(self.flags["margin_floor"]))
            margin = np.clip(base_m + self.MARGIN_SIGMA * self.noise, base_m, max(self.MAX_MARGIN, base_m))
            comfort_low = self.comfort[0] + margin
            comfort_high = self.comfort[1] - margin
            out_ema = self.outside_ema if self.outside_ema is not None else 290.0
            ahu_eng = [False] * self.na
            any_eng = False
            new_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
            new_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
            for a, grp in enumerate(self.members):
                if not grp.size:
                    continue
                g_heat = float(np.max(np.maximum(comfort_low[grp] - estimate[grp], 0.0)))
                g_cool = float(np.max(np.maximum(estimate[grp] - comfort_high[grp], 0.0)))
                if g_heat >= g_cool:
                    lpk = float(self.LEAD_HOURS_PER_K)
                    lmax = float(self.LEAD_MAX_HOURS)
                    if self.v2["deep_cold_preheat"] and out_ema < (273.15 + float(self.v2["deep_cold_out_c"])) and g_heat > float(self.v2["deep_cold_gap_k"]):
                        lpk = max(lpk, 0.11)
                        lmax = max(lmax, 3.5)
                    lmin = 0.25 if g_heat < 2.0 else float(self.LEAD_MIN_HOURS)
                    lead = float(np.clip((self.LEAD_BASE_HOURS + lpk * g_heat) * self.lead_scale, lmin, lmax))
                else:
                    lead = float(np.clip(0.15 + 0.08 * g_cool, 0.25, 1.0))
                if wait <= lead:
                    ahu_eng[a] = True
                    any_eng = True
                    steps_left = max(1.0, wait * 12.0 - 3.0)
                    lo_g = np.where(estimate[grp] < comfort_low[grp],
                                    estimate[grp] + (comfort_low[grp] - estimate[grp]) / steps_left, comfort_low[grp])
                    hi_g = np.where(estimate[grp] > comfort_high[grp],
                                    estimate[grp] - (estimate[grp] - comfort_high[grp]) / steps_left, comfort_high[grp])
                    new_low[grp] = np.minimum(lo_g, comfort_low[grp])
                    new_high[grp] = np.maximum(hi_g, comfort_high[grp])
            if any_eng:
                self.morning_checked = False
                self._in_preheat = True
                self._ahu_engaged = ahu_eng
                low, high, engaged = new_low, new_high, True
            else:
                self._ahu_engaged = None
                low, high, engaged = new_low, new_high, False
        else:
            self._ahu_engaged = None

        # Optional TOU thermal battery pre-cooling
        if self.v3["tou_precool"] and engaged:
            out_ema = self.outside_ema if self.outside_ema is not None else 290.0
            if out_ema > 295.0:
                occ_z = (high - low) < 4.5
                if 5.0 <= hour < 6.0:
                    high = np.where(occ_z, np.minimum(high, self.comfort[0] + 0.35), high)
                elif 10.0 <= hour < 12.0:
                    high = np.where(occ_z, np.minimum(high, self.comfort[0] + 0.50), high)

        # Tiered Bayesian occupancy release (ONLY after arrival window closes!)
        if self.v3["bayes_occ"] and now and engaged and not self._b_dead:
            rel_cold = float(self.v3["occ_release_cold"])
            rel_warm = float(self.v3["occ_release_warm"])

            # Always deepen original HBD provably-released zones when leaving
            if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                low = np.where(self.released, np.minimum(low, self.comfort[0] - rel_cold), low)
                high = np.where(self.released, np.maximum(high, self.comfort[1] + rel_warm), high)

            if hour >= self._b_rel_hr_today:
                p_empty = self._b_p[:, 0]

                # Tier 1: strip extra margin on likely-empty zones (zero comfort risk, stays in true band)
                t1 = p_empty >= float(self.v3["bayes_tier1_p"])
                if np.any(t1):
                    low = np.where(t1, np.minimum(low, self.comfort[0]), low)
                    high = np.where(t1, np.maximum(high, self.comfort[1]), high)

                # Tier 3: moderate-confidence heating setback
                t3_h = p_empty >= float(self.v3["bayes_tier3_p_heat"])
                if np.any(t3_h):
                    low = np.where(t3_h, np.minimum(low, self.comfort[0] - float(self.v3["bayes_tier3_heat_k"])), low)

                # Tier 2: high-confidence full release
                t2_c = p_empty >= float(self.v3["bayes_tier2_p_cool"])
                if np.any(t2_c):
                    high = np.where(t2_c, np.maximum(high, self.comfort[1] + rel_warm), high)
                t2_h = p_empty >= float(self.v3["bayes_tier2_p_heat"])
                if np.any(t2_h):
                    low = np.where(t2_h, np.minimum(low, self.comfort[0] - rel_cold), low)

        return low, high, now, engaged

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        if self._ahu_engaged is not None and len(group):
            a = int(self.zone_ahu[group[0]])
            if not self._ahu_engaged[a]:
                engaged = False
        if not self.v3["airflow_mixing"] or not self.flags["exact_dispatch"]:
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
        back_init = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
        s0, r0 = self._operating_sr(back_init, high, outside)

        full_max = self.AIR_WK * max_flow[None, :]
        least_min = self.DAMPER_FLOOR * full_max * math.sqrt(self.PRESSURE_FLOOR / self.DESIGN_PRESSURE)
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]
        span = np.maximum(hot - lo, 0.5)
        w_elec = self._effective_electric_weight()

        def _eval_sr(s_arr, r_arr, back_vec):
            mixed0 = r_arr * back_vec + (1.0 - r_arr) * outside
            supply0 = np.minimum(s_arr, mixed0)[:, None]
            water_cap0 = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply0, 0.0)
            useful0 = water_cap0 / np.maximum(hot - supply0, 0.5)

            heat0 = least_min * (supply0 - lo) < nl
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
            s = np.concatenate([s_arr, s_arr])
            r = np.concatenate([r_arr, r_arr])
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
            return p, s, r, mixed, supply, full, conductance, coil

        # Pass 1 with initial return air, then Pass 2 with exact candidate airflow-weighted return air
        back1 = np.full(s0.shape[0], back_init, dtype=float)
        p1, s1, r1, mixed1, supply1, full1, cond1, coil1 = _eval_sr(s0, r0, back1)
        # Candidate-specific airflow-weighted return temp (exact simulator mixing law)
        air1 = np.maximum(cond1.sum(axis=1), 1e-9)
        back2 = (cond1 @ temp) / air1  # (2*C0,)
        mixed2 = r1 * back2 + (1.0 - r1) * outside
        supply2 = np.minimum(s1, mixed2)[:, None]
        water_cap2 = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply2, 0.0)
        least2 = self.DAMPER_FLOOR * full1
        heat2 = least2 * (supply2 - lo) < nl
        useful2 = np.maximum(least2, water_cap2 / np.maximum(hot - supply2, 0.5))
        g_heat2 = np.clip(np.maximum(least2, nl / span), least2, np.minimum(full1, useful2))
        warm_air2 = supply2 > lo + 0.5
        g_warm2 = np.clip(nl / np.maximum(supply2 - lo, 0.5), least2, full1)
        g_heat2 = np.where(warm_air2, g_warm2, g_heat2)
        coil2 = np.clip(
            nl + g_heat2 * (lo - supply2),
            0.0,
            np.minimum(g_heat2 * np.maximum(hot - supply2, 0.0), water_cap2),
        )
        cool2 = least2 * (supply2 - hi) > nh
        g_cool2 = np.where(
            supply2 < hi - 0.3,
            np.clip(-nh / np.maximum(hi - supply2, 0.3), least2, full1),
            np.where(supply2 < temp[None, :], full1, least2),
        )
        conductance = np.where(heat2, g_heat2, np.where(cool2, g_cool2, least2))
        coil = np.where(heat2, coil2, 0.0)

        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply2 + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :])
        )
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        pen = np.sum(miss + q_c * miss * miss, axis=1)
        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * np.maximum(p1, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r1)
        chiller = air * np.maximum(mixed2 - supply2[:, 0], 0.0) / self.COOLING_COP
        cost = w_elec * (fan + chiller) + coil.sum(axis=1) + self.COMFORT_W_PER_K * pen
        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off
        return {
            "run": 1, "pressure": float(p1[best]), "setpoint": float(s1[best]), "recirc": float(r1[best]),
            "damper": np.clip(conductance[best] / np.maximum(full1[best], 1e-9), self.DAMPER_FLOOR, 1.0),
            "conductance": conductance[best], "supply": np.full(group.size, float(supply2[best, 0])),
            "coil": coil[best], "miss": float(miss[best].sum()),
        }
