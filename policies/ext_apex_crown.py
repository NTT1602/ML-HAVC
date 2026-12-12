# Third-party controller, copied for local evaluation only (not our work):
#   ApexCrownPolicy, Kaggle notebook rishabhbafnaiiitd/smart-buildings-competition-beginner-friendly
#   (Rishabh Bafna; built on CtrlY / CtrlX, Apache-2.0). Packaging edit: import lines only.
"""2. ApexCrownPolicy — Unified Physics-MPC & Residual Ensemble Controller
Author: Rishabh Bafna
"""
from __future__ import annotations

import math
import traceback
import numpy as np

try:  # packaged notebook
    from ctrl_y import CtrlY
except ImportError:
    from .ctrl_y import CtrlY


class ApexCrownPolicy(CtrlY):
    """Unified Physics-Informed & Residual-Ensemble HVAC Controller.
    Author: Rishabh Bafna
    """

    name = "apex_crown_rishabh_bafna"

    PARAMS = {
        **CtrlY.PARAMS,
        "y_mode": "start",
        "y_post": "ramp",
        "y_safety": 0.75,
        "y_slack_hours": 0.0,
        "y_max_lead_hours": 3.5,
        "y_window_hours": 4.5,
        "standby_minimum": 262.0,
    }

    RECIRC_GRID = (
        0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30,
        0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65,
    )
    PRESSURE_SAFETY_FACTOR = 1.001

    def _operating_points(self, group: np.ndarray, temperature: np.ndarray, high: np.ndarray, outside: float):
        inside = float(np.average(temperature[group], weights=self.zone_area[group]))
        targets = np.arange(285.0, 305.01, 0.5)
        targets = np.concatenate((targets, [float(np.clip(np.min(high[group]) - 1.5, 285.0, 305.0))]))
        setpoint = np.repeat(targets, 2)
        recirc = np.full_like(setpoint, self.MAX_RECIRCULATION)
        if outside < inside - 0.5:
            recirc[1::2] = np.clip((targets - outside) / max(inside - outside, 1e-6), 0.0, self.MAX_RECIRCULATION)
            orig_mixed = recirc * inside + (1.0 - recirc) * outside
            orig_supply = np.minimum(orig_mixed, setpoint)
            ratios = np.asarray(self.RECIRC_GRID, dtype=float)
            mixed = ratios * inside + (1.0 - ratios) * outside
            feasible = (
                (ratios >= 0.0)
                & (ratios < self.MAX_RECIRCULATION)
                & (mixed >= float(np.min(orig_supply)) - 0.5)
                & (mixed <= 305.0)
            )
            ratios = ratios[feasible]
            if ratios.size:
                setpoint = np.concatenate((setpoint, np.full(ratios.size, 305.0)))
                recirc = np.concatenate((recirc, ratios))
        return setpoint, recirc, inside

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        """Joint 0.5 K supply-temperature, 5% economizer, airflow, fan reset, and reheat search."""
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        response = self.theta[group, 5]
        capacity = max_flow[group]
        setpoint, recirc, inside = self._operating_points(group, temperature, high, outside)
        mixed = recirc * inside + (1.0 - recirc) * outside
        supply = np.minimum(mixed, setpoint)
        sa = supply[:, None]

        cool_need = np.maximum(t + d - hi, 0.0) * 1000.0 / response
        heat_need = np.maximum(lo - t - d, 0.0) * 1000.0 / response
        cooling_flow = cool_need[None, :] / (self.AIR_CAPACITY * np.maximum(hi[None, :] - sa, 0.05))
        heating_flow = heat_need[None, :] / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo[None, :], 0.5))
        maximum_water_heat = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
        maximum_heating_flow = maximum_water_heat / (
            self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1)
        )
        heating_flow = np.minimum(heating_flow, maximum_heating_flow)
        needed_flow = np.maximum(cooling_flow, heating_flow)
        fraction = np.max(needed_flow / capacity[None, :], axis=1)
        pressure = np.clip(self.DESIGN_PRESSURE * fraction ** 2, self.MIN_PRESSURE, self.DESIGN_PRESSURE)
        pressure_ratio = np.sqrt(pressure / self.DESIGN_PRESSURE)
        dampers = np.clip(needed_flow / (capacity[None, :] * pressure_ratio[:, None]), self.MIN_DAMPER, 1.0)
        flow = dampers * capacity[None, :] * pressure_ratio[:, None]
        conductance = flow * self.AIR_CAPACITY
        water_gap = np.maximum(water - sa, 0.0)
        wanted_reheat = np.maximum(
            (lo[None, :] - t[None, :] - d[None, :]) * 1000.0 / response[None, :] + conductance * (lo[None, :] - sa),
            0.0,
        )
        reheat_limit = np.minimum(
            conductance * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
            self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * water_gap,
        )
        reheat = np.minimum(wanted_reheat, reheat_limit)
        predicted = (t[None, :] + d[None, :] + response[None, :] * (conductance * sa + reheat) / 1000.0) / (
            1.0 + response[None, :] * conductance / 1000.0
        )
        violation = np.maximum(lo[None, :] - predicted, 0.0) + np.maximum(predicted - hi[None, :], 0.0)
        thermal_penalty = np.sum(violation + 2.0 * violation ** 2, axis=1)
        total_flow = flow.sum(axis=1)
        fan = total_flow * pressure * (2.0 - recirc) / 0.9
        chiller = total_flow * self.AIR_CAPACITY * np.maximum(mixed - supply, 0.0) / 3.5
        gas = reheat.sum(axis=1)
        weight_e, weight_g = self._energy_weights()
        objective = weight_e * (fan + chiller) + weight_g * gas
        objective += self.parameters["comfort_cost"] * thermal_penalty

        off_prediction = t + d
        off_violation = np.maximum(lo - off_prediction, 0.0) + np.maximum(off_prediction - hi, 0.0)
        off_objective = self.parameters["comfort_cost"] * np.sum(off_violation + 2.0 * off_violation ** 2)
        best = int(np.argmin(objective))
        if off_objective <= objective[best]:
            return {
                "run": 0,
                "pressure": 0.0,
                "setpoint": 305.0,
                "recirc": 0.7,
                "damper": np.full(group.size, self.MIN_DAMPER),
                "conductance": np.zeros(group.size),
                "supply": np.full(group.size, mixed[best]),
                "reheat": np.zeros(group.size),
            }
        return {
            "run": 1,
            "pressure": float(pressure[best]),
            "setpoint": float(setpoint[best]),
            "recirc": float(recirc[best]),
            "damper": dampers[best],
            "conductance": conductance[best],
            "supply": np.full(group.size, supply[best]),
            "reheat": reheat[best],
        }

    def _norm_limits(self, kind: str, default_low: float, default_high: float):
        spec = self.action_norm.get(kind)
        if spec is None:
            spec = next((v for k, v in self.action_norm.items() if str(k).endswith(kind)), None)
        if spec:
            return (
                float(spec.get("min_native_value", default_low)),
                float(spec.get("max_native_value", default_high)),
                float(spec.get("min_normalized_value", -1.0)),
                float(spec.get("max_normalized_value", 1.0)),
            )
        return float(default_low), float(default_high), -1.0, 1.0

    def _encode_upward(self, kind: str, desired, limits, default_low: float, default_high: float):
        enc = np.asarray(self._native_action(kind, desired, default_low, default_high), dtype=np.float32)
        n_lo, n_hi, o_lo, o_hi = limits
        dec = n_lo + (enc.astype(float) - o_lo) * (n_hi - n_lo) / max(o_hi - o_lo, 1e-12)
        enc = np.where(dec < desired, np.nextafter(enc, np.float32(np.inf)), enc).astype(np.float32)
        return np.clip(enc, -1.0, 1.0).astype(np.float32)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        flat_obs = np.asarray(obs, dtype=float).reshape(-1)
        self._select_gain(flat_obs)
        saved_wr = self.water_reset_enabled
        self.water_reset_enabled = False
        try:
            action = super().get_action(obs)
        finally:
            self.water_reset_enabled = saved_wr

        continuous = action["continuous_action"]
        discrete = action["discrete_action"]

        # Near-Minimum Hydraulic Pump Head (1.001x) with flow-product invariance
        if len(self.pressure_indices) > self.num_ahus and discrete[-1]:
            p_kind = "differential_pressure_setpoint"
            v_kind = "reheat_valve_percentage_command"
            p_lim = self._norm_limits(p_kind, 0.0, 20.0)
            v_lim = self._norm_limits(v_kind, 0.0, 1.0)
            p_idx = self.pressure_indices[-1]
            old_p = float(self._native_value(p_kind, continuous[p_idx], 0.0, 20.0))
            old_v = np.clip(self._native_value(v_kind, continuous[self.valve_indices], 0.0, 1.0), 0.0, 1.0)
            v_cap = min(1.0, v_lim[1])
            if np.isfinite(old_p) and old_p > 0.0 and v_cap > 0.0:
                flow_prod = old_v * math.sqrt(old_p)
                max_fp = float(np.max(flow_prod))
                if max_fp <= 1e-10:
                    continuous[p_idx] = -1.0
                    continuous[self.valve_indices] = -1.0
                    discrete[-1] = 0
                else:
                    min_p = (max_fp / v_cap) ** 2
                    target_p = min(old_p, max(1e-6, p_lim[0], min_p * self.PRESSURE_SAFETY_FACTOR))
                    if 0.0 < target_p < old_p:
                        enc_p = self._encode_upward(p_kind, target_p, p_lim, 0.0, 20.0)
                        new_p = float(self._native_value(p_kind, enc_p, 0.0, 20.0))
                        if 0.0 < new_p < old_p:
                            des_v = flow_prod / math.sqrt(new_p)
                            if np.all(des_v <= v_cap):
                                enc_v = self._encode_upward(v_kind, des_v, v_lim, 0.0, 1.0)
                                continuous[p_idx] = enc_p
                                continuous[self.valve_indices] = enc_v

        if len(self.pressure_indices) > self.num_ahus:
            self._last_pump_dp = float(
                np.clip(
                    self._native_value("differential_pressure_setpoint", continuous[self.pressure_indices[-1]], 0.0, 20.0),
                    0.0,
                    20.0,
                )
            )
        if self.water_reset_enabled and self.water_indices and len(self.pressure_indices) > self.num_ahus:
            self._reset_water(flat_obs, continuous)
        return action
