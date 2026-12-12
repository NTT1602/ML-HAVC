"""Đồ nghề cho notebook học sb06 (learn/sb06_hoc_tu_dau.ipynb).

File này KHÔNG phải một phần của sb06 và không được nhúng vào bài nộp. Nó chỉ:
  * tạo môi trường mô phỏng giống cách evaluate.py / gateway Kaggle tạo,
  * chạy một policy trong N ngày và GHI LẠI những gì policy "nghĩ" ở mỗi bước
    (băng nhiệt độ mục tiêu, nhiệt độ phòng, quyết định của từng AHU, reward tách 3 phần...),
  * lưu kết quả vào learn/cache/ để lần sau mở notebook khỏi phải chạy lại.

Lớp Tracer chỉ ĐỌC trạng thái của policy (copy mảng, gọi hàm không có tác dụng phụ);
nó không đổi một hành động nào, nên reward của Tracer bằng reward của policy gốc.
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE = ROOT / "learn" / "cache"
DAY = 288  # 288 bước x 5 phút = 24 giờ

# theta mà CMA-ES học được (đúng file mà sb06 đã nướng vào notebook Kaggle)
THETA_SB06 = json.loads((ROOT / "runs" / "es" / "apex_r2" / "best_params.json").read_text())["es_theta"]

_SIM_READY = False


def sim():
    """Nạp simulator 'corrected' (bản vòng 2) + bản vá tăng tốc chính xác (fastpatch)."""
    global _SIM_READY
    if not _SIM_READY:
        from rl import sbenv
        sbenv.init_worker("corrected", True)
        _SIM_READY = True


def make_env(scenario: str, offset_days: int = 0):
    """(env, meta, action_spec, evaluate) -- y như evaluate.py: load_hybrid_environment,
    occupancy normalization 125, create_building_meta_data."""
    sim()
    from rl import sbenv
    from sbx import scenarios
    path = scenarios.config_path("corrected", scenario)
    return sbenv._make_env(dict(config_path=str(path), offset_days=int(offset_days),
                                tmp_dir=str(ROOT / "runs" / "es" / "tmp"), seed=0))


def es_class(theta):
    """ApexCrownES với một theta cho trước (theta = 0 -> đúng ApexCrown)."""
    from policies.rl_apex_es import ApexCrownES
    return type("ApexCrownES_theta", (ApexCrownES,), {"PARAMS": {**ApexCrownES.PARAMS, "es_theta": list(theta)}})


class MidRange:
    """Hành động 'an toàn' của vỏ SubmissionPolicy trong notebook Kaggle: mọi giá trị
    chuẩn hoá = 0 (giữa dải), mọi thiết bị bật. Dùng làm mốc 'không có bộ điều khiển'."""

    def __init__(self, building_meta_data, action_spec=None):
        self.nc = int(building_meta_data["n_continuous_action"])
        self.nd = int(building_meta_data["n_discrete_action"])

    def get_action(self, obs):
        return {"continuous_action": np.zeros(self.nc, np.float32),
                "discrete_action": np.ones(self.nd, np.int32)}


def traced(cls):
    """Lớp con 'nghe lén' của cls: ghi băng nhiệt độ và quyết định AHU ở mỗi bước."""

    class Tracer(cls):
        def reset(self):
            super().reset()
            self.tr_band = None
            self.tr_ahu = []
            self.tr_snaps = []
            self.tr_snap_now = False

        def _band(self, obs, temperature):
            low, high, now = super()._band(obs, temperature)
            self.tr_band = (np.array(low, float).copy(), np.array(high, float).copy(), bool(now),
                            np.array(temperature, float).copy())
            return low, high, now

        def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
            choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
            self.tr_ahu.append(choice)
            if self.tr_snap_now:
                self.tr_snaps.append(dict(
                    step=int(self.step_count), hour=float(self._hour(self._r2_obs)),
                    group=np.array(group).copy(), temperature=np.array(temperature, float).copy(),
                    free=np.array(free, float).copy(), low=np.array(low, float).copy(),
                    high=np.array(high, float).copy(), max_flow=np.array(max_flow, float).copy(),
                    outside=float(outside), water=float(water), area=np.array(self.zone_area, float).copy(),
                    response=self.theta[group, 5].copy(), weights=tuple(map(float, self._energy_weights())),
                    comfort_cost=float(self.parameters["comfort_cost"]),
                    choice={k: (np.array(v).copy() if isinstance(v, np.ndarray) else v) for k, v in choice.items()},
                ))
            return choice

    Tracer.__name__ = "Traced" + cls.__name__
    return Tracer


def _snap_due(weekday, hour, snaps):
    return any(weekday == d and abs(hour - h) < 1.0 / 24.0 for d, h in snaps)


def run(cls, scenario, days, offset_days=0, snaps=(), trace=True, progress=True):
    """Chạy `cls` trên `scenario` trong `days` ngày, trả về dict các mảng theo thời gian."""
    from rl.sbenv import ComponentTap

    env, meta, spec, ev = make_env(scenario, offset_days)
    pcls = traced(cls) if trace else cls
    pol = ev.initialize_policy(pcls, meta, spec)
    tap = ComponentTap(env)
    obs, _ = env.reset()
    n = int(days * DAY)
    rec = {k: [] for k in ("hour", "weekday", "outside", "occupants", "comfort_now", "reward", "comfort",
                           "energy", "carbon")}
    if trace:
        for k in ("zone_T", "est_T", "low", "high", "water_set", "water_obs", "pump_dp", "ahu_run",
                  "ahu_setpoint", "ahu_recirc", "reheat_kW", "es_last", "released", "y_started",
                  "group_T", "lead", "res_corr", "res_valid"):
            rec[k] = []
    t0 = time.time()
    for k in range(n):
        o = np.asarray(obs, dtype=float).reshape(-1)
        if trace:
            hour, wd = float(pol._hour(o)), pol._weekday(o)
            pol.tr_ahu = []
            pol.tr_snap_now = _snap_due(wd, hour, snaps)
        action = ev.validate_action(ev.get_policy_action(pol, obs), spec)
        obs, r, term, trunc, _ = env.step(action)
        c = tap.read()
        rec["reward"].append(float(r))
        rec["comfort"].append(c[0])
        rec["energy"].append(c[1])
        rec["carbon"].append(c[2])
        if trace:
            rec["hour"].append(hour)
            rec["weekday"].append(wd)
            rec["outside"].append(float(np.mean([pol._temperature(o, j, "outside_air_temperature_sensor", 290.0)
                                                 for j in pol.outside_obs])))
            rec["occupants"].append(float(o[pol.occupancy_index]) if pol.occupancy_index is not None else np.nan)
            rec["comfort_now"].append(bool(o[pol.comfort_now_index] > 0.5) if pol.comfort_now_index is not None else True)
            low, high, now, est = pol.tr_band
            rec["zone_T"].append(np.array(pol.previous_observed, float).copy())
            rec["est_T"].append(est)
            rec["low"].append(low)
            rec["high"].append(high)
            cont = np.asarray(action["continuous_action"], float)
            disc = np.asarray(action["discrete_action"])
            rec["water_set"].append(float(pol._native_value("supply_water_temperature_setpoint",
                                                            cont[pol.water_indices[0]], 310.0, 350.0))
                                    if pol.water_indices else np.nan)
            rec["water_obs"].append(pol._temperature(o, pol.water_sensor, "supply_water_temperature_sensor", 340.0))
            rec["pump_dp"].append(float(getattr(pol, "_last_pump_dp", np.nan)))
            rec["ahu_run"].append(disc[:pol.num_ahus].astype(int).copy())
            rec["ahu_setpoint"].append(np.array([ch["setpoint"] for ch in pol.tr_ahu], float))
            rec["ahu_recirc"].append(np.array([ch["recirc"] for ch in pol.tr_ahu], float))
            rec["reheat_kW"].append(float(np.sum(pol.history[-1]["reheat"])) / 1000.0)
            rec["es_last"].append(tuple(pol.es_last) if getattr(pol, "es_last", None) else (np.nan,) * 4)
            rec["released"].append(bool(getattr(pol, "_released", False)))
            started = getattr(pol, "_y_started", None)
            rec["y_started"].append(None if started is None else np.array(started).copy())
            gT = np.array([pol._gmean(est, i) for i in range(len(pol.groups))])
            rec["group_T"].append(gT)
            # Thời gian sưởi trước (lead) mà mô hình CtrlY dự đoán cho từng nhóm AHU, trong cửa sổ sáng
            lead = np.full(len(pol.groups), np.nan)
            if started is not None:
                out = pol._group_outside(o)
                margin = float(pol.parameters["comfort_margin"])
                target = pol.comfort_band[0] + margin + pol.y_target_margin_K
                cap = int(pol.y_max_lead_hours * 12.0) + 1
                for i in range(len(pol.groups)):
                    if pol.groups[i].size and pol._ready(i):
                        lead[i] = pol._lead_steps(i, gT[i], out[i], target, cap) / 12.0
            rec["lead"].append(lead)
            # Phần hiệu chỉnh của mạng MLP (ResidualPolicy) ở bước này
            x = pol.record["x"] if pol.record is not None else None
            if x is not None and pol.alpha > 0:
                pred, spread, valid = pol.ensemble.predict(x)
                valid &= spread <= pol.disagreement_limit
                corr = np.where(valid, np.clip(pred, -pol.correction_limit, pol.correction_limit), 0.0)
                rec["res_corr"].append(pol.alpha * corr)
                rec["res_valid"].append(valid.copy())
            else:
                rec["res_corr"].append(np.zeros(pol.n_zones))
                rec["res_valid"].append(np.zeros(pol.n_zones, bool))
        if progress and (k + 1) % DAY == 0:
            print(f"  ngày {(k + 1) // DAY}/{days} xong ({time.time() - t0:.0f} s)", flush=True)
        if term or trunc:
            break
    out = {}
    for key, v in rec.items():
        if not v:
            continue
        if key == "y_started":
            out[key] = v
        else:
            try:
                out[key] = np.array(v)
            except ValueError:
                out[key] = v
    out["wall_s"] = time.time() - t0
    out["scenario"] = scenario
    out["offset_days"] = offset_days
    out["policy"] = cls.__name__
    if trace:
        out["info"] = dict(
            zone_ids=list(pol.zone_ids), ahu_ids=list(pol.ahu_ids), groups=[g.copy() for g in pol.groups],
            zone_area=np.array(pol.zone_area, float), comfort_band=pol.comfort_band, eco_band=pol.eco_band,
            start_hour=pol.start_hour, end_hour=pol.end_hour, n_obs=len(pol.field_names),
            n_cont=pol.n_continuous, n_disc=pol.n_discrete,
            heat_w=pol._heat_w.copy(), cool_w=pol._cool_w.copy(), n_heat=pol._n_heat.copy(),
            n_cool=pol._n_cool.copy(), es_theta=np.array(pol.es_theta, float),
            y_safety_base=float(pol._es_base["safety"]), y_lead_base=float(pol._es_base["lead"]),
            standby_base=float(pol._es_base["standby"]),
        )
        out["snaps"] = pol.tr_snaps
    return out


def cached(name, fn):
    """Đọc learn/cache/<name>.pkl nếu có; nếu chưa thì chạy fn() rồi lưu lại."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}.pkl"
    if f.exists():
        with open(f, "rb") as h:
            data = pickle.load(h)
        print(f"[cache] đọc {f.relative_to(ROOT)} (xoá file này nếu muốn chạy lại mô phỏng)")
        return data
    print(f"[sim] chưa có cache -> chạy mô phỏng '{name}' ...", flush=True)
    data = fn()
    with open(f, "wb") as h:
        pickle.dump(data, h)
    print(f"[sim] xong sau {data.get('wall_s', 0):.0f} s, lưu {f.relative_to(ROOT)}")
    return data


# --------------------------------------------------------------------------------------------
# Mở hộp đen _choose_ahu: tính lại TẤT CẢ ứng viên mà ApexCrownPolicy._choose_ahu xét ở một bước
# --------------------------------------------------------------------------------------------
def ahu_candidates(snap):
    """Chép lại đúng phép tính của ApexCrownPolicy._choose_ahu (policies/ext_apex_crown.py),
    nhưng trả về bảng mọi ứng viên (điểm đặt nhiệt độ cấp x tỉ lệ hồi gió) thay vì chỉ cái tốt nhất.

    Trả về (DataFrame ứng viên, objective của phương án 'tắt AHU').
    """
    import pandas as pd
    from policies.ext_apex_crown import ApexCrownPolicy as P

    g = snap["group"]
    t, d = snap["temperature"][g], snap["free"][g]
    lo, hi = snap["low"][g], snap["high"][g]
    response, capacity = snap["response"], snap["max_flow"][g]
    outside, water, area = snap["outside"], snap["water"], snap["area"][g]
    # 1) lưới điểm vận hành (_operating_points)
    inside = float(np.average(t, weights=area))
    targets = np.arange(285.0, 305.01, 0.5)
    targets = np.concatenate((targets, [float(np.clip(np.min(hi) - 1.5, 285.0, 305.0))]))
    setpoint = np.repeat(targets, 2)
    recirc = np.full_like(setpoint, P.MAX_RECIRCULATION)
    if outside < inside - 0.5:
        recirc[1::2] = np.clip((targets - outside) / max(inside - outside, 1e-6), 0.0, P.MAX_RECIRCULATION)
        orig_supply = np.minimum(recirc * inside + (1.0 - recirc) * outside, setpoint)
        ratios = np.asarray(P.RECIRC_GRID, dtype=float)
        mixed_r = ratios * inside + (1.0 - ratios) * outside
        ok = (ratios >= 0) & (ratios < P.MAX_RECIRCULATION) & (mixed_r >= float(np.min(orig_supply)) - 0.5) & (mixed_r <= 305.0)
        if ok.any():
            setpoint = np.concatenate((setpoint, np.full(ok.sum(), 305.0)))
            recirc = np.concatenate((recirc, ratios[ok]))
    # 2) mỗi ứng viên: khí trộn -> khí cấp -> lưu lượng cần -> áp suất quạt -> van gió -> sưởi lại
    mixed = recirc * inside + (1.0 - recirc) * outside
    supply = np.minimum(mixed, setpoint)
    sa = supply[:, None]
    cool_need = np.maximum(t + d - hi, 0.0) * 1000.0 / response
    heat_need = np.maximum(lo - t - d, 0.0) * 1000.0 / response
    cooling_flow = cool_need[None, :] / (P.AIR_CAPACITY * np.maximum(hi[None, :] - sa, 0.05))
    heating_flow = heat_need[None, :] / (P.AIR_CAPACITY * np.maximum(P.MAX_DISCHARGE_K - lo[None, :], 0.5))
    max_water_heat = P.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
    heating_flow = np.minimum(heating_flow, max_water_heat / (P.AIR_CAPACITY * np.maximum(P.MAX_DISCHARGE_K - sa, 0.1)))
    needed = np.maximum(cooling_flow, heating_flow)
    fraction = np.max(needed / capacity[None, :], axis=1)
    pressure = np.clip(P.DESIGN_PRESSURE * fraction ** 2, P.MIN_PRESSURE, P.DESIGN_PRESSURE)
    pr = np.sqrt(pressure / P.DESIGN_PRESSURE)
    dampers = np.clip(needed / (capacity[None, :] * pr[:, None]), P.MIN_DAMPER, 1.0)
    flow = dampers * capacity[None, :] * pr[:, None]
    cond = flow * P.AIR_CAPACITY
    wanted = np.maximum((lo[None, :] - t[None, :] - d[None, :]) * 1000.0 / response[None, :] + cond * (lo[None, :] - sa), 0.0)
    limit = np.minimum(cond * np.maximum(P.MAX_DISCHARGE_K - sa, 0.0),
                       P.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0))
    reheat = np.minimum(wanted, limit)
    # 3) dự đoán nhiệt độ phòng bước sau bằng mô hình một bước (Euler ẩn)
    pred = (t[None, :] + d[None, :] + response[None, :] * (cond * sa + reheat) / 1000.0) / (1.0 + response[None, :] * cond / 1000.0)
    viol = np.maximum(lo[None, :] - pred, 0.0) + np.maximum(pred - hi[None, :], 0.0)
    penalty = np.sum(viol + 2.0 * viol ** 2, axis=1)
    total_flow = flow.sum(axis=1)
    fan = total_flow * pressure * (2.0 - recirc) / 0.9
    chiller = total_flow * P.AIR_CAPACITY * np.maximum(mixed - supply, 0.0) / 3.5
    gas = reheat.sum(axis=1)
    we, wg = snap["weights"]
    energy = we * (fan + chiller) + wg * gas
    objective = energy + snap["comfort_cost"] * penalty
    off_pred = t + d
    off_v = np.maximum(lo - off_pred, 0.0) + np.maximum(off_pred - hi, 0.0)
    off_obj = snap["comfort_cost"] * float(np.sum(off_v + 2.0 * off_v ** 2))
    df = pd.DataFrame(dict(setpoint_K=setpoint, recirc=recirc, supply_K=supply, pressure_Pa=pressure,
                           flow_m3s=total_flow, fan_W=fan, chiller_W=chiller, gas_W=gas,
                           comfort_penalty=penalty, energy_cost=energy, objective=objective))
    return df, off_obj
