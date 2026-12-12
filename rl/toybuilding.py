"""A toy building with the competition's observation/action layout (tests and --mock runs only).

Not physics-accurate: zone temperatures relax to the outside air and rise with reheat and
warm supply air, so the real CtrlX code takes its heating, idle and water-reset branches.
"""
import math

import numpy as np


def make_meta(n_ahus=2, zones_per_ahu=3, comfort=(293.15, 297.15), eco=(288.15, 301.15)):
    zones = [f"VAV_{i + 1}" for i in range(n_ahus * zones_per_ahu)]
    fields = []
    for z in zones:
        fields += [f"{z}_zone_air_temperature_sensor",
                   f"{z}_zone_air_heating_temperature_setpoint_sensor",
                   f"{z}_zone_air_cooling_temperature_setpoint_sensor",
                   f"{z}_supply_air_flowrate_setpoint"]
    for k in range(n_ahus):
        fields.append(f"ahs_ahu_{k + 1}_outside_air_temperature_sensor")
    fields += ["hws_supply_water_temperature_sensor", "comfort_mode_now", "comfort_mode_soon",
               "num_occupants", "hod_sin_000", "hod_cos_000", "dow_sin_000", "dow_cos_000"]
    temp, pres, rec, water, zact = [], [], [], [], {}
    c = 0
    for k in range(n_ahus):
        temp.append(c); pres.append(c + 1); rec.append(c + 2); c += 3
    water.append(c); c += 1
    pump = c; c += 1
    for z in zones:
        zact[z] = {"supply_air_damper_percentage_command": c, "reheat_valve_percentage_command": c + 1}
        c += 2
    assignments = {f"ahu_{k + 1}": [f"room_{k * zones_per_ahu + j + 1}" for j in range(zones_per_ahu)]
                   for k in range(n_ahus)}
    meta = {
        "n_discrete_action": n_ahus + 1, "n_continuous_action": c,
        "temp_indices": temp, "pressure_indices": pres + [pump], "water_indices": water,
        "recirculation_indices": rec, "zone_action_indices": zact,
        "zone_temp_indices": [fields.index(f"{z}_zone_air_temperature_sensor") for z in zones],
        "observation_field_names": fields, "floor_plan": None, "zone_map": None,
        "ahu_zone_assignments": assignments, "num_floors": 1,
        "morning_start_hour": 6, "evening_start_hour": 19,
        "comfort_temp_window": comfort, "eco_temp_window": eco,
        "time_zone": "UTC", "holidays": [],
        "observation_normalization_metadata": {}, "action_normalization_metadata": {},
    }
    return meta


class ToyBuilding:
    """Steps every 5 minutes from a Sunday 00:00; cold outside so heating matters."""

    def __init__(self, meta, outside_mean=268.0, seed=0):
        self.meta = meta
        self.f = {n: i for i, n in enumerate(meta["observation_field_names"])}
        self.zones = sorted(meta["zone_action_indices"], key=lambda s: int(s.split("_")[1]))
        self.n = len(self.zones)
        self.rng = np.random.default_rng(seed)
        self.outside_mean = outside_mean
        self.reset()

    def reset(self):
        self.t = 0
        self.T = np.full(self.n, 290.0) + self.rng.normal(0, 0.3, self.n)
        self.water = 330.0
        return self._obs(), {}

    def _clock(self):
        minutes = self.t * 5
        hour = (minutes / 60.0) % 24.0
        day = int(minutes // 1440) % 7  # 0 = Sunday here
        weekday = (day + 6) % 7          # Monday = 0 like the competition features
        return hour, weekday

    def _outside(self):
        hour, _ = self._clock()
        return self.outside_mean + 5.0 * math.sin(2 * math.pi * (hour - 9) / 24)

    def _obs(self):
        hour, weekday = self._clock()
        workday = weekday < 5
        now = workday and 6 <= hour < 19
        soon = workday and 4 <= hour < 6
        o = np.zeros(len(self.f))
        lo, hi = self.meta["comfort_temp_window"] if now else self.meta["eco_temp_window"]
        for i, z in enumerate(self.zones):
            o[self.f[f"{z}_zone_air_temperature_sensor"]] = self.T[i]
            o[self.f[f"{z}_zone_air_heating_temperature_setpoint_sensor"]] = lo
            o[self.f[f"{z}_zone_air_cooling_temperature_setpoint_sensor"]] = hi
            o[self.f[f"{z}_supply_air_flowrate_setpoint"]] = 1.0
        for k in range(len(self.meta["temp_indices"])):
            o[self.f[f"ahs_ahu_{k + 1}_outside_air_temperature_sensor"]] = self._outside()
        o[self.f["hws_supply_water_temperature_sensor"]] = self.water
        o[self.f["comfort_mode_now"]] = float(now)
        o[self.f["comfort_mode_soon"]] = float(soon)
        o[self.f["num_occupants"]] = 10.0 if now and 8 <= hour < 17 else 0.0
        o[self.f["hod_sin_000"]] = math.sin(2 * math.pi * hour / 24)
        o[self.f["hod_cos_000"]] = math.cos(2 * math.pi * hour / 24)
        o[self.f["dow_sin_000"]] = math.sin(2 * math.pi * weekday / 7)
        o[self.f["dow_cos_000"]] = math.cos(2 * math.pi * weekday / 7)
        return o

    def step(self, action):
        cont = np.asarray(action["continuous_action"], dtype=float)
        za = self.meta["zone_action_indices"]
        valve = np.array([(cont[za[z]["reheat_valve_percentage_command"]] + 1) / 2 for z in self.zones])
        damper = np.array([(cont[za[z]["supply_air_damper_percentage_command"]] + 1) / 2 for z in self.zones])
        water_sp = 310 + (cont[self.meta["water_indices"][0]] + 1) / 2 * 40
        self.water += 0.2 * (water_sp - self.water)
        heat = 0.25 * valve * max(self.water - 300.0, 0.0) / 30.0
        self.T += 0.02 * (self._outside() - self.T) + heat - 0.05 * damper + self.rng.normal(0, 0.02, self.n)
        hour, weekday = self._clock()
        now = weekday < 5 and 6 <= hour < 19
        lo, hi = self.meta["comfort_temp_window"]
        comfort = np.mean(np.maximum(lo - self.T, 0) + np.maximum(self.T - hi, 0)) if now else 0.0
        energy = 0.002 * np.sum(valve) * (self.water - 290) / 40 + 0.001 * np.sum(damper)
        reward = -(0.6 * comfort + 0.4 * energy) * 0.01
        self.t += 1
        return self._obs(), float(reward), False, False, {}
