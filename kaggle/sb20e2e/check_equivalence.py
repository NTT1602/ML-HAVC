#!/usr/bin/env python3
"""SB20Policy == the shipped controllers, action for action, on the competition simulator.

  SB20Policy(params={})            vs policies/hbd_super_v3.py:HBDSuperV3        (sb19)
  SB20Policy(params=sb20 values)   vs policies/hbd_super_v4_final.py:HBDSuperV4Final (sb20)

Both policies see the same observations (the first one's actions drive the simulator).
Usage: python kaggle/sb20e2e/check_equivalence.py --mount ../../comp_data [--steps 1152]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "policies")]

import sb20_tune  # noqa: E402

SB20 = {
    "margin_floor": 0.02618846105442268,
    "MARGIN_SIGMA": 1.1215730209530355,
    "COMFORT_W_PER_K": 32345.48842476619,
    "DISTURBANCE_RATE": 0.8645568331520267,
    "HOT_WATER_ACTIVE": 316.1657758366076,
    "LEAD_MIN_HOURS": 0.5826809413625837,
    "bayes_tier2_p_heat": 0.9956557654594661,
    "deep_cold_preheat": True,
    "deep_cold_out_c": -9.0,
    "deep_cold_gap_k": 10.0,
}


def compare(sid: str, steps: int, params: dict, ref_cls) -> tuple[float, int, float]:
    from sb20_policy import SB20Policy

    ev = sb20_tune._W["evaluate"]
    config = Path(sb20_tune._W["mount"]) / "smart_buildings" / "training_scenarios" / sid / "config.gin"
    env = ev.load_hybrid_environment(config)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, config.parent)
    spec = env.action_spec()
    a_pol, b_pol = SB20Policy(meta, spec, params=params), ref_cls(meta, spec)
    obs, _ = env.reset()
    worst, ddiff = 0.0, 0
    t0 = time.time()
    for _ in range(steps):
        a = ev.validate_action(a_pol.get_action(obs), spec)
        b = ev.validate_action(b_pol.get_action(obs), spec)
        worst = max(worst, float(np.max(np.abs(np.asarray(a["continuous_action"]) - np.asarray(b["continuous_action"])))))
        ddiff += int(np.sum(np.asarray(a["discrete_action"]) != np.asarray(b["discrete_action"])))
        obs, *_ = env.step(a)
    return worst, ddiff, (time.time() - t0) / steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mount", required=True)
    ap.add_argument("--steps", type=int, default=1152)
    args = ap.parse_args()
    sb20_tune.worker_init(str(Path(args.mount).resolve()), True)
    print("fastpatch:", len(sb20_tune._W["patched"]), "patches", flush=True)
    from hbd_super_v3 import HBDSuperV3
    from hbd_super_v4_final import HBDSuperV4Final
    ok = True
    for sid in ("building_train_8/fairbanks_8", "building_train_1/phoenix_5"):
        for name, params, ref in (("sb19", {}, HBDSuperV3), ("sb20", SB20, HBDSuperV4Final)):
            worst, dd, sps = compare(sid, args.steps, params, ref)
            good = worst == 0.0 and dd == 0
            ok &= good
            print(f"{sid:<30} {name}: max|cont diff|={worst:.3g} discrete diffs={dd} "
                  f"({sps * 1000:.0f} ms per step, both policies + sim) {'OK' if good else 'MISMATCH'}", flush=True)
    print("ALL IDENTICAL" if ok else "MISMATCH FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
