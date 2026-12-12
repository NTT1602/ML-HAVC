"""Check that Alex Chilton's residual policy on our ApexFloor with ZERO heads is exactly ApexCrown (so an untrained
residual = the base, as in his zt setups), and time one step of each.

    python -u rl/alexapex_equiv.py [--ckpt runs/alexft/init_ft258k_zerohead.pt] [--steps 300]
"""
import argparse
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "runs" / "alexft" / "root"
KIT = REPO / "sims" / "corrected"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=REPO / "runs" / "alexft" / "init_ft258k_zerohead.pt")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--scenario", default="building_hold_003/fairbanks_g1")
    a = ap.parse_args()
    a.ckpt = a.ckpt.resolve()
    os.environ["SB_KIT"] = str(KIT)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(REPO))
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import sbrl
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
    from skynet.policy import SkynetPolicy, load
    from policies.ext_apex_crown import ApexCrownPolicy

    b, w = a.scenario.split("/")
    E, env, meta, spec, _ = sbrl.make_base(str(KIT / "smart_buildings" / "training_scenarios" / b), w)
    net, params, scale, latch = load(str(a.ckpt))
    assert params["controller"] == "apex", params
    pol = SkynetPolicy(meta, spec, net, params, scale, PIDWaterResetPolicy, E.validate_action, latch)
    ref = ApexCrownPolicy(meta, spec)
    obs, _ = env.reset()
    worst, ndiff, tp, tr = 0.0, 0, 0.0, 0.0
    for _ in range(a.steps):
        t0 = time.time(); pa = pol.get_action(obs); t1 = time.time()
        ra = E.validate_action(ref.get_action(obs), spec); t2 = time.time()
        tp += t1 - t0; tr += t2 - t1
        d = float(np.max(np.abs(pa["continuous_action"] - ra["continuous_action"])))
        dd = int(np.sum(pa["discrete_action"] != ra["discrete_action"]))
        worst = max(worst, d); ndiff += int(d > 0 or dd > 0)
        obs, *_ = env.step(pa)
    print(f"{a.scenario}: {a.steps} steps, steps with any difference {ndiff}, worst |cont diff| {worst:.3e}; "
          f"ms/step residual-policy {1000 * tp / a.steps:.1f}, ApexCrown alone {1000 * tr / a.steps:.1f}")
    print("EQUIVALENT" if ndiff == 0 else "DIFFERENT")


if __name__ == "__main__":
    main()
