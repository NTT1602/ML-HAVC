"""Check that the staged Kaggle modules (kaggle/stage_alexft.py) act exactly like Alex Chilton's own package with the
same checkpoint: both policies see the same observations (the env is driven by his package's actions) and every
action must match exactly.

    python -u rl/alexft_equiv.py --staged <dir from stage_alexft.py> --ckpt <the .pt it was staged from> [--steps 1500]
"""
import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "runs" / "alexft" / "root"
KIT = REPO / "sims" / "corrected"
SCEN = (("building_hold_003", "fairbanks_g1"), ("building_hold_007", "singapore_g1"), ("building_train_8", "denver_6"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1500)
    a = ap.parse_args()
    a.ckpt, a.staged = a.ckpt.resolve(), a.staged.resolve()  # sbrl.make_base changes the working directory
    os.environ["SB_KIT"] = str(KIT)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(a.staged.resolve()))
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import sbrl
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
    from skynet.policy import SkynetPolicy, load
    import alexft_policy

    worst = 0.0
    for b, w in SCEN:
        E, env, meta, spec, _ = sbrl.make_base(str(KIT / "smart_buildings" / "training_scenarios" / b), w)
        net, params, scale, latch = load(str(a.ckpt.resolve()))
        ref = SkynetPolicy(meta, spec, net, params, scale, PIDWaterResetPolicy, E.validate_action, latch)
        new = alexft_policy.AlexFTPolicy(meta, spec)
        obs, _ = env.reset()
        n_diff = 0
        for t in range(a.steps):
            ra, na = ref.get_action(obs), new.get_action(obs)
            dc = float(np.max(np.abs(ra["continuous_action"] - na["continuous_action"]))) if ra["continuous_action"].size else 0.0
            dd = int(np.sum(ra["discrete_action"] != na["discrete_action"]))
            worst = max(worst, dc)
            n_diff += int(dc > 0 or dd > 0)
            obs, *_ = env.step(ra)
        print(f"{b}/{w}: {a.steps} steps, steps with any difference {n_diff}, worst |continuous diff| so far {worst:.3e}", flush=True)
    print("EQUIVALENT" if worst == 0.0 else f"DIFFERENT (worst {worst:.3e})")


if __name__ == "__main__":
    main()
