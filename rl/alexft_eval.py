"""Score Alex Chilton's residual PPO stack (ext/alex_residual_rl, Apache-2.0) on OUR held-out bench (rlstudy EVAL6,
7 days from day 0, the competition's shipped bill), next to pid_water, so it sits on the same scale as the RL story.

    python -u rl/alexft_eval.py --policy pid|rule|rl [--ckpt runs/alexft/root/skynet.pt] [--tag name] [--workers 3] [--set eval6|b8]

  pid   the starter kit's pid_water (sanity check: must reproduce rlstudy's base 0.06391)
  rule  Alex's rule alone (zt_off_all + the CMA constants stored in the checkpoint), no residual
  rl    the rule + the residual net of --ckpt (mean actions)

His code runs from runs/alexft/root (a copy laid out as his package expects). Writes runs/alexft/eval_<tag>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "runs" / "alexft" / "root"
KIT = REPO / "sims" / "corrected"
EVAL6 = ("building_hold_003/fairbanks_g1", "building_hold_000/fairbanks_g1", "building_hold_003/minneapolis_g1",
         "building_hold_000/minneapolis_g1", "building_hold_007/singapore_g1", "building_hold_003/phoenix_g5")
B8 = tuple(f"building_train_8/{w}" for w in ("atlanta_1", "denver_6", "fairbanks_8", "phoenix_4", "singapore_7"))
TRAIN6 = ("building_train_1/fairbanks_1", "building_train_5/fairbanks_5", "building_train_1/denver_7",
          "building_gen_005/fairbanks_g2", "building_gen_010/fairbanks_g4", "building_gen_014/denver_g4")  # in the training pool
SETS = {"eval6": EVAL6, "b8": B8, "train6": TRAIN6}  # b8 = Alex's own held-out building (never in his or our fine-tune pool)
DAY = 288


def _load_ckpt_safe(path):
    """Load checkpoint safely: third-party checkpoints must load with weights_only=True;
    only our own fine-tune checkpoints (under data/skynet or runs/alexft) may fall back."""
    import torch
    from skynet.nets import FlatNets

    p = Path(path).resolve()
    try:
        ck = torch.load(str(p), map_location="cpu", weights_only=True)
    except Exception:
        if "data/skynet" not in p.as_posix():
            raise
        ck = torch.load(str(p), map_location="cpu", weights_only=False)
    net = FlatNets.from_checkpoint(ck)
    net.hold = ck["args"].get("hold", 1)
    return net, ck["params"], ck["args"]["scale"], ck["args"].get("latch", 1)


class _EnsembleNet:
    """Mean-action ensemble of K FlatNets checkpoints (averages mz, ma, mp including switch vote logits)."""

    def __init__(self, nets):
        self.nets = list(nets)
        self.hold = int(getattr(self.nets[0], "hold", 1))

    def __call__(self, zone, zmask, ahu, amask, plant):
        import torch

        mzs, mas, mps, vs = [], [], [], []
        for n in self.nets:
            (mz, ma, mp), v = n(zone, zmask, ahu, amask, plant)
            mzs.append(mz); mas.append(ma); mps.append(mp); vs.append(v)
        k = float(len(self.nets))
        return (sum(mzs) / k, sum(mas) / k, sum(mps) / k), sum(vs) / k


def _task(t):
    try:
        os.environ["SB_KIT"] = str(KIT)
        tmp = Path(os.environ.get("TEMP", "/tmp")) / "alexft_cache"
        os.environ.setdefault("NUMBA_CACHE_DIR", str(tmp / "numba")); os.environ.setdefault("MPLCONFIGDIR", str(tmp / "mpl"))
        sys.path.insert(0, str(ROOT))
        import numpy as np
        import torch
        torch.set_num_threads(1)
        import sbrl
        if t.get("bill") == "honest":  # Alex's training bill: hot-water flow billed at the tank's actual temperature
            sbrl.honest_bill()
        b, w = t["sid"].split("/")
        E, env, meta, spec, pid = sbrl.make_base(str(KIT / "smart_buildings" / "training_scenarios" / b), w)
        if t["policy"] == "pid":
            act = lambda o: E.validate_action(E.get_policy_action(pid, o), spec)  # noqa: E731
        elif t["policy"] == "apex":  # third-party ApexCrown (Rishabh Bafna, Apache-2.0), policies/ext_apex_crown.py
            sys.path.insert(0, str(REPO))
            from policies.ext_apex_crown import ApexCrownPolicy
            ap_ = ApexCrownPolicy(meta, spec)
            act = lambda o: E.validate_action(ap_.get_action(o), spec)  # noqa: E731
        else:
            from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
            from skynet.policy import SkynetPolicy
            if t["policy"] == "rl_ens":
                loaded = [_load_ckpt_safe(c) for c in t["ckpts"]]
                nets, params0, scale0, latch0 = [x[0] for x in loaded], loaded[0][1], loaded[0][2], loaded[0][3]
                hold0 = int(getattr(nets[0], "hold", 1))
                for idx, (ni, pi, si, li) in enumerate(loaded[1:], 1):
                    assert pi.get("controller") == params0.get("controller"), f"ckpt {idx} controller mismatch"
                    assert pi.get("attrs") == params0.get("attrs"), f"ckpt {idx} base attrs mismatch"
                    assert si == scale0 and li == latch0 and int(getattr(ni, "hold", 1)) == hold0, f"ckpt {idx} cfg mismatch"
                net, params, scale, latch = _EnsembleNet(nets), params0, scale0, latch0
            else:
                net, params, scale, latch = _load_ckpt_safe(t["ckpt"])
            if t["policy"] == "rule":
                from skynet.base import make_floor
                fl = make_floor(meta, spec, params, PIDWaterResetPolicy, E.validate_action)
                act = lambda o: fl.finish(*fl.propose(o))  # noqa: E731
            else:
                pol = SkynetPolicy(meta, spec, net, params, scale, PIDWaterResetPolicy, E.validate_action, latch)
                act = pol.get_action
        sys.path.insert(0, str(REPO))
        from rl.sbenv import ComponentTap  # comfort / energy / carbon of each step's own reward computation
        tap = ComponentTap(env)
        comp = np.zeros(3)
        obs, _ = env.reset()
        rs, t0 = [], time.time()
        for _ in range(t["days"] * DAY):
            obs, r, te, tr, _ = env.step(act(obs))
            rs.append(float(r))
            comp += tap.read()
            if te or tr:
                break
        return dict(sid=t["sid"], steps=len(rs), score=-float(np.sum(rs)) / len(rs),
                    comfort=-comp[0] / len(rs), energy=-comp[1] / len(rs), carbon=-comp[2] / len(rs), wall=time.time() - t0)
    except Exception:  # noqa: BLE001
        return dict(sid=t["sid"], error=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["pid", "rule", "rl", "rl_ens", "apex"], required=True)
    ap.add_argument("--ckpt", default=str(ROOT / "skynet.pt"))
    ap.add_argument("--ckpts", default=None, help="comma-separated checkpoints for --policy rl_ens")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--set", choices=sorted(SETS), default="eval6")
    ap.add_argument("--bill", choices=["shipped", "honest"], default="shipped")
    a = ap.parse_args()
    tag = a.tag or a.policy
    a.ckpt = str(Path(a.ckpt).resolve())
    ckpts = [str(Path(c.strip()).resolve()) for c in a.ckpts.split(",") if c.strip()] if a.ckpts else None
    if a.policy == "rl_ens" and not ckpts:
        raise SystemExit("--policy rl_ens requires --ckpts a,b,c")
    tasks = [dict(sid=s, policy=a.policy, ckpt=a.ckpt, ckpts=ckpts, days=a.days, bill=a.bill) for s in SETS[a.set]]
    rows = []
    with get_context("spawn").Pool(a.workers) as pool:
        for r in pool.imap_unordered(_task, tasks):
            if "error" in r:
                print(f"[alexft] {tag} {r['sid']} FAILED\n{r['error']}", flush=True)
                continue
            rows.append(r)
            print(f"[alexft] {tag:<14} {r['sid']:<36} score {r['score']:.5f}  ({r['wall']:.0f}s)", flush=True)
    n = sum(r["steps"] for r in rows)
    pooled = sum(r["score"] * r["steps"] for r in rows) / max(n, 1)
    out = dict(tag=tag, set=a.set, bill=a.bill, policy=a.policy, ckpt=a.ckpt, days=a.days, score=pooled, rows=rows)
    if ckpts:
        out["ckpts"] = ckpts
    (REPO / "runs" / "alexft").mkdir(parents=True, exist_ok=True)
    (REPO / "runs" / "alexft" / f"eval_{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[alexft] {tag}: pooled score {pooled:.5f} over {len(rows)} scenarios", flush=True)


if __name__ == "__main__":
    main()
