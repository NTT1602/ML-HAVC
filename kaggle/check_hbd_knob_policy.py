#!/usr/bin/env python3
"""Parity check for the packaged policy: policies/rl_hbd_knobs.HBDKnobsRL (what the notebook runs) must give the
same actions, step for step, as the research path rlstudy.core (base class + Featurizer + Context, hour
boundaries of core.Building) driven by the same exported actor, on the same observation stream.

    python kaggle/check_hbd_knob_policy.py [--scenario building_hold_003/fairbanks_g1] [--days 2]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from policies.rl_hbd_knobs import Actor, HBDKnobsRL  # noqa: E402
from policies.rl_hbd_knobs_weights import WEIGHTS  # noqa: E402
from rlstudy import core  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="building_hold_003/fairbanks_g1")
    ap.add_argument("--days", type=int, default=2)
    ap.add_argument("--offset-days", type=int, default=2)
    a = ap.parse_args()
    if not WEIGHTS:
        raise SystemExit("policies/rl_hbd_knobs_weights.py has no actor (WEIGHTS = None)")
    base = {"comfort": "hbd", "energy": "hbd_e"}[WEIGHTS["knobs"]]
    t0 = time.time()
    env, meta, spec, ev = core.make_env(a.scenario, offset_days=a.offset_days)
    pkg = ev.initialize_policy(HBDKnobsRL, meta, spec)
    ref = ev.initialize_policy(core.base_class(base), meta, spec)
    actor = Actor(WEIGHTS)
    feat = core.Featurizer(meta)
    ctx = core.Context(feat.low) if WEIGHTS["context"] else None
    prev_u = np.zeros(core.N_ACT)

    obs, _ = env.reset()
    n_diff, worst, us = 0, 0.0, []
    for step in range(a.days * core.DAY):
        if step % core.DECISION_STEPS == 0:  # rlstudy.core.Building.hour
            if ctx is not None and step > 0:
                ctx.update(feat(obs, prev_u))
            f = feat(obs, prev_u)
            if ctx is not None:
                f = np.nan_to_num(np.clip(np.concatenate([f, ctx.vector()]), -20.0, 20.0)).astype(np.float32)
            u = np.clip(np.nan_to_num(np.asarray(actor(f), dtype=float).reshape(-1)[:core.N_ACT]), -1.0, 1.0)
            ref.set_u(u)
            prev_u = u
            us.append(u)
        a_ref = ev.validate_action(ev.get_policy_action(ref, obs), spec)
        a_pkg = ev.validate_action(ev.get_policy_action(pkg, obs), spec)
        dc = float(np.max(np.abs(a_ref["continuous_action"] - a_pkg["continuous_action"])))
        dd = int(np.sum(a_ref["discrete_action"] != a_pkg["discrete_action"]))
        worst = max(worst, dc)
        n_diff += int(dc > 0.0 or dd > 0)
        obs, _, te, tr, _ = env.step(a_ref)
        if te or tr:
            break
    us = np.array(us)
    ok = n_diff == 0 and getattr(pkg, "rl_failures", 0) == 0
    print(f"[parity] {a.scenario} knobs={WEIGHTS['knobs']} {step + 1} steps ({time.time() - t0:.0f}s): "
          f"act_diff_steps={n_diff}, worst_cont={worst:.2e}, rl_failures={pkg.rl_failures}, "
          f"mean|u|={np.abs(us).mean(axis=0).round(3).tolist()} -> {'IDENTICAL' if ok else 'DIFFERENT'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
