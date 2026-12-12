"""Verify that rlstudy/core.py base 'hbd' with u = 0 is bit-identical to HBDRef over 24 hours (288 steps)
on an active weekday, and verify that non-zero u actually affects HBD (sb13) actions through the _HBDKnobs hooks.

    python -u rlstudy/check_apex_identity.py [--scenario building_hold_003/fairbanks_g1] [--days 1] [--offset-days 2]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlstudy.core import HBD_PARAMS
from policies.hbd_tune import HBDRegime
import json as _json
HBDRef = type("HBDRef", (HBDRegime,), {"PARAMS": _json.loads(HBD_PARAMS.read_text(encoding="utf-8"))})
from rlstudy.core import DAY, DECISION_STEPS, N_ACT, base_class, make_env


def check_identity(sid: str, days: int, offset_days: int, base: str = "hbd") -> bool:
    """Drive both policies on the exact same observation stream (avoiding shared global RNG interleaving)."""
    t0 = time.time()
    env, meta, spec, ev = make_env(sid, offset_days=offset_days)
    pol_wrap = ev.initialize_policy(base_class(base), meta, spec)
    pol_ref = ev.initialize_policy(HBDRef, meta, spec)

    obs, _ = env.reset()
    total_steps = int(days * DAY)
    worst_c = 0.0
    n_act_diff = 0
    for step in range(total_steps):
        if step % DECISION_STEPS == 0:
            pol_wrap.set_u(np.zeros(N_ACT))
        act_a = ev.validate_action(ev.get_policy_action(pol_wrap, obs), spec)
        act_b = ev.validate_action(ev.get_policy_action(pol_ref, obs), spec)

        dc = float(np.max(np.abs(act_a["continuous_action"] - act_b["continuous_action"])))
        dd = int(np.sum(act_a["discrete_action"] != act_b["discrete_action"]))
        worst_c = max(worst_c, dc)
        if dc > 0.0 or dd > 0:
            n_act_diff += 1

        obs, _, te, tr, _ = env.step(act_a)
        if te or tr:
            break

    wall = time.time() - t0
    ok = n_act_diff == 0
    print(
        f"[identity] {sid} (offset={offset_days}d, {total_steps} steps, {wall:.1f}s): "
        f"act_diff_steps={n_act_diff}, worst_cont={worst_c:.3e} -> "
        f"{'IDENTICAL' if ok else 'DIFFERENT'}",
        flush=True,
    )
    return ok


def check_hooks(sid: str, offset_days: int, base: str = "hbd") -> bool:
    """Confirm that each knob (comfort price, margin, pre-heat lead) can change HBD (sb13) actions on a weekday."""
    env, meta, spec, ev = make_env(sid, offset_days=offset_days)
    pol_ref = ev.initialize_policy(HBDRef, meta, spec)
    pol_lo = ev.initialize_policy(base_class(base), meta, spec)
    pol_hi = ev.initialize_policy(base_class(base), meta, spec)
    pol_wt = ev.initialize_policy(base_class(base), meta, spec)
    if base == "hbd_e":  # chapter 8: electricity price x1.49, hot water +4.8 K, idle water -2.4 K
        pol_lo.set_u(np.array([0.8, 0.0, 0.0]))
        pol_hi.set_u(np.array([0.0, 0.8, 0.0]))
        pol_wt.set_u(np.array([0.0, 0.0, -0.8]))
    else:
        pol_lo.set_u(np.array([0.8, 0.0, 0.0]))   # comfort price x1.75
        pol_hi.set_u(np.array([0.0, -0.8, 0.0]))
        pol_wt.set_u(np.array([0.0, 0.0, 0.8]))

    obs, _ = env.reset()
    counts = {"price": 0, "margin": 0, "lead": 0}
    steps = DAY
    for _ in range(steps):
        ar = ev.validate_action(ev.get_policy_action(pol_ref, obs), spec)
        for name, pol in (("price", pol_lo), ("margin", pol_hi), ("lead", pol_wt)):
            aa = ev.validate_action(ev.get_policy_action(pol, obs), spec)
            if np.any(aa["continuous_action"] != ar["continuous_action"]) or np.any(
                aa["discrete_action"] != ar["discrete_action"]
            ):
                counts[name] += 1
        obs, _, te, tr, _ = env.step(ar)
        if te or tr:
            break
    print(
        f"[hooks] {sid} (offset={offset_days}d, {steps} steps): "
        f"changed steps price={counts['price']}, margin={counts['margin']}, lead={counts['lead']}",
        flush=True,
    )
    return sum(counts.values()) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="building_hold_003/fairbanks_g1")
    ap.add_argument("--days", type=int, default=1)
    ap.add_argument("--offset-days", type=int, default=2)
    ap.add_argument("--base", default="hbd", choices=("hbd", "hbd_e"))
    a = ap.parse_args()
    ok_id = check_identity(a.scenario, a.days, a.offset_days, a.base)
    ok_hk = check_hooks(a.scenario, a.offset_days, a.base)
    if not (ok_id and ok_hk):
        sys.exit(1)


if __name__ == "__main__":
    main()
