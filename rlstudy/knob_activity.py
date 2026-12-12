"""How often does each HBD knob actually change the actions? (pre-flight for chapter 8)

For each scenario, sb13 (u = 0) drives the building; alongside it, one shadow policy per (knob, sign) holds a
constant u = +-1 on that knob only and is fed the same observations. We count the steps where the shadow's action
differs from sb13's. A knob that changes no action over several days cannot be learned.

    python -u rlstudy/knob_activity.py --base hbd_e --days 2 --scenario building_train_8/phoenix_4 --scenario ...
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

from rlstudy.core import DAY, N_ACT, base_class, make_env  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="hbd_e")
    ap.add_argument("--scenario", action="append", required=True)
    ap.add_argument("--days", type=int, default=2)
    ap.add_argument("--offset-days", type=int, default=0)
    a = ap.parse_args()
    for sid in a.scenario:
        t0 = time.time()
        env, meta, spec, ev = make_env(sid, offset_days=a.offset_days)
        cls = base_class(a.base)
        ref = ev.initialize_policy(cls, meta, spec)
        ref.set_u(np.zeros(N_ACT))
        shadows = {}
        for k in range(N_ACT):
            for s in (-1.0, 1.0):
                u = np.zeros(N_ACT)
                u[k] = s
                p = ev.initialize_policy(cls, meta, spec)
                p.set_u(u)
                shadows[(k, s)] = p
        counts = {key: 0 for key in shadows}
        obs, _ = env.reset()
        n = 0
        for _ in range(a.days * DAY):
            ar = ev.validate_action(ev.get_policy_action(ref, obs), spec)
            for key, p in shadows.items():
                aa = ev.validate_action(ev.get_policy_action(p, obs), spec)
                if np.any(aa["continuous_action"] != ar["continuous_action"]) or np.any(
                        aa["discrete_action"] != ar["discrete_action"]):
                    counts[key] += 1
            obs, _, te, tr, _ = env.step(ar)
            n += 1
            if te or tr:
                break
        cells = "  ".join(f"u{k}{'+' if s > 0 else '-'}={c}" for (k, s), c in counts.items())
        print(f"[activity] {a.base} {sid} offset={a.offset_days}d {n} steps ({time.time() - t0:.0f}s): {cells}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
