#!/usr/bin/env python3
"""Export the deterministic actor of a local SB3 SAC checkpoint trained on HBD knobs (rlstudy chapters 7 / 8)
to policies/rl_hbd_knobs_weights.py (pure Python lists, read by policies/rl_hbd_knobs.py), and check it.

    python kaggle/export_hbd_knob_actor.py runs/rlstudy/ch7_hbdknobs/sac_s0/ckpt_008000.zip
    python kaggle/export_hbd_knob_actor.py runs/rlstudy/ch8_energyknobs/sac_s0/ckpt_008000.zip

Checks: (a) the exported numpy actor (policies/rl_hbd_knobs.Actor) against SB3's predict(deterministic=True) on
every hourly feature vector of the run's held-out trace (if present) and on 2000 random vectors; (b) the module
written to disk round-trips. A copy is also kept in kaggle/packaged/. Only our own checkpoints are loaded
(SB3's loader unpickles parts of the zip).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "kaggle"))
from export_sb3_actor import sac_actor_arrays  # noqa: E402

KNOBS = {"hbd": "comfort", "hbd_e": "energy"}


def write_module(path: Path, weights: dict, meta: dict) -> None:
    lines = ['"""Actor weights for policies/rl_hbd_knobs.py -- written by kaggle/export_hbd_knob_actor.py, do not edit.',
             "", f"source: {meta['ckpt']} (sha256 {meta['ckpt_sha256']})",
             f"config: {json.dumps(meta['config'])}",
             f"max |u - SB3 u| at export: {meta['max_abs_u_diff']:.2e}", '"""', "", "WEIGHTS = {"]
    lines.append(f"    'knobs': {weights['knobs']!r},")
    lines.append(f"    'context': {weights['context']!r},")
    for k in ("w0", "b0", "w1", "b1", "w_mu", "b_mu"):
        lines.append(f"    {k!r}: {np.asarray(weights[k], dtype=np.float64).tolist()!r},")  # repr(float) round-trips exactly
    lines.append("}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--module", type=Path, default=ROOT / "policies" / "rl_hbd_knobs_weights.py")
    a = ap.parse_args(argv)
    import torch
    from stable_baselines3 import SAC

    torch.set_num_threads(1)
    run = a.ckpt.parent
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    if cfg.get("base") not in KNOBS:
        raise SystemExit(f"run base {cfg.get('base')!r} is not an HBD-knob base {sorted(KNOBS)}")
    context = bool(cfg.get("context"))
    model = SAC.load(str(a.ckpt), device="cpu")
    n_in = 18 + (3 if context else 0)
    if model.observation_space.shape != (n_in,) or model.action_space.shape != (3,):
        raise SystemExit(f"spaces {model.observation_space} / {model.action_space} do not fit {n_in} -> 3")
    if not (np.all(model.action_space.low == -1) and np.all(model.action_space.high == 1)):
        raise SystemExit("action space is not [-1, 1]^3")

    from policies.rl_hbd_knobs import Actor
    weights = dict(sac_actor_arrays(model), knobs=KNOBS[cfg["base"]], context=context)
    actor = Actor(weights)

    feats = []
    for tr in sorted(run.glob("trace_last_d7*.json")):
        feats += [h["f"] for r in json.loads(tr.read_text(encoding="utf-8")) for h in r["hours"]]
    n_trace = len(feats)
    rng = np.random.default_rng(0)
    feats += list(rng.normal(0.0, 2.0, size=(2000, n_in)))
    worst = max(float(np.abs(actor(f) - model.predict(np.asarray(f, np.float32), deterministic=True)[0]).max())
                for f in feats)
    print(f"checked {len(feats)} feature vectors ({n_trace} from held-out traces): max |u diff| {worst:.2e}")
    if worst > 1e-4:
        raise SystemExit("exported actor disagrees with SB3")

    meta = dict(ckpt=str(a.ckpt).replace("\\", "/"), ckpt_sha256=hashlib.sha256(a.ckpt.read_bytes()).hexdigest(),
                max_abs_u_diff=worst,
                config={k: cfg.get(k) for k in ("base", "algo", "steps", "n_envs", "seed", "resample_days", "prefill",
                                                "context", "hold_b8", "note")})
    write_module(a.module, weights, meta)
    ns: dict = {}
    exec(compile(a.module.read_text(encoding="utf-8"), str(a.module), "exec"), ns)  # our own generated file
    back = Actor(ns["WEIGHTS"])
    assert all(np.array_equal(back(f), actor(f)) for f in feats[:200]), "module round-trip changed the actor"
    keep = ROOT / "kaggle" / "packaged" / f"rl_hbd_knobs_weights_{run.parent.name}_{run.name}_{a.ckpt.stem}.py"
    keep.parent.mkdir(parents=True, exist_ok=True)
    keep.write_text(a.module.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"wrote {a.module} (+ copy {keep.name}), knobs={weights['knobs']}, context={context}")
    print(json.dumps(meta["config"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
