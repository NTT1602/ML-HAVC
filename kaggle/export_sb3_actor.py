#!/usr/bin/env python3
"""Export the deterministic actor of a locally trained SB3 SAC checkpoint to the numpy format of the
end-to-end scoring code (kaggle/e2e/e2e_core.NumpyActor), and check that both give the same u.

    python kaggle/export_sb3_actor.py runs/rlstudy/story/ch4_prefill/sac_s0/ckpt_008000.zip \
        --out kaggle/packaged/ch4_prefill_s0_8000.npz

The check feeds the exported actor and SB3's own `predict(deterministic=True)` (what the research
evaluation in rlstudy uses) with (a) every hourly feature vector recorded in the run's held-out
trace, if present, and (b) random feature vectors, and reports the largest |u| difference.
Only our own checkpoints are loaded (SB3's loader unpickles parts of the zip).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "e2e"))
import e2e_core  # noqa: E402


def sac_actor_arrays(model) -> dict:
    actor = model.policy.actor
    lin = [m for m in actor.latent_pi if m.__class__.__name__ == "Linear"]
    acts = [m.__class__.__name__ for m in actor.latent_pi if m.__class__.__name__ != "Linear"]
    if len(lin) != 2 or any(a != "ReLU" for a in acts):
        raise SystemExit(f"unexpected actor layout {actor.latent_pi}")
    if actor.features_extractor.__class__.__name__ != "FlattenExtractor":
        raise SystemExit(f"unexpected features extractor {actor.features_extractor}")
    t = lambda x: x.detach().cpu().numpy().astype(np.float64)  # noqa: E731
    return dict(w0=t(lin[0].weight), b0=t(lin[0].bias), w1=t(lin[1].weight), b1=t(lin[1].bias),
                w_mu=t(actor.mu.weight), b_mu=t(actor.mu.bias))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    import torch
    from stable_baselines3 import SAC

    torch.set_num_threads(1)
    model = SAC.load(str(a.ckpt), device="cpu")
    space = model.action_space
    if space.shape != (e2e_core.N_ACT,) or not (np.all(space.low == -1) and np.all(space.high == 1)):
        raise SystemExit(f"action space {space} is not [-1, 1]^{e2e_core.N_ACT}")
    if model.observation_space.shape != (e2e_core.N_FEAT,):
        raise SystemExit(f"observation space {model.observation_space} is not {e2e_core.N_FEAT} features")
    arrays = sac_actor_arrays(model)
    actor = e2e_core.NumpyActor(arrays)

    feats = []
    run = a.ckpt.parent
    trace = run / "trace_last_d7.json"
    if trace.exists():
        feats += [h["f"] for r in json.loads(trace.read_text(encoding="utf-8")) for h in r["hours"]]
    n_trace = len(feats)
    rng = np.random.default_rng(0)
    feats += list(rng.normal(0.0, 2.0, size=(2000, e2e_core.N_FEAT)))
    diffs = [np.abs(actor(f) - model.predict(np.asarray(f, np.float32), deterministic=True)[0]).max() for f in feats]
    worst = float(np.max(diffs))
    print(f"checked {len(feats)} feature vectors ({n_trace} from the held-out trace): max |u diff| {worst:.2e}"
          f" (= {worst * 4:.1e} K on a band edge)")
    if worst > 1e-4:
        raise SystemExit("exported actor disagrees with SB3")

    cfg = json.loads((run / "config.json").read_text(encoding="utf-8")) if (run / "config.json").exists() else {}
    meta = dict(source="local SB3 SAC checkpoint", ckpt=str(a.ckpt).replace("\\", "/"),
                ckpt_sha256=hashlib.sha256(a.ckpt.read_bytes()).hexdigest(), max_abs_u_diff=worst,
                config={k: cfg.get(k) for k in ("base", "algo", "steps", "n_envs", "seed", "resample_days", "prefill",
                                                "comfort_budget", "note")})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, meta=np.array(json.dumps(meta)), **{k: arrays[k] for k in e2e_core.ACTOR_KEYS})
    back = e2e_core.NumpyActor.load(a.out)
    assert all(np.array_equal(back(f), actor(f)) for f in feats[:50])
    print(f"wrote {a.out} ({a.out.stat().st_size} bytes) sha256 {hashlib.sha256(a.out.read_bytes()).hexdigest()}")
    print(json.dumps(meta["config"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
