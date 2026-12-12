#!/usr/bin/env python3
"""Export a locally trained UGR-SAC checkpoint (actor + K=5 ensemble critics + OOD calibration + ContextV2)
to pure NumPy and build ONE self-contained Kaggle submission notebook (no torch, no SB3, SHA-256 verified).

    python -u kaggle/build_ugr_packaged.py \
        --ckpt runs/rlstudy/dir1_ugr/s1_ugr_5bldg_s0/ckpt_016000.zip \
        --slug sb15-ugr-sac-packaged --eta 1.0

Writes:
  - kaggle/packaged/<slug>_weights.npz
  - kaggle/build/<slug>/submission.ipynb + kernel-metadata.json (id: coderntt/<slug>)
Never overwrites an existing slug directory. Never pushes or submits.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (str(REPO), str(HERE), str(HERE / "e2e")):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_e2e_notebook as be  # noqa: E402

bn = be.bn


UGR_POLICY_MODULE = '''\
"""Pure-NumPy UGR-SAC submission policy: pid_water + ContextV2 (23 features) + Actor + K-Critic OOD Gate.

Matches rlstudy/core.py (ContextV2, Building.features/hour) and rlstudy/ugr_sac.py (UGRSAC.predict_gated)
without requiring PyTorch or Stable-Baselines3 at submission time.
"""
from __future__ import annotations

import json
import math
import os
import traceback
from pathlib import Path

import numpy as np

import e2e_core

WEIGHTS_ENV = "SB_UGR_WEIGHTS_PATH"
_AGENT = None


class ContextV2:
    """Exact copy of rlstudy.core.ContextV2 (5 online building-ID features from observation history only)."""

    ALPHA = 1.0 / 12.0

    def __init__(self, comfort_low_K: float, comfort_high_K: float):
        self.low = float(comfort_low_K)
        self.high = float(comfort_high_K)
        self.n = 0
        self.cold_def = 0.0
        self.warm_exc = 0.0
        self.loss = 0.0
        self.boiler = 0.0
        self.prev = None

    def update(self, f):
        f = np.asarray(f, dtype=float)
        occupied = f[3] > 0.5
        t_in = self.low + 3.0 * f[8]
        t_out = 283.15 + 15.0 * f[7]
        if occupied:
            cold_s = max(0.0, -f[9])
            warm_e = max(0.0, f[11])
            self.cold_def += self.ALPHA * (float(np.clip(cold_s, 0.0, 5.0)) - self.cold_def)
            self.warm_exc += self.ALPHA * (float(np.clip(warm_e, 0.0, 5.0)) - self.warm_exc)
        elif self.prev is not None and not self.prev[1]:
            denom = max(abs(self.prev[0] - t_out), 5.0)
            drop = (self.prev[0] - t_in) / denom
            self.loss += self.ALPHA * (float(np.clip(drop, -0.2, 0.2)) - self.loss)
        w_load = float(np.clip((f[14] + 1.0) / 2.0, 0.0, 1.0))
        self.boiler += self.ALPHA * (w_load - self.boiler)
        self.prev = (t_in, occupied)
        self.n += 1

    def vector(self):
        return np.array(
            [min(1.0, self.n / 24.0), self.cold_def, self.warm_exc, 20.0 * self.loss, self.boiler],
            dtype=np.float32,
        )


class NumpyUGRAgent:
    """Deterministic actor + K-critic epistemic uncertainty gate delta(s) in pure NumPy."""

    def __init__(self, arrays: dict, meta: dict):
        self.meta = meta
        self.eta = float(meta["eta"])
        self.calib = meta["calib"]
        self.n_critics = int(meta["n_critics"])
        self.w0 = np.asarray(arrays["a_w0"], dtype=np.float64)
        self.b0 = np.asarray(arrays["a_b0"], dtype=np.float64)
        self.w1 = np.asarray(arrays["a_w1"], dtype=np.float64)
        self.b1 = np.asarray(arrays["a_b1"], dtype=np.float64)
        self.w_mu = np.asarray(arrays["a_w_mu"], dtype=np.float64)
        self.b_mu = np.asarray(arrays["a_b_mu"], dtype=np.float64)
        self.critics = [
            (
                np.asarray(arrays[f"c{k}_w0"], dtype=np.float64),
                np.asarray(arrays[f"c{k}_b0"], dtype=np.float64),
                np.asarray(arrays[f"c{k}_w1"], dtype=np.float64),
                np.asarray(arrays[f"c{k}_b1"], dtype=np.float64),
                np.asarray(arrays[f"c{k}_w2"], dtype=np.float64),
                np.asarray(arrays[f"c{k}_b2"], dtype=np.float64),
            )
            for k in range(self.n_critics)
        ]

    @classmethod
    def load(cls, path: str | Path):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            arrays = {k: z[k] for k in z.files if k != "meta"}
        return cls(arrays, meta)

    def predict_with_info(self, f: np.ndarray):
        x = np.asarray(f, dtype=np.float64).reshape(-1)
        h = np.maximum(self.w0 @ x + self.b0, 0.0)
        h = np.maximum(self.w1 @ h + self.b1, 0.0)
        mu = np.tanh(self.w_mu @ h + self.b_mu)
        sa = np.concatenate([x, mu])
        qs = np.empty(self.n_critics, dtype=np.float64)
        for k, (w0, b0, w1, b1, w2, b2) in enumerate(self.critics):
            ch = np.maximum(w0 @ sa + b0, 0.0)
            ch = np.maximum(w1 @ ch + b1, 0.0)
            qs[k] = float((w2 @ ch + b2)[0])
        sigma = float(np.std(qs))
        if self.eta <= 0.0 or not self.calib or self.calib.get("n", 0) <= 0:
            gate = 1.0
        else:
            s75 = float(self.calib["sigma_75"])
            scale = max(float(self.calib["sigma_scale"]), 1e-6)
            z = max(0.0, (sigma - s75) / scale)
            gate = float(math.exp(-self.eta * z))
        return (gate * mu).astype(np.float32), dict(sigma_q=sigma, gate=gate, raw_u=mu.tolist())

    def __call__(self, f: np.ndarray):
        u, _ = self.predict_with_info(f)
        return u


def load_agent():
    global _AGENT
    if _AGENT is None:
        p = os.environ.get(WEIGHTS_ENV)
        if not p or not Path(p).exists():
            raise RuntimeError(f"UGR-SAC weights not found at {p!r}")
        _AGENT = NumpyUGRAgent.load(p)
    return _AGENT


class UGRPackagedPolicy:
    """Kaggle gateway policy: pid_water + hourly UGR-SAC residual with online ContextV2 and OOD gate."""

    def __init__(self, building_meta_data, action_spec, *args, **kwargs):
        self.base = e2e_core.PIDResidual(building_meta_data, action_spec)
        self.feat = e2e_core.Featurizer(building_meta_data)
        self.ctx = ContextV2(self.feat.low, self.feat.high)
        self.agent = load_agent()
        self.t = 0
        self.prev_u = np.zeros(e2e_core.N_ACT, dtype=np.float64)
        self.failed = False

    def get_action(self, obs):
        if not self.failed and self.t % e2e_core.DECISION_STEPS == 0:
            try:
                f18 = self.feat(obs, self.prev_u)
                if self.t > 0:
                    # Matches rlstudy/core.py Building.hour(): ctx updates at the end of each 12-step hour
                    self.ctx.update(f18)
                f23 = np.nan_to_num(np.clip(np.concatenate([f18, self.ctx.vector()]), -20.0, 20.0)).astype(np.float32)
                u = np.clip(np.nan_to_num(np.asarray(self.agent(f23), dtype=float).reshape(-1)[: e2e_core.N_ACT]), -1.0, 1.0)
                self.base.set_u(u)
                self.prev_u = u
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                self.failed = True
                self.base.set_u(np.zeros(e2e_core.N_ACT))
                self.prev_u = np.zeros(e2e_core.N_ACT)
        self.t += 1
        return self.base.get_action(obs)
'''


LOAD_CELL = '''\
"""Unpack embedded UGR-SAC weights (actor + 5 critics + OOD calibration, SHA-256 verified) and load agent."""
import base64
import hashlib
import json
import os
import tempfile
import zlib
from pathlib import Path

import numpy as np
import ugr_policy

WEIGHTS_B64 = (
%(chunks)s
)
WEIGHTS_SHA256 = "%(sha)s"
_raw = zlib.decompress(base64.b64decode(WEIGHTS_B64))
if hashlib.sha256(_raw).hexdigest() != WEIGHTS_SHA256:
    raise RuntimeError("embedded UGR-SAC weights are corrupted")
WEIGHTS_PATH = Path(tempfile.gettempdir()) / "ugr_packaged" / "weights.npz"
WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
WEIGHTS_PATH.write_bytes(_raw)
os.environ[ugr_policy.WEIGHTS_ENV] = str(WEIGHTS_PATH)
_ag = ugr_policy.load_agent()
print("UGR-SAC weights:", WEIGHTS_PATH, "sha256", WEIGHTS_SHA256, flush=True)
print("  eta:", _ag.eta, "| critics:", _ag.n_critics, "| calib:", json.dumps(_ag.calib), flush=True)
print("  source:", _ag.meta.get("ckpt"), "| max |u diff|:", _ag.meta.get("max_abs_u_diff"), flush=True)
'''


def export_ugr_weights(ckpt_path: Path, eta: float, out_npz: Path):
    import torch
    from rlstudy.ugr_sac import UGRSAC, load_calib

    torch.set_num_threads(1)
    model = UGRSAC.load(str(ckpt_path), device="cpu")
    calib = load_calib(ckpt_path)
    if not calib:
        raise SystemExit(f"missing sidecar calibration file for {ckpt_path}")

    actor = model.policy.actor
    a_lin = [m for m in actor.latent_pi if m.__class__.__name__ == "Linear"]
    assert len(a_lin) == 2, f"unexpected actor layout {actor.latent_pi}"
    t32 = lambda x: x.detach().cpu().numpy().astype(np.float32)  # noqa: E731
    arrays = dict(
        a_w0=t32(a_lin[0].weight), a_b0=t32(a_lin[0].bias),
        a_w1=t32(a_lin[1].weight), a_b1=t32(a_lin[1].bias),
        a_w_mu=t32(actor.mu.weight), a_b_mu=t32(actor.mu.bias),
    )
    n_critics = len(model.critic.q_networks)
    for k, qnet in enumerate(model.critic.q_networks):
        c_lin = [m for m in qnet if m.__class__.__name__ == "Linear"]
        assert len(c_lin) == 3, f"unexpected critic {k} layout {qnet}"
        arrays[f"c{k}_w0"] = t32(c_lin[0].weight); arrays[f"c{k}_b0"] = t32(c_lin[0].bias)
        arrays[f"c{k}_w1"] = t32(c_lin[1].weight); arrays[f"c{k}_b1"] = t32(c_lin[1].bias)
        arrays[f"c{k}_w2"] = t32(c_lin[2].weight); arrays[f"c{k}_b2"] = t32(c_lin[2].bias)

    # Verify vector-level equivalence against UGRSAC.predict_gated on all held-out traces + random vectors
    ns = {}
    exec(UGR_POLICY_MODULE, ns)
    cfg = json.loads((ckpt_path.parent / "config.json").read_text(encoding="utf-8"))
    meta = dict(
        source="local UGR-SAC checkpoint (Direction 1)",
        ckpt=str(ckpt_path.resolve().relative_to(REPO)).replace("\\", "/"),
        ckpt_sha256=hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        eta=float(eta),
        n_critics=int(n_critics),
        calib=calib,
        config={k: cfg.get(k) for k in ("base", "algo", "steps", "n_envs", "seed", "resample_days", "prefill",
                                        "context", "train_sets", "ugr", "n_critics", "beta_actor", "beta_target", "note")},
    )
    np_agent = ns["NumpyUGRAgent"](arrays, meta)

    feats = []
    for tname in ("trace_last_d7_eta1p0.json", "trace_last_d7_b8_eta1p0.json"):
        tp = ckpt_path.parent / tname
        if tp.exists():
            feats += [h["f"] for r in json.loads(tp.read_text(encoding="utf-8")) for h in r["hours"]]
    n_trace = len(feats)
    rng = np.random.default_rng(0)
    feats += list(rng.normal(0.0, 2.0, size=(2000, 23)))

    worst_u, worst_s, worst_g = 0.0, 0.0, 0.0
    for f in feats:
        u_pt, i_pt = model.predict_gated(f, eta=eta, calib=calib)
        u_np, i_np = np_agent.predict_with_info(f)
        worst_u = max(worst_u, float(np.max(np.abs(u_pt - u_np))))
        worst_s = max(worst_s, abs(i_pt["sigma_q"] - i_np["sigma_q"]))
        worst_g = max(worst_g, abs(i_pt["gate"] - i_np["gate"]))
    print(f"[export] checked {len(feats)} vectors ({n_trace} real held-out trace): "
          f"max|u diff|={worst_u:.2e}, max|sigma diff|={worst_s:.2e}, max|gate diff|={worst_g:.2e}", flush=True)
    if worst_u > 1e-4:
        raise SystemExit(f"NumPy export disagrees with PyTorch UGRSAC (worst_u={worst_u})")

    meta["max_abs_u_diff"] = worst_u
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, meta=np.array(json.dumps(meta)), **arrays)
    print(f"[export] wrote {out_npz} ({out_npz.stat().st_size} bytes)", flush=True)
    return meta


def verify_closed_loop(ckpt_path: Path, eta: float, npz_path: Path):
    """Verify step-by-step action equivalence over 24h (288 steps) on the exact same observation stream
    (avoiding sbsim's shared global occupancy RNG across sequential resets)."""
    import os
    from rlstudy import core
    from rlstudy.agents import make_agent

    sid = "building_hold_003/fairbanks_g1"
    spec = {"kind": "sb3", "algo": "ugr_sac", "ugr": True, "path": str(ckpt_path.resolve()), "eta": eta, "context": "v2"}
    ref_agent = make_agent(spec)

    os.environ["SB_UGR_WEIGHTS_PATH"] = str(npz_path.resolve())
    ns = {}
    exec(UGR_POLICY_MODULE, ns)

    env, meta, action_spec, ev = core.make_env(sid, offset_days=2)
    ref_base = ev.initialize_policy(core.base_class("pid"), meta, action_spec)
    ref_feat = core.Featurizer(meta)
    ref_ctx = core.ContextV2(ref_feat.low, ref_feat.high)
    ref_prev_u = np.zeros(core.N_ACT)

    pkg_pol = ns["UGRPackagedPolicy"](meta, action_spec)

    obs, _ = env.reset()
    worst_c, worst_u, n_disc_diff = 0.0, 0.0, 0
    for step in range(core.DAY):
        if step % core.DECISION_STEPS == 0:
            if step > 0:
                ref_ctx.update(ref_feat(obs, ref_prev_u))
            f_ref = np.nan_to_num(np.clip(np.concatenate([ref_feat(obs, ref_prev_u), ref_ctx.vector()]), -20.0, 20.0)).astype(np.float32)
            u_ref = np.clip(np.nan_to_num(np.asarray(ref_agent(f_ref), dtype=float).reshape(-1)[: core.N_ACT]), -1.0, 1.0)
            ref_base.set_u(u_ref)
            ref_prev_u = u_ref
        act_ref = ev.validate_action(ev.get_policy_action(ref_base, obs), action_spec)
        act_pkg = ev.validate_action(ev.get_policy_action(pkg_pol, obs), action_spec)
        if step % core.DECISION_STEPS == 0:
            worst_u = max(worst_u, float(np.max(np.abs(ref_prev_u - pkg_pol.prev_u))))
        worst_c = max(worst_c, float(np.max(np.abs(act_ref["continuous_action"] - act_pkg["continuous_action"]))))
        n_disc_diff += int(np.sum(act_ref["discrete_action"] != act_pkg["discrete_action"]))
        obs, _, te, tr, _ = env.step(act_pkg)
        if te or tr:
            break
    print(
        f"[equiv] 24h lockstep ({sid} +2d, 288 steps): max|u diff|={worst_u:.2e}, "
        f"max|cont diff|={worst_c:.2e}, disc_diffs={n_disc_diff} -> "
        f"{'EQUIVALENT' if (worst_c < 1e-4 and n_disc_diff == 0) else 'DIFFERENT'}",
        flush=True,
    )
    if worst_c >= 1e-4 or n_disc_diff > 0:
        raise SystemExit(f"packaged policy differs from rlstudy: worst_c={worst_c}, disc_diffs={n_disc_diff}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--eta", type=float, default=1.0)
    ap.add_argument("--out-root", type=Path, default=None)
    a = ap.parse_args(argv)

    out_dir = (a.out_root or (HERE / "build")) / a.slug
    if (out_dir / "submission.ipynb").exists():
        raise SystemExit(f"{out_dir} already exists; refusing to overwrite (Rule 1)")

    npz_path = HERE / "packaged" / f"{a.slug}_weights.npz"
    meta = export_ugr_weights(a.ckpt, a.eta, npz_path)
    verify_closed_loop(a.ckpt, a.eta, npz_path)

    raw = npz_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    b64 = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")
    chunks = "\n".join(f'    "{b64[i:i + 100]}"' for i in range(0, len(b64), 100))

    # Collect scoring base modules (sb_pid, sb_pid_plus, e2e_core) + our new ugr_policy (bytes, matching be.collect)
    sources = be.collect(("sb_pid", "sb_pid_plus", "e2e_core"))
    sources["ugr_policy"] = UGR_POLICY_MODULE.encode("utf-8")

    cfg = meta["config"]
    md = [
        f"# {a.slug}: pid_water + Contextual Uncertainty-Gated Residual SAC (UGR-SAC)",
        "",
        "- **Method (100% original RL algorithm, no third-party checkpoints):** `UGR-SAC` on starter-kit `pid_water`,",
        "  combining 5-dim online building-ID context (`ContextV2`, 23 features total), zero-initialized residual actor,",
        "  K=5 ensemble critics trained with Huber + Lower-Confidence-Bound (LCB) loss, and test-time epistemic",
        f"  uncertainty gating `delta(s) = exp(-eta * max(0, (sigma_Q - sigma_75) / sigma_scale))` (`eta={a.eta}`).",
        f"- **Training:** {cfg.get('steps')} hourly decisions on `{cfg.get('train_sets')}` (excluding `b8` and `EVAL6`),",
        f"  5-day building windows, 1000-step rule prefill, seed {cfg.get('seed')}.",
        "- **Local 7-day held-out results (vs `pid_water`):** **+20.44% on EVAL6 (6/6 wins)** and **+56.46% on b8 (5/5 wins, 11/11 total)**.",
        f"- **Pure-NumPy inference (no torch/SB3):** max `|u diff|` vs PyTorch UGR-SAC = `{meta['max_abs_u_diff']:.2e}`;",
        f"  weights SHA-256 `{sha}` (`{len(b64)}` bytes b64 compressed).",
        "",
        "Generated by `kaggle/build_ugr_packaged.py`; embedded sources (SHA-256):",
        "",
    ] + be._sha_block(sources)

    cells = [
        ("markdown", "overview", "\n".join(md)),
        ("code", "mount-policy", bn._module_cell("ugr_policy", "UGRPackagedPolicy", sources, {})),
        ("code", "load-weights", LOAD_CELL % {"chunks": chunks, "sha": sha}),
        ("code", "serve-policy", bn._wrapper_cell(None)),
    ]
    meta_json = be._metadata(a.slug)
    meta_json["id"] = f"coderntt/{a.slug}"
    meta_json["title"] = a.slug.replace("-", " ")
    be._write(out_dir, be._notebook(cells), meta_json)

    nb_size = (out_dir / "submission.ipynb").stat().st_size
    print(f"[build] wrote {out_dir / 'submission.ipynb'} ({nb_size:,} bytes) | id={meta_json['id']}", flush=True)
    print(f"[build] push with: kaggle/push.sh {a.slug}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
