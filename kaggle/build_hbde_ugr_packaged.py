#!/usr/bin/env python3
"""Export a locally trained UGR-SAC checkpoint on base `hbd_e` (sb13 energy knobs)
to pure NumPy (actor + K=5 ensemble critics + OOD calibration + ContextV2) and build ONE
self-contained Kaggle submission notebook (no torch, no SB3, SHA-256 verified).

    python -u kaggle/build_hbde_ugr_packaged.py \
        --ckpt runs/rlstudy/dir1_ugr/hbde_ugr_s0/ckpt_016000.zip \
        --slug sb16-hbde-ugr-16k --eta 1.0

Writes:
  - kaggle/packaged/<slug>_weights.npz
  - kaggle/build/<slug>/submission.ipynb + kernel-metadata.json (id: coderntt/<slug>)
Never overwrites an existing slug directory or existing policies/ files. Never pushes or submits.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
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


HBDE_UGR_POLICY_TEMPLATE = '''\
"""Pure-NumPy UGR-SAC submission policy on sb13 (hbd_e energy knobs) + ContextV2 (23 features) + K-Critic OOD Gate.

Credits for the base controller (not RL):
- Heat-Balance Dispatch (policies/ext_hbd.py) by nmindui (unmodified).
- Weather-regime layer (policies/ext_hbd_regime.py) by elreyleon (unmodified).
- CMA-ES constants (runs/es/hbd_r1/final_params.json) from our sb13 search.

The RL component is our original Contextual Uncertainty-Gated Residual SAC (UGR-SAC, Direction 1):
once per hour (12 steps) a pure-NumPy actor + K=5 critic ensemble computes u in [-1, 1]^3 with
test-time OOD gating delta(s) = exp(-eta * max(0, (sigma_Q - sigma_75) / sigma_scale)) and
re-weights HBD's three energy-side optimiser knobs (matching rlstudy.core._HBDEnergyKnobs):
    ELECTRIC_WEIGHT   = base * exp(0.5 * u[0])
    HOT_WATER_IDLE    = clip(base + 3.0 * u[2], 310.0, 350.0)
    HOT_WATER_ACTIVE  = max(HOT_WATER_IDLE, base + 6.0 * u[1])
If anything fails, the policy falls back cleanly to u = 0 (plain sb13).
"""
from __future__ import annotations

import json
import math
import os
import traceback
from pathlib import Path

import numpy as np

try:  # packaged notebook: embedded sibling modules on sys.path
    from hbd_tune import HBDRegime
except ImportError:  # workspace fallback
    from policies.hbd_tune import HBDRegime

DECISION_STEPS = 12
N_ACT = 3
WEIGHTS_ENV = "SB_HBDE_UGR_WEIGHTS_PATH"
_AGENT = None

# Exact sb13 constants loaded from runs/es/hbd_r1/final_params.json at build time
SB13_PARAMS = __SB13_PARAMS__


class Featurizer:
    """Exact copy of rlstudy.core.Featurizer (18 building-size-independent features)."""

    def __init__(self, meta):
        names = [str(x) for x in meta["observation_field_names"]]
        idx = {n: i for i, n in enumerate(names)}
        self.norm = meta.get("observation_normalization_metadata", {}) or {}
        self.i_hs, self.i_hc = idx.get("hod_sin_000"), idx.get("hod_cos_000")
        self.i_ds, self.i_dc = idx.get("dow_sin_000"), idx.get("dow_cos_000")
        self.i_now, self.i_soon = idx.get("comfort_mode_now"), idx.get("comfort_mode_soon")
        self.i_occ = idx.get("num_occupants")
        self.i_out = [i for n, i in idx.items() if n.endswith("outside_air_temperature_sensor")]
        self.i_water = idx.get("hws_supply_water_temperature_sensor")
        self.i_zone = np.array([i for n, i in idx.items() if n.endswith("_zone_air_temperature_sensor")], dtype=int)
        self.low, self.high = map(float, meta["comfort_temp_window"])
        self.start = float(meta.get("morning_start_hour", 6))
        z = self.norm.get("zone_air_temperature_sensor", {})
        self.z_mean = float(z.get("sample_mean", 0.0))
        self.z_std = float(z.get("sample_std", math.sqrt(z.get("sample_variance", 1.0))))

    def _native(self, value, kind, fallback):
        value = float(value)
        if 150.0 < value < 450.0:
            return value
        n = self.norm.get(kind, {})
        mean = float(n.get("sample_mean", fallback))
        std = float(n.get("sample_std", math.sqrt(n.get("sample_variance", 1.0))))
        v = value * std + mean
        return v if np.isfinite(v) and 150.0 < v < 450.0 else fallback

    def zone_T(self, o):
        t = o[self.i_zone].astype(float)
        return np.where((t > 150) & (t < 450), t, t * self.z_std + self.z_mean)

    def hour(self, o):
        if self.i_hs is None:
            return 12.0
        return (math.atan2(float(o[self.i_hs]), float(o[self.i_hc])) / (2 * math.pi) * 24.0) % 24.0

    def __call__(self, obs, prev_u):
        o = np.asarray(obs, dtype=float).reshape(-1)
        h = self.hour(o)
        a = 2.0 * math.pi * h / 24.0
        if self.i_ds is not None:
            day = int(math.floor((math.atan2(float(o[self.i_ds]), float(o[self.i_dc])) / (2 * math.pi) * 7.0) % 7.0)) % 7
        else:
            day = 0
        workday = 0.0 if day >= 5 else 1.0
        now = float(o[self.i_now] > 0.5) if self.i_now is not None else 0.0
        soon = float(o[self.i_soon] > 0.5) if self.i_soon is not None else 0.0
        occ = float(o[self.i_occ] > 0.0) if self.i_occ is not None else now
        out = float(np.mean([self._native(o[i], "outside_air_temperature_sensor", 290.0) for i in self.i_out])) if self.i_out else 290.0
        t = self.zone_T(o)
        gl, gh = t - self.low, t - self.high
        water = self._native(o[self.i_water], "supply_water_temperature_sensor", 340.0) if self.i_water is not None else 340.0
        f = np.array([
            math.sin(a), math.cos(a), workday, now, soon, ((self.start - h) % 24.0) / 24.0, occ,
            (out - 283.15) / 15.0,
            float(np.mean(gl)) / 3.0, float(np.min(gl)) / 3.0, float(np.mean(gh)) / 3.0, float(np.max(gh)) / 3.0,
            float(np.mean(gl < 0.0)), float(np.mean(gh > 0.0)), (water - 330.0) / 20.0,
            *np.asarray(prev_u, dtype=float),
        ], dtype=np.float32)
        return np.nan_to_num(np.clip(f, -20.0, 20.0)).astype(np.float32)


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
            raise RuntimeError(f"HBD-E UGR-SAC weights not found at {p!r}")
        _AGENT = NumpyUGRAgent.load(p)
    return _AGENT


class HBDEUGRPackagedPolicy(HBDRegime):
    """Kaggle gateway policy: sb13 (HBDRegime) + hourly UGR-SAC energy-knob residual + ContextV2 + OOD gate."""

    PARAMS = SB13_PARAMS

    def __init__(self, building_meta_data, action_spec=None):
        super().__init__(building_meta_data, action_spec)
        self.feat = Featurizer(building_meta_data)
        self.agent = load_agent()
        self._rl_reset()

    def reset(self):
        super().reset()
        if hasattr(self, "feat"):
            self._rl_reset()

    def _rl_reset(self):
        self.t_rl = 0
        self.prev_u = np.zeros(N_ACT, dtype=np.float64)
        self._u = None
        self.ctx = ContextV2(self.feat.low, self.feat.high)
        self.rl_failures = 0

    def _hourly(self, obs):
        try:
            f18 = self.feat(obs, self.prev_u)
            if self.t_rl > 0:
                # Matches rlstudy/core.py Building.hour(): ctx updates at the end of each 12-step hour
                self.ctx.update(f18)
            f23 = np.nan_to_num(np.clip(np.concatenate([f18, self.ctx.vector()]), -20.0, 20.0)).astype(np.float32)
            u = np.clip(np.nan_to_num(np.asarray(self.agent(f23), dtype=float).reshape(-1)[:N_ACT]), -1.0, 1.0)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            self.rl_failures += 1
            u = np.zeros(N_ACT, dtype=np.float64)
        self._u = u
        self.prev_u = u

    def get_action(self, obs):
        if self.t_rl % DECISION_STEPS == 0:
            self._hourly(obs)
        self.t_rl += 1
        return super().get_action(obs)

    def _decide(self, obs):
        u = getattr(self, "_u", None)
        if u is not None:
            base = self.sets[self.regime]
            self.ELECTRIC_WEIGHT = base["ELECTRIC_WEIGHT"] * math.exp(0.5 * u[0])
            self.HOT_WATER_IDLE = float(np.clip(base["HOT_WATER_IDLE"] + 3.0 * u[2], 310.0, 350.0))
            self.HOT_WATER_ACTIVE = max(self.HOT_WATER_IDLE, base["HOT_WATER_ACTIVE"] + 6.0 * u[1])
        return super()._decide(obs)

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(), "rl_failures": getattr(self, "rl_failures", 0)}
'''


LOAD_CELL = '''\
"""Unpack embedded HBD-E UGR-SAC weights (actor + 5 critics + OOD calibration, SHA-256 verified) and load agent."""
import base64
import hashlib
import json
import os
import tempfile
import zlib
from pathlib import Path

import numpy as np
import hbde_ugr_policy

WEIGHTS_B64 = (
%(chunks)s
)
WEIGHTS_SHA256 = "%(sha)s"
_raw = zlib.decompress(base64.b64decode(WEIGHTS_B64))
if hashlib.sha256(_raw).hexdigest() != WEIGHTS_SHA256:
    raise RuntimeError("embedded HBD-E UGR-SAC weights are corrupted")
WEIGHTS_PATH = Path(tempfile.gettempdir()) / "hbde_ugr_packaged" / "weights.npz"
WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
WEIGHTS_PATH.write_bytes(_raw)
os.environ[hbde_ugr_policy.WEIGHTS_ENV] = str(WEIGHTS_PATH)
_ag = hbde_ugr_policy.load_agent()
print("HBD-E UGR-SAC weights:", WEIGHTS_PATH, "sha256", WEIGHTS_SHA256, flush=True)
print("  eta:", _ag.eta, "| critics:", _ag.n_critics, "| calib:", json.dumps(_ag.calib), flush=True)
print("  source:", _ag.meta.get("ckpt"), "| max |u diff|:", _ag.meta.get("max_abs_u_diff"), flush=True)
'''


def render_policy_source() -> str:
    params_path = REPO / "runs" / "es" / "hbd_r1" / "final_params.json"
    params = json.loads(params_path.read_text(encoding="utf-8"))
    return HBDE_UGR_POLICY_TEMPLATE.replace("__SB13_PARAMS__", json.dumps(params, indent=4))


def export_ugr_weights(ckpt_path: Path, eta: float, out_npz: Path, policy_src: str):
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

    ns = {}
    exec(policy_src, ns)
    cfg = json.loads((ckpt_path.parent / "config.json").read_text(encoding="utf-8"))
    meta = dict(
        source="local UGR-SAC checkpoint on hbd_e (Direction 1)",
        ckpt=str(ckpt_path.resolve().relative_to(REPO)).replace("\\", "/"),
        ckpt_sha256=hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        eta=float(eta),
        n_critics=int(n_critics),
        calib=calib,
        config={k: cfg.get(k) for k in ("base", "algo", "steps", "n_envs", "seed", "resample_days", "prefill",
                                        "context", "train_sets", "ugr", "n_critics", "beta_actor", "beta_target",
                                        "huber_beta", "init_ent", "note")},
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


def verify_closed_loop(ckpt_path: Path, eta: float, npz_path: Path, policy_src: str):
    """Verify step-by-step action equivalence over 24h (288 steps) on the exact same observation stream
    (avoiding sbsim's shared global occupancy RNG across sequential resets)."""
    import os
    from rlstudy import core
    from rlstudy.agents import make_agent

    spec = {"kind": "sb3", "algo": "ugr_sac", "ugr": True, "path": str(ckpt_path.resolve()), "eta": eta, "context": "v2"}
    ref_agent = make_agent(spec)

    os.environ["SB_HBDE_UGR_WEIGHTS_PATH"] = str(npz_path.resolve())
    ns = {}
    exec(policy_src, ns)

    for sid in ("building_hold_003/fairbanks_g1", "building_train_8/atlanta_1"):
        env, meta, action_spec, ev = core.make_env(sid, offset_days=2)
        ref_base = ev.initialize_policy(core.base_class("hbd_e"), meta, action_spec)
        ref_feat = core.Featurizer(meta)
        ref_ctx = core.ContextV2(ref_feat.low, ref_feat.high)
        ref_prev_u = np.zeros(core.N_ACT)

        pkg_pol = ns["HBDEUGRPackagedPolicy"](meta, action_spec)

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
        status = "EQUIVALENT" if (worst_c < 1e-4 and n_disc_diff == 0) else "DIFFERENT"
        print(
            f"[equiv] 24h lockstep ({sid} +2d, 288 steps): max|u diff|={worst_u:.2e}, "
            f"max|cont diff|={worst_c:.2e}, disc_diffs={n_disc_diff} -> {status}",
            flush=True,
        )
        if worst_c >= 1e-4 or n_disc_diff > 0:
            raise SystemExit(f"packaged policy differs from rlstudy on {sid}: worst_c={worst_c}, disc_diffs={n_disc_diff}")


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

    policy_src = render_policy_source()
    npz_path = HERE / "packaged" / f"{a.slug}_weights.npz"
    meta = export_ugr_weights(a.ckpt, a.eta, npz_path, policy_src)
    verify_closed_loop(a.ckpt, a.eta, npz_path, policy_src)

    raw = npz_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    b64 = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")
    chunks = "\n".join(f'    "{b64[i:i + 100]}"' for i in range(0, len(b64), 100))

    # Collect base HBD modules (hbd_tune, ext_hbd_regime, ext_hbd) + our new hbde_ugr_policy
    sources = bn.collect_modules(REPO / "policies" / "hbd_tune.py")
    sources["hbde_ugr_policy"] = policy_src.encode("utf-8")

    cfg = meta["config"]
    md = [
        f"# {a.slug}: sb13 (HBD-E energy knobs) + Contextual Uncertainty-Gated Residual SAC (UGR-SAC, 16k)",
        "",
        "- **Base controller credits (not RL):** Heat-Balance Dispatch (`ext_hbd.py`, by nmindui, unmodified),",
        "  weather-regime layer (`ext_hbd_regime.py`, by elreyleon, unmodified), and CMA-ES constants",
        "  (`runs/es/hbd_r1/final_params.json`, sb13).",
        "- **Original RL layer (Direction 1, `UGR-SAC`):** 5-dim online building-ID context (`ContextV2`, 23 features),",
        "  zero-initialized residual actor, K=5 ensemble critics (Huber `beta=1.0` + LCB `beta_a=beta_t=1.0`),",
        f"  and test-time OOD gating `delta(s) = exp(-eta * max(0, (sigma_Q - sigma_75) / sigma_scale))` (`eta={a.eta}`).",
        f"- **Training:** {cfg.get('steps')} hourly decisions on `{cfg.get('train_sets')}` (excluding `b8` and `EVAL6`),",
        f"  5-day building windows, 1000-step prefill, `init_ent={cfg.get('init_ent')}`, seed {cfg.get('seed')}.",
        "- **Local 7-day held-out results (vs `sb13`/`hbd_e`):** **-0.05% on EVAL6 (1/6 wins, 0.01171 vs 0.01170)**",
        "  and **+0.02% on b8 (3/5 wins, 0.006476 vs 0.006477)** — avoids Ch7/sb14 degradation (-0.95% / -0.67%).",
        f"- **Pure-NumPy inference (no torch/SB3):** max `|u diff|` vs PyTorch UGR-SAC = `{meta['max_abs_u_diff']:.2e}`;",
        f"  weights SHA-256 `{sha}` (`{len(b64)}` bytes b64 compressed).",
        "",
        "Generated by `kaggle/build_hbde_ugr_packaged.py`; embedded sources (SHA-256):",
        "",
    ] + be._sha_block(sources)

    cells = [
        ("markdown", "overview", "\n".join(md)),
        ("code", "mount-policy", bn._module_cell("hbde_ugr_policy", "HBDEUGRPackagedPolicy", sources, {})),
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
