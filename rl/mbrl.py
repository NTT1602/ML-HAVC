"""Model-based RL for CtrlX: refit its learned dynamics model on the agent's own round-2 transitions.

CtrlX (Wu's planner) chooses every action by a one-step search through a zone model:
an implicit heat balance identified online, plus a learned correction, the residual ensemble
(two MLPs 18 -> 256 -> 256 -> 1, Wu's weights were fit on the round-1 simulator). This is a
model-based agent: model + planner. Here the model is the thing that learns:

  collect  run the current agent on TRAINING scenarios (dev30, gen_train; never gen_hold) and
           record, for every zone and sampled step, Wu's 18 features and the transition target
           (wu_core.transition_target: what the learned correction should have been, given the
           zone temperature the simulator reports two steps later -- zone readings lag one step)
  train    fit two new members (same architecture, schema and output squashing as Wu's)
  offline  one-step prediction error of: no correction / Wu's members / new members, on data
           the new members never saw (figure)
  closed-loop evaluation: python -m sbx.evalrun --policy policies.ctrl_x_mb:CtrlXMB
           --params '{"mb_model_dir": "runs/mbrl/model_r1"}' ...

Iterating collect -> train with the new model in the loop is the DAgger / PETS-style outer loop.

  python -m rl.mbrl collect --out runs/mbrl/data_r0 --windows 16 --days 8 --workers 2
  python -m rl.mbrl train --data runs/mbrl/data_r0 --out runs/mbrl/model_r1
  python -m rl.mbrl offline --data runs/mbrl/data_hold --models wu runs/mbrl/model_r1 --fig runs/mbrl/figs/offline.png
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DAY = 288
STATIONS = ("fairbanks", "denver", "atlanta", "phoenix", "singapore", "minneapolis")


def station_of(sid: str) -> str:
    leaf = sid.split("/")[-1]
    return next((s for s in STATIONS if leaf.startswith(s)), leaf.split("_")[0])


# ============================================================================ collect
def _policy_class(model_dir: str, base: str = "ctrlx"):
    """The collecting agent: CtrlX (or ApexCrown, base="apexcrown") with the given dynamics model."""
    if base == "apexcrown":
        from policies.ext_apex_crown_mb import ApexCrownMB as cls
    else:
        from policies.ctrl_x_mb import CtrlXMB as cls
    return type("MBp", (cls,), {"PARAMS": {**cls.PARAMS, "mb_model_dir": model_dir}})


def collect_window(task):
    """Run the agent on one window; return per-zone transitions (see module docstring)."""
    try:
        from policies.wu_core import transition_target
        from rl import sbenv

        t0 = time.time()
        env, meta, action_spec, evaluate = sbenv._make_env(task)
        policy = evaluate.initialize_policy(_policy_class(task["model_dir"], task.get("base", "ctrlx")), meta, action_spec)
        obs, _ = env.reset()
        stride, skip, steps = int(task["stride"]), int(task["skip_steps"]), int(task["steps"])
        pending = {}
        rows = {k: [] for k in ("x", "y1", "y2", "base", "step", "zone", "hour")}
        reward = 0.0
        for t in range(steps):
            flat = np.asarray(obs, dtype=float).reshape(-1)
            observed = np.asarray(policy._zone_temperatures(flat), dtype=float)
            r1 = pending.get(t - 1)
            if r1 is not None and "y1" not in r1:
                r1["y1"] = transition_target(r1, observed)
            r2 = pending.pop(t - 2, None)
            if r2 is not None and "y1" in r2:
                n = r2["x"].shape[0]
                rows["x"].append(r2["x"])
                rows["y1"].append(r2["y1"])
                rows["y2"].append(transition_target(r2, observed))
                rows["base"].append(r2["base"].astype(np.float32))
                rows["step"].append(np.full(n, t - 2, dtype=np.int32))
                rows["zone"].append(np.arange(n, dtype=np.int16))
                rows["hour"].append(np.full(n, r2["hour"], dtype=np.float32))
            action = evaluate.validate_action(evaluate.get_policy_action(policy, obs), action_spec)
            rec = policy.record
            if rec is not None and "applied" in rec and t >= skip and t % stride == 0:
                pending[t] = dict(x=np.array(rec["x"], dtype=np.float32, copy=True),
                                  temperature=np.array(rec["temperature"], copy=True),
                                  base=np.array(rec["base"], copy=True), gain=np.array(rec["gain"], copy=True),
                                  applied={k: np.array(v, copy=True) for k, v in rec["applied"].items()},
                                  hour=float(policy._hour(flat)))
            obs, r, term, trunc, _ = env.step(action)
            reward += float(r)
            if term or trunc:
                break
        out = {k: (np.concatenate(v) if v else np.zeros((0, 18) if k == "x" else 0, dtype=np.float32))
               for k, v in rows.items()}
        Path(task["out_file"]).parent.mkdir(parents=True, exist_ok=True)
        np.savez(task["out_file"], **out, scenario=np.array(task["scenario"]),
                 offset_days=np.array(task["offset_days"]), model_dir=np.array(task["model_dir"]))
        return dict(scenario=task["scenario"], offset=task["offset_days"], rows=int(out["x"].shape[0]),
                    rate=reward / max(t + 1, 1), wall=time.time() - t0, file=task["out_file"])
    except Exception:  # noqa: BLE001
        return dict(scenario=task.get("scenario"), error=traceback.format_exc())


def make_windows(sets, n_windows, days, seed, sim):
    from rl.train_rppo import list_scenarios

    scen = list_scenarios(sets, sim, False)
    if any("gen_hold" in s for s in sets.split(",")):
        pass  # explicit request (held-out data for the offline check only)
    rng = np.random.default_rng(seed)
    by_station: dict = {}
    for sid, path in scen:
        by_station.setdefault(station_of(sid), []).append((sid, path))
    stations = sorted(by_station)
    picks = []
    for i in range(n_windows):
        st = stations[i % len(stations)]
        sid, path = by_station[st][int(rng.integers(len(by_station[st])))]
        offset = int(rng.integers(0, max(1, 30 - days)))
        picks.append((sid, path, offset))
    return picks


def cmd_collect(a):
    from multiprocessing import get_context

    from rl import sbenv

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    tmp = ROOT / "runs" / "mbrl" / "tmp"
    windows = make_windows(a.sets, a.windows, a.days, a.seed, a.sim)
    tasks = []
    for k, (sid, path, off) in enumerate(windows):
        f = out / f"w{k:03d}_{sid.replace('/', '__')}_o{off}.npz"
        if f.exists():
            continue
        tasks.append(dict(scenario=sid, config_path=path, offset_days=off, steps=a.days * DAY, stride=a.stride,
                          skip_steps=a.skip_steps, model_dir=a.model_dir, base=a.base, tmp_dir=str(tmp), out_file=str(f),
                          seed=k))
    (out / "collect.json").write_text(json.dumps(dict(vars(a), windows=windows), indent=1), encoding="utf-8")
    print(f"[mbrl] collect: {len(tasks)} windows to run ({len(windows) - len(tasks)} done) -> {out}", flush=True)
    if not tasks:
        return
    ctx = get_context("spawn")
    with ctx.Pool(a.workers, initializer=sbenv.init_worker, initargs=(a.sim, True), maxtasksperchild=4) as pool:
        for i, res in enumerate(pool.imap_unordered(collect_window, tasks), 1):
            if "error" in res:
                print(f"[mbrl] {i}/{len(tasks)} {res['scenario']} FAILED\n{res['error']}", flush=True)
            else:
                print(f"[mbrl] {i}/{len(tasks)} {res['scenario']} off {res['offset']}: {res['rows']} rows, "
                      f"reward/step {res['rate']:.5f}, {res['wall']:.0f}s", flush=True)


# ============================================================================ data
def load_data(dirs, target="y2"):
    xs, ys, groups, bases, hours, files = [], [], [], [], [], []
    for d in dirs:
        for k, f in enumerate(sorted((ROOT / d).glob("w*.npz"))):
            z = np.load(f, allow_pickle=False)
            if z["x"].shape[0] == 0:
                continue
            xs.append(z["x"])
            ys.append(z[target])
            bases.append(z["base"])
            hours.append(z["hour"])
            groups.append(np.full(z["x"].shape[0], len(files), dtype=np.int32))
            files.append(str(f.relative_to(ROOT)))
    X, Y = np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32)
    keep = np.isfinite(X).all(axis=1) & np.isfinite(Y)
    return X[keep], Y[keep], np.concatenate(groups)[keep], np.concatenate(hours)[keep], files


# ============================================================================ train
def _member_arrays(net, mean, std, lo, hi, manifest):
    from policies.wu_core import BASE_SHA, FEATURES

    layers = [m for m in net if hasattr(m, "weight")]
    out = dict(schema=np.array("|".join(FEATURES)), base_sha=np.array(BASE_SHA),
               mean=mean.astype(np.float32), std=std.astype(np.float32),
               minimum=lo.astype(np.float32), maximum=hi.astype(np.float32),
               manifest_sha=np.array(manifest), diagnostic=np.array(0, dtype=np.int64))
    for i, layer in enumerate(layers):
        out[f"w{i}"] = layer.weight.detach().cpu().numpy().astype(np.float32)
        out[f"b{i}"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    return out


def cmd_train(a):
    import torch

    torch.set_num_threads(max(1, a.threads))
    X, Y, G, H, files = load_data(a.data, a.target)
    Yc = np.clip(Y, -a.clip, a.clip)
    print(f"[mbrl] train: {X.shape[0]} rows from {len(files)} windows; target {a.target}: "
          f"std {Y.std():.4f}, |y|>{a.clip} {np.mean(np.abs(Y) > a.clip):.2%}", flush=True)
    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 0.05)
    lo, hi = X.min(axis=0), X.max(axis=0)
    manifest = hashlib.sha256("|".join(files).encode()).hexdigest()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    ng = int(G.max()) + 1
    report = dict(rows=int(X.shape[0]), windows=files, target=a.target, members=[])
    for m in range(a.members):
        rng = np.random.default_rng(1000 + m)
        val_groups = rng.choice(ng, size=max(1, ng // 8), replace=False)
        val = np.isin(G, val_groups)
        boot = rng.choice(np.flatnonzero(~val), size=int((~val).sum()), replace=True)  # bootstrap: members differ
        torch.manual_seed(1000 + m)
        net = torch.nn.Sequential(torch.nn.Linear(18, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256),
                                  torch.nn.SiLU(), torch.nn.Linear(256, 1))
        opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=1e-6)
        xt = torch.from_numpy(np.clip((X - mean) / std, -8, 8).astype(np.float32))
        yt = torch.from_numpy(Yc.astype(np.float32))
        tr_idx, va_idx = torch.from_numpy(boot), torch.from_numpy(np.flatnonzero(val))

        def predict(idx):
            return 2.0 * torch.tanh(net(xt[idx])[:, 0] / 2.0)

        best, best_state, bad = float("inf"), None, 0
        for ep in range(a.epochs):
            net.train()
            perm = tr_idx[torch.randperm(len(tr_idx))]
            for s in range(0, len(perm), a.batch):
                idx = perm[s:s + a.batch]
                loss = torch.nn.functional.huber_loss(predict(idx), yt[idx], delta=0.25)
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                pv = predict(va_idx)
                vloss = float(torch.mean((pv - yt[va_idx]) ** 2))
            if vloss < best - 1e-7:
                best, bad = vloss, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
            print(f"[mbrl]   member {m} epoch {ep:2d}: val mse {vloss:.6f} (zero {float(torch.mean(yt[va_idx] ** 2)):.6f})",
                  flush=True)
            if bad >= a.patience:
                break
        net.load_state_dict(best_state)
        np.savez(out / f"member_{m}.npz", **_member_arrays(net, mean, std, lo, hi, manifest))
        report["members"].append(dict(val_mse=best, val_windows=[files[g] for g in val_groups]))
    (out / "train.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"[mbrl] wrote {a.members} members -> {out}", flush=True)


# ============================================================================ offline
def _runtime_correction(ens, X, alpha=0.75, limit=0.25, disagreement=0.15):
    pred, spread, valid = ens.predict(X)
    valid &= spread <= disagreement
    return alpha * np.where(valid, np.clip(pred, -limit, limit), 0.0), pred, valid


def cmd_offline(a):
    from policies.ctrl_w import _ensemble
    from policies.ctrl_x_mb import load_ensemble

    X, Y, G, H, files = load_data(a.data, a.target)
    print(f"[mbrl] offline: {X.shape[0]} rows from {len(files)} windows", flush=True)
    res = {"none (alpha = 0)": np.zeros_like(Y)}
    raw = {}
    for m in a.models:
        ens = _ensemble() if m == "wu" else load_ensemble(m)
        label = "Wu (round-1 fit)" if m == "wu" else m.split("/")[-1]
        corr, pred, valid = _runtime_correction(ens, X)
        res[f"{label}, as deployed"] = corr
        raw[label] = (pred, valid)
    lines = []
    for k, c in res.items():
        rmse = float(np.sqrt(np.mean((Y - c) ** 2)))
        mae = float(np.mean(np.abs(Y - c)))
        lines.append(f"{k:40s} rmse {rmse:.5f}  mae {mae:.5f}")
    for k, (p, v) in raw.items():
        lines.append(f"{k + ', raw prediction':40s} rmse {float(np.sqrt(np.mean((Y - p) ** 2))):.5f}  valid {v.mean():.1%}")
    print("\n".join(lines))
    if a.fig:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
        names = list(res)
        vals = [float(np.sqrt(np.mean((Y - res[k]) ** 2))) for k in names]
        axs[0].barh(range(len(names)), vals, color=["grey"] + ["tab:blue"] * (len(names) - 1))
        axs[0].set_yticks(range(len(names)), names, fontsize=8)
        for i, v in enumerate(vals):
            axs[0].text(v, i, f" {v:.4f}", va="center", fontsize=8)
        axs[0].set_xlabel("one-step error of the zone model, RMSE (K per 5 min)")
        axs[0].set_title("lower = better model; data never used in training")
        hrs = np.floor(H).astype(int) % 24
        for k in names:
            per = [float(np.sqrt(np.mean((Y[hrs == h] - res[k][hrs == h]) ** 2))) if np.any(hrs == h) else np.nan
                   for h in range(24)]
            axs[1].plot(range(24), per, marker=".", label=k)
        axs[1].set_xlabel("hour of day")
        axs[1].set_ylabel("RMSE (K per 5 min)")
        axs[1].set_title("model error by hour")
        axs[1].legend(fontsize=7)
        fig.tight_layout()
        Path(ROOT / a.fig).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ROOT / a.fig, dpi=120)
        print("figure:", a.fig)
    (ROOT / (a.fig or "runs/mbrl/offline").replace(".png", "") ).with_suffix(".txt").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", required=True)
    c.add_argument("--sets", default="dev30,gen_train")
    c.add_argument("--windows", type=int, default=16)
    c.add_argument("--days", type=int, default=8)
    c.add_argument("--stride", type=int, default=3)
    c.add_argument("--skip-steps", type=int, default=0)
    c.add_argument("--model-dir", default="")
    c.add_argument("--base", default="ctrlx", choices=("ctrlx", "apexcrown"), help="collecting agent")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--sim", default="corrected")
    c.add_argument("--workers", type=int, default=2)
    t = sub.add_parser("train")
    t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--target", default="y2", choices=("y1", "y2"))
    t.add_argument("--members", type=int, default=2)
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--patience", type=int, default=5)
    t.add_argument("--batch", type=int, default=4096)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--clip", type=float, default=1.5)
    t.add_argument("--threads", type=int, default=2)
    o = sub.add_parser("offline")
    o.add_argument("--data", nargs="+", required=True)
    o.add_argument("--models", nargs="+", default=["wu"])
    o.add_argument("--target", default="y2", choices=("y1", "y2"))
    o.add_argument("--fig", default=None)
    a = ap.parse_args()
    {"collect": cmd_collect, "train": cmd_train, "offline": cmd_offline}[a.cmd](a)


if __name__ == "__main__":
    main()
