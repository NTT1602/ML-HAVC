"""Background trainer of the end-to-end submission (started by the notebook before the server).

    python e2e_train.py --mount <competition data folder> --out <dir> --minutes 40 --envs 4

Trains SAC on pid_water (e2e_sac.py) on the competition's own training scenarios, then writes
<out>/actor_final.npz and <out>/status.json phase "done". On any error status.json says
"failed" and the scoring policy falls back (latest checkpoint, else pid_water itself).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def plot_curve(out: Path) -> None:
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rows = list(csv.DictReader(open(out / "curve.csv", encoding="utf-8")))
    if len(rows) < 2:
        return
    x = np.array([float(r["decisions"]) for r in rows])
    y = np.array([float(r["day_return"]) for r in rows])
    k = min(32, len(y))
    sm = np.convolve(y, np.ones(k) / k, mode="valid")
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=120)
    ax.plot(x, y, ".", ms=3, color="#9aa5b1", label="one training day")
    ax.plot(x[k - 1:], sm, lw=2, color="#2a6fdb", label=f"mean of last {k} days")
    ax.set_xlabel("decisions (hours of control)")
    ax.set_ylabel("day return (100 x reward)")
    ax.set_title("SAC on pid_water, trained inside the submission")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "training_curve.png")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mount", required=True, help="folder holding smart_buildings/ (the competition data mount)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=40.0, help="wall-clock training budget")
    ap.add_argument("--max-decisions", type=int, default=8000, help="also stop here (the story's budget); 0 = no cap")
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resample-days", type=int, default=2, help="v2 data: new (scenario, offset) every N days")
    ap.add_argument("--fast", type=int, default=1, help="1 = bit-identical simulator speed patch (fastpatch.py)")
    ap.add_argument("--comfort-budget", type=float, default=0.0, help="> 0: Lagrangian SAC (story chapter 3)")
    ap.add_argument("--lambda-eta", type=float, default=0.1)
    ap.add_argument("--lambda-max", type=float, default=20.0)
    ap.add_argument("--prefill", type=int, default=0, help="> 0: warm-up plays u=0 for N decisions (chapter 4)")
    ap.add_argument("--export-every", type=float, default=120.0, help="seconds between actor_latest.npz exports")
    ap.add_argument("--scenarios", default="", help="comma list of training scenario ids (default: all)")
    a = ap.parse_args(argv)

    out = Path(a.out).resolve()  # workers chdir to the mount, so keep paths absolute
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(mount=str(Path(a.mount).resolve()), out=str(out), minutes=a.minutes, max_decisions=a.max_decisions, n_envs=a.envs,
               seed=a.seed, resample_days=a.resample_days, fast=bool(a.fast), comfort_budget=a.comfort_budget,
               lambda_eta=a.lambda_eta, lambda_max=a.lambda_max, prefill=a.prefill, export_every=a.export_every,
               scenarios=[s for s in a.scenarios.split(",") if s] or None, sys_path=[str(HERE)])
    print(f"[e2e_train] start {time.strftime('%Y-%m-%d %H:%M:%S')} pid {os.getpid()} config "
          f"{json.dumps({k: v for k, v in cfg.items() if k != 'sys_path'})}", flush=True)
    try:
        import e2e_sac

        result = e2e_sac.train(cfg)
    except Exception:
        tb = traceback.format_exc()
        print(tb, flush=True)
        try:
            st = json.loads((out / "status.json").read_text())
        except Exception:
            st = {}
        st.update(phase="failed", error=tb[-2000:], heartbeat_unix=time.time())
        tmp = out / "status.tmp.json"
        tmp.write_text(json.dumps(st, indent=1))
        os.replace(tmp, out / "status.json")
        return 1
    try:
        plot_curve(out)
    except Exception as exc:
        print(f"[e2e_train] no curve figure ({type(exc).__name__}: {exc})", flush=True)
    print(f"[e2e_train] result {json.dumps(result)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
