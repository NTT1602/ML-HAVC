"""Build the END-TO-END pipeline as two Kaggle notebooks: training and submission, both run on Kaggle.

    python kaggle/build_e2e_notebook.py --base sb07-e2e-sac [--seed 0] [--max-decisions 8000]
        [--comfort-budget X] [--prefill N]

writes
  kaggle/build/<base>-train/    notebook A: trains SAC on Kaggle (a normal notebook run, up to
                                ~12 h allowed; this one stops at --max-decisions or --minutes).
                                Output: e2e_train/actor_final.npz, curve.csv, training_curve.png,
                                train_log.txt, status.json.
  kaggle/build/<base>-submit/   notebook B: the competition submission. Notebook A's output is
                                attached as input (kernel_sources); it loads that actor and serves
                                pid_water + the hourly SAC residual. No training, no torch.

Nothing trained on the local machine is shipped: both notebooks carry code only, embedded
byte-for-byte from kaggle/e2e/*.py with SHA-256 checks. Never pushes or submits.
Order on Kaggle: push A, wait until it finishes, push B, submit B.
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import sys
import textwrap
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import build_notebook as bn  # noqa: E402

E2E = HERE / "e2e"
KAGGLE_USER = "coderntt"
SCORING = ("e2e_policy", "e2e_core", "sb_pid_plus", "sb_pid")
TRAINING = ("e2e_train", "e2e_sac", "e2e_sim", "e2e_core", "fastpatch", "sb_pid_plus", "sb_pid")
FORBIDDEN_SCORING = ("smart_buildings", "torch", "e2e_sim", "e2e_sac", "stable_baselines3")
SIZE_LIMIT = 1_000_000  # the kernels API rejects ~1.04 MB+ notebooks


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _imports(src: bytes) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def collect(names) -> dict[str, bytes]:
    sources = {n: (E2E / f"{n}.py").read_bytes() for n in names}
    for n, src in sources.items():
        for imp in _imports(src):
            if (E2E / f"{imp}.py").is_file() and imp not in sources:
                raise SystemExit(f"{n}.py imports sibling {imp}.py which is not embedded")
    # provenance: the starter-kit base and the speed patch are copies, not edits
    sim = REPO / "sims" / "corrected" / "smart_buildings" / "baselines"
    if sources["sb_pid"] != (sim / "pid.py").read_bytes():
        raise SystemExit("sb_pid.py differs from smart_buildings/baselines/pid.py")
    want = (sim / "pid_plus.py").read_bytes().replace(
        b"from smart_buildings.baselines.pid import PIDPolicy",
        b"from sb_pid import PIDPolicy  # e2e: sibling copy of smart_buildings/baselines/pid.py")
    if sources["sb_pid_plus"] != want:
        raise SystemExit("sb_pid_plus.py is not pid_plus.py with the one import line changed")
    if "fastpatch" in sources and sources["fastpatch"] != (REPO / "sbx" / "fastpatch.py").read_bytes():
        raise SystemExit("fastpatch.py differs from sbx/fastpatch.py")
    return sources


def _notebook(cells) -> dict:
    out = []
    for i, (kind, cid, text) in enumerate(cells):
        cell = {"cell_type": kind, "id": cid, "metadata": {}, "source": text.splitlines(True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        out.append(cell)
    return {"cells": out,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python", "version": "3.11"}},
            "nbformat": 4, "nbformat_minor": 5}


def _metadata(slug, kernel_sources=()) -> dict:
    return {"id": f"{KAGGLE_USER}/{slug}", "title": slug, "code_file": "submission.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "keywords": [], "dataset_sources": [],
            "kernel_sources": [f"{KAGGLE_USER}/{s}" for s in kernel_sources],
            "competition_sources": [bn.COMPETITION_SLUG], "model_sources": []}


def _write(out: Path, nb: dict, meta: dict) -> None:
    text = json.dumps(nb, indent=1) + "\n"
    if len(text.encode()) > SIZE_LIMIT:
        raise SystemExit(f"{out.name}: notebook is {len(text.encode())} bytes, over the ~1 MB kernels API limit")
    out.mkdir(parents=True, exist_ok=True)
    (out / "submission.ipynb").write_text(text, encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out / 'submission.ipynb'} ({len(text.encode()) / 1024:.0f} KiB) -> kernel {meta['id']}")


def _sha_block(sources) -> list[str]:
    return ["```"] + [f"{_sha(sources[n])}  {n}.py" for n in sorted(sources)] + ["```", ""]


# --------------------------------------------------------------------------- notebook A
TRAIN_SETUP = '''\
"""Find the competition data and write the embedded training code to disk.

Generated by kaggle/build_e2e_notebook.py; edit kaggle/e2e/*.py, not this cell.
"""
import base64
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import zlib
from pathlib import Path

# The competition mount (holds smart_buildings/ with the simulator and training_scenarios/).
# SB_COMPETITION_DATA_FOLDER is set only by local tests.
_override = os.environ.get("SB_COMPETITION_DATA_FOLDER")
_candidates = [_override] if _override else [%(mount)r, %(mount_alt)r]
SIM_ROOT = next((c for c in _candidates if c and Path(c, "smart_buildings", "training_scenarios").is_dir()), None)
if SIM_ROOT is None and not _override and Path("/kaggle/input").is_dir():
    _found = sorted(Path("/kaggle/input").glob("*/smart_buildings/training_scenarios"))
    _found += sorted(Path("/kaggle/input").glob("*/*/smart_buildings/training_scenarios"))
    SIM_ROOT = str(_found[0].parent.parent) if _found else None
if SIM_ROOT is None:
    raise RuntimeError(f"competition data with smart_buildings/training_scenarios not found in {_candidates}")
print("Competition data:", SIM_ROOT, flush=True)

MODULE_SOURCES = %(sources)r
MODULE_SHA256 = %(digests)r
WORK = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
MODULE_DIR = Path(os.environ.get("SB_MODULE_DIR") or WORK / "e2e_modules")
MODULE_DIR.mkdir(parents=True, exist_ok=True)
for _name, _payload in MODULE_SOURCES.items():
    _source = zlib.decompress(base64.b64decode(_payload)).decode("utf-8")
    if hashlib.sha256(_source.encode("utf-8")).hexdigest() != MODULE_SHA256[_name]:
        raise RuntimeError(f"embedded source of {_name} does not match its digest")
    (MODULE_DIR / f"{_name}.py").write_text(_source, encoding="utf-8")
print("Training modules:", sorted(MODULE_SOURCES), "->", MODULE_DIR, flush=True)

import numpy
try:
    import torch
    _torch = torch.__version__
except Exception as _exc:
    _torch = f"MISSING ({_exc})"
print(f"python {platform.python_version()}, numpy {numpy.__version__}, torch {_torch}, "
      f"{os.cpu_count()} CPUs", flush=True)
'''

TRAIN_RUN = '''\
"""Train: SAC on pid_water, on the competition's own simulator and training scenarios.

One decision per hour; u in [-1, 1]^3 shifts pid_water's comfort band (up to 4 K per edge) and its
hot-water setpoint (up to 10 K). Same algorithm, hyper-parameters and environment as the local
research runs (story chapter %(chapter)s). The log is streamed below.
"""
TRAIN_ARGS = %(train_args)r
OUT = WORK / "e2e_train"
OUT.mkdir(parents=True, exist_ok=True)
for _f in ("status.json", "actor_final.npz", "actor_latest.npz", "curve.csv"):  # never mix two runs
    (OUT / _f).unlink(missing_ok=True)
_env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore", OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
_cmd = [sys.executable, "-u", str(MODULE_DIR / "e2e_train.py"), "--mount", SIM_ROOT, "--out", str(OUT), *TRAIN_ARGS]
print(" ".join(_cmd[2:]), flush=True)
_t0 = time.time()
with open(OUT / "train_log.txt", "w", encoding="utf-8") as _log:
    _p = subprocess.Popen(_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=_env, cwd=str(OUT),
                          text=True, encoding="utf-8", errors="replace")
    for _line in _p.stdout:
        _log.write(_line)
        _log.flush()
        print(_line, end="", flush=True)
    _rc = _p.wait()
print(f"trainer exit code {_rc} after {(time.time() - _t0) / 60:.1f} min", flush=True)
'''

TRAIN_RESULT = '''\
"""Check the result; notebook B (the submission) loads e2e_train/actor_final.npz from this output."""
import shutil

shutil.rmtree(OUT / "gin", ignore_errors=True)  # shifted config copies, not needed as output
STATUS = json.loads((OUT / "status.json").read_text())
if STATUS.get("phase") != "done" or not (OUT / "actor_final.npz").is_file():
    raise RuntimeError(f"training did not finish: {json.dumps(STATUS)[:2000]}")
print("decisions", STATUS["decisions"], "| gradient updates", STATUS["updates"],
      f"| {STATUS['minutes']:.0f} min | stopped by: {STATUS['reason']}"
      f" | mean training-day return (last 32) {STATUS.get('mean_last32') or float('nan'):.3f}", flush=True)
print("actor_final.npz sha256", hashlib.sha256((OUT / "actor_final.npz").read_bytes()).hexdigest(), flush=True)
try:
    from IPython.display import Image, display

    display(Image(filename=str(OUT / "training_curve.png")))
except Exception as _exc:
    print("(no figure:", _exc, ")")
'''


def chapter_of(a) -> str:
    if a.comfort_budget > 0 and a.prefill > 0:
        return "3+4"
    if a.comfort_budget > 0:
        return "3"
    if a.prefill > 0:
        return "4"
    return "2"


def train_args(a) -> list[str]:
    args = ["--minutes", f"{a.minutes:g}", "--max-decisions", str(a.max_decisions), "--envs", str(a.envs),
            "--seed", str(a.seed), "--resample-days", str(a.resample_days), "--fast", "1" if a.fast else "0",
            "--export-every", "300"]
    if a.comfort_budget > 0:
        args += ["--comfort-budget", f"{a.comfort_budget:g}"]
    if a.prefill > 0:
        args += ["--prefill", str(a.prefill)]
    return args


def build_train(a, slug: str, out: Path) -> None:
    sources = collect(TRAINING)
    embedded = {n: base64.b64encode(zlib.compress(s, 9)).decode("ascii") for n, s in sources.items()}
    digests = {n: _sha(s) for n, s in sources.items()}
    opts = []
    if a.comfort_budget > 0:
        opts.append(f"Lagrangian comfort constraint, budget {a.comfort_budget:g} (story chapter 3)")
    if a.prefill > 0:
        opts.append(f"first {a.prefill} decisions play u = 0 (story chapter 4)")
    md = [
        f"# {slug}: train the RL agent on Kaggle (notebook A of 2)",
        "",
        f"Trains the agent that `{a.base}-submit` (notebook B, the competition submission) loads from this",
        "notebook's output. Both run on Kaggle; nothing trained on another machine is used.",
        "",
        "- **Algorithm:** SAC (PyTorch; same update rule and hyper-parameters as stable-baselines3 SAC:"
        " MLP 64-64, lr 3e-4, batch 256, buffer 100k, gamma 0.97, tau 0.005, automatic entropy).",
        "- **Where RL acts:** once per hour it outputs u in [-1, 1]^3. u shifts the starter kit's `pid_water`"
        " (PIDWaterResetPolicy) comfort band by up to 4 K at each edge, and its hot-water setpoint by up to 10 K."
        " u = 0 is `pid_water` itself.",
        "- **Training data:** the competition's `smart_buildings/training_scenarios` (30 building x weather pairs),"
        f" with the competition's own simulator; a new random (scenario, start day) every {a.resample_days} days.",
        f"- **Budget:** {a.max_decisions} decisions (hours of control), {a.envs} buildings in parallel, seed {a.seed};"
        f" hard stop after {a.minutes:g} min." + (" Simulator speed patch on (bit-identical results)." if a.fast else ""),
        "- **Options:** " + ("; ".join(opts) if opts else "none: plain SAC + diverse data (story chapter 2)."),
        "- **Output:** `e2e_train/actor_final.npz` (the trained actor), `curve.csv`, `training_curve.png`,"
        " `train_log.txt`, `status.json`.",
        "",
        "Generated by `kaggle/build_e2e_notebook.py`; embedded sources (SHA-256):",
        "",
    ] + _sha_block(sources)
    cells = [
        ("markdown", "overview", "\n".join(md)),
        ("code", "setup", TRAIN_SETUP % {"mount": bn.DEFAULT_COMPETITION_DATA_FOLDER,
                                         "mount_alt": f"/kaggle/input/{bn.COMPETITION_SLUG}/",
                                         "sources": embedded, "digests": digests}),
        ("code", "train", TRAIN_RUN % {"train_args": train_args(a), "chapter": chapter_of(a)}),
        ("code", "result", TRAIN_RESULT),
    ]
    _write(out, _notebook(cells), _metadata(slug))


# --------------------------------------------------------------------------- notebook B
LOCATE = '''\
"""Load the actor trained on Kaggle by notebook A (%(train_slug)s), attached as input."""
import json

import e2e_policy

_override = os.environ.get("SB_E2E_INPUT")  # local tests only
_roots = [_override] if _override else ["/kaggle/input"]
ACTOR_PATH, TRAIN_STATUS = e2e_policy.locate_training_output(_roots)
if ACTOR_PATH is None:
    _listing = sorted(str(p) for p in Path(_roots[0]).glob("*/*"))[:40] if Path(_roots[0]).is_dir() else []
    raise RuntimeError(f"no finished e2e_train/actor_final.npz under {_roots}; attach notebook A's output. "
                       f"Inputs: {_listing}")
os.environ[e2e_policy.ACTOR_ENV] = str(ACTOR_PATH)
if e2e_policy.load_actor() is None:
    raise RuntimeError(f"{ACTOR_PATH} could not be loaded")
print("Actor:", ACTOR_PATH, flush=True)
print("  sha256", e2e_policy.sha256(ACTOR_PATH), flush=True)
print("  trained on Kaggle:", TRAIN_STATUS.get("decisions"), "decisions,", TRAIN_STATUS.get("updates"),
      "updates,", f"{float(TRAIN_STATUS.get('minutes', 0)):.0f} min; config",
      json.dumps({k: TRAIN_STATUS.get("config", {}).get(k) for k in
                  ("seed", "n_envs", "resample_days", "comfort_budget", "prefill", "max_decisions")}), flush=True)
'''


def build_submit(a, slug: str, train_slug: str, out: Path) -> None:
    sources = collect(SCORING)
    for n in SCORING:
        bad = _imports(sources[n]) & set(FORBIDDEN_SCORING)
        if bad:
            raise SystemExit(f"{n}.py (scoring side) imports {sorted(bad)}")
    md = [
        f"# {slug}: the competition submission (notebook B of 2)",
        "",
        f"Serves the SAC agent that notebook A (`{train_slug}`) trained **on Kaggle**; its output is attached"
        " as input. No model trained on another machine is used, and no training happens here.",
        "",
        "- **Controller:** the starter kit's `pid_water` (PIDWaterResetPolicy), with an hourly residual"
        " u = actor(18 features) in [-1, 1]^3: comfort-band edges +-4 K, hot-water setpoint +-10 K.",
        "- Every scenario uses the same frozen actor (numpy, `e2e_train/actor_final.npz` of notebook A;"
        " its SHA-256 is printed below). If the residual fails on a building, that scenario runs `pid_water`.",
        "",
    ]
    if a.smoke_steps:
        md.insert(2, f"**TEST BUILD: episodes truncated to {a.smoke_steps} steps. Never submit this version.**\n")
    md += ["Generated by `kaggle/build_e2e_notebook.py`; embedded sources (SHA-256):", ""] + _sha_block(sources)
    cells = [
        ("markdown", "overview", "\n".join(md)),
        ("code", "mount-policy", bn._module_cell("e2e_policy", "E2EPolicy", sources, {})),
        ("code", "load-actor", LOCATE % {"train_slug": train_slug}),
        ("code", "serve-policy", bn._wrapper_cell(a.smoke_steps)),
    ]
    _write(out, _notebook(cells), _metadata(slug, kernel_sources=[train_slug]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="slug prefix; builds <base>-train and <base>-submit")
    ap.add_argument("--max-decisions", type=int, default=8000, help="training budget (the local story uses 8000)")
    ap.add_argument("--minutes", type=float, default=540.0, help="hard stop (a Kaggle session allows ~12 h)")
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resample-days", type=int, default=2)
    ap.add_argument("--fast", type=int, default=1)
    ap.add_argument("--comfort-budget", type=float, default=0.0)
    ap.add_argument("--prefill", type=int, default=0)
    ap.add_argument("--smoke-steps", type=int, default=None, help="TEST BUILDS ONLY (submission notebook)")
    ap.add_argument("--out-root", default=None, help="default kaggle/build")
    a = ap.parse_args(argv)
    if a.minutes > 660:
        raise SystemExit("--minutes > 660 risks the ~12 h session limit")
    root = Path(a.out_root) if a.out_root else HERE / "build"
    train_slug, submit_slug = f"{a.base}-train", f"{a.base}-submit"
    for s in (train_slug, submit_slug):
        if (root / s / "submission.ipynb").exists():
            raise SystemExit(f"{root / s} exists; each version gets its own --base (no overwriting)")
    build_train(a, train_slug, root / train_slug)
    build_submit(a, submit_slug, train_slug, root / submit_slug)
    if a.smoke_steps:
        print(f"TEST BUILD ({a.smoke_steps} steps per scenario): never submit")
    print(f"order on Kaggle: push {train_slug}, wait until it finishes, push {submit_slug}, submit {submit_slug}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
