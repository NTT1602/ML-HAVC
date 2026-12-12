#!/usr/bin/env python3
"""Build the two end-to-end sb20 notebooks.

  A  <slug>-tune    writes the whole controller out in readable cells (public HBD + regime, then our
                    sb17-sb20 parts) into one file, then tunes it on Kaggle (kaggle/sb20e2e/sb20_tune.py):
                    CMA-ES over 7 constants on TRAIN6, the preheat-guard choice on 30-day Fairbanks, a b8
                    check. Output: sb20_out/sb20_params.json, sb20_src/sb20_controller.py, report.md.
  B  <slug>-submit  attaches A's output (kernel_sources), loads sb20_params.json into SB20Policy and
                    serves it to the competition gateway. sb20's numbers are not in B: they come from A.

Usage: python kaggle/build_sb20_e2e.py [--slug sb20-e2e] [--user coderntt] [--fast]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COMP = "neurips-2026-smart-buildings"
EXISTING_SB20 = REPO / "kaggle/build/sb20-hbd-v4-final/submission.ipynb"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def notebook(cells):
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def mount_block() -> str:
    """The competition-mount discovery of the shipped notebooks (kaggle/build_notebook.py), verbatim."""
    nb = json.loads(EXISTING_SB20.read_text(encoding="utf-8"))
    s = "".join(nb["cells"][1]["source"])
    a = s.index("import time as _time")
    b = s.index('print("Competition data folder:"')
    b = s.index("\n", b) + 1
    return s[a:b]


def serve_block() -> str:
    """The gateway wrapper cell of the shipped notebooks, verbatim (uses PolicyImpl)."""
    nb = json.loads(EXISTING_SB20.read_text(encoding="utf-8"))
    return "".join(nb["cells"][2]["source"])


SIBLING_IMPORT = re.compile(
    r"^try:[^\n]*\n(?:    from \w+ import [^\n]+\n)+except ImportError:\n(?:    from \.\w+ import [^\n]+\n)+",
    re.MULTILINE)


def part_source(path: Path) -> str:
    """A module's code as one part of the single controller file: sibling imports, the
    `from __future__` line (once, in the header) and `__all__` removed; nothing else changed."""
    text = path.read_text(encoding="utf-8")
    text, n = SIBLING_IMPORT.subn("", text)
    text = re.sub(r"^from __future__ import annotations\n", "", text, flags=re.MULTILINE)
    text = re.sub(r"^__all__ = \[[^\]]*\]\n", "", text, flags=re.MULTILINE)
    return text.rstrip() + "\n"


CONTROLLER_PARTS = (
    ("Part 1 - Heat-Balance Dispatch (public notebook by **nmindui**, third-party code, unmodified)",
     "The base controller: a per-zone heat-balance observer identified online, a dispatcher that "
     "enumerates air-handler operating points and solves damper and coil duty in closed form, and an "
     "occupancy sensor that releases rooms it can prove empty.",
     REPO / "policies/ext_hbd.py"),
    ("Part 2 - Weather regime + safety layer (public notebook by **elreyleon**, third-party code)",
     "Two CMA-ES-tuned sets of HBD's 23 constants (mild / cold), switched when the 24 h mean outdoor "
     "temperature crosses -16 C, plus a sanitizer. Leaderboard 0.00946 (our `sb12`).",
     REPO / "policies/ext_hbd_regime.py"),
    ("Part 3 - sb17 (ours): comfort-margin floor, exact AHU dispatch and pump head, tariff weights, idle-tank setback",
     "Report Section 3.2 (1). The margin floor alone gives +1.14% on b8. Leaderboard 0.00939.",
     REPO / "policies/hbd_super.py"),
    ("Part 4 - sb18 (ours): deep-cold preheat guard",
     "Report Section 3.2 (3). Adds a preheat lead in deep cold; its thresholds are chosen in stage 2 below.",
     REPO / "policies/hbd_super_v2.py"),
    ("Part 5 - sb19 (ours): Bayesian occupancy filter, no 72 h boiler hold, idle hot water 310 K",
     "Report Section 3.2 (2). Student-t filter over occupants per room, tiered release thresholds. "
     "Leaderboard 0.00934.",
     REPO / "policies/hbd_super_v3.py"),
    ("Part 6 - sb20 (ours): the tunable knobs",
     "`SB20Policy` = Part 5 with the seven constants and the guard thresholds read from a params dict. "
     "With `params={}` it is exactly sb19; the values come from the tuning below (stage 1 and 2).",
     REPO / "kaggle/sb20e2e/sb20_policy.py"),
)


def build_tune(slug: str, fast: bool) -> dict:
    ctrl = "sb20_out/sb20_src/sb20_controller.py"
    intro = f"""
# {slug}-tune — the sb20 controller, built and tuned end to end (notebook A of 2)

Read top to bottom. The whole controller is written out below, part by part, into one file
(`{ctrl}`), from the public base controller to our final mechanisms; nothing is
imported except numpy and the competition's own simulator. Then the notebook tunes it on the
competition's training scenarios exactly as we did to obtain **sb20**:

1. **Stage 1, CMA-ES over 7 constants** (5 generations x 8 candidates, seed 2026) on TRAIN6: six 5-day
   scenarios from buildings 1, 2 and 7, disjoint from our b8 / EVAL6 benches. A candidate with more than
   5 false occupancy releases is penalised.
2. **Stage 2, deep-cold preheat guard**: four settings with the tuned constants on two 30-day Fairbanks
   scenarios; the cheapest one with no false release wins.
3. **Stage 3, check on b8** (one official building, 5 climates, 7 days): sb19 vs the result.

Output in `/kaggle/working/sb20_out/`: `sb20_params.json` and `sb20_src/sb20_controller.py` (the input of
notebook B `{slug}-submit`), `report.md`, `tune_state.json` (every evaluation).
CPU only, 4 worker processes; expected run time 6-8 h (`FAST = True`: about 3 h).

Credits: Parts 1-2 are public work (nmindui; elreyleon), copied unmodified. Parts 3-6 and the tuning are ours.
"""
    c_setup = f'''
"""Locate the competition data (it holds the simulator and the training scenarios)."""
import os, sys
from pathlib import Path

{mount_block()}
WORK = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
os.chdir(WORK)
OUT = WORK / "sb20_out"
SRC = OUT / "sb20_src"
SRC.mkdir(parents=True, exist_ok=True)
print("working dir:", WORK, "| CPUs:", os.cpu_count(), flush=True)
'''
    cells = [md(intro), code(c_setup),
             md("## The controller\n\nEach cell below appends one part to `" + ctrl + "`."),
             code(f"%%writefile {ctrl}\n" + '"""sb20 controller: public Heat-Balance Dispatch + weather regime (Parts 1-2) and our sb17-sb20 mechanisms (Parts 3-6)."""\nfrom __future__ import annotations\n')]
    for title, text, path in CONTROLLER_PARTS:
        cells.append(md(f"### {title}\n\n{text}"))
        cells.append(code(f"%%writefile -a {ctrl}\n\n# {'=' * 100}\n# {re.sub(r'[*]', '', title)}\n# {'=' * 100}\n" + part_source(path)))
    cells.append(code(f'''
"""Load the controller just written and check that it constructs."""
sys.path.insert(0, str(SRC))
import importlib
import sb20_controller
importlib.reload(sb20_controller)
print("controller classes:", [n for n in ("HeatBalanceDispatchPolicy", "TunedPolicy", "HBDSuper", "HBDSuperV2", "HBDSuperV3", "SB20Policy") if hasattr(sb20_controller, n)])
'''))
    cells.append(md("## Simulator speed patch (optional)\n\nOur patch to the simulator's hot loops. It changes no number "
                    "(checked bit for bit against the plain simulator); without it the tuning gives the same result, only slower."))
    fp = (REPO / "sbx/fastpatch.py").read_text(encoding="utf-8")
    fp_b64 = base64.b64encode(zlib.compress(fp.encode("utf-8"), 9)).decode("ascii")
    fp_sha = hashlib.sha256(fp.encode("utf-8")).hexdigest()
    cells.append(code(f'''
"""Write fastpatch.py (sbx/fastpatch.py in our repo, sha256 {fp_sha}).
Infrastructure, not part of the method: it caches and vectorises the simulator's air-side solve
and zone means. Stored compressed because Kaggle's notebook runtime altered it when it was
written with %%writefile (SyntaxError at line 226), which silently fell back to the 2.4x
slower plain simulator."""
import base64, hashlib, zlib
_src = zlib.decompress(base64.b64decode("{fp_b64}")).decode("utf-8")
assert hashlib.sha256(_src.encode("utf-8")).hexdigest() == "{fp_sha}", "fastpatch source corrupted"
(SRC / "fastpatch.py").write_text(_src, encoding="utf-8")
print("wrote", SRC / "fastpatch.py", len(_src.splitlines()), "lines")
'''))
    cells.append(md("## The tuning procedure\n\nStage 1 (CMA-ES), stage 2 (guard), stage 3 (b8 check). Each simulation runs in a "
                    "worker process, so the code is a file the workers import."))
    cells.append(code("%%writefile sb20_out/sb20_src/sb20_tune.py\n" + (REPO / "kaggle/sb20e2e/sb20_tune.py").read_text(encoding="utf-8")))
    cells.append(code('''
"""Check that every file written above compiles, and that the speed patch installs."""
import py_compile, subprocess
for _f in ("sb20_controller.py", "fastpatch.py", "sb20_tune.py"):
    py_compile.compile(str(SRC / _f), doraise=True)
    print("compiles:", _f)
_probe = subprocess.run([sys.executable, "-c", (
    "import sys; sys.path[:0] = [%r, %r]; import os; os.chdir(%r); "
    "from smart_buildings import evaluate; import fastpatch; print(len(fastpatch.apply(None)), 'patches')"
) % (str(SRC), COMPETITION_DATA_FOLDER, COMPETITION_DATA_FOLDER)], capture_output=True, text=True)
print(_probe.stdout.strip(), _probe.stderr.strip()[-500:])
if "patches" not in _probe.stdout or _probe.stdout.strip().startswith("0 "):
    raise RuntimeError("fastpatch does not install: the tuning would run 2.4x slower")
'''))
    cells.append(code(f'''
"""Run the tuning. Its log streams below; every result is also saved to tune_state.json."""
import subprocess, time

FAST = {fast!r}   # True: 3 CMA generations and no b8 check
TUNE_ARGS = ["--gens", "3", "--val-days", "0"] if FAST else []
TUNE_ARGS = os.environ.get("SB20_TUNE_ARGS", "").split() or TUNE_ARGS  # local smoke tests only
cmd = [sys.executable, "-u", str(SRC / "sb20_tune.py"),
       "--mount", COMPETITION_DATA_FOLDER, "--out", str(OUT), "--workers", "4", *TUNE_ARGS]
print(" ".join(cmd), flush=True)
t0 = time.time()
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
print(f"tuning exited with {{rc}} after {{(time.time() - t0) / 3600:.2f}} h", flush=True)
if rc != 0 or not (OUT / "sb20_params.json").is_file():
    raise RuntimeError("tuning failed: no sb20_params.json")
'''))
    cells.append(code('''
"""Result: the parameters notebook B will serve, and the report."""
import json
print(json.dumps(json.loads((OUT / "sb20_params.json").read_text()), indent=2))
print((OUT / "report.md").read_text())
'''))
    return notebook(cells)


def build_submit(slug: str, user: str) -> dict:
    intro = f"""
# {slug}-submit — serve the controller built by `{slug}-tune` (notebook B of 2)

Attaches the output of notebook A (`{user}/{slug}-tune`) and reads from it:
- `sb20_out/sb20_params.json`: the constants and guard thresholds A found;
- `sb20_out/sb20_src/sb20_controller.py`: the controller A wrote out part by part (public HBD + regime, our sb17-sb20).

No tuned number is written in this notebook: if A's output is missing, the run stops with an error.
CPU only, internet off; every action is clipped into the scenario's action space.
"""
    c1 = f'''
"""Locate the competition data and notebook A's output; build the policy class from it."""
import importlib, json, os, sys
from pathlib import Path

{mount_block()}
EVALUATION_FOLDER = COMPETITION_DATA_FOLDER + "kaggle_evaluation"
for _path in (EVALUATION_FOLDER, COMPETITION_DATA_FOLDER):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# Notebook A's output: /kaggle/input/<A>/sb20_out/... (Kaggle has also nested it one level deeper).
_override = os.environ.get("SB20_TUNE_OUTPUT")
_roots = [Path(_override)] if _override else [Path("/kaggle/input")]
_hits = sorted(p for r in _roots if r.is_dir() for p in r.rglob("sb20_params.json"))
if not _hits:
    raise RuntimeError(f"sb20_params.json not found under {{_roots}}: attach the output of {user}/{slug}-tune")
PARAMS_FILE = _hits[0]
SRC = PARAMS_FILE.parent / "sb20_src"
if not (SRC / "sb20_controller.py").is_file():
    raise RuntimeError(f"{{SRC}} has no sb20_controller.py")
sys.path.insert(0, str(SRC))
PARAMS = json.loads(PARAMS_FILE.read_text())
print("params from", PARAMS_FILE, flush=True)
print(json.dumps(PARAMS, indent=2), flush=True)

_policy_module = importlib.import_module("sb20_controller")
PolicyImpl = _policy_module.SB20Policy
PolicyImpl.PARAMS = dict(PARAMS)
print("Policy class:", PolicyImpl.__module__ + "." + PolicyImpl.__qualname__, flush=True)
'''
    return notebook([md(intro), code(c1), code(serve_block())])


def meta(kid: str, title: str, kernel_sources: list[str]) -> dict:
    return {"id": kid, "title": title, "code_file": "notebook.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "keywords": [], "dataset_sources": [], "kernel_sources": kernel_sources,
            "competition_sources": [COMP], "model_sources": []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", default="sb20-e2e")
    ap.add_argument("--user", default="coderntt")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--out-root", default=str(REPO / "kaggle/build"))
    args = ap.parse_args()
    root = Path(args.out_root)
    a_slug, b_slug = f"{args.slug}-tune", f"{args.slug}-submit"
    for sub, nb, md_ in ((a_slug, build_tune(args.slug, args.fast), meta(f"{args.user}/{a_slug}", a_slug, [])),
                         (b_slug, build_submit(args.slug, args.user),
                          meta(f"{args.user}/{b_slug}", b_slug, [f"{args.user}/{a_slug}"]))):
        d = root / sub
        d.mkdir(parents=True, exist_ok=True)
        (d / "notebook.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps(md_, indent=2), encoding="utf-8")
        print("built", d)


if __name__ == "__main__":
    main()
