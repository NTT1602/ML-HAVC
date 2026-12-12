#!/usr/bin/env python3
"""Build a single readable sb19 submission notebook: the whole controller is defined in plain code
cells, top to bottom (public Heat-Balance Dispatch + weather regime, then our sb17-sb19 parts),
followed by the gateway cell. No embedded or compressed modules, no %%writefile, no imports of
our own code; only numpy, the standard library and the competition's kaggle_evaluation.

Same sources as kaggle/build/sb19-hbd-bayes-occ (checked identical), so the actions are the same.
Usage: python kaggle/build_sb19_readable.py [--slug sb19-hbd-readable] [--user coderntt]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_sb20_e2e import COMP, REPO, code, md, mount_block, notebook, part_source, serve_block

PARTS = (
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
     "The margin floor (0.03 K) stops the dispatcher from aiming exactly at the comfort-band edge; alone it "
     "gives +1.14% on our b8 bench. Leaderboard 0.00939.",
     REPO / "policies/hbd_super.py"),
    ("Part 4 - sb18 (ours): deep-cold preheat guard",
     "When the outdoor mean is below -6 C and the cold gap above 8 K, add a preheat lead proportional to the "
     "gap; removes the 06:00 comfort penalty of 30-day Fairbanks runs. Leaderboard 0.00940.",
     REPO / "policies/hbd_super_v2.py"),
    ("Part 5 - sb19 (ours): Bayesian occupancy filter, no 72 h boiler hold, idle hot water 310 K",
     "A Student-t Bayesian filter over the occupants of each room releases empty rooms in tiers of posterior "
     "emptiness (0.88 / 0.992 cooling / 0.995 heating) with no false release on our benches; two boiler "
     "settings cut standing loss in the corrected simulator. Leaderboard 0.00934.",
     REPO / "policies/hbd_super_v3.py"),
)


def build(slug: str) -> dict:
    intro = f"""
# {slug} — sb19 controller, written out top to bottom

The whole controller is defined in the cells below, in the order it was built: the public base
controller (Parts 1-2, credited to their authors and copied unmodified), then our three versions
(Parts 3-5). The last cell serves `HBDSuperV3` (sb19) to the competition gateway.

Nothing is imported except numpy, the Python standard library and the competition's own
`kaggle_evaluation` package. No training or tuning runs here: every constant is fixed in the code
(the ones we chose come from ablations on our local benches; Parts 1-2 carry their authors' values).
CPU only, internet off; every action is clipped into the scenario's action space.

Leaderboard: sb12 (Parts 1-2) 0.00946, sb17 0.00939, sb18 0.00940, **sb19 0.00934**.
"""
    setup = f'''
"""Locate the competition data and make its kaggle_evaluation package importable."""
import os
import sys
from pathlib import Path

{mount_block()}
EVALUATION_FOLDER = COMPETITION_DATA_FOLDER + "kaggle_evaluation"
for _path in (EVALUATION_FOLDER, COMPETITION_DATA_FOLDER):
    if _path not in sys.path:
        sys.path.insert(0, _path)
'''
    cells = [md(intro), code(setup)]
    for i, (title, text, path) in enumerate(PARTS):
        body = part_source(path)
        if i == 0:
            body = "from __future__ import annotations\n\n" + body
        cells += [md(f"## {title}\n\n{text}"), code(body)]
    cells += [md("## Serve sb19\n\nOne `SubmissionPolicy` per scenario; it wraps `HBDSuperV3` and guarantees a valid action."),
              code('PolicyImpl = HBDSuperV3\nprint("Policy class:", PolicyImpl.__qualname__, flush=True)'),
              code(serve_block())]
    return notebook(cells)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", default="sb19-hbd-readable")
    ap.add_argument("--user", default="coderntt")
    args = ap.parse_args()
    d = REPO / "kaggle/build" / args.slug
    d.mkdir(parents=True, exist_ok=True)
    (d / "notebook.ipynb").write_text(json.dumps(build(args.slug), indent=1), encoding="utf-8")
    meta = {"id": f"{args.user}/{args.slug}", "title": args.slug, "code_file": "notebook.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False,
            "enable_tpu": False, "enable_internet": False, "keywords": [], "dataset_sources": [],
            "kernel_sources": [], "competition_sources": [COMP], "model_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("built", d)


if __name__ == "__main__":
    main()
