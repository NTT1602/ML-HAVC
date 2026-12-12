"""Resumable bench of the HBD family against ApexCrown (sbx.evalrun, 30 days, corrected sim, --fast).

sbx.evalrun writes one JSON per finished scenario and no mid-episode checkpoint, so a shutdown loses only the
scenarios still running. `run` re-launches exactly the missing ones under the same tag; `report` scores every
tag from its per-scenario JSONs (not from summary.json, which only covers the last batch).

  python -m rl.hbd_bench run --which hbd,regime --set genhold6 --workers 6
  python -m rl.hbd_bench run --which apex,hbd,regime --set b8 --workers 6
  python -m rl.hbd_bench report
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

SETS = {
    "genhold6": ("building_hold_000/fairbanks_g1", "building_hold_000/minneapolis_g1", "building_hold_003/fairbanks_g1",
                 "building_hold_003/minneapolis_g1", "building_hold_003/phoenix_g5", "building_hold_007/singapore_g1"),
    "b8": tuple(f"building_train_8/{w}" for w in ("atlanta_1", "denver_6", "fairbanks_8", "phoenix_4", "singapore_7")),
}
POLICIES = {  # key -> (evalrun policy, params file or None, tag stem)
    "apex": ("policies.ext_apex_crown:ApexCrownPolicy", None, "ext_apexcrown"),
    "hbd": ("policies.ext_hbd:HeatBalanceDispatchPolicy", None, "ext_hbd"),
    "regime": ("policies.ext_hbd_regime:TunedPolicy", None, "ext_hbdregime"),
    "tuned": ("policies.hbd_tune:HBDRegime", "runs/es/hbd_r1/final_params.json", "hbd_tuned_r1"),  # CMA mean after gen 6
}


def tag_of(key, set_name):
    return f"{POLICIES[key][2]}_{set_name}"


def missing(key, set_name):
    out = ROOT / "results" / tag_of(key, set_name)
    return [s for s in SETS[set_name] if not (out / (s.replace("/", "__") + ".json")).exists()]


def cmd_run(a):
    for key in a.which.split(","):
        todo = missing(key, a.set)
        if not todo:
            print(f"[bench] {tag_of(key, a.set)}: complete", flush=True)
            continue
        policy, params, _ = POLICIES[key]
        cmd = [PY, "-m", "sbx.evalrun", "--policy", policy, "--scenario", *todo, "--steps", str(a.steps),
               "--sim", "corrected", "--workers", str(min(a.workers, len(todo))), "--fast", "--tag", tag_of(key, a.set)]
        if params:
            cmd += ["--params", params]
        print(f"[bench] {tag_of(key, a.set)}: running {len(todo)} missing scenario(s)", flush=True)
        subprocess.run(cmd, cwd=ROOT, check=False)
    cmd_report(a)


def score_tag(tag, set_name):
    rows = {}
    for s in SETS[set_name]:
        f = ROOT / "results" / tag / (s.replace("/", "__") + ".json")
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            c = d.get("components", {})
            rows[s] = dict(score=abs(d["mean_per_step_reward"]), steps=d["steps"],
                           comfort=c.get("sum_comfort"), energy=c.get("sum_energy"), carbon=c.get("sum_carbon"))
    return rows


def cmd_report(a=None):
    for set_name in SETS:
        print(f"\n=== {set_name} (30 days, corrected) ===")
        table = {k: score_tag(tag_of(k, set_name), set_name) for k in POLICIES}
        head = "scenario".ljust(36) + "".join(k.rjust(11) for k in POLICIES)
        print(head)
        for s in SETS[set_name]:
            print(s.ljust(36) + "".join((f"{table[k][s]['score']:.6f}" if s in table[k] else "-").rjust(11)
                                        for k in POLICIES))
        print("mean (complete)".ljust(36) + "".join(
            (f"{sum(r['score'] for r in table[k].values()) / len(table[k]):.6f}" if len(table[k]) == len(SETS[set_name])
             else f"{len(table[k])}/{len(SETS[set_name])}").rjust(11) for k in POLICIES))
        both = [s for s in SETS[set_name] if all(s in table[k] for k in POLICIES if table[k])]
        if both:
            for k in POLICIES:
                if k != "apex" and table[k] and table["apex"]:
                    common = [s for s in SETS[set_name] if s in table[k] and s in table["apex"]]
                    if common:
                        ra = sum(table["apex"][s]["score"] for s in common)
                        rk = sum(table[k][s]["score"] for s in common)
                        print(f"  {k} vs apex on {len(common)} common scenario(s): {100 * (rk / ra - 1):+.2f}%")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--which", default="hbd,regime")
    r.add_argument("--set", choices=list(SETS), default="genhold6")
    r.add_argument("--steps", type=int, default=8641)
    r.add_argument("--workers", type=int, default=6)
    sub.add_parser("report")
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
