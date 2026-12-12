"""Overnight run (2026-12-07): Alex Chilton's residual PPO net on the ApexCrown base (Chapter 6 of rlstudy/BAO_CAO.md).

  1. train: rl/alexft_train.py --base apex --init runs/alexft/init_ft258k_zerohead.pt (trunk of our ft 258k, heads zero,
     so step 0 is exactly ApexCrown), pool = his train buildings minus b8 + our 64 generated ones;
  2. every snapshot (ckpt_*.pt) and final.pt: score on EVAL6 and b8 with rl/alexft_eval.py (2 workers, after training);
  3. write runs/alexft/summary_apex_res.txt (vs ApexCrown, the rule under it).

    python -u rl/alexapex_overnight.py [--steps 600000] [--snap-every 150000] [--workers 6] [--run apex_res]
        [--reward paired] [--log-std -2.5]     (E1b: python -u rl/alexapex_overnight.py --run apex_paired --steps 300000
                                                  --snap-every 100000 --reward paired --log-std -2.5 --workers 4)
Resumable: re-running skips finished stages (training resumes from latest.pt; evals with an existing json are skipped).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
OUT = REPO / "runs" / "alexft"
RUN = CK = None  # set in main() from --run


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(OUT / f"overnight_{RUN}.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def scores(tag):
    p = OUT / f"eval_{tag}.json"
    return {r["sid"]: r["score"] for r in json.loads(p.read_text(encoding="utf-8"))["rows"]} if p.exists() else None


def _steps(p):
    import torch
    return int(torch.load(p, map_location="cpu", weights_only=False)["steps"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="600000")
    ap.add_argument("--snap-every", default="150000")
    ap.add_argument("--workers", default="6")
    ap.add_argument("--run", default="apex_res")
    ap.add_argument("--reward", default="raw", help="paired: minus an ApexCrown shadow on the same scenario (E1b)")
    ap.add_argument("--log-std", default=None)
    a = ap.parse_args()
    global RUN, CK
    RUN, CK = a.run, OUT / "root" / "data" / "skynet" / a.run
    if not (CK / "final.pt").exists():
        cmd = [PY, "-u", str(REPO / "rl" / "alexft_train.py"), "--run", RUN, "--steps", a.steps, "--workers", a.workers,
               "--base", "apex", "--init", str(OUT / "init_ft258k_zerohead.pt"), "--snap-every", a.snap_every, "--reward", a.reward]
        if a.log_std is not None:
            cmd += ["--log-std", a.log_std]
        if (CK / "latest.pt").exists():
            cmd.append("--resume")
        log("train: " + " ".join(cmd[2:]))
        with open(OUT / f"train_{RUN}.log", "a", encoding="utf-8") as f:
            rc = subprocess.call(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
        log(f"train exit {rc}")
        if not (CK / "final.pt").exists():
            log("no final.pt; evaluating the snapshots that exist")
    cks = sorted(CK.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if (CK / "final.pt").exists() and not any(c.stem == f"ckpt_{_steps(CK / 'final.pt')}" for c in cks):
        cks.append(CK / "final.pt")  # final.pt is usually the last snapshot: not scored twice
    for c in cks:
        name = c.stem.replace("ckpt_", "")
        for st, pre in (("eval6", ""), ("b8", "b8_"), ("train6", "tr_")):  # train6: did it optimize where it trained?
            tag = f"{pre}{RUN.replace('_', '')}_{name}"
            if scores(tag) is None:
                log(f"eval {tag}")
                subprocess.call([PY, "-u", str(REPO / "rl" / "alexft_eval.py"), "--policy", "rl", "--ckpt", str(c),
                                 "--tag", tag, "--set", st, "--workers", "3"], cwd=REPO,
                                stdout=open(OUT / f"eval_{tag}.log", "w", encoding="utf-8"), stderr=subprocess.STDOUT)
    lines = []
    names = {"": "EVAL6 (our held-out)", "b8_": "b8 (Alex held-out)", "tr_": "TRAIN6 (in the training pool)"}
    for pre, base in (("", "apex"), ("b8_", "b8_apex"), ("tr_", "tr_apex")):
        ref = scores(base)
        lines.append(f"== {names[pre]}: ApexCrown {sum(ref.values()) / len(ref):.5f}")
        for c in cks:
            s = scores(f"{pre}{RUN.replace('_', '')}_{c.stem.replace('ckpt_', '')}")
            if not s or len(s) != len(ref):
                lines.append(f"  {c.name}: missing"); continue
            m = sum(s.values()) / len(s); wins = sum(s[k] < ref[k] for k in ref)
            per = " ".join(f"{k.split('/')[-1]} {100 * (ref[k] - s[k]) / ref[k]:+.1f}%" for k in ref)
            lines.append(f"  {c.name:<16} {m:.5f}  vs ApexCrown {100 * (sum(ref.values()) / len(ref) - m) / (sum(ref.values()) / len(ref)):+.2f}%"
                         f"  wins {wins}/{len(ref)}  | {per}")
    (OUT / f"summary_{RUN}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("summary:\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
