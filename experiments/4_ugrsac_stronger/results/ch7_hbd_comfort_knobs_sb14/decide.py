"""Apply the pre-registered rule of rlstudy/CH7_KE_HOACH.md section 6 to chapter 7 seed 0. Prints one word."""
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
def last(name):
    f = run / name
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()] if f.exists() else []
    return max(rows, key=lambda r: r["steps"]) if rows else None
e, b = last("evals_d7.jsonl"), last("evals_d7_b8.jsonl")
if not e or not b:
    print("missing"); sys.exit(0)
ep, bp = e["pct"], b["pct"]
verdict = "improves" if ep >= 0.5 and bp >= 0.0 else ("neutral" if abs(ep) <= 0.5 and abs(bp) <= 0.5 else "loses")
(run / "verdict.json").write_text(json.dumps(dict(eval6_pct=ep, b8_pct=bp, verdict=verdict, steps=e["steps"]), indent=1))
print("seed1" if verdict == "improves" else "oracle")
