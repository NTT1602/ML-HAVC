"""The RL story: one core algorithm (SAC), one change per chapter, decided by the previous chapter's result.

    python -m rlstudy.story run --chapters 1,2 --parallel 2 --eval-workers 2 [--stop-at 08:30]
    python -m rlstudy.story calibrate          (comfort budget for chapter 3; run automatically)
    python -m rlstudy.story report             -> runs/rlstudy/story/STORY.md + figs/

Constant in every chapter (so a difference between chapters is the chapter's change alone):
    base pid_water (starter kit); residual interface of rlstudy.core (u in [-1,1]^3 every hour);
    SAC, 64x64 nets, gamma 0.97; 8000 decisions, 2 envs, 4 checkpoints;
    held-out bench: the 6 EVAL6 scenarios x 7 days, paired against the base (u = 0);
    seeds 0, 1, 2. Same seed => same sequence of training windows across chapters 2-4,
    so their training curves are paired too.

Chapters (folders runs/rlstudy/story/<key>/sac_s<seed>; chapter 1 seed 0 is the existing
runs/rlstudy/zoo_pid/sac_s0, nothing is retrained or overwritten):
    1  plain SAC, v1 environment (whole 30-day scenarios streamed)
    2  + v2 environment: new random scenario and start date every 2 days  (data)
    3  2 + comfort as a constraint, Lagrangian SAC (rlstudy/story_sac.py)    (objective)
    4  2 + warm-up plays the base controller (u = 0) for 1000 decisions      (starting point)

The decision rules that read the results were written before the results (DECISION_RULES).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from rlstudy import core

R = core.ROOT / "runs" / "rlstudy"
STORY = R / "story"
FIGS = STORY / "figs"
SEEDS = (0, 1, 2)
BUDGET, N_ENVS, N_CKPT, DAYS = 8000, 2, 4, 7
CALIB = STORY / "calib_pid_v2.json"
LOG = core.ROOT.parents[1] / "rl_story_log.txt"

COLD = ("fairbanks", "minneapolis")
WARM = ("singapore", "phoenix")

CHAPTERS = {
    1: dict(key="ch1_plain", label="1. plain SAC (v1)", tick="ch1\nplain SAC\n(v1 data)", args=[], reuse={0: "runs/rlstudy/zoo_pid/sac_s0"},
            title="SAC nguyên bản thất bại, và thất bại như thế nào",
            question="Một thuật toán RL chuẩn, đặt ở tầng giám sát trên pid_water, học được gì từ 8000 giờ mô phỏng?",
            change="(mốc) SAC nguyên bản, môi trường v1: chạy liền từng kịch bản 30 ngày.",
            lit="SAC là baseline chính thức của simulator sbsim (Goldfeder & Sipple, arXiv 2410.03756)."),
    2: dict(key="ch2_data", label="2. + diverse data (v2)", tick="ch2\n+ diverse\ndata (v2)", args=["--resample-days", "2"],
            title="Sửa dữ liệu: domain randomization",
            question="H1: SAC cắt sưởi vì chưa từng thấy mùa đông? Nếu cho thấy đủ loại khí hậu và mùa, nó có thôi cắt sưởi ở vùng lạnh không?",
            change="Môi trường v2: cứ 2 ngày bốc lại ngẫu nhiên kịch bản và ngày bắt đầu (`--resample-days 2`). Mọi thứ khác giữ nguyên.",
            lit="NOMAD-RL (arXiv 2609.05822): domain randomization để tổng quát hoá; tổng quan RL-HVAC 2024: train thiếu đa dạng điều kiện ngoại sinh là rào cản chính."),
    3: dict(key="ch3_constraint", label="3. + comfort constraint", tick="ch3\n+ comfort\nconstraint", args=["--resample-days", "2", "--comfort-budget", "@calib"],
            title="Sửa mục tiêu: comfort là ràng buộc (SAC-Lagrangian)",
            question="H2: phạt comfort trong reward không đủ mạnh hoặc đến muộn. Ràng buộc tường minh 'comfort không tệ hơn base' có chặn được kiểu đổi comfort lấy năng lượng không, và RL phải trả giá bao nhiêu?",
            change="Chương 2 + ràng buộc: chi phí comfort trung bình ≤ mức của chính base trên phân phối train; nhân tử Lagrange λ học bằng dual ascent (RCPO).",
            lit="SAC có ràng buộc cho bơm nhiệt (arXiv 2409.19716); RCPO (Tessler et al., ICLR 2019); tổng quan 2611.03152: phạt trong reward không bảo đảm an toàn."),
    4: dict(key="ch4_prefill", label="4. + start from the rule", tick="ch4\n+ start from\nthe rule", args=["--resample-days", "2", "--prefill", "1000"],
            title="Sửa điểm xuất phát: học từ hành vi của rule trước",
            question="Giai đoạn khởi động bằng hành động ngẫu nhiên có hại không? Nếu 1000 quyết định đầu là hành vi của base (u = 0), SAC học nhanh hơn và ít thua base hơn trong lúc học không?",
            change="Chương 2 + khởi động: 1000 quyết định đầu (trong cùng ngân sách 8000) đi theo base thay vì 100 quyết định ngẫu nhiên.",
            lit="RUBICON (rule làm regularizer cho RL), Gnu-RL (bắt chước rồi tinh chỉnh); arXiv 2606.01665: trên sbsim, buffer đổ sẵn dữ liệu rule lại làm SAC kém đi (96% khoảng thua)."),
    # Former chapter 7 (TD3+BC toward the rule, key "ch7_bcreg") was dropped on 2026-12-09 by the user: one seed
    # (-5.3% vs pid_water) stays in runs/rlstudy/story/ch7_bcreg/sac_s0. The new chapter 7 (RL on the knobs of the
    # strongest controller, HBD/sb13) lives outside this pid story: rlstudy/CH7_KE_HOACH.md.
}

DECISION_RULES = """\
Luật đọc kết quả (viết ngày 2026-12-06, trước khi có kết quả các chương 2–4):

- **Đơn vị.** "% so với base" = (điểm base − điểm policy) / điểm base. Gộp mọi bước, 6 kịch bản held-out × 7 ngày. Dương là tốt hơn base. Vùng lạnh = fairbanks + minneapolis (4 kịch bản), vùng nóng = singapore + phoenix (2 kịch bản).
- **"u_lạnh"** = mức dịch trung bình của mép dưới dải nhiệt (K) mà policy chọn trong các giờ trời dưới 0 °C. Âm nghĩa là hạ sưởi.
- **Chương 2.**
  - H1 (dữ liệu) được ủng hộ nếu, so với chương 1, % vùng lạnh tăng ≥ 20 điểm VÀ u_lạnh tăng ≥ 1 K.
  - H2 (mục tiêu) còn đứng nếu ở chương 2 % vùng lạnh vẫn < −10% HOẶC u_lạnh vẫn ≤ −1 K.
- **Chương 3.**
  - Ràng buộc giữ được trên held-out nếu comfort của policy ≤ 1.05 × comfort của base.
  - Hiệu quả so với chương 2 tính theo hiệu từng cặp cùng seed.
- **Chương 4.**
  - So với chương 2, ghép cặp theo seed: % cuối, % ở checkpoint sớm nhất, điểm train trong 2000 quyết định đầu.
  - Các chương 2–4 có cùng chuỗi cửa sổ train khi cùng seed.
- **Chương 7 cũ (BC, đã bỏ ngày 2026-12-09; giữ lại để đối chiếu).**
  - So với chương 4, ghép cặp theo seed: % cuối và % ở từng checkpoint.
  - BC regularizer "giúp" nếu % cuối tốt hơn chương 4 ở mọi seed đã xong. "Vượt base" nếu % cuối > 0 ở mọi seed.
  - Xem `bc.csv`: nếu mean|μ| → 0 thì policy đã co về rule (α quá nhỏ), kết quả ≈ 0% là đúng dự đoán chứ không phải RL học được gì.
- **Số seed.** Kết luận chỉ coi là chắc khi đủ 3 seed và dấu của hiệu số giống nhau ở cả 3 seed.
"""


def run_dir(ch, seed):
    c = CHAPTERS[ch]
    return c.get("reuse", {}).get(seed) or f"runs/rlstudy/story/{c['key']}/sac_s{seed}"


# --------------------------------------------------------------------------- runner
_lock = threading.Lock()


def log(msg, path=None):
    with _lock:
        print(msg, flush=True)
        with open(path or LOG, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


def _sh(cmd, tag, logpath):
    log(f"{tag} > {' '.join(cmd[2:])}", logpath)
    p = subprocess.Popen(cmd, cwd=str(core.ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        line = line.rstrip()
        if not line or "warn" in line.lower():
            continue
        log(f"{tag} {line}", logpath)
    return p.wait()


def budget_value():
    if not CALIB.exists():
        raise RuntimeError("chapter 3 needs the comfort budget: python -m rlstudy.story calibrate")
    return json.loads(CALIB.read_text(encoding="utf-8"))["comfort_per_step"]


def do_item(ch, seed, a):
    rel = run_dir(ch, seed)
    d = core.ROOT / rel
    tag = f"[ch{ch} s{seed}]"
    if getattr(a, "dry_run", False):
        args = ["<budget from calibrate>" if x == "@calib" else x for x in CHAPTERS[ch]["args"]]
        log(f"{tag} would {'train + ' if not (d / 'done.json').exists() else ''}evaluate {rel}  extra args: {' '.join(args) or '-'}", a.log)
        return True
    if not (d / "done.json").exists():
        args = [f"{budget_value():.6f}" if x == "@calib" else x for x in CHAPTERS[ch]["args"]]
        cmd = [sys.executable, "-u", "-m", "rlstudy.train_sb3", "--base", "pid", "--algo", "sac", "--steps", str(BUDGET),
               "--n-envs", str(N_ENVS), "--seed", str(seed), "--ckpts", str(N_CKPT), "--out", rel,
               "--note", f"story chapter {ch}"] + args
        t0 = time.time()
        rc = _sh(cmd, tag, a.log)
        if rc != 0 or not (d / "done.json").exists():
            log(f"{tag} training FAILED (code {rc})", a.log)
            return False
        log(f"{tag} trained in {(time.time() - t0) / 60:.0f} min", a.log)
    if not (d / f"eval_done_d{DAYS}.json").exists():
        rc = _sh([sys.executable, "-u", "-m", "rlstudy.evaluate", "ckpts", "--run", rel, "--workers", str(a.eval_workers),
                  "--days", str(DAYS)], tag, a.log)
        if rc != 0:
            log(f"{tag} evaluation FAILED (code {rc})", a.log)
            return False
    log(f"{tag} done", a.log)
    return True


def free_gb():
    """Available physical memory (GB), Windows; 99 if unknown."""
    try:
        import ctypes

        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = _MS()
        m.dwLength = ctypes.sizeof(_MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 2 ** 30
    except Exception:  # noqa: BLE001
        return 99.0


_slots = {"running": 0, "last_start": 0.0, "queue": []}


def _acquire_slot(tag, a, stop):
    """The first run always starts; a further parallel run starts only when --ram-per-run GB are
    free (re-checked every 10 s, and not sooner than 3 min after the previous start, so that
    run's memory is already counted). Slots are granted first come, first served: a run waiting
    for RAM is not overtaken by a later item when a slot frees up. Returns False if --stop-at
    passes while waiting."""
    waited = False
    with _lock:
        _slots["queue"].append(tag)
    try:
        while True:
            with _lock:
                now = time.time()
                first = _slots["queue"][0] == tag
                if first and (_slots["running"] == 0
                              or (now - _slots["last_start"] >= 180 and free_gb() >= a.ram_per_run)):
                    _slots["running"] += 1
                    _slots["last_start"] = now
                    return True
            if not waited:
                log(f"{tag} waiting for RAM before running in parallel ({free_gb():.1f} GB free, need {a.ram_per_run:.1f})", a.log)
                waited = True
            if stop and dt.datetime.now() >= stop:
                return False
            time.sleep(10)
    finally:
        with _lock:
            _slots["queue"].remove(tag)


def _release_slot():
    with _lock:
        _slots["running"] -= 1


def _deadline(s):
    if not s:
        return None
    h, m = map(int, s.split(":"))
    now = dt.datetime.now()
    t = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return t if t > now else t + dt.timedelta(days=1)


def cmd_run(a):
    chapters = [int(x) for x in a.chapters.split(",") if x.strip()]
    stop = _deadline(a.stop_at)
    log(f"\n=== story run {dt.datetime.now():%Y-%m-%d %H:%M} | chapters {chapters} | parallel {a.parallel} | "
        f"eval workers {a.eval_workers} | stop at {stop or '-'} ===", a.log)
    if 3 in chapters and not CALIB.exists() and not a.dry_run:
        rc = _sh([sys.executable, "-u", "-m", "rlstudy.story", "calibrate", "--workers", str(max(a.eval_workers, 2))],
                 "[calib]", a.log)
        if rc != 0:
            log("[calib] FAILED: chapter 3 skipped", a.log)
            chapters.remove(3)
    items = [(ch, s) for s in SEEDS for ch in chapters]  # seed-major: paired comparisons finish first
    todo = [(ch, s) for ch, s in items if not (core.ROOT / run_dir(ch, s) / f"eval_done_d{DAYS}.json").exists()]
    log(f"{len(items) - len(todo)} of {len(items)} items already finished; to do: "
        + ", ".join(f"ch{c}/s{s}" for c, s in todo), a.log)

    def guarded(item):
        tag = f"[ch{item[0]} s{item[1]}]"
        if stop and dt.datetime.now() >= stop:
            log(f"{tag} not started: past --stop-at", a.log)
            return False
        if a.dry_run:
            return do_item(*item, a)
        if not _acquire_slot(tag, a, stop):
            log(f"{tag} not started: past --stop-at", a.log)
            return False
        try:
            ok = do_item(*item, a)
        finally:
            _release_slot()
        try:
            with _lock:
                cmd_report(a, quiet=True)
        except Exception as e:  # noqa: BLE001 -- a figure bug must not stop the night
            log(f"[report] failed: {e!r}", a.log)
        return ok

    with ThreadPoolExecutor(max_workers=max(1, a.parallel)) as ex:
        results = list(ex.map(guarded, todo))
    log(f"=== story run finished {dt.datetime.now():%H:%M}: {sum(results)}/{len(todo)} items ok. "
        f"Story: {STORY / 'STORY.md'} ===", a.log)


# --------------------------------------------------------------------------- calibration (chapter 3 budget)
def _calib_task(t):
    import traceback
    try:
        return core.run_episode("pid", t["sid"], t["days"], None, t["offset"])
    except Exception:  # noqa: BLE001
        return dict(sid=t["sid"], error=traceback.format_exc())


def cmd_calibrate(a):
    """Comfort penalty per step of the base itself on the v2 training distribution (same sampling
    as rlstudy.env with resample_days=2): the 'no worse than the base' budget of chapter 3."""
    from multiprocessing import get_context

    rng = np.random.default_rng(20261206)
    held = set(core.EVAL6) | {s for s, _ in core.scenario_paths("gen_hold")}
    pool_sids = [s for s, _ in core.scenario_paths(core.TRAIN_SETS) if s not in held]
    tasks = [dict(sid=pool_sids[int(rng.integers(len(pool_sids)))], offset=int(rng.integers(0, 28)), days=2)
             for _ in range(a.windows)]
    rows = []
    with get_context("spawn").Pool(min(a.workers, len(tasks)), initializer=core.init_sim, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(_calib_task, tasks):
            if "error" in r:
                print(f"[calib] {r['sid']} FAILED\n{r['error']}", flush=True)
                continue
            rows.append(r)
            print(f"[calib] {r['sid']:<36} +{r['offset']:>2}d  score {r['score']:.5f}  comfort/step {-r['comfort'] / r['steps']:.5f}",
                  flush=True)
    n = sum(r["steps"] for r in rows)
    out = dict(base="pid", windows=len(rows), days=2, steps=n,
               comfort_per_step=-sum(r["comfort"] for r in rows) / n,
               energy_per_step=-sum(r["energy"] for r in rows) / n,
               carbon_per_step=-sum(r["carbon"] for r in rows) / n,
               score=-sum(r["reward"] for r in rows) / n,
               rows=[{k: r[k] for k in ("sid", "offset", "steps", "score", "comfort", "energy", "carbon")} for r in rows])
    STORY.mkdir(parents=True, exist_ok=True)
    CALIB.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[calib] base pid on {len(rows)} training windows: comfort {out['comfort_per_step']:.5f} per step "
          f"(budget of chapter 3), score {out['score']:.5f}", flush=True)


# --------------------------------------------------------------------------- loading + metrics
def _climate(sid):
    return sid.split("/")[1].split("_")[0] if "/" in sid else "?"


def _read_csv(p):
    import csv
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def u_by_outside(trace):
    """(outside temperature in C, lower-edge offset in K) for every recorded hour."""
    pts = []
    for sc in trace or []:
        for h in sc.get("hours", []):
            pts.append((h["f"][7] * 15.0 + 10.0, h["u"][0] * core.LOW_K))
    return np.array(pts) if pts else np.zeros((0, 2))


def metrics(run):
    f = run["final"]
    if not f or f.get("n", 0) < len(core.EVAL6):
        return None
    per = f["per_scenario"]
    cold = [v for s, v in per.items() if _climate(s) in COLD]
    warm = [v for s, v in per.items() if _climate(s) in WARM]
    pts = u_by_outside(run["trace"])
    uc = pts[pts[:, 0] < 0.0, 1] if len(pts) else np.zeros(0)
    uw = pts[pts[:, 0] > 15.0, 1] if len(pts) else np.zeros(0)
    curve = [(e["steps"], e["pct"]) for e in run["evals"] if e.get("n", 0) == len(core.EVAL6)]
    return dict(pct=f["pct"], cold=float(np.mean(cold)) if cold else math.nan, warm=float(np.mean(warm)) if warm else math.nan,
                comfort=-f["comfort"], energy=-f["energy"], carbon=-f["carbon"],
                ref_comfort=-f["ref_comfort"], ref_energy=-f["ref_energy"], ref_carbon=-f["ref_carbon"],
                score=f["score"], ref_score=f["ref_score"], per=per,
                u_cold=float(np.mean(uc)) if len(uc) else math.nan, u_warm=float(np.mean(uw)) if len(uw) else math.nan,
                curve=curve, steps=f["steps"])


def load_chapter(ch):
    from rlstudy import report
    out = []
    for s in SEEDS:
        d = core.ROOT / run_dir(ch, s)
        r = report.load_run(d) if d.exists() else None
        if r is None:
            continue
        r.update(seed=s, ch=ch, m=metrics(r), days=report.training_days_by_climate(d),
                 lag=_read_csv(d / "lagrange.csv"))
        out.append(r)
    return out


def summary(runs):
    ms = [r["m"] for r in runs if r["m"]]
    if not ms:
        return None
    keys = ("pct", "cold", "warm", "comfort", "energy", "carbon", "ref_comfort", "ref_energy", "ref_carbon", "u_cold", "u_warm")
    s = {k: float(np.nanmean([m[k] for m in ms])) for k in keys}
    s["n"] = len(ms)
    s["pcts"] = [m["pct"] for m in ms]
    return s


def paired(a_runs, b_runs, key):
    """b - a for seeds present (with metrics) in both."""
    A = {r["seed"]: r["m"] for r in a_runs if r["m"]}
    B = {r["seed"]: r["m"] for r in b_runs if r["m"]}
    return {s: B[s][key] - A[s][key] for s in sorted(set(A) & set(B))}


def curve_at(m, steps):
    for st, p in m["curve"]:
        if st == steps:
            return p
    return math.nan


def train_score_early(run, upto=2000):
    """Mean training-episode score (per 5-min step, lower is better) over the first `upto` decisions."""
    xs = [sc for t, sc in run["progress"] if t <= upto]
    return float(np.mean(xs)) if xs else math.nan


# --------------------------------------------------------------------------- figures
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CH_COLOR = {1: C[0], 2: C[1], 3: C[2], 4: C[3], 7: C[7]}        # colour follows the chapter in every figure
COMP_COLOR = {"comfort": C[4], "energy": C[5], "carbon": C[6]}
INK, INK2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
SCEN_LABEL = {s: f"{_climate(s)}\n{s.split('/')[0].replace('building_', 'b')}" for s in core.EVAL6}


def _plt():
    from rlstudy.report import _plt as p
    return p()


def _zero(ax, text="base (u = 0)"):
    ax.axhline(0, color=INK, lw=0.9)
    ax.annotate(text, xy=(1, 0), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                ha="right", va="bottom", fontsize=8, color=INK2)


def fig_arc(chs):
    plt = _plt()
    done = [c for c in sorted(chs) if summary(chs[c])]
    if not done:
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[1.1, 1]))
    for i, c in enumerate(done):
        ms = [r["m"] for r in chs[c] if r["m"]]
        ys = [m["pct"] for m in ms]
        a1.scatter([i] * len(ys), ys, s=36, color=INK2, zorder=3, edgecolor="white", linewidth=1.5)
        mean = float(np.mean(ys))
        a1.plot([i - 0.25, i + 0.25], [mean, mean], color=INK, lw=2, solid_capstyle="round", zorder=2)
        a1.annotate(f"{mean:+.1f}%", (i + 0.28, mean), va="center", fontsize=9, color=INK)
    a1.set_xticks(range(len(done)))
    a1.set_xticklabels([CHAPTERS[c]["tick"] for c in done], fontsize=8)
    a1.set_xlim(-0.5, len(done) - 0.3)
    a1.set_ylabel("held-out, % better than the base")
    a1.set_title("Each chapter changes one thing (dots = seeds, bar = mean)", loc="left", fontsize=10)
    _zero(a1)
    xs = np.arange(len(done))
    for k, (key, lab, col) in enumerate((("cold", "cold scenarios (4)", C[0]), ("warm", "warm scenarios (2)", C[1]))):
        ys = [summary(chs[c])[key] for c in done]
        a2.plot(xs, ys, color=col, lw=2, marker="o", ms=8, markeredgecolor="white", markeredgewidth=2, label=lab)
        a2.annotate(lab, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    a2.set_xticks(xs)
    a2.set_xticklabels([f"ch{c}" for c in done])
    a2.set_xlim(-0.3, len(done) - 0.3 + 0.9)
    a2.set_title("Where it wins and loses (mean over seeds)", loc="left", fontsize=10)
    a2.legend(fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.12))
    _zero(a2)
    fig.suptitle("The RL story: SAC on pid_water, one change per chapter", x=0.01, ha="left", fontsize=11)
    fig.savefig(FIGS / "arc.png")
    plt.close(fig)
    return "figs/arc.png"


def _components(ax, entries):
    """Horizontal stacked bars of comfort / energy / carbon penalty per step (x100)."""
    for i, (lab, vals) in enumerate(entries):
        left = 0.0
        for k in ("comfort", "energy", "carbon"):
            w = vals[k] * 100
            ax.barh(i, w, left=left, color=COMP_COLOR[k], height=0.55, edgecolor="white", linewidth=2,
                    label=k if i == 0 else None)
            left += w
        ax.annotate(f"{left:.2f}", (left, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(entries)))
    ax.set_yticklabels(["\n".join(textwrap.wrap(e[0], 16)) for e in entries], fontsize=8)   # long labels ran into the next panel
    ax.invert_yaxis()
    ax.set_xlabel("penalty per 5-min step (x100), lower is better")
    ax.legend(fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.2))


def _share(days):
    tot = sum(days.values()) or 1
    return {c: 100.0 * days.get(c, 0) / tot for c in ("atlanta", "denver", "fairbanks", "minneapolis", "phoenix", "singapore")}


def _mean_days(runs):
    acc = {}
    for r in runs:
        for c, v in _share(r["days"]).items():
            acc.setdefault(c, []).append(v)
    return {c: float(np.mean(v)) for c, v in acc.items()}


def _coverage(ax, groups):
    """groups: [(label, colour, {climate: share %})]; plus the held-out composition in grey."""
    clim = ("atlanta", "denver", "fairbanks", "minneapolis", "phoenix", "singapore")
    held = {c: 100.0 * sum(_climate(s) == c for s in core.EVAL6) / len(core.EVAL6) for c in clim}
    groups = groups + [("held-out bench", REF, held)]
    w = 0.8 / len(groups)
    for k, (lab, col, sh) in enumerate(groups):
        ax.bar(np.arange(len(clim)) + (k - (len(groups) - 1) / 2) * w, [sh.get(c, 0.0) for c in clim], width=w * 0.92,
               color=col, label=lab, edgecolor="white", linewidth=1)
    ax.set_xticks(range(len(clim)))
    ax.set_xticklabels(clim, fontsize=8, rotation=20)
    ax.set_ylabel("share of days (%)")
    ax.legend(fontsize=8)


def _per_scenario(ax, runs_by_ch):
    k = len(runs_by_ch)
    w = 0.7 / max(k, 1)
    for j, (ch, runs) in enumerate(runs_by_ch):
        ms = [r["m"] for r in runs if r["m"]]
        for i, s in enumerate(core.EVAL6):
            x = i + (j - (k - 1) / 2) * w
            ys = [m["per"].get(s, math.nan) for m in ms]
            ax.scatter([x] * len(ys), ys, s=22, color=CH_COLOR[ch], edgecolor="white", linewidth=1.2, zorder=3,
                       label=CHAPTERS[ch]["label"] if i == 0 else None)
            if ys:
                ax.plot([x - w * 0.4, x + w * 0.4], [np.nanmean(ys)] * 2, color=CH_COLOR[ch], lw=2.5, solid_capstyle="round")
    ax.set_xticks(range(len(core.EVAL6)))
    ax.set_xticklabels([SCEN_LABEL[s] for s in core.EVAL6], fontsize=7)
    ax.set_ylabel("% better than the base")
    ax.legend(fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.2))
    _zero(ax)


def _u_curve(ax, runs_by_ch):
    edges = np.arange(-35, 46, 5)
    for ch, runs in runs_by_ch:
        pts = np.concatenate([u_by_outside(r["trace"]) for r in runs if r["trace"]] or [np.zeros((0, 2))])
        if not len(pts):
            continue
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = pts[(pts[:, 0] >= lo) & (pts[:, 0] < hi), 1]
            if len(sel) >= 10:
                xs.append((lo + hi) / 2)
                ys.append(sel.mean())
        ax.plot(xs, ys, color=CH_COLOR[ch], lw=2, marker="o", ms=6, markeredgecolor="white", markeredgewidth=1.5,
                label=CHAPTERS[ch]["label"])
    ax.set_xlabel("outside temperature (C)")
    ax.set_ylabel("lower band edge offset (K)")
    ax.set_ylim(-4.3, 4.3)
    ax.legend(fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.2))
    _zero(ax, "base (no shift)")


def fig_ch1(chs):
    plt = _plt()
    runs = chs.get(1, [])
    s = summary(runs)
    if not s:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw=dict(width_ratios=[1, 1, 1.3]))
    _components(axes[0], [("base pid_water", dict(comfort=s["ref_comfort"], energy=s["ref_energy"], carbon=s["ref_carbon"])),
                          (f"plain SAC (mean of {s['n']} seed{'s' if s['n'] > 1 else ''})", dict(comfort=s["comfort"], energy=s["energy"], carbon=s["carbon"]))])
    axes[0].set_title("(a) It trades comfort for energy", loc="left", fontsize=10)
    _coverage(axes[1], [("training days, plain SAC (v1)", CH_COLOR[1], _mean_days(runs))])
    axes[1].set_title("(b) What it trained on vs what it is tested on", loc="left", fontsize=10)
    _per_scenario(axes[2], [(1, runs)])
    axes[2].set_title("(c) Wins where it trained, collapses in the cold", loc="left", fontsize=10)
    fig.suptitle("Chapter 1: plain SAC on pid_water fails, and how", x=0.01, ha="left", fontsize=11)
    fig.savefig(FIGS / "ch1_failure.png")
    plt.close(fig)
    return "figs/ch1_failure.png"


def fig_ch2(chs):
    plt = _plt()
    if not summary(chs.get(2, [])):
        return None
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    pair = [(1, chs.get(1, [])), (2, chs[2])]
    _per_scenario(axes[0], pair)
    axes[0].set_title("(a) Held-out per scenario (dots = seeds)", loc="left", fontsize=10)
    _coverage(axes[1], [(CHAPTERS[c]["label"], CH_COLOR[c], _mean_days(r)) for c, r in pair if r])
    axes[1].set_title("(b) Training days by climate", loc="left", fontsize=10)
    _u_curve(axes[2], pair)
    axes[2].set_title("(c) What it learned: heating band vs weather", loc="left", fontsize=10)
    fig.suptitle("Chapter 2: same SAC, more diverse training data", x=0.01, ha="left", fontsize=11)
    fig.savefig(FIGS / "ch2_data.png")
    plt.close(fig)
    return "figs/ch2_data.png"


def fig_ch3(chs):
    plt = _plt()
    runs = chs.get(3, [])
    if not any(r["lag"] for r in runs):
        return None
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    budget = None
    for r in runs:
        if not r["lag"]:
            continue
        t = [int(x["timesteps"]) for x in r["lag"]]
        axes[0].plot(t, [float(x["lambda"]) for x in r["lag"]], color=CH_COLOR[3], lw=1.5, alpha=0.5 + 0.5 * (r["seed"] == 0))
        axes[1].plot(t, [float(x["c_bar"]) * 100 for x in r["lag"]], color=CH_COLOR[3], lw=1.5, alpha=0.5 + 0.5 * (r["seed"] == 0))
        budget = float(r["lag"][0]["budget"]) * 100
    axes[0].set_title("(a) Learned price of comfort, lambda (one line per seed)", loc="left", fontsize=10)
    axes[0].set_xlabel("decisions")
    axes[1].set_title("(b) Training comfort penalty vs budget", loc="left", fontsize=10)
    axes[1].set_xlabel("decisions")
    axes[1].set_ylabel("comfort penalty per step (x100)")
    if budget is not None:
        axes[1].axhline(budget, color=INK, lw=1, ls="--")
        axes[1].annotate("budget = base on training data", xy=(0, budget), xycoords=("axes fraction", "data"),
                         xytext=(4, 3), textcoords="offset points", ha="left", fontsize=8, color=INK2)
    s2, s3 = summary(chs.get(2, [])), summary(runs)
    if s3:
        ent = [("base pid_water", dict(comfort=s3["ref_comfort"], energy=s3["ref_energy"], carbon=s3["ref_carbon"]))]
        if s2:
            ent.append((CHAPTERS[2]["label"], dict(comfort=s2["comfort"], energy=s2["energy"], carbon=s2["carbon"])))
        ent.append((CHAPTERS[3]["label"], dict(comfort=s3["comfort"], energy=s3["energy"], carbon=s3["carbon"])))
        _components(axes[2], ent)
        axes[2].set_title("(c) Held-out penalty breakdown", loc="left", fontsize=10)
    fig.suptitle("Chapter 3: comfort as a constraint (Lagrangian SAC)", x=0.01, ha="left", fontsize=11)
    fig.savefig(FIGS / "ch3_constraint.png")
    plt.close(fig)
    return "figs/ch3_constraint.png"


def _binned_train(run, width=500):
    b = {}
    for t, sc in run["progress"]:
        b.setdefault(int(t // width), []).append(sc)
    ks = sorted(b)
    return np.array([(k + 0.5) * width for k in ks]), np.array([np.mean(b[k]) * 100 for k in ks])


def fig_ch4(chs):
    plt = _plt()
    if not summary(chs.get(4, [])):
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ch in (2, 4):
        runs = [r for r in chs.get(ch, []) if r["m"]]
        if not runs:
            continue
        steps = sorted({st for r in runs for st, _ in r["m"]["curve"]})
        ys = [np.nanmean([curve_at(r["m"], st) for r in runs]) for st in steps]
        axes[0].plot(steps, ys, color=CH_COLOR[ch], lw=2, marker="o", ms=7, markeredgecolor="white", markeredgewidth=1.5,
                     label=CHAPTERS[ch]["label"])
        xs_all = [_binned_train(r) for r in chs.get(ch, []) if r["progress"]]
        if xs_all:
            n = min(len(x) for x, _ in xs_all)
            axes[1].plot(xs_all[0][0][:n], np.mean([y[:n] for _, y in xs_all], axis=0), color=CH_COLOR[ch], lw=2,
                         label=CHAPTERS[ch]["label"])
    axes[0].set_title("(a) Held-out during learning (mean over seeds)", loc="left", fontsize=10)
    axes[0].set_xlabel("decisions")
    axes[0].set_ylabel("% better than the base")
    axes[0].legend(fontsize=8)
    _zero(axes[0])
    axes[1].set_title("(b) Training score on the same windows (paired by seed)", loc="left", fontsize=10)
    axes[1].set_xlabel("decisions")
    axes[1].set_ylabel("training penalty per step (x100), lower is better")
    axes[1].axvline(1000, color=REF, lw=1, ls="--")
    axes[1].legend(fontsize=8)
    fig.suptitle("Chapter 4: start from the rule's behaviour instead of random actions", x=0.01, ha="left", fontsize=11)
    fig.savefig(FIGS / "ch4_start.png")
    plt.close(fig)
    return "figs/ch4_start.png"


# --------------------------------------------------------------------------- the written story
def _f(x, fmt="{:+.1f}"):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else fmt.format(x)


def _seed_table(runs):
    lines = ["| Seed | % so với base | Vùng lạnh | Vùng nóng | u_lạnh (K) | comfort ×100 | năng lượng ×100 | carbon ×100 | Thư mục |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        m = r["m"]
        rel = run_dir(r["ch"], r["seed"])
        if not m:
            state = "đã train, chưa chấm xong" if r["done"] else "đang chạy / chưa xong"
            lines.append(f"| {r['seed']} | {state} | | | | | | | `{rel}` |")
            continue
        lines.append(f"| {r['seed']} | {m['pct']:+.1f}% | {m['cold']:+.1f}% | {m['warm']:+.1f}% | {_f(m['u_cold'], '{:+.2f}')} | "
                     f"{m['comfort'] * 100:.2f} | {m['energy'] * 100:.2f} | {m['carbon'] * 100:.2f} | `{rel}` |")
    return "\n".join(lines)


def read_ch1(chs):
    s = summary(chs.get(1, []))
    if not s:
        return "Chưa có kết quả."
    dc = (s["comfort"] / s["ref_comfort"] - 1) * 100
    de = (s["energy"] / s["ref_energy"] - 1) * 100
    dk = (s["carbon"] / s["ref_carbon"] - 1) * 100
    days = _mean_days(chs[1])
    warm_share = days.get("phoenix", 0) + days.get("singapore", 0)
    out = [f"- SAC tệ hơn base **{-s['pct']:.1f}%** (trung bình {s['n']} seed: " + ", ".join(f"{p:+.1f}%" for p in s["pcts"]) + ").",
           f"- So với base: comfort {dc:+.0f}%, năng lượng {de:+.0f}%, carbon {dk:+.0f}%."
           + (" Agent **đổi comfort lấy năng lượng**." if dc > 0 and de < 0 else ""),
           f"- Vùng nóng {s['warm']:+.1f}%, vùng lạnh {s['cold']:+.1f}%. Ở các giờ trời dưới 0 °C, mép dưới dải nhiệt bị dịch trung bình "
           f"{_f(s['u_cold'], '{:+.2f}')} K.",
           f"- {warm_share:.0f}% số ngày train là Phoenix/Singapore. Môi trường v1 chạy liền từng kịch bản 30 ngày, nên "
           "8000 quyết định chỉ đủ cho khoảng 11 kịch bản. Bộ held-out thì 4 trên 6 kịch bản là mùa đông lạnh.",
           "- Có hai giả thuyết cạnh tranh: **H1 (dữ liệu)**, agent chưa từng thấy mùa đông; **H2 (mục tiêu)**, phạt comfort "
           "đến muộn và thưa hơn lợi ích năng lượng, nên ở đâu agent cũng học cắt sưởi. PPO (−42%) và CMA-ES (−39%) trong "
           "`runs/rlstudy/report` thất bại cùng một kiểu, nên vấn đề nằm ở thiết lập chứ không ở riêng SAC.",
           "- **Câu hỏi tiếp theo:** kiểm định H1 bằng cách chỉ đổi dữ liệu (Chương 2)."]
    return "\n".join(out)


def read_ch2(chs):
    s1, s2 = summary(chs.get(1, [])), summary(chs.get(2, []))
    if not s2:
        return "Chưa có kết quả."
    if not s1:
        return "Thiếu Chương 1 để so sánh."
    dcold, du = s2["cold"] - s1["cold"], s2["u_cold"] - s1["u_cold"]
    h1 = dcold >= 20 and du >= 1
    h2 = s2["cold"] < -10 or s2["u_cold"] <= -1
    pp = paired(chs[1], chs[2], "pct")
    out = [f"- Chương 2 đạt **{s2['pct']:+.1f}%** so với base, Chương 1 đạt {s1['pct']:+.1f}%. Hiệu theo từng cặp seed: "
           + (", ".join(f"s{k} {v:+.1f}" for k, v in pp.items()) or "chưa có cặp") + " điểm.",
           f"- Vùng lạnh: {s1['cold']:+.1f}% → {s2['cold']:+.1f}% ({dcold:+.1f} điểm). Vùng nóng: {s1['warm']:+.1f}% → {s2['warm']:+.1f}%.",
           f"- u_lạnh: {_f(s1['u_cold'], '{:+.2f}')} → {_f(s2['u_cold'], '{:+.2f}')} K ({_f(du, '{:+.2f}')} K).",
           f"- **H1 (dữ liệu): {'được ủng hộ' if h1 else 'không được ủng hộ đủ'}** theo luật đã viết trước (cần +20 điểm ở vùng lạnh và +1 K ở u_lạnh)."]
    if h2:
        out.append("- **H2 (mục tiêu) vẫn đứng:** dù đã thấy mùa đông, agent vẫn để vùng lạnh tệ hoặc vẫn hạ sưởi khi trời lạnh. "
                   "Dữ liệu là chưa đủ, nên Chương 3 (comfort là ràng buộc) là bước tiếp theo hợp lý.")
    else:
        out.append("- H2 không còn cần thiết để giải thích vùng lạnh. Câu hỏi chuyển sang tốc độ học và điểm xuất phát (Chương 4). "
                   "Chương 3 vẫn có giá trị để đo cái giá của comfort.")
    if s2["n"] < 3:
        out.append(f"- Mới có {s2['n']} seed nên kết luận còn tạm.")
    return "\n".join(out)


def read_ch3(chs):
    s2, s3 = summary(chs.get(2, [])), summary(chs.get(3, []))
    if not s3:
        return "Chưa có kết quả."
    ratio = s3["comfort"] / s3["ref_comfort"]
    lams = [float(r["lag"][-1]["lambda"]) for r in chs[3] if r["lag"]]
    out = [f"- Chương 3 đạt **{s3['pct']:+.1f}%** so với base" + (f", Chương 2 đạt {s2['pct']:+.1f}%" if s2 else "") + ".",
           f"- Comfort trên held-out bằng {ratio:.2f}× base: ràng buộc **{'giữ được' if ratio <= 1.05 else 'không giữ được'}** trên toà nhà chưa thấy (ngưỡng 1.05×).",
           f"- λ cuối (giá của comfort agent tự tìm): " + (", ".join(f"{x:.2f}" for x in lams) or "–")
           + ". λ > 0 nghĩa là ràng buộc có hiệu lực; trọng số comfort thực tế thành 0.6 × (1 + λ)."]
    if s2:
        pp = paired(chs[2], chs[3], "pct")
        pc = paired(chs[2], chs[3], "cold")
        out.append("- So với Chương 2, hiệu theo cặp seed: tổng " + (", ".join(f"s{k} {v:+.1f}" for k, v in pp.items()) or "–")
                   + "; vùng lạnh " + (", ".join(f"s{k} {v:+.1f}" for k, v in pc.items()) or "–") + " điểm.")
    return "\n".join(out)


def read_ch4(chs):
    s2, s4 = summary(chs.get(2, [])), summary(chs.get(4, []))
    if not s4:
        return "Chưa có kết quả."
    out = [f"- Chương 4 đạt **{s4['pct']:+.1f}%** so với base" + (f", Chương 2 đạt {s2['pct']:+.1f}%" if s2 else "") + "."]
    if s2:
        A = {r["seed"]: r for r in chs[2] if r["m"]}
        B = {r["seed"]: r for r in chs[4] if r["m"]}
        common = sorted(set(A) & set(B))
        pf = [B[k]["m"]["pct"] - A[k]["m"]["pct"] for k in common]
        early = min((st for k in common for st, _ in A[k]["m"]["curve"]
                     if not math.isnan(curve_at(B[k]["m"], st))), default=2000)
        pe = [curve_at(B[k]["m"], early) - curve_at(A[k]["m"], early) for k in common]
        tr = [(train_score_early(A[k]) - train_score_early(B[k])) * 100 for k in common]
        out += [f"- Hiệu theo cặp seed ({len(common)} cặp), dương là Chương 4 tốt hơn:",
                "  - % cuối: " + ", ".join(f"{x:+.1f}" for x in pf),
                f"  - % ở checkpoint sớm nhất ({early} quyết định): " + ", ".join(_f(x) for x in pe),
                "  - điểm train trong 2000 quyết định đầu (×100, cùng cửa sổ): " + ", ".join(_f(x, "{:+.3f}") for x in tr),
                "- Đối chiếu với arXiv 2606.01665 (buffer đổ sẵn dữ liệu rule làm SAC kém đi): "
                + ("ở đây kết luận ngược lại, đổ sẵn **có ích**." if pf and np.mean(pf) > 0 else "ở đây đổ sẵn **không giúp**, cùng chiều với bài đó.")]
    return "\n".join(out)


def read_ch7(chs):
    s4, s7 = summary(chs.get(4, [])), summary(chs.get(7, []))
    if not s7:
        return "Chưa có kết quả."
    out = [f"- Chương 7 đạt **{s7['pct']:+.1f}%** so với base" + (f", Chương 4 đạt {s4['pct']:+.1f}%" if s4 else "") + "."]
    if s4:
        A = {r["seed"]: r for r in chs[4] if r["m"]}
        B = {r["seed"]: r for r in chs[7] if r["m"]}
        common = sorted(set(A) & set(B))
        pf = [B[k]["m"]["pct"] - A[k]["m"]["pct"] for k in common]
        out.append(f"- Hiệu theo cặp seed ({len(common)} cặp), dương là Chương 7 tốt hơn: " + ", ".join(f"{x:+.1f}" for x in pf))
    bcs = []
    for r in chs.get(7, []):
        f = core.ROOT / run_dir(7, r["seed"]) / "bc.csv"
        if f.exists():
            rows = list(csv.DictReader(open(f, encoding="utf-8")))
            if rows:
                bcs.append(float(rows[-1]["mean_abs_mu"]))
    if bcs:
        out.append("- mean|μ| cuối quá trình học (0 = trùng rule): " + ", ".join(f"{x:.3f}" for x in bcs))
    return "\n".join(out)


def fig_ch7(chs):
    plt = _plt()
    if not summary(chs.get(7, [])):
        return None
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 3.8))
    for ch in (4, 7):
        runs = [r for r in chs.get(ch, []) if r["m"]]
        if not runs:
            continue
        steps = sorted({st for r in runs for st, _ in r["m"]["curve"]})
        ys = [np.nanmean([curve_at(r["m"], st) for r in runs]) for st in steps]
        ax.plot(steps, ys, color=CH_COLOR[ch], lw=2, marker="o", ms=7, markeredgecolor="white", markeredgewidth=1.5,
                label=CHAPTERS[ch]["label"])
    ax.set_title("Held-out during learning (mean over seeds)", loc="left", fontsize=10)
    ax.set_xlabel("decisions")
    ax.set_ylabel("% better than the base")
    ax.legend(fontsize=8)
    _zero(ax)
    fig.suptitle("Chapter 7: keep the actor near the rule (TD3+BC)", x=0.01, ha="left", fontsize=11)
    fig.savefig(FIGS / "ch7_bcreg.png")
    plt.close(fig)
    return "figs/ch7_bcreg.png"


READERS = {1: read_ch1, 2: read_ch2, 3: read_ch3, 4: read_ch4}
FIGS_OF = {1: fig_ch1, 2: fig_ch2, 3: fig_ch3, 4: fig_ch4}


def cmd_report(a=None, quiet=False):
    FIGS.mkdir(parents=True, exist_ok=True)
    chs = {c: load_chapter(c) for c in CHAPTERS}
    arc = fig_arc(chs)
    L = ["# Câu chuyện RL: một thuật toán, mỗi chương sửa một chỗ", "",
         f"*Tự sinh bởi `python -m rlstudy.story report` lúc {dt.datetime.now():%Y-%m-%d %H:%M}. Lộ trình và văn liệu: "
         "`rlstudy/LO_TRINH_NGHIEN_CUU.md`.*", "",
         "**Câu hỏi nghiên cứu.** RL thất bại ở đâu khi điều khiển HVAC, và mỗi chỗ sửa đóng góp bao nhiêu?", "",
         "**Giữ cố định ở mọi chương.**",
         "- Thuật toán SAC (mạng 64×64, γ = 0.97), base pid_water.",
         "- Giao diện: mỗi giờ RL dịch mép dưới / mép trên dải nhiệt (±4 K) và nhiệt độ nước nóng (±10 K).",
         f"- {BUDGET} quyết định (giờ mô phỏng), {N_ENVS} môi trường, seed {', '.join(map(str, SEEDS))}.",
         f"- Chấm điểm trên 6 kịch bản held-out (toà nhà và thời tiết chưa thấy) × {DAYS} ngày, so cặp với chính base.", "",
         DECISION_RULES, "## Toàn cảnh", ""]
    if arc:
        L.append(f"![arc]({arc})")
    L += ["", "| Chương | Thay đổi duy nhất | Seed xong | % so với base (TB) | Vùng lạnh | Vùng nóng | u_lạnh (K) |", "|---|---|---|---|---|---|---|"]
    for c, ch in CHAPTERS.items():
        s = summary(chs[c])
        L.append(f"| {c} | {ch['change']} | {s['n'] if s else 0}/{len(SEEDS)} | {_f(s and s['pct'], '{:+.1f}%')} | "
                 f"{_f(s and s['cold'], '{:+.1f}%')} | {_f(s and s['warm'], '{:+.1f}%')} | {_f(s and s['u_cold'], '{:+.2f}')} |")
    for c, ch in CHAPTERS.items():
        L += ["", f"## Chương {c}: {ch['title']}", "", f"**Câu hỏi.** {ch['question']}", "",
              f"**Thay đổi duy nhất.** {ch['change']}", "", f"**Văn liệu.** {ch['lit']}", ""]
        if chs[c]:
            L += [_seed_table(chs[c]), ""]
        try:
            fg = FIGS_OF[c](chs)
        except Exception as e:  # noqa: BLE001
            fg = None
            L.append(f"*(lỗi vẽ hình: {e!r})*")
        if fg:
            L += [f"![ch{c}]({fg})", ""]
        L += ["**Đọc kết quả** (tự động theo luật ở trên; cần người đọc kiểm lại):", "", READERS[c](chs)]
    (STORY / "STORY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    if not quiet:
        print(f"[story] {STORY / 'STORY.md'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--chapters", default="1,2")
    p.add_argument("--parallel", type=int, default=2, help="training runs at the same time")
    p.add_argument("--eval-workers", type=int, default=2)
    p.add_argument("--stop-at", default="", help="HH:MM: start no new run after this time")
    p.add_argument("--log", default=str(LOG))
    p.add_argument("--dry-run", action="store_true", help="only print what would run")
    p.add_argument("--ram-per-run", type=float, default=3.0, help="free GB needed to start a further parallel run")
    p = sub.add_parser("calibrate")
    p.add_argument("--windows", type=int, default=24)
    p.add_argument("--workers", type=int, default=3)
    sub.add_parser("report")
    a = ap.parse_args()
    {"run": cmd_run, "calibrate": cmd_calibrate, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
