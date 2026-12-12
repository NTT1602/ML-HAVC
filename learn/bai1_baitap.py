"""Bài tập Bài 1: reward, điểm số và một giờ quyết định của SAC, đọc từ dữ liệu có sẵn.

Chạy từ thư mục sb26-stop-heating:

    C:\\Users\\admin\\Documents\\sb2026\\.venv\\Scripts\\python.exe learn/bai1_baitap.py          # phần A-C, vài giây, không cần simulator
    C:\\Users\\admin\\Documents\\sb2026\\.venv\\Scripts\\python.exe learn/bai1_baitap.py --sim    # thêm phần D: chạy simulator thật (~1.1 GB RAM, 3-5 phút)

Phần A: công thức phạt comfort của cuộc thi (chép đúng từ code reward), in bảng và vẽ đường cong.
Phần B: điểm 7 ngày của pid_water trên 6 tòa held-out, tách comfort / năng lượng / carbon.
Phần C: giải mã một giờ quyết định của SAC Chương 1 trên tòa held-out Fairbanks: 18 feature, u, reward.
Phần D (--sim): tự chạy pid_water 1 ngày với u = 0 và với u = [-1, 0, 0], so sánh.

Hình ghi vào learn/out/.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "learn" / "out"

# Bảng màu: thứ tự cố định (comfort, năng lượng, carbon), chữ và lưới dùng màu trung tính.
C_COMFORT, C_ENERGY, C_CARBON = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

FEATURE_NAMES = (  # giống hệt rlstudy/core.py dòng 51-55
    "hour_sin", "hour_cos", "workday", "comfort_now", "comfort_soon", "to_start_frac",
    "occupied", "outside_T", "gap_low_mean", "gap_low_min", "gap_high_mean", "gap_high_max",
    "frac_below_low", "frac_above_high", "water_T", "prev_u_low", "prev_u_high", "prev_u_water",
)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# --------------------------------------------------------------------------- phần A
def shortfall(deviation_k: float, w: float = 5.0) -> float:
    """Chép từ base_setpoint_energy_carbon_reward.py dòng 105-114 (w = productivity_deviation_ref = 5 K)."""
    d = max(0.0, deviation_k)
    return d / w if d <= w else 1.0 + ((d - w) / w) ** 2


def part_a(plt):
    print("\n=== A. Phạt comfort của MỘT zone có người, theo độ lệch khỏi dải (w = 5 K) ===")
    print(f"{'lệch (K)':>9} | {'shortfall':>9} | năng suất còn lại")
    for d in (0.0, 0.5, 1.0, 2.0, 5.0, 7.5, 10.0, 15.0):
        s = shortfall(d)
        print(f"{d:9.1f} | {s:9.2f} | {100 * (1 - s):6.0f}%")
    print("Nhận xét: tới 5 K thì tuyến tính (mỗi 1 K mất 20%), quá 5 K thì tăng theo bình phương, không có trần.")

    d = np.linspace(0, 12, 241)
    s = np.array([shortfall(x) for x in d])
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=130)
    ax.plot(d, s, color=C_COMFORT, linewidth=2)
    ax.axvline(5.0, color=INK2, linewidth=1, linestyle=(0, (3, 3)))
    ax.annotate("w = 5 K: hết tuyến tính,\nbắt đầu bình phương", xy=(5, 1), xytext=(6.2, 0.35),
                color=INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=INK2, linewidth=1))
    ax.annotate("1 K lệch = mất 20% năng suất", xy=(1, 0.2), xytext=(1.3, 1.6), color=INK, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=INK2, linewidth=1))
    _style(ax)
    ax.set_xlabel("Nhiệt độ zone lệch ra ngoài dải comfort (K)", color=INK, fontsize=10)
    ax.set_ylabel("shortfall (1 = mất hết năng suất)", color=INK, fontsize=10)
    ax.set_title("Phạt comfort của một zone có người (code reward của cuộc thi)", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    p = OUT / "bai1_A_shortfall.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    print(f"-> hình {p.relative_to(ROOT)}")


# --------------------------------------------------------------------------- phần B
def part_b(plt):
    ref = json.loads((ROOT / "runs/rlstudy/ref/pid_d7.json").read_text())
    print("\n=== B. pid_water, 7 ngày, 6 tòa held-out (EVAL6): điểm = comfort + năng lượng + carbon ===")
    print("(mỗi thành phần là phần đóng góp vào điểm, trung bình mỗi bước 5 phút; điểm càng thấp càng tốt)")
    rows = []
    for r in ref["rows"]:
        n = r["steps"]
        c, e, k = -r["comfort"] / n, -r["energy"] / n, -r["carbon"] / n
        rows.append((r["sid"], c, e, k, r["score"]))
        print(f"{r['sid']:34s} điểm {r['score']:.4f} = comfort {c:.4f} + năng lượng {e:.4f} + carbon {k:.4f}")
    tc, te, tk = -ref["comfort"], -ref["energy"], -ref["carbon"]
    print(f"{'GỘP 6 tòa':34s} điểm {ref['score']:.4f} = comfort {tc:.4f} + năng lượng {te:.4f} + carbon {tk:.4f}"
          f"  -> comfort chiếm {100 * tc / ref['score']:.0f}%")

    rows.append(("GỘP 6 tòa", tc, te, tk, ref["score"]))
    labels = [s.replace("building_", "").replace("/", "  ") for s, *_ in rows]
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 3.9), dpi=130)
    left = np.zeros(len(rows))
    for j, (name, col) in enumerate((("comfort", C_COMFORT), ("năng lượng", C_ENERGY), ("carbon", C_CARBON))):
        vals = np.array([r[1 + j] for r in rows])
        ax.barh(y, vals, left=left, color=col, edgecolor="white", linewidth=2, height=0.62, label=name)
        left += vals
    for yi, r in zip(y, rows):
        ax.text(r[4] + 0.002, yi, f"{r[4]:.4f}", va="center", color=INK, fontsize=8.5)
    ax.set_yticks(y, labels, fontsize=8.5, color=INK)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(left) * 1.15)
    ax.set_xlabel("Điểm trung bình mỗi bước (thấp hơn là tốt hơn)", color=INK, fontsize=10)
    ax.set_title("pid_water trên 6 tòa held-out, 7 ngày: comfort chiếm phần lớn điểm phạt", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
    fig.tight_layout()
    p = OUT / "bai1_B_pid_thanh_phan.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    print(f"-> hình {p.relative_to(ROOT)}")


# --------------------------------------------------------------------------- phần C
def decode(name: str, v: float) -> str:
    """Đảo ngược phép chuẩn hóa ở rlstudy/core.py dòng 237-243, ra đơn vị dễ hiểu."""
    if name == "outside_T":
        return f"{v * 15 + 283.15 - 273.15:+.1f} °C ngoài trời"
    if name.startswith("gap_"):
        return f"{v * 3:+.2f} K so với mép dải"
    if name.startswith("frac_"):
        return f"{100 * v:.0f}% số zone"
    if name == "water_T":
        return f"{v * 20 + 330 - 273.15:.1f} °C nước nóng"
    if name == "to_start_frac":
        return f"còn {v * 24:.0f} giờ tới giờ bắt đầu ngày làm việc"
    if name.startswith("prev_u"):
        k = 10 if name.endswith("water") else 4
        return f"giờ trước dịch {v * k:+.1f} K"
    return ""


def part_c():
    p = ROOT / "runs/rlstudy/zoo_pid/sac_s0/trace_last_d7.json"
    trace = json.loads(p.read_text())
    ep = next(t for t in trace if t["sid"] == "building_hold_000/fairbanks_g1")
    i = 30
    h = ep["hours"][i]
    f, u = h["f"], h["u"]
    hour = (math.atan2(f[0], f[1]) / (2 * math.pi) * 24) % 24
    print(f"\n=== C. SAC Chương 1, tòa held-out {ep['sid']}, quyết định thứ {i} (giờ {hour:.0f}:00, ngày làm việc = {f[2]:.0f}) ===")
    for name, v in zip(FEATURE_NAMES, f):
        print(f"  {name:16s} {v:+8.3f}   {decode(name, v)}")
    print(f"  u = [{u[0]:+.2f}, {u[1]:+.2f}, {u[2]:+.2f}]  ->  mép dưới {4 * u[0]:+.1f} K, mép trên {4 * u[1]:+.1f} K, "
          f"nước nóng {10 * u[2]:+.1f} K")
    n = h["n"]
    print(f"  tổng reward giờ này = {h['r']:.3f} (comfort {h['c']:.3f} + năng lượng {h['e']:.3f} + carbon {h['k']:.3f}, "
          f"tổng 3 phần = {h['c'] + h['e'] + h['k']:.3f})")
    print(f"  reward agent nhận = 100 x {h['r']:.3f} / {n} = {100 * h['r'] / n:.2f}   (rlstudy/env.py dòng 79)")
    print("  Đọc: trưa thứ Hai, có người, ngoài trời quanh 0 °C. 84% zone đã nằm dưới mép dải (trung bình 3.7 K,")
    print("       zone lạnh nhất 10.8 K) mà agent vẫn hạ mép dưới -4 K và hạ nước nóng -10 K, tức là cắt sưởi.")
    print("       Phần comfort chiếm 91% reward âm của giờ này. Đây là thất bại của Chương 1.")
    s = np.array([x["r"] for x in ep["hours"]]).sum()
    print(f"  Kiểm tra: tổng reward 7 ngày = {s:.2f}; điểm = -tổng / số bước = {-s / ep['steps']:.4f} "
          f"(file ghi {ep['score']:.4f})")


# --------------------------------------------------------------------------- phần D
def part_d():
    sys.path.insert(0, str(ROOT))
    from rlstudy import core

    sid = "building_train_1/fairbanks_1"
    print(f"\n=== D. Chạy simulator thật: pid_water, {sid}, 1 ngày ===")
    for label, u in (("u = 0 (pid_water nguyên bản)", None), ("u = [-1, 0, 0] (hạ mép dưới 4 K)", [-1.0, 0.0, 0.0])):
        agent = None if u is None else (lambda f, u=u: np.array(u))
        r = core.run_episode("pid", sid, 1, agent)
        n = r["steps"]
        print(f"  {label:34s} điểm {r['score']:.4f} | comfort {-r['comfort'] / n:.4f} | năng lượng {-r['energy'] / n:.4f} "
              f"| carbon {-r['carbon'] / n:.4f} | nạp {r['load']:.0f}s, chạy {r['wall']:.0f}s")
    print("  Câu hỏi: hạ mép dưới thì thành phần nào giảm, thành phần nào tăng? Vì sao ngày đầu (Chủ nhật) hầu như không thấy phạt comfort?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="thêm phần D: chạy simulator thật (~1.1 GB RAM)")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    part_a(plt)
    part_b(plt)
    part_c()
    if a.sim:
        part_d()


if __name__ == "__main__":
    main()
