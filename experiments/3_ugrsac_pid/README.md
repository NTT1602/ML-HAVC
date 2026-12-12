# 3. UGR-SAC → pid_water: đóng góp chính (báo cáo Mục 2.3)

**UGR-SAC** = SAC + 4 thay đổi, mỗi thay đổi xử lý một nguyên nhân tìm ra ở thí nghiệm 1–2:
1. **`ContextV2`:** 5 đặc trưng ngữ cảnh tòa nhà, tính online.
2. **Actor khởi tạo tại luật:** đầu ra trung bình μ = 0 lúc bắt đầu.
3. **K = 5 critic:** dùng loss Huber và mục tiêu LCB (Q̄ − β·σ_Q).
4. **Cổng bất định khi chạy:** u = δ(s)·μ(s), với δ giảm khi các critic bất đồng.

**Thiết lập.** 16 000 quyết định, 4 môi trường song song, giữ `b8` ngoài tập train. η = 0 nghĩa là tắt cổng trên cùng checkpoint.

**Kết quả (Bảng 3 của báo cáo, 7 ngày, so cặp với `pid_water`).**

| Run | Tòa train | η | EVAL6 | b8 | Trong `results/` |
|---|---|---|---|---|---|
| M1: SAC + `ContextV2` | 21 | — | −29.1% (0/6) | +2.5% (2/5) | `m1_ctx_sac_s0` |
| M2: UGR-SAC, seed 0 / 1 | 21 | 1 | +5.1% / +9.5% | +55.6% / +45.7% | `m2_ugr_sac_s0`, `m2_ugr_sac_s1` |
| S1: UGR-SAC, seed 0 / 1 | 5 | 1 | +20.4% / +16.3% | +56.5% / +47.8% | `s1_ugr_5bldg_s0`, `s1_ugr_5bldg_s1` |
| **S1, trung bình 2 seed** | 5 | 1 | **+18.4% (12/12)** | **+52.1% (9/10)** | `summary.csv` |

- **30 ngày:** S1 seed 0 thắng 11/11 kịch bản, +17.4% trên EVAL6 và +49.4% trên b8 (`eval30_*`, `fig_dir1_sensitivity_30d.png`).
- **Cổng:** độ nhạy theo η nằm trong `eta_sensitivity.csv`; giá trị cổng theo từng tòa trong `mechanism_ood.csv` và `fig_dir1_mechanism.png`.
- **Ablation:** `fig_dir1_ablation.png`.
- **Leaderboard:** bản nộp Kaggle `sb15` (đóng gói NumPy của S1) thắng `pid_water`.

## Code

| File | Vai trò |
|---|---|
| `rlstudy/ugr_sac.py` | thuật toán UGR-SAC |
| `rlstudy/core.py` | `ContextV2`, giao diện residual |
| `rlstudy/dir1_runner.py` | chạy M1/M2/S1 và vẽ hình, bảng |
| `rlstudy/verify_dir1.py` | kiểm tra cơ chế trước khi train (unit test, bit-identity, probe `ContextV2`) |
| `rlstudy/dir1_extra_checks.py` | quét η và chấm 30 ngày |
| `kaggle/build_ugr_packaged.py` | đóng gói checkpoint thành notebook Kaggle (`sb15`) |

## Lệnh chạy lại

```powershell
python -u rlstudy/verify_dir1.py --workers 4
python -u -m rlstudy.dir1_runner --stages m1_s0,m2_s0,m2_s1,s1_s0,s1_s1 --n-envs 4 --eval-workers 4
python -u rlstudy/dir1_extra_checks.py
python -u -m rlstudy.dir1_runner --report-only
```

Kết quả gốc (có checkpoint) nằm ở `runs/rlstudy/dir1_ugr/`.
