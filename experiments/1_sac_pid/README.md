# 1. SAC → pid_water: SAC thuần thất bại vì đổi tòa nhà (báo cáo Mục 2.1)

**Câu hỏi.** SAC thuần (Stable-Baselines3), đặt residual lên luật `pid_water`, có thắng luật đó trên tòa nhà chưa thấy không?

**Thiết lập chung.** SAC, mạng 64×64, γ = 0.97, thưởng mỗi giờ = −100 × chi phí trung bình, episode 24 giờ, 8 000 quyết định theo giờ. Chấm trên `EVAL6` (7 ngày, so cặp với `pid_water`, base = 0.06391).

**Kết quả (Bảng 2 của báo cáo).** Mỗi chương chỉ đổi đúng một yếu tố so với chương trước.

| Chương | Thay đổi | Held-out | Train | Δ | Kết quả trong `results/` |
|---|---|---|---|---|---|
| ch1 | SAC thuần (2 seed) | −78.4% | +31.9% | 112 | `ch1_plain_sac_s0`, `ch1_plain_sac_s1` |
| ch2 | lấy kịch bản mới mỗi 2 ngày (thêm ngày lạnh) | −74.0% | +24.0% | 98 | `ch2_resample_sac_s0` |
| ch3 | ch2 + ràng buộc comfort RCPO | −87.4% | −18.9% | 69 | `ch3_rcpo_sac_s0` |
| ch4 | ch2 + 1 000 bước đầu đi theo luật (u = 0) | **−12.0%** | +7.7% | **20** | `ch4_prefill_sac_s0` |

**Kết luận.** Policy thắng +24% trên phân phối train nhưng thua −74% trên tòa held-out: lỗi nằm ở chênh lệch giữa tòa nhà (transfer gap Δ), không phải do thời tiết (`fig_traingap.png`, Hình 1 của báo cáo).

## Code

| File | Vai trò |
|---|---|
| `rlstudy/story.py` | chạy các chương 1–4 và viết `STORY.md` |
| `rlstudy/story_sac.py` | biến thể SAC của chương 3 (RCPO / Lagrangian) |
| `rlstudy/core.py`, `rlstudy/env.py` | giao diện residual (u ∈ [−1,1]³ mỗi giờ), môi trường Gymnasium |
| `rlstudy/traingap.py`, `rlstudy/fig_traingap.py` | chấm trên cửa sổ train và vẽ Hình 1 |
| `kaggle/build_e2e_notebook.py` | bản nộp Kaggle `sb07` (SAC thuần, LB 0.07288, kém hơn luật) |

## Lệnh chạy lại (từ thư mục gốc repo, Python của `sb2026/.venv`)

```powershell
python -m rlstudy.story run --chapters 1,2,3,4 --parallel 2 --eval-workers 2
python -m rlstudy.story report
python -m rlstudy.traingap --runs runs/rlstudy/story/ch2_data/sac_s0 runs/rlstudy/zoo_pid/sac_s0 --workers 1
python -m rlstudy.fig_traingap
```

Script ghi kết quả gốc (có checkpoint) vào `runs/rlstudy/story/` (chương 1, seed 0 nằm ở `runs/rlstudy/zoo_pid/sac_s0`). Thư mục `results/` ở đây là bản sao các file tóm tắt: config, progress, kết quả chấm, hình. Bản sao không có checkpoint và trace.
