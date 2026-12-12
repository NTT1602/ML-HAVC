# Nhật ký thí nghiệm Phiên 1: D0, D1, X4 (Luật đọc viết trước)

*Giờ viết luật đọc (trước khi chạy và trước khi có bất kỳ số liệu nào): **2026-12-08 16:43***
*Thực hiện theo kế hoạch bàn giao tại `rlstudy/KE_HOACH_CHO_GEMINI.md`.*

---

## 1. D0 — Kiểm bộ ước lượng so cặp (`d0_paired_nonoise`)

- **Mục đích:** Kiểm tra xem reward so cặp (`--reward paired`) có thực sự về 0 khi policy trùng ApexCrown và tắt nhiễu thăm dò (`--log-std -10`, std ≈ 4.54e-5) hay không.
- **Lệnh chạy (1 update = 4 worker × 2048 = 8192 bước):**
  ```
  C:\Users\admin\Documents\sb2026\.venv\Scripts\python.exe -u rl/alexft_train.py --run d0_paired_nonoise --steps 8192 --workers 4 --base apex --init C:\Users\admin\Documents\sb2026\reference\sb26-stop-heating\runs\alexft\init_ft258k_zerohead.pt --reward paired --log-std -10
  ```
- **Luật đọc (viết trước):**
  - `|reward_mean|` ở update 1 `< 1e-5` ⇒ bộ ước lượng so cặp đúng, không có bug lệch giữa env chính và shadow; giả thuyết **I5** (nhiễu std 0.08 tự nó làm rollout tệ đi cỡ −0.00245/bước) được xác nhận.
  - `|reward_mean| >= 1e-5` ⇒ có bug lệch shadow trong `runs/alexft/root/skynet/env.py`; phải kiểm tra sửa bug và báo lại rằng E1b cần chạy lại.

---

## 2. D1 — Thăm dò chi phí nhiễu theo nhóm actuator (`rl/alexapex_noise_probe.py`)

- **Mục đích:** Trả lời **Q2** — nhiễu thăm dò (std = 0.08) trên nền ApexCrown đắt do nhóm actuator nào gây ra (zone, AHU liên tục, AHU công tắc, plant liên tục, hay plant công tắc)?
- **Thiết kế:**
  - Không train. Nạp `runs/alexft/init_ft258k_zerohead.pt` (head = 0 ⇒ mean = ApexCrown).
  - Chạy rollout so cặp với shadow ApexCrown trên 3 kịch bản TRAIN6 (`building_train_1/fairbanks_1`, `building_train_1/denver_7`, `building_gen_014/denver_g4`), 2 ngày (576 bước) mỗi kịch bản, bill `honest` giống E1b.
  - 5 nhóm actuator: `zone` (3 cột), `ahu_cont` (cột 0–2), `ahu_switch` (cột 3), `plant_cont` (cột 0–1), `plant_switch` (cột 2), cộng 2 đối chứng `none` (tất cả log-std −10) và `all` (tất cả std 0.08).
  - Đo chi phí so cặp trung bình mỗi bước `-(r - r_base)` tách thành comfort / năng lượng / carbon, kèm `overrides/1k`.
- **Đầu ra:** `runs/alexft/noise_probe.csv`, `runs/alexft/noise_probe_per_scenario.csv`, `runs/alexft/noise_probe.png`.
- **Luật đọc (viết trước):**
  - Đối chứng `none` phải có `|paired_cost| < 1e-5` (nếu lớn hơn thì có lỗi cài đặt/reset).
  - Nhóm nào chiếm **≥ 50%** tổng chi phí nhiễu của 5 nhóm sẽ là nhóm bị **che** (không residual, không nhiễu) nếu làm X5a.

---

## 3. X4 — Ensemble checkpoint của dòng Alex (`rl/alexft_eval.py --policy rl_ens`)

- **Mục đích:** Trả lời một phần **Q5** — trung bình mean-action (kể cả logit của vote công tắc) của 3 checkpoint dòng Alex (`skynet.pt` gốc, `ft_ourgen/ckpt_258048.pt` = sb10, `ft_ourgen/ckpt_503808.pt` = ft 504k) có cải thiện cả b8 lẫn EVAL6 so với checkpoint đơn tốt nhất (sb10) không?
- **Thay đổi duy nhất so với sb10:** thay 1 mạng residual bằng trung bình mean-action của 3 checkpoint cùng base `zt_off_cmagen_ramp_all` (scale 1.0, latch 1, hold 1).
- **Mốc so sánh (bill chính thức, 7 ngày):**
  - Rule zt của Alex: EVAL6 `0.01450`, b8 `0.00821`
  - Alex RL gốc: EVAL6 `0.01424`, b8 `0.00781`
  - sb10 (ft 258k, tốt nhất đơn): EVAL6 `0.01387`, b8 `0.00775`
  - ft 504k: EVAL6 `0.01392`, b8 `0.00776`
- **Đầu ra:** `runs/alexft/eval_x4_ens3.json`, `runs/alexft/eval_b8_x4_ens3.json`, CSV + hình so sánh `runs/alexft/x4_ensemble.csv` & `runs/alexft/x4_ensemble.png`.
- **Luật đọc (viết trước):**
  - Tốt hơn checkpoint đơn tốt nhất (sb10) trên **cả** `b8` (`< 0.00775`) **và** `EVAL6` (`< 0.01387`) ⇒ ứng viên nộp (`sb12`). Theo I3, lợi ích kỳ vọng trên LB chỉ khoảng 0.3–0.5 lần lợi ích trên `b8`.
  - Nếu hòa hoặc chỉ hơn 1 trong 2 tập ⇒ ghi nhận kết quả trung thực, không dựng bản nộp từ X4.

---

## 4. Kết quả thực đo (Phiên 1, hoàn thành 2026-12-08 17:35)

### Giai đoạn 0 — Kiểm trùng khít
- `rl/alexapex_equiv.py`: **`EQUIVALENT`** (300 bước, 0 bước khác nhau, `worst |cont diff| = 0.000e+00`).
- `rlstudy/check_apex_identity.py`: **`IDENTICAL`** trên 288 bước ngày làm việc (`offset=2d`, 0 sai khác, `worst_cont = 0.000e+00`), và cả 3 hook `_WuResidual` đều tác động (`low=191/288`, `high=198/288`, `water=190/288`).

### D0 — Kiểm bộ ước lượng so cặp
- Lượt đầu `d0_paired_nonoise` (`--workers 4` = 8 simulator) chết do thiếu RAM ở SuperLU (`SUPERLU_MALLOC fails` → `EOFError`, cùng kiểu lỗi khiến E1b chết lúc 15:11).
- Chạy lại bằng run mới `d0_paired_nonoise_w2` (`--workers 2 --steps 4096`, 4 simulator, đúng 1 update):
  - `reward_mean = -2.79e-7` (`|-2.79e-7| < 1e-5`), `overrides/1k = 0.0`, `explained_var = 0.868`.
- **Đối chiếu luật đọc:** **ĐẠT.** Không có bug lệch shadow trong `skynet/env.py`. Kết quả E1b hợp lệ và giả thuyết **I5** được xác nhận: chính nhiễu thăm dò `std = 0.08` tự nó làm rollout sụt −0.00245/bước (lớn gấp ~8700 lần sàn 0-nhiễu).

### D1 — Thăm dò chi phí nhiễu theo nhóm actuator (`runs/alexft/noise_probe.csv`, `noise_probe.png`)
Tổng hợp trên 3 kịch bản TRAIN6 × 2 ngày (1728 bước/nhóm, bill `honest`):

| Nhóm | paired_r | paired_cost (×1e-3) | dComfort (×1e-3) | dEnergy (×1e-3) | dCarbon (×1e-3) | ov/1k | Tỷ trọng 5 nhóm |
|---|---:|---:|---:|---:|---:|---:|---:|
| `none` (đối chứng) | −0.000013 | +0.013 | +0.016 | −0.003 | +0.000 | 0.00 | — |
| `zone` (3 cột) | −0.000453 | +0.453 | +0.394 | +0.028 | +0.031 | 0.00 | **38.4%** |
| **`ahu_cont` (cột 0–2)** | **−0.000641** | **+0.641** | **+0.495** | **+0.076** | **+0.071** | **0.00** | **54.4%** |
| `ahu_switch` (cột 3) | −0.000014 | +0.014 | +0.020 | −0.004 | −0.002 | 0.00 | 1.2% |
| `plant_cont` (cột 0–1) | −0.000075 | +0.075 | +0.087 | −0.009 | −0.003 | 0.00 | 6.4% |
| `plant_switch` (cột 2) | +0.000004 | −0.004 | +0.001 | −0.004 | −0.001 | 0.00 | −0.3% |
| `all` (std 0.08 tất cả) | −0.000898 | +0.898 | +0.655 | +0.114 | +0.129 | 0.00 | — |

- **Đối chiếu luật đọc:**
  - Nghi ngờ ban đầu ở I5 ("các công tắc gây đắt") **bị bác bỏ** ở `std = 0.08`: `ahu_switch` (1.2%) và `plant_switch` (−0.3%) có `overrides/1k = 0.00` do ngưỡng chết ±0.5 của latch cách 0 tới 6.25σ.
  - **`ahu_cont` chiếm 54.4% (≥ 50%)** ⇒ nếu D2 cho chỗ hở `h >= 1%` và làm X5a, nhóm cần che là `ahu_cont` (cùng với `zone` 38.4%, hai nhóm liên tục phía không khí chiếm 92.8% tổng chi phí nhiễu, trong đó ~73% là phạt comfort do ApexCrown chạy sát biên `margin = 0.08 K`).
  - *Lưu ý trung thực về đối chứng `none`:* `none` là `1.3e-5` (nhỉnh hơn `1e-5` một chút ở `fairbanks_1`: `5.7e-5`) do tái sử dụng `env.reset()` giữa các nhóm làm tiến RNG ngẫu nhiên của occupancy trong sbsim (khác D0 tạo 2 env mới song song ra `2.8e-7`). Nhiễu nền này nhỏ hơn ~50–70 lần so với `ahu_cont` và `all`, nên kết luận phân bổ tỷ trọng vẫn vững chắc.

### X4 — Ensemble 3 checkpoint dòng Alex (`runs/alexft/x4_ensemble.csv`, `x4_ensemble.png`)
Chấm 7 ngày, bill chính thức:

| Biến thể | EVAL6 | % vs rule (EVAL6) | % vs sb10 (EVAL6) | b8 | % vs rule (b8) | % vs sb10 (b8) | Số tòa thắng sb10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Alex rule (`zt_off_all`) | 0.01450 | +0.00% | −4.49% | 0.00821 | +0.00% | −5.90% | 1/11 |
| Alex RL gốc (7.0M) | 0.01424 | +1.81% | −2.60% | 0.00781 | +4.85% | −0.77% | 3/11 |
| **sb10 (ft 258k)** | **0.01387** | **+4.30%** | **0.00%** | **0.00775** | **+5.57%** | **0.00%** | — |
| ft 504k (final) | 0.01392 | +4.02% | −0.30% | 0.00776 | +5.42% | −0.16% | 4/11 |
| **X4 ensemble (3 ckpt)** | **0.01398** | **+3.57%** | **−0.76%** | **0.00776** | **+5.42%** | **−0.16%** | **4/11** (2/6 E6, 2/5 b8) |

- **Đối chiếu luật đọc:** **KHÔNG ĐẠT** điều kiện ứng viên nộp (`X4` thua `sb10` trên cả `EVAL6` −0.76% lẫn `b8` −0.16%). Không dựng `sb12` từ X4.
- **Nhận xét (khám phá, ngoài kế hoạch):** Ensemble 3 checkpoint bị checkpoint gốc (`skynet.pt`, yếu hơn sb10 rõ rệt ở vùng lạnh: −3.55% và −4.12% trên Fairbanks EVAL6, −1.50% trên `fairbanks_8` b8) kéo tụt lại ở mọi kịch bản lạnh, trong khi nhỉnh lên rất nhẹ (+0.06% đến +0.16%) ở 4/4 kịch bản nóng (`singapore`, `phoenix`). Nói cách khác, trộn bản chưa fine-tune vào làm pha loãng đúng phần lợi vùng lạnh mà sb10 vừa học được.

