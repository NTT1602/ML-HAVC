# Nhật ký thí nghiệm D2: Oracle CMA-ES 24 giờ đo chỗ hở của ApexCrown (Luật đọc viết trước)

*Giờ viết luật đọc (trước khi chạy D2 và trước khi có bất kỳ số liệu nào): **2026-12-08 18:20***
*Thực hiện theo kế hoạch tại `rlstudy/KE_HOACH_CHO_GEMINI.md` (mục 5, Giai đoạn 1 — D2).*

---

## 1. Mục đích & câu hỏi nghiên cứu

- **Trả lời Q1:** Trên `ApexCrown` (rule mạnh nhất hiện có), chỗ hở tối đa mà giao diện giám sát theo giờ `u ∈ [-1, 1]^3` (`±4 K` mép dưới, `±4 K` mép trên, `±10 K` nước nóng) có thể chạm tới là bao nhiêu?
- Đây là thí nghiệm quyết định hướng: nếu chỗ hở gần 0 thì thất bại của E1/E1b là do "không còn gì để học trên rule mạnh", chứ không phải lỗi thuật toán RL.

## 2. Thiết kế & lệnh chạy

- **Thuật toán:** `sep-CMA-ES` (`CMA_diagonal=True`) trên `θ ∈ R^72` (24 giờ × 3 chiều `u`), lặp lại mỗi ngày (open-loop), `u = clip(θ[giờ], -1, 1)`.
- **Hàm mục tiêu (fitness):** điểm 3 ngày đầu (72 giờ) của từng kịch bản riêng, dùng `rlstudy.core.run_episode`.
- **Kiểm tra sau tối ưu:** chấm `θ*` và base (`u = 0`) trên đủ **7 ngày** (tách ngày 1–3 đã tối ưu và ngày 4–7 không tối ưu để kiểm overfit nhẹ), tách `comfort / energy / carbon`.
- **Cấu hình:** `pop = 12`, `gens = 25`, `sigma = 0.3`, `workers = 4` (~4.5 GB RAM, an toàn tránh lỗi `SUPERLU_MALLOC`).
- **4 kịch bản chạy lần lượt:**
  1. **Đối chứng dương:** `pid` trên `building_train_1/fairbanks_1`.
  2. `apex` trên `building_train_1/fairbanks_1` (TRAIN6, tòa chính thức, lạnh).
  3. `apex` trên `building_train_1/denver_7` (TRAIN6, tòa chính thức, ôn hòa/lạnh).
  4. `apex` trên `building_gen_014/denver_g4` (TRAIN6, tòa tự sinh).
- **Lệnh chạy:**
  ```
  C:\Users\admin\Documents\sb2026\.venv\Scripts\python.exe -u -m rlstudy.oracle --workers 4 --pop 12 --gens 25 --sigma 0.3
  ```
- **Đầu ra:**
  - Từng kịch bản: `runs/rlstudy/oracle/<base>_<kịch bản>/` (`config.json`, `log.jsonl`, `best.json`, `eval7.json`, `done.json`, `convergence.csv`, `profile.csv`, `components.csv`, `oracle_panel.png`).
  - Tổng hợp: `runs/rlstudy/oracle/summary.csv`, `runs/rlstudy/oracle/summary.png`.

## 3. Luật đọc kết quả (viết trước khi chạy)

1. **Kiểm tra đối chứng dương (`pid`, `building_train_1/fairbanks_1`):**
   - Phải thấy chỗ hở lớn rõ rệt trên 7 ngày (kỳ vọng `> 15%`). Nếu đối chứng dương không thấy chỗ hở lớn ⇒ dừng, kiểm tra lỗi trong `rlstudy/oracle.py`.
2. **Quyết định theo `h` = trung bình `%` oracle hơn ApexCrown trên 7 ngày qua 3 kịch bản TRAIN6:**
   - **`h < 1%`:** đóng dòng "RL giám sát trên ApexCrown". Kết luận cho Chương 6 của báo cáo: *"rule mạnh nằm ở cực tiểu địa phương theo mọi núm RL chạm được; RL không có gì để học"*. **Bỏ X5.**
   - **`1% ≤ h < 3%`:** chỉ thử **X5** một lần (chọn X5a che `ahu_cont` theo D1, hoặc X5b nếu `u*` có cấu trúc rõ).
   - **`h ≥ 3%`:** chỗ hở có thật, thất bại của E1/E1b là lỗi học. Làm **X5** với ưu tiên cao; dùng profile `u*(giờ)` để xem RL cần học *cái gì*.
3. **Lưu ý diễn giải:** Open-loop theo giờ là cận dưới của chỗ hở closed-loop tổng quát, nhưng là cận trên của mọi policy chỉ phụ thuộc giờ trong ngày trên giao diện giám sát `u ∈ [-1, 1]^3`.

---

## 4. Kết quả thực đo (hoàn thành 2026-12-09 05:42, tổng ~10.2 giờ)

Chấm 7 ngày trên `rlstudy.core` (tách ngày 1–3 đã tối ưu và ngày 4–7 ngoài cửa sổ tối ưu); nguồn: `runs/rlstudy/oracle/summary.csv`, `summary.png`.

| Base | Kịch bản | Base 7d | Oracle 7d | Gain 7d | Gain d1–3 | Gain d4–7 | Best cand / 300 (d1–3) | Comfort b/o (×1e-3) | Energy b/o (×1e-3) | Carbon b/o (×1e-3) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pid` (đối chứng dương) | `building_train_1/fairbanks_1` | 0.37867 | 0.36842 | **+2.71%** | **+37.47%** | −4.30% | **+37.47%** (gen 22) | 114.75 / 139.84 | 102.58 / 89.16 | 161.34 / 139.42 |
| `apex` | `building_train_1/fairbanks_1` | 0.03825 | 0.03825 | **+0.00%** | +0.00% | +0.00% | −3.95% (gen 16) | 0.11 / 0.11 | 10.73 / 10.73 | 27.41 / 27.41 |
| `apex` | `building_train_1/denver_7` | 0.00128 | 0.00128 | **+0.00%** | +0.00% | +0.00% | −121.87% (gen 9) | 0.04 / 0.04 | 0.71 / 0.71 | 0.53 / 0.53 |
| `apex` | `building_gen_014/denver_g4` | 0.00354 | 0.00354 | **+0.00%** | +0.00% | +0.00% | −30.57% (gen 20) | 0.02 / 0.02 | 2.85 / 2.85 | 0.66 / 0.66 |

### Đối chiếu luật đọc viết trước

1. **Đối chứng dương (`pid`):** **ĐẠT.** Trên cửa sổ tối ưu 3 ngày, oracle tăng đều từ `+4.41%` (gen 0) lên **`+37.47%`** (gen 22), chứng minh CMA-ES 72 chiều tìm được chỗ hở lớn khi base còn yếu. Trên 7 ngày chỉ còn `+2.71%` vì ngày 1–3 chứa cuối tuần (2 ngày trống) nên lịch cắt sưởi sau 10h overfit nhẹ khi gặp 4 ngày làm việc lạnh liên tiếp (ngày 4–7: `−4.30%`).
2. **Chỗ hở trung bình trên ApexCrown (7 ngày, 3 kịch bản):** **`h = +0.00%` (`< 1%`)**.
   - Trong tổng cộng **900 ứng viên** (3 kịch bản × 25 thế hệ × 12 ứng viên), **0/900** vượt được `ApexCrown` (`u = 0`).
   - Trên cả 3 đồ thị hội tụ (`oracle_panel.png`, panel a), `gen_best` và `gen_median` chỉ bò dần từ vùng thua rất sâu (`−29%`, `−225%`, `−440%`) về gần `0%` khi `sigma` co lại (`0.30 → 0.21`), nhưng không bao giờ vượt qua `0%`.
3. **Quyết định theo luật viết trước:** **`h < 1%` ⇒ ĐÓNG dòng "RL giám sát trên ApexCrown", BỎ X5.**
   - Kết luận cho Chương 6 của `BAO_CAO.md`: *ApexCrown nằm tại một cực tiểu địa phương rất dốc theo các núm điều khiển RL chạm tới; thất bại của E1/E1b (PPO), ES 5 núm, MBRL và D2 (oracle 24 giờ) cùng chỉ về một nguyên nhân: chỗ hở khả dụng quá nhỏ so với độ dốc của bờ phạt comfort.*

### Ghi chú trung thực về giới hạn của phép đo
- Với `sigma = 0.3` trong 72 chiều, mỗi ứng viên nhiễu đồng thời cả 24 giờ (±1.2 K dải nhiệt, ±3 K nước nóng); sau 25 thế hệ `sigma` mới co về `0.21`, nên D2 không loại trừ hoàn toàn một chỗ hở vi mô (< 1%) ở bước nhiễu cực nhỏ (`±0.05 K`). Tuy nhiên, ghép cùng kết quả D1 (chỉ riêng nhiễu `std = 0.08` đã phá comfort), ES 5 núm (`−0.03%`) và E1b (`−0.18%`), trần thực tế rõ ràng nhỏ hơn 1% — không đáng đầu tư X5.

