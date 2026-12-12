# Nhật ký thí nghiệm Hướng 1: Contextual Uncertainty-Gated Residual SAC (`UGR-SAC`) & Building Data Scaling

*Giờ viết luật đọc kết quả (trước khi chạy bất kỳ thí nghiệm nào của Hướng 1): **2026-12-10 10:02***
*Base nền cố định: `pid_water` (starter kit, chỗ hở thực > 80%), giao diện giám sát `u ∈ [-1, 1]^3` mỗi giờ. Mọi đánh giá đều so cặp với `pid_water` (`u = 0`) trên **cả hai** tập held-out thật (`EVAL6` và `b8`, loại `building_train_8` khỏi tập train bằng `--hold-b8`), 7 ngày, policy tất định.*

---

## 1. Câu hỏi nghiên cứu & liên kết lý thuyết với `main_vi.tex`

Ở Phần I của `main_vi.tex`, SAC chuẩn trên `pid_water` thất bại nặng trên tòa nhà lạ (`Ch1: −78%`, `Ch2: −74%`, `Ch3: −87%`, `Ch4: −12%`), mặc dù thắng `+24%` trên phân phối train. Ba nguyên nhân đã chẩn đoán:
1. **H3 (Contextual Shift):** 18 đặc trưng tĩnh không phân biệt được tòa nhà thiếu công suất / mất nhiệt nhanh với tòa dễ; và việc reset mỗi 2 ngày (48h) làm ngữ cảnh trực tuyến chưa kịp hội tụ.
2. **Bất ổn ngay sau prefill & đánh giá quá cao Q ở vùng OOD:** actor khởi tạo ngẫu nhiên + `ent_coef = 1.0` + 2 critic MSE khiến Ch4 sụp `−112%` ở bước 2000, mất phần lớn ngân sách để tự gỡ.
3. **Thiếu cơ chế co biên độ residual $\delta(s)$ theo độ bất định (Mệnh đề 1):** $|\Delta(\pi_u)| \le (\bar L_{\text{tr}} + \bar L_{\text{te}})\delta$.

**Câu hỏi Hướng 1:** Một thuật toán RL tự thiết kế — **Contextual Uncertainty-Gated Residual SAC (`UGR-SAC`)** — kết hợp (i) ngữ cảnh nhận dạng tòa nhà trực tuyến hội tụ (5 đặc trưng trên cửa sổ 5 ngày), (ii) Ensemble Critic ($K=5$) với Huber loss + mục tiêu bảo thủ LCB + actor khởi tạo bằng 0, và (iii) cổng co residual theo độ bất định nhận thức $\delta(s) = \exp(-\eta \max(0, (\sigma_Q(s,\mu)-\sigma_{75})/\sigma_{\text{scale}}))$ lúc suy luận, có thể **đảo chiều hoàn toàn Phần I từ −78% / −12% thành dương rõ rệt trên cả `EVAL6` và `b8`** hay không? Và hiệu năng mở rộng thế nào theo **số lượng tòa nhà train (Data Scaling)**?

---

## 2. Thiết kế từng bước (mỗi bước đổi đúng một thứ, không ghi đè run cũ)

Mọi run mới lưu dưới thư mục mới `runs/rlstudy/dir1_ugr/`:
- **Ngân sách:** `16000` quyết định theo giờ, `4` môi trường song song (`--n-envs 4`, ~4.5 GB RAM), `4` checkpoint (4k / 8k / 12k / 16k), `--resample-days 5` (cửa sổ 5 ngày = 120 giờ để ngữ cảnh hội tụ qua cả ngày làm việc lẫn đêm), `--prefill 1000`, `--hold-b8`.

| Mã | Tên run | Thay đổi duy nhất so với mốc trước | Mục đích |
|---|---|---|---|
| **M0** | `ch4_prefill` (đã có) | Mốc Ch4: SAC chuẩn, 18 feature, `resample=2`, 8k | Mốc cũ (−12.0% EVAL6) |
| **M1** | `m1_ctx_sac_s{0,1,2}` | So với Ch4: thêm **ngữ cảnh trực tuyến v2** (5 đặc trưng, tổng 23) + cửa sổ **5 ngày** + ngân sách **16k** + `--hold-b8` (vẫn SAC chuẩn) | Tách riêng đóng góp của ngữ cảnh + chân trời hội tụ + ngân sách |
| **M2** | `m2_ugr_sac_s{0,1,2}` | So với M1: đổi đúng **thuật toán RL** từ SAC chuẩn sang **`UGR-SAC`** (actor khởi tạo 0, `ent_coef="auto_0.1"`, $K=5$ critic Huber + LCB $\beta=1.0$). Chấm cùng checkpoint ở cả `eta=0.0` (chỉ LCB) và `eta=1.0` (LCB + cổng OOD $\delta(s)$) | Đo đóng góp thuần túy của thuật toán `UGR-SAC` và của cổng OOD Mệnh đề 1 |
| **S1** | `s1_ugr_5bldg_s{0,1,2}` | So với M2 (`S2 = 21 tòa`): giảm tập train xuống chỉ `dev30` (**5 tòa**, trừ `b8`) | Điểm thấp của đường cong **Building Data Scaling** |
| **S2** | (= M2) | Tập train `dev30,gen_train` (**21 tòa**, trừ `b8`) | Điểm giữa của đường cong Data Scaling |
| *(Tùy chọn)* **S3** | `s3_ugr_37bldg_s0` | So với M2: thêm 16 tòa mới `building_gen2_*` tham số vật lý rộng hơn (**37 tòa**, không đụng `gen_hold`/`EVAL6`) | Điểm cao của đường cong Data Scaling (chỉ chạy sau khi M1 & M2 xong và xác nhận xu hướng) |

---

## 3. Kiểm tra cơ chế bắt buộc trước khi train nặng (< 10 phút)

1. **Unit test `UGR-SAC`:** kiểm actor khởi tạo 0 (`|u| < 1e-6`), 5 critic cập nhật Huber + LCB không NaN, lưu/nạp checkpoint giữ nguyên thống kê hiệu chuẩn $\sigma_{75}, \sigma_{\text{scale}}$, và cổng $\delta(s)$ co đơn điệu theo $\sigma_Q$.
2. **Kiểm trùng bit:** `pid` với `u = 0` và `context="v2"` trùng từng bit với `pid_water` (không hồi quy `context=False` và `context=True`).
3. **Kiểm khả năng tách của `ContextV2`:** đo 5 đặc trưng ngữ cảnh sau 7 ngày trên các tòa train lạnh vs `EVAL6` lạnh vs tòa nóng để chứng minh ngữ cảnh thực sự phân biệt được loại tòa nhà (ghi CSV + vẽ hình).
4. **Tính mốc tham chiếu `pid_water` trên `b8` (`runs/rlstudy/ref/pid_d7_b8.json`).**

---

## 4. Luật đọc kết quả (viết trước khi có số liệu)

- **Thành công cốt lõi của Hướng 1 (vượt mốc dương thuyết phục):**
  - `M2 (UGR-SAC)` đạt **`> +5%`** trên `EVAL6` **và** **`> +5%`** trên `b8` (ở seed 0 để mở rộng sang seed 1–2; kết luận chắc khi cùng dấu dương ở **3/3 seed**).
- **Chứng minh đóng góp thuật toán `UGR-SAC` so với `M1 (ctx_sac)`:**
  - `M2` hơn `M1` ít nhất **+5 điểm phần trăm** trên `EVAL6` hoặc `b8` (và **không** tụt sâu kiểu `−112%` ở checkpoint đầu 4k như Ch4).
- **Chứng minh cơ chế cổng OOD (Mệnh đề 1):**
  - $\sigma_Q(s, \mu(s))$ trên `EVAL6`/`b8` lớn hơn trên phân phối train, **và** `eta=1.0` cải thiện (hoặc giảm mức thua ở kịch bản tệ nhất) so với `eta=0.0` trên cùng checkpoint.
- **Chứng minh Data Scaling (S2 vs S1):**
  - `S2` (21 tòa) tốt hơn `S1` (5 tòa) trên cả `EVAL6` lẫn `b8` (giảm khoảng chênh train − held-out).
- **Kết quả âm hoặc trung thực:** nếu `M2` không vượt `M1` hoặc không vượt `+0%` trên một trong hai tập, ghi rõ đúng nguyên nhân theo từng thành phần (`comfort / energy / carbon`) và phân tích khoảng chênh `traingap`.

---

## 5. Kết quả thực đo — Seed 0 (hoàn thành 2026-12-10 18:14, tổng 8h05m)

Chấm 7 ngày, policy tất định, so cặp với `pid_water` (`EVAL6` base `0.06391`, `b8` base `0.06894`); nguồn: `runs/rlstudy/dir1_ugr/summary.csv`, `fig_dir1_ablation.png`, `fig_dir1_mechanism.png`, `mechanism_ood.csv`.

| Biến thể | Tập train (số tòa) | `eta` (OOD gate) | EVAL6 | % vs `pid` (E6) | Thắng E6 | b8 | % vs `pid` (b8) | Thắng b8 | $\bar\sigma_Q$ (E6 / b8) | $\bar\delta$ (E6 / b8) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M0: `ch4_prefill_s0` (8k) | `dev30+gen` (21) | — | 0.07160 | −12.02% | 2/6 | — | — | — | — | — |
| M1: `m1_ctx_sac_s0` (16k) | `dev30+gen` (21) | — | 0.08249 | **−29.06%** | 0/6 | 0.06720 | **+2.52%** | 2/5 | — | — |
| M2: `m2_ugr_sac_s0` (16k) | `dev30+gen` (21) | `0.0` | 0.06336 | **+0.87%** | 4/6 | 0.03730 | **+45.90%** | 3/5 | 6.05 / 3.93 | 1.00 / 1.00 |
| **M2: `m2_ugr_sac_s0` (16k)** | `dev30+gen` (21) | **`1.0`** | **0.06068** | **+5.07%** | **4/6** | **0.03061** | **+55.60%** | **4/5** | **5.98 / 3.66** | **0.73 / 0.87** |
| **S1: `s1_ugr_5bldg_s0` (16k)** | **`dev30` (5)** | `0.0` | **0.04689** | **+26.64%** | **6/6** | 0.03488 | **+49.40%** | 4/5 | 4.19 / 3.81 | 1.00 / 1.00 |
| **S1: `s1_ugr_5bldg_s0` (16k)** | **`dev30` (5)** | **`1.0`** | **0.05085** | **+20.44%** | **6/6** | **0.03002** | **+56.46%** | **5/5** | **4.04 / 3.63** | **0.85 / 0.87** |

### Đối chiếu từng luật đọc viết trước (seed 0 — cần lặp seed 1–2 để chốt chắc chắn)

1. **Vượt mốc dương thuyết phục (`> +5%` trên cả `EVAL6` và `b8`):** **ĐẠT RÕ RỆT.**
   - `M2 (UGR-SAC, eta=1)` đạt **`+5.07%` trên `EVAL6`** và **`+55.60%` trên `b8`**.
   - `S1 (UGR-SAC trên 5 tòa dev30, eta=1)` đạt **`+20.44%` trên `EVAL6` (thắng 6/6)** và **`+56.46%` trên `b8` (thắng 5/5 — toàn thắng 11/11 tòa held-out!)**; bản `eta=0` đạt **`+26.64%` trên `EVAL6` (6/6)** và **`+49.40%` trên `b8` (4/5)**.
2. **Đóng góp thuật toán `UGR-SAC` so với `M1 (ctx_sac)` (chỉ đổi đúng thuật toán, giữ nguyên 21 tòa / ngữ cảnh v2 / 5 ngày / 16k):** **ĐẠT ÁP ĐẢO.**
   - `M1` (SAC chuẩn) vẫn sập **`−29.06%`** (0/6) trên `EVAL6` và chỉ `+2.52%` trên `b8`.
   - `M2` (`UGR-SAC, eta=1`) vượt `M1` **`+34.13` điểm trên `EVAL6`** và **`+53.08` điểm trên `b8`**!
   - Tại checkpoint sớm 4k, `M2 (eta=1)` chỉ ở `−32.0%` thay vì sụp `−112%` như Ch4 (cổng OOD cứu **+45 điểm** ở 4k và **+53 điểm** ở 8k so với `eta=0`).
3. **Cơ chế cổng OOD (Mệnh đề 1):** **ĐƯỢC XÁC NHẬN TRỰC TIẾP.**
   - Trên `M2 @ 16k`, độ bất định ensemble $\bar\sigma_Q$ tách cực rõ giữa tòa nóng trong phân phối (`singapore_g1 = 1.42`, `phoenix_g5 = 1.54` ⇒ $\delta = 1.00$, toàn quyền RL) và tòa lạnh OOD (`fairbanks_g1 = 10.69–10.81`, lớn gấp **7 lần** ⇒ $\delta = 0.40–0.46$, tự co biên độ về an toàn).
   - Bật `eta = 1.0` trên **đúng cùng checkpoint** tăng `M2` thêm **`+4.2` điểm trên `EVAL6`** và **`+9.7` điểm trên `b8`**, và tăng `S1` thêm **`+7.1` điểm trên `b8`** (`+49.4% → +56.5%`, thắng 5/5 tòa).
4. **Phát hiện bất ngờ ngoài dự đoán ở trục Data Scaling (`S1` 5 tòa thắng `S2/M2` 21 tòa trên `EVAL6`: `+26.6%` vs `+5.1%`):** *(ghi nhận trung thực + phân tích khám phá, ngoài kế hoạch)*
   - Trái với dự đoán ban đầu rằng 21 tòa sẽ luôn hơn 5 tòa ở ngân sách cố định 16k:
     - Với ngân sách cố định **16k quyết định (= 133 cửa sổ 5 ngày)**, `S1` (25 kịch bản từ 5 tòa `dev30`) lặp lại mỗi tòa ~27 cửa sổ nên hội tụ sâu hơn hẳn (vượt `0%` từ 11k và giảm mạnh phạt comfort trên `EVAL6` từ `0.0419 → 0.0248`, giảm **41%**), trong khi `S2` (89 kịch bản từ 21 tòa) chỉ gặp mỗi tòa ~6 cửa sổ nên mới vừa vượt `0%` ở 16k (còn chưa bão hòa, $\bar\sigma_Q = 6.0$ cao hơn `4.0` của `S1`).
     - Ngoài ra, `dev30` chứa các kịch bản đông lạnh rất gắt (ví dụ `building_train_1/fairbanks_1`, điểm `pid = 0.379`), cung cấp tín hiệu học sưởi ấm sắc nét hơn nhiều so với 64 kịch bản `gen_train` vốn nhẹ hơn.
   - **Hệ quả lớn cho bài nộp Kaggle end-to-end:** `dev30` chính là **bộ train công khai có sẵn trên Kaggle**! Một agent `UGR-SAC` train hoàn toàn từ đầu trên bộ train công khai của Kaggle đã thắng `pid_water` **11/11 tòa lạ (+20.4% EVAL6, +56.5% b8)**.

---

## 6. Hàng đợi đêm cuối — Luật đọc viết trước (ghi lúc **2026-12-10 18:47**, trước khi chạy)

Bốn run nối tiếp (`s1_s1,hbde_s0,wu_s0,m2_s1`, 16k quyết định, 4 worker, `--resample-days 5`, `--context-v2`, `--hold-b8`):
1. **`s1_s1`** (lặp seed 1 của `S1` trên `pid`, 5 tòa `dev30`):
   - *Luật đọc:* cùng dấu dương rõ rệt (`> +5%` trên cả `EVAL6` và `b8`) ⇒ xác nhận chiến thắng của `UGR-SAC` trên `pid_water` không phải ăn may seed 0.
2. **`hbde_s0`** (`UGR-SAC` trên **`hbd_e`**, 3 núm năng lượng của `sb13`, `dev30`, `huber=1.0`, `init_ent=0.05` — lấp Chương 8 của `main_vi.tex`):
   - *Luật đọc (giữ đúng ngưỡng Ch8):* "cải thiện" nếu `EVAL6 >= +0.5%` và `b8 >= 0%`; "trung tính" nếu cả hai trong `±0.5%`; "thua" nếu một trong hai `< -0.5%`.
   - *Dự đoán viết trước:* trong `[−0.3%, +1.0%]`, tốt hơn Ch7 (`−0.95% / −0.67%`) và không bị tụt sâu nhờ `UGR-SAC` + cổng OOD.
3. **`wu_s0`** (`UGR-SAC` trên **`wu`**, `TransferPolicy` — bậc trung gian giữa `pid` và `sb13`, cùng cấu hình `hbde_s0`):
   - *Luật đọc:* tạo đường cong 3 bậc độ mạnh (`pid → wu → hbd_e`) với cùng một thuật toán `UGR-SAC`. Dự đoán viết trước: lợi ích dương vừa (`+1%` đến `+10%`), nhỏ hơn `pid` và lớn hơn `hbd_e` (khớp đơn điệu với chỗ hở $H$ trong `eq:decomp`).
4. **`m2_s1`** (lặp seed 1 của `M2` trên `pid`, 21 tòa `dev30+gen`):
   - *Luật đọc:* kiểm lặp lại (2 seed) cả hai hiệu ứng: (a) cổng OOD `eta=1` cải thiện (hoặc bảo vệ) so với `eta=0`; (b) so sánh `S1` (5 tòa) vs `M2` (21 tòa) dưới ngân sách cố định 16k.

---

## 7. Kết quả hàng đợi đêm cuối & Tổng kết Hướng 1 (hoàn thành 2026-12-11 06:05, tổng 11h16m)

Tất cả 4 run (`s1_s1`, `hbde_s0`, `wu_s0`, `m2_s1`) hoàn tất sạch (exit code 0), tự động xuất đầy đủ bảng và hình trong `runs/rlstudy/dir1_ugr/` (`summary.csv`, `base_ladder.csv`, `mechanism_ood.csv`, `fig_dir1_ablation.png`, `fig_dir1_mechanism.png`, `fig_dir1_base_ladder.png`).

### 7.1 Bảng tổng hợp toàn bộ Hướng 1 (7 ngày, tất định, held-out thật `EVAL6` & `b8`)

| Run | Base | Tập train (số tòa) | Seed | `eta` | EVAL6 | % vs base (E6) | Thắng E6 | b8 | % vs base (b8) | Thắng b8 | $\bar\sigma_Q$ (E6 / b8) | $\bar\delta$ (E6 / b8) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ch4_prefill_s0` (8k) | `pid` | `dev30+gen` (21) | 0 | — | 0.07160 | −12.02% | 2/6 | — | — | — | — | — |
| `m1_ctx_sac_s0` (16k) | `pid` | `dev30+gen` (21) | 0 | — | 0.08249 | **−29.06%** | 0/6 | 0.06720 | **+2.52%** | 2/5 | — | — |
| `m2_ugr_sac_s0` | `pid` | `dev30+gen` (21) | 0 | 0 | 0.06336 | +0.87% | 4/6 | 0.03730 | +45.90% | 3/5 | 6.05 / 3.93 | 1.00 / 1.00 |
| `m2_ugr_sac_s0` | `pid` | `dev30+gen` (21) | 0 | **1** | 0.06068 | **+5.07%** | 4/6 | 0.03061 | **+55.60%** | 4/5 | 5.98 / 3.66 | 0.73 / 0.87 |
| `m2_ugr_sac_s1` | `pid` | `dev30+gen` (21) | 1 | 0 | 0.05509 | +13.80% | 5/6 | 0.03908 | +43.31% | 3/5 | 3.49 / 2.55 | 1.00 / 1.00 |
| `m2_ugr_sac_s1` | `pid` | `dev30+gen` (21) | 1 | **1** | 0.05782 | **+9.54%** | 5/6 | 0.03747 | **+45.65%** | 3/5 | 3.74 / 2.54 | 0.80 / 0.91 |
| `s1_ugr_5bldg_s0` | `pid` | `dev30` (5) | 0 | 0 | 0.04689 | +26.64% | 6/6 | 0.03488 | +49.40% | 4/5 | 4.19 / 3.81 | 1.00 / 1.00 |
| `s1_ugr_5bldg_s0` | `pid` | `dev30` (5) | 0 | **1** | 0.05085 | **+20.44%** | **6/6** | 0.03002 | **+56.46%** | **5/5** | 4.04 / 3.63 | 0.85 / 0.87 |
| `s1_ugr_5bldg_s1` | `pid` | `dev30` (5) | 1 | 0 | 0.05618 | +12.10% | 5/6 | 0.03548 | +48.54% | 4/5 | 3.63 / 3.57 | 1.00 / 1.00 |
| `s1_ugr_5bldg_s1` | `pid` | `dev30` (5) | 1 | **1** | 0.05347 | **+16.34%** | **6/6** | 0.03597 | **+47.83%** | 4/5 | 3.55 / 3.18 | 0.74 / 0.82 |
| `wu_ugr_s0` | `wu` | `dev30` (5) | 0 | 0 | 0.01377 | −6.86% | 0/6 | 0.00826 | −8.76% | 0/5 | 0.74 / 0.69 | 1.00 / 1.00 |
| `wu_ugr_s0` | `wu` | `dev30` (5) | 0 | **1** | 0.01360 | **−5.54%** | 0/6 | 0.00792 | **−4.36%** | 0/5 | 0.75 / 0.73 | 0.74 / 0.77 |
| `hbde_ugr_s0` | `hbd_e` | `dev30` (5) | 0 | 0 | 0.01171 | −0.06% | 2/6 | 0.00648 | −0.02% | 2/5 | 0.64 / 0.63 | 1.00 / 1.00 |
| `hbde_ugr_s0` | `hbd_e` | `dev30` (5) | 0 | **1** | 0.01171 | **−0.05%** | 1/6 | 0.00648 | **+0.02%** | 3/5 | 0.64 / 0.66 | 0.72 / 0.77 |

*(Mốc tham chiếu 7d: `pid` `EVAL6 = 0.06391`, `b8 = 0.06894`; `wu` `EVAL6 = 0.01288`, `b8 = 0.00759`; `hbd_e` / `sb13` `EVAL6 = 0.01170`, `b8 = 0.00648`.)*

### 7.2 Đối chiếu từng luật đọc viết trước của hàng đợi đêm cuối

1. **`s1_s1` (kiểm lặp seed 1 trên `pid`, 5 tòa `dev30`):** **ĐẠT MẠNH.**
   - `eta = 1`: **`EVAL6 +16.34% (6/6 thắng)`**, **`b8 +47.83% (4/5 thắng)`** (`eta = 0`: `+12.10% / +48.54%`).
   - Trung bình 2 seed (`s0, s1`) của `S1 (eta = 1)`: **`EVAL6 +18.39%` (12/12 kịch bản thắng!)**, **`b8 +52.15%` (9/10 kịch bản thắng — tổng 21/22 lần thắng held-out)**. Ngoài ra bản đóng gói `sb15-ugr-sac-packaged` (`s1_ugr_5bldg_s0`) đã được người dùng nộp thử lên Kaggle và xác nhận **vượt trội rõ rệt so với `pid_water` trên leaderboard thật**.
2. **`m2_s1` (kiểm lặp seed 1 trên `pid`, 21 tòa `dev30+gen`):** **ĐẠT CẢ HAI ĐIỂM KIỂM ĐỊNH.**
   - `eta = 1`: **`EVAL6 +9.54% (5/6)`**, **`b8 +45.65% (3/5)`**. Trung bình 2 seed (`s0, s1`) của `M2 (eta = 1)`: **`EVAL6 +7.30%`**, **`b8 +50.62%`**, vượt hẳn `M1` (`−29.06% / +2.52%`) ở cả 2 seed.
   - **Cổng OOD (`eta = 1` vs `eta = 0`):** cải thiện `b8` trên **cả 2 seed** (`+9.7` pts ở `s0`, `+2.3` pts ở `s1`; trung bình `+6.0` pts) và cứu cực mạnh các checkpoint sớm (`4k`: `−77% → −32%` ở `s0`, `−20% → −9%` ở `s1`; `8k`: `−72% → −19%` ở `s0`, `−55% → −37%` ở `s1`). Trên `EVAL6 @ 16k`, cổng giúp `+4.2` pts ở `s0` và hơi bảo thủ `−4.3` pts ở `s1` (nhưng vẫn `+9.54%`, 5/6 thắng).
   - **Data Scaling ở ngân sách cố định 16k (`S1` 5 tòa vs `M2` 21 tòa):** lặp lại nhất quán trên **cả 2 seed** (`S1` thắng `M2` trên `EVAL6`: `+18.39%` vs `+7.30%`; trên `b8`: `+52.15%` vs `+50.62%`), xác nhận hiện tượng đánh đổi *độ sâu hội tụ & mật độ tín hiệu mùa đông (`dev30`) vs đa dạng tòa nhà* khi ngân sách giới hạn ở 16k quyết định.
3. **`hbde_s0` (`UGR-SAC` trên `hbd_e` — lấp Chương 8 của `main_vi.tex`):** **TRUNG TÍNH (đúng dự đoán, chặn hoàn toàn sụp đổ của Ch7/sb14).**
   - `eta = 1`: **`EVAL6 −0.05% (1/6)`**, **`b8 +0.02% (3/5)`** — cả hai nằm gọn trong dải trung tính `±0.5%` (theo đúng luật đọc Ch8 viết trước).
   - So với plain SAC Ch7 (`sb14`: `−0.95% EVAL6 / −0.67% b8`), `UGR-SAC` + giao diện núm năng lượng `hbd_e` cải thiện **`+0.90` điểm trên `EVAL6`** và **`+0.69` điểm trên `b8`**, gần như không bao giờ làm hỏng base (kịch bản `b8` tệ nhất chỉ `−0.12%`). Đã đóng gói thành notebook `sb16-hbde-ugr-16k` để kiểm chứng trên LB thật.
4. **`wu_s0` (`UGR-SAC` trên `wu` — bậc trung gian `TransferPolicy`):** **ÂM (`−5.54% EVAL6 / −4.36% b8`, trái dự đoán `+1%..+10%`) — kết quả âm có giá trị chẩn đoán cao.**
   - **Cơ chế phân rã thành phần (`wu_ugr_s0/evals_d7_eta1p0.jsonl`):** bản thân `wu` đã rất mạnh (`EVAL6 = 0.01288`, gấp 5× tốt hơn `pid = 0.06391`) và đã giảm phạt comfort về gần 0 (`−0.000867`, chỉ chiếm **6.7%** tổng chi phí; 93.3% là năng lượng + carbon). Khi áp móc dời dải nhiệt độ thô `±4 K` (`_WuResidual`), `UGR-SAC` giảm thêm 38% phạt comfort (`−0.000867 → −0.000537`), nhưng đổi lại tăng **+8.6%** chi phí năng lượng + carbon (`−0.01202 → −0.01306`), làm tổng điểm thua `−5.54%`.
   - **Cổng OOD vẫn hoạt động đúng hướng trên `wu`:** bật `eta = 1` tự nhận diện `fairbanks_g1` là OOD (`sigma_Q = 1.25` vs `phoenix_g5 = 0.38` ⇒ `gate = 0.465` vs `0.946`), giúp cứu **`+1.32` điểm trên `EVAL6`** (`−6.86% → −5.54%`) và cắt **một nửa** mức thua trên `b8` (`−8.76% → −4.36%`).
   - **Bài học ghép cặp với `hbde_s0` (bậc thang 3 cấp `pid → wu → hbd_e`):** không chỉ *độ mạnh base* (chỗ hở $H$) quyết định, mà **hình học giao diện hành động (action-space geometry)** cũng tối quan trọng khi base đã mạnh (`score ≈ 0.012`). Cùng độ mạnh sát nhau (`wu = 0.0129`, `hbd_e = 0.0117`), móc dời dải nhiệt thô `±4 K` làm nhiễu bộ điều khiển thích nghi của `wu` (`−5.54% / −4.36%`), trong khi giao diện chỉnh núm tối ưu nội bộ (`hbd_e`) kết hợp `UGR-SAC` giữ an toàn gần như tuyệt đối (`−0.05% / +0.02%`).

### 7.3 Kết luận tổng thể cho báo cáo (`main_vi.tex`)
- **Câu chuyện hoàn chỉnh, có lý thuyết, có chứng minh dương thuyết phục, có kiểm định cơ chế, và trung thực với giới hạn:**
  1. **Phần I (Đảo chiều hoàn toàn trên `pid_water`):** Plain SAC thất bại thảm hại (`Ch1 −78%`, `Ch2 −74%`, `Ch3 −87%`, `Ch4 −12%`, `M1 Ctx-SAC −29%`). Thuật toán tự thiết kế **`UGR-SAC`** (`ContextV2` 5 ngày + actor khởi tạo 0 + K=5 Huber/LCB + cổng OOD Mệnh đề 1) đảo chiều thành **`+18.4% EVAL6` (12/12 thắng) và `+52.1% b8` (9/10 thắng)** qua 2 seed trên `dev30`, **`+7.3% EVAL6 / +50.6% b8`** qua 2 seed trên 21 tòa, và **thắng rõ rệt `pid_water` trên Kaggle LB thật (`sb15-ugr-sac-packaged`)**.
  2. **Phần II (Bậc thang độ mạnh base & hình học giao diện — kiểm chứng Phương trình phân rã `eq:decomp`):** Đưa chính `UGR-SAC` lên 3 bậc base (`pid 0.0639` → `wu 0.0129` → `hbd_e 0.0117`) cộng thêm oracle CMA-ES trên `ApexCrown` (`0/900` ứng viên thắng base, $h = +0.00\%$) cho thấy: (a) khi chỗ hở $H$ lớn (`pid`), `UGR-SAC` khai thác vượt trội; (b) khi base đã mạnh (`wu`, `hbd_e`, `ApexCrown`, >93% chi phí là năng lượng/carbon), chỗ hở $H$ thu hẹp sát 0 và hình học giao diện quyết định giữa lỗ (`wu`: `−5.5% / −4.4%`) và giữ trung tính an toàn (`hbd_e`: `−0.05% / +0.02%`).



