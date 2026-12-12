# Câu chuyện RL: một thuật toán, mỗi chương sửa một chỗ

*Tự sinh bởi `python -m rlstudy.story report` lúc 2026-12-09 23:09. Lộ trình và văn liệu: `rlstudy/LO_TRINH_NGHIEN_CUU.md`.*

**Câu hỏi nghiên cứu.** RL thất bại ở đâu khi điều khiển HVAC, và mỗi chỗ sửa đóng góp bao nhiêu?

**Giữ cố định ở mọi chương.**
- Thuật toán SAC (mạng 64×64, γ = 0.97), base pid_water.
- Giao diện: mỗi giờ RL dịch mép dưới / mép trên dải nhiệt (±4 K) và nhiệt độ nước nóng (±10 K).
- 8000 quyết định (giờ mô phỏng), 2 môi trường, seed 0, 1, 2.
- Chấm điểm trên 6 kịch bản held-out (toà nhà và thời tiết chưa thấy) × 7 ngày, so cặp với chính base.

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

## Toàn cảnh

![arc](figs/arc.png)

| Chương | Thay đổi duy nhất | Seed xong | % so với base (TB) | Vùng lạnh | Vùng nóng | u_lạnh (K) |
|---|---|---|---|---|---|---|
| 1 | (mốc) SAC nguyên bản, môi trường v1: chạy liền từng kịch bản 30 ngày. | 2/3 | -78.4% | -99.0% | +22.6% | -3.04 |
| 2 | Môi trường v2: cứ 2 ngày bốc lại ngẫu nhiên kịch bản và ngày bắt đầu (`--resample-days 2`). Mọi thứ khác giữ nguyên. | 1/3 | -74.0% | -91.1% | -1.2% | -3.82 |
| 3 | Chương 2 + ràng buộc: chi phí comfort trung bình ≤ mức của chính base trên phân phối train; nhân tử Lagrange λ học bằng dual ascent (RCPO). | 1/3 | -87.4% | -98.0% | -37.0% | -3.95 |
| 4 | Chương 2 + khởi động: 1000 quyết định đầu (trong cùng ngân sách 8000) đi theo base thay vì 100 quyết định ngẫu nhiên. | 1/3 | -12.0% | -15.3% | +3.5% | -1.12 |

## Chương 1: SAC nguyên bản thất bại, và thất bại như thế nào

**Câu hỏi.** Một thuật toán RL chuẩn, đặt ở tầng giám sát trên pid_water, học được gì từ 8000 giờ mô phỏng?

**Thay đổi duy nhất.** (mốc) SAC nguyên bản, môi trường v1: chạy liền từng kịch bản 30 ngày.

**Văn liệu.** SAC là baseline chính thức của simulator sbsim (Goldfeder & Sipple, arXiv 2410.03756).

| Seed | % so với base | Vùng lạnh | Vùng nóng | u_lạnh (K) | comfort ×100 | năng lượng ×100 | carbon ×100 | Thư mục |
|---|---|---|---|---|---|---|---|---|
| 0 | -80.3% | -98.0% | +10.3% | -3.95 | 10.10 | 0.77 | 0.66 | `runs/rlstudy/zoo_pid/sac_s0` |
| 1 | -76.4% | -100.0% | +34.9% | -2.14 | 9.65 | 0.83 | 0.79 | `runs/rlstudy/story/ch1_plain/sac_s1` |

![ch1](figs/ch1_failure.png)

**Đọc kết quả** (tự động theo luật ở trên; cần người đọc kiểm lại):

- SAC tệ hơn base **78.4%** (trung bình 2 seed: -80.3%, -76.4%).
- So với base: comfort +136%, năng lượng -22%, carbon -38%. Agent **đổi comfort lấy năng lượng**.
- Vùng nóng +22.6%, vùng lạnh -99.0%. Ở các giờ trời dưới 0 °C, mép dưới dải nhiệt bị dịch trung bình -3.04 K.
- 80% số ngày train là Phoenix/Singapore. Môi trường v1 chạy liền từng kịch bản 30 ngày, nên 8000 quyết định chỉ đủ cho khoảng 11 kịch bản. Bộ held-out thì 4 trên 6 kịch bản là mùa đông lạnh.
- Có hai giả thuyết cạnh tranh: **H1 (dữ liệu)**, agent chưa từng thấy mùa đông; **H2 (mục tiêu)**, phạt comfort đến muộn và thưa hơn lợi ích năng lượng, nên ở đâu agent cũng học cắt sưởi. PPO (−42%) và CMA-ES (−39%) trong `runs/rlstudy/report` thất bại cùng một kiểu, nên vấn đề nằm ở thiết lập chứ không ở riêng SAC.
- **Câu hỏi tiếp theo:** kiểm định H1 bằng cách chỉ đổi dữ liệu (Chương 2).

## Chương 2: Sửa dữ liệu: domain randomization

**Câu hỏi.** H1: SAC cắt sưởi vì chưa từng thấy mùa đông? Nếu cho thấy đủ loại khí hậu và mùa, nó có thôi cắt sưởi ở vùng lạnh không?

**Thay đổi duy nhất.** Môi trường v2: cứ 2 ngày bốc lại ngẫu nhiên kịch bản và ngày bắt đầu (`--resample-days 2`). Mọi thứ khác giữ nguyên.

**Văn liệu.** NOMAD-RL (arXiv 2609.05822): domain randomization để tổng quát hoá; tổng quan RL-HVAC 2024: train thiếu đa dạng điều kiện ngoại sinh là rào cản chính.

| Seed | % so với base | Vùng lạnh | Vùng nóng | u_lạnh (K) | comfort ×100 | năng lượng ×100 | carbon ×100 | Thư mục |
|---|---|---|---|---|---|---|---|---|
| 0 | -74.0% | -91.1% | -1.2% | -3.82 | 9.91 | 0.68 | 0.53 | `runs/rlstudy/story/ch2_data/sac_s0` |

![ch2](figs/ch2_data.png)

**Đọc kết quả** (tự động theo luật ở trên; cần người đọc kiểm lại):

- Chương 2 đạt **-74.0%** so với base, Chương 1 đạt -78.4%. Hiệu theo từng cặp seed: s0 +6.4 điểm.
- Vùng lạnh: -99.0% → -91.1% (+7.9 điểm). Vùng nóng: +22.6% → -1.2%.
- u_lạnh: -3.04 → -3.82 K (-0.78 K).
- **H1 (dữ liệu): không được ủng hộ đủ** theo luật đã viết trước (cần +20 điểm ở vùng lạnh và +1 K ở u_lạnh).
- **H2 (mục tiêu) vẫn đứng:** dù đã thấy mùa đông, agent vẫn để vùng lạnh tệ hoặc vẫn hạ sưởi khi trời lạnh. Dữ liệu là chưa đủ, nên Chương 3 (comfort là ràng buộc) là bước tiếp theo hợp lý.
- Mới có 1 seed nên kết luận còn tạm.

## Chương 3: Sửa mục tiêu: comfort là ràng buộc (SAC-Lagrangian)

**Câu hỏi.** H2: phạt comfort trong reward không đủ mạnh hoặc đến muộn. Ràng buộc tường minh 'comfort không tệ hơn base' có chặn được kiểu đổi comfort lấy năng lượng không, và RL phải trả giá bao nhiêu?

**Thay đổi duy nhất.** Chương 2 + ràng buộc: chi phí comfort trung bình ≤ mức của chính base trên phân phối train; nhân tử Lagrange λ học bằng dual ascent (RCPO).

**Văn liệu.** SAC có ràng buộc cho bơm nhiệt (arXiv 2409.19716); RCPO (Tessler et al., ICLR 2019); tổng quan 2611.03152: phạt trong reward không bảo đảm an toàn.

| Seed | % so với base | Vùng lạnh | Vùng nóng | u_lạnh (K) | comfort ×100 | năng lượng ×100 | carbon ×100 | Thư mục |
|---|---|---|---|---|---|---|---|---|
| 0 | -87.4% | -98.0% | -37.0% | -3.95 | 10.45 | 0.89 | 0.64 | `runs/rlstudy/story/ch3_constraint/sac_s0` |

![ch3](figs/ch3_constraint.png)

**Đọc kết quả** (tự động theo luật ở trên; cần người đọc kiểm lại):

- Chương 3 đạt **-87.4%** so với base, Chương 2 đạt -74.0%.
- Comfort trên held-out bằng 2.49× base: ràng buộc **không giữ được** trên toà nhà chưa thấy (ngưỡng 1.05×).
- λ cuối (giá của comfort agent tự tìm): 19.92. λ > 0 nghĩa là ràng buộc có hiệu lực; trọng số comfort thực tế thành 0.6 × (1 + λ).
- So với Chương 2, hiệu theo cặp seed: tổng s0 -13.4; vùng lạnh s0 -6.9 điểm.

## Chương 4: Sửa điểm xuất phát: học từ hành vi của rule trước

**Câu hỏi.** Giai đoạn khởi động bằng hành động ngẫu nhiên có hại không? Nếu 1000 quyết định đầu là hành vi của base (u = 0), SAC học nhanh hơn và ít thua base hơn trong lúc học không?

**Thay đổi duy nhất.** Chương 2 + khởi động: 1000 quyết định đầu (trong cùng ngân sách 8000) đi theo base thay vì 100 quyết định ngẫu nhiên.

**Văn liệu.** RUBICON (rule làm regularizer cho RL), Gnu-RL (bắt chước rồi tinh chỉnh); arXiv 2606.01665: trên sbsim, buffer đổ sẵn dữ liệu rule lại làm SAC kém đi (96% khoảng thua).

| Seed | % so với base | Vùng lạnh | Vùng nóng | u_lạnh (K) | comfort ×100 | năng lượng ×100 | carbon ×100 | Thư mục |
|---|---|---|---|---|---|---|---|---|
| 0 | -12.0% | -15.3% | +3.5% | -1.12 | 4.65 | 1.20 | 1.31 | `runs/rlstudy/story/ch4_prefill/sac_s0` |

![ch4](figs/ch4_start.png)

**Đọc kết quả** (tự động theo luật ở trên; cần người đọc kiểm lại):

- Chương 4 đạt **-12.0%** so với base, Chương 2 đạt -74.0%.
- Hiệu theo cặp seed (1 cặp), dương là Chương 4 tốt hơn:
  - % cuối: +62.0
  - % ở checkpoint sớm nhất (2000 quyết định): -29.7
  - điểm train trong 2000 quyết định đầu (×100, cùng cửa sổ): +1.463
- Đối chiếu với arXiv 2606.01665 (buffer đổ sẵn dữ liệu rule làm SAC kém đi): ở đây kết luận ngược lại, đổ sẵn **có ích**.
