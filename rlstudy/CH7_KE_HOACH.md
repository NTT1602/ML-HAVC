# Chương 7 (mới): RL chỉnh "núm" của bộ tối ưu trong rule mạnh nhất (HBD / sb13)

*Viết ngày 2026-12-09, trước khi chạy. Luật đọc kết quả ở mục 4 không được sửa sau khi có số.*

*Ghi chú: chương này thay cho Chương 7 cũ (SAC + BC kéo về rule trên pid_water, kiểu TD3+BC). Chương cũ đã dừng theo quyết định của người dùng ngày 2026-12-09; kết quả seed 0 của nó (−5.3% so với pid_water) vẫn lưu ở `runs/rlstudy/story/ch7_bcreg/sac_s0`.*

## 1. Câu hỏi

Chương 6 cho thấy RL cộng residual thẳng vào **actuator** của rule mạnh (ApexCrown) thì thua. Lý do đo được: nhiễu thăm dò trên damper/AHU phá biên comfort, chi phí bậc nhất (D1, Mệnh đề 2), trong khi chỗ hở chỉ khoảng 1%.

**Câu hỏi của Chương 7:** nếu RL không chạm vào actuator mà chỉnh **trọng số trong hàm mục tiêu** của một bộ điều khiển dựa trên mô hình, thì nó có cải thiện được rule mạnh nhất không? Bộ điều khiển đó vẫn tự tối ưu theo vật lý ở mỗi bước, nên nhiễu thăm dò không đẩy thẳng nhiệt độ qua mép dải comfort.

Văn liệu: học tham số của MPC bằng RL (Gros & Zanon, IEEE TAC 2020).

## 2. Thiết lập (đổi so với Chương 4)

| | Chương 4 | Chương 7 |
|---|---|---|
| Rule nền (u = 0) | pid_water | **sb13**: HBD (nmindui) + lớp regime (elreyleon) + hằng số CMA-ES (`runs/es/hbd_r1/final_params.json`) |
| RL điều khiển | dịch dải nhiệt và nước nóng | **3 núm của bộ tối ưu HBD, mỗi giờ** |
| Quan sát | 18 feature | 18 feature + **3 feature ngữ cảnh tòa nhà** (`core.CTX_NAMES`) |
| Thuật toán, ngân sách | SAC, 8000 quyết định, 2 môi trường, đổi kịch bản mỗi 2 ngày, 1000 quyết định đầu u = 0 | giữ nguyên |

Đây không phải "đổi một thứ" so với Ch4: rule nền, giao diện và quan sát cùng đổi. Chương 7 là một thí nghiệm mới ở Phần II, không phải một bước trong chuỗi Ch1–4. Nó được so với chính sb13 (u = 0).

**Ba núm** (`core._HBDKnobs`), áp lên giá trị của regime hiện tại trước mỗi bước:
- `u[0]`: `COMFORT_W_PER_K × exp(0.7·u0)`, tức giá của 1 K lệch comfort trong hàm chi phí, ×0.5 tới ×2;
- `u[1]`: `BASE_MARGIN + 0.25·u1` K, kẹp trong [0, MAX_MARGIN], tức biên an toàn bên trong dải comfort;
- `u[2]`: `LEAD_BASE_HOURS + 1.0·u2` giờ, ≥ 0, tức sưởi trước buổi sáng sớm hay muộn.

**Ba feature ngữ cảnh**, chỉ tính từ lịch sử quan sát:
- `ctx_conf`: độ tin cậy, bằng số giờ đã thấy / 48;
- `ctx_deficit`: EMA của mức thiếu nhiệt ở zone tệ nhất trong giờ có người;
- `ctx_loss`: EMA của tốc độ mất nhiệt trong các giờ không có người.

**Kiểm tra trùng bit:** `python -u rlstudy/check_hbd_identity.py`. Với u = 0, hành động phải trùng sb13 từng bit, và mỗi núm khi khác 0 phải làm đổi hành động.

## 3. Đã biết trước khi chạy

- Oracle biết tòa nhà, chọn giữa ApexCrown và sb13 cho từng tòa: genhold6 +0.07%, b8 +1.21% so với sb13. Chỗ hở ở mức chọn controller vào khoảng 0–1.2%, và tập trung ở Fairbanks rất lạnh.
- D3 (chỗ hở của tham số HBD theo từng tòa nhà) **không** đo trước, theo yêu cầu của người dùng.

## 4. Luật đọc kết quả (viết trước)

**Bộ chấm.**
- EVAL6, 7 ngày, so cặp với sb13 (u = 0).
- **b8**, 7 ngày (tòa `building_train_8` bị loại khỏi pool train bằng `--hold-b8`), là cổng chính, vì EVAL6 cùng bộ sinh với một phần pool train (I3).

**Kết luận.**
- **"RL cải thiện rule mạnh nhất"** nếu checkpoint cuối đạt ≥ +0.5% trên EVAL6 **và** ≥ 0% trên b8.
- **"Trung tính"** nếu cả hai nằm trong ±0.5%.
- **"Thua"** nếu một trong hai < −0.5%.
- Mới 1 seed thì chỉ là tạm. Kết luận chắc cần 3 seed cùng dấu.

**Dự đoán** (từ Mục 6 của báo cáo):
- Kết quả nằm trong [−1%, +1%]; khả năng cao nhất là hơi âm ở 8000 quyết định.
- Nếu có lợi, nó phải tập trung ở các tòa Fairbanks lạnh (nơi sb13 thua ApexCrown), và `u` phải đổi theo `ctx_deficit`.
- Nếu lợi ích lại đến từ vùng nóng thì cơ chế không như dự đoán, cần phân tích riêng.

**Kiểm tra cơ chế.**
- Chi phí thăm dò = reward lúc train sau quyết định 1000 so với 1000 quyết định đầu (u = 0, cùng chuỗi cửa sổ). Đem so với chi phí nhiễu trên actuator của ApexCrown đo ở E1b (−0.00245/bước, khoảng 20–30% điểm base).
- Nếu chi phí thăm dò của núm nhỏ hơn rõ rệt (< 5% điểm base) thì Mệnh đề 2 giải thích được vì sao chỉnh núm an toàn hơn chỉnh actuator.

## 5. Lệnh

```
python -u -m rlstudy.train_sb3 --base hbd --algo sac --steps 8000 --n-envs 2 --seed 0 --ckpts 4 \
    --out runs/rlstudy/ch7_hbdknobs/sac_s0 --resample-days 2 --prefill 1000 --context --hold-b8 --note "chapter 7"
python -u -m rlstudy.evaluate ckpts --run runs/rlstudy/ch7_hbdknobs/sac_s0 --workers 2 --days 7
python -u -m rlstudy.evaluate ckpts --run runs/rlstudy/ch7_hbdknobs/sac_s0 --workers 2 --days 7 --set b8
```

## 6. Thí nghiệm tiếp theo, chọn tự động theo kết quả (viết 2026-12-09 23:50, trước khi có kết quả)

Người dùng giao: khi Chương 7 có kết quả thì tự thiết kế và chạy thêm một thí nghiệm tới sáng. Luật chọn viết trước, script `runs/rlstudy/ch7_hbdknobs/night_followup.sh` áp dụng nó tự động:

- **Nếu Chương 7 "cải thiện"** (EVAL6 ≥ +0.5% và b8 ≥ 0%): chạy **seed 1** của đúng cấu hình đó (`runs/rlstudy/ch7_hbdknobs/sac_s1`). Lý do: một kết quả dương 1 seed trên rule mạnh nhất cần lặp lại trước khi tin; đây là thứ đáng tiền nhất.
- **Nếu "trung tính" hoặc "thua"**: chạy **oracle núm theo từng tòa nhà** (`rlstudy/knob_oracle.py`). Với mỗi tòa nhà, CMA-ES tìm một bộ 3 núm cố định (pop 8 × 10 thế hệ, tối ưu trên 3 ngày đầu), rồi chấm 7 ngày so cặp với sb13. Ba tòa: `building_train_8/fairbanks_8` (lạnh, nơi sb13 thua ApexCrown 2.5%), `building_hold_000/minneapolis_g1` (lạnh, EVAL6), `building_train_8/phoenix_4` (nóng).
  - Đọc: nếu **không tòa nào** được ≥ 1% trên ngày 4–7 (ngày không được tối ưu), giao diện núm không có chỗ hở theo từng tòa trên sb13. Khi đó kết quả Chương 7 là tính chất của giao diện, không phải lỗi của SAC.
  - Nếu **có tòa** được ≥ 1% mà RL Chương 7 không được, thì RL đã bỏ lỡ chỗ hở có thật: lỗi tối ưu hoặc thiếu ngữ cảnh.

## 7. Cập nhật 2026-12-09 23:55: mục 6 bị hủy

Người dùng không muốn chạy kiểm chứng (seed 1 / oracle núm). Thay vào đó:
- **Chương 8**: RL trên núm năng lượng của sb13 (`rlstudy/CH8_KE_HOACH.md`), chạy tự động sau khi Chương 7 xong.
- **Đóng gói notebook** từ actor của Chương 7 để người dùng tự nộp.

`decide.py` vẫn dùng được để áp luật ở mục 4.
