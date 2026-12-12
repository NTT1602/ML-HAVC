# Thiết kế thí nghiệm: RL đạt điểm cao nhất (2026-12-07 tối)

**Mục tiêu:** có một bản nộp mà phần RL được dùng thật, và điểm cao hơn mọi bản RL công khai. Bản RL công khai tốt nhất hiện là residual PPO của Alex Chilton, khoảng 0.0111 ở round 2. Công lao của RL chỉ tính phần nó thêm vào so với rule nền của chính nó.

## Insight từ dữ liệu đã có

Đo trên 7 ngày, tính tiền theo bill của cuộc thi. EVAL6 là 6 tòa held-out của mình; b8 là tòa held-out của Alex. Thấp hơn là tốt hơn.

| | EVAL6 | b8 |
|---|---|---|
| Rule của Alex (zt_off_all) | 0.01450 | 0.00821 |
| Rule + RL của Alex | 0.01424 | 0.00781 |
| + fine-tune tòa nhà đa dạng (sb10) | 0.01387 | 0.00775 |
| **ApexCrown (rule, không RL)** | **0.01196** | **0.00672** |

1. **Rule nền quyết định điểm nhiều hơn RL.**
   - RL chỉ thêm 2–6% so với rule của nó. Riêng khoảng cách giữa hai rule đã là 14–18%.
   - ApexCrown thắng mọi biến thể của Alex trên **11/11 tòa**.
2. **Không có gì để chọn rule.** Lấy rule tốt nhất cho từng tòa thì vẫn ra ApexCrown, nên một RL chọn giữa các rule (bandit/meta-controller) có trần bằng 0. Hướng này bị loại.
3. **RL ăn ở chỗ rule yếu.**
   - RL gốc của Alex lợi nhiều ở trời nóng (Singapore +8%, Phoenix +9.5%), gần như 0 ở Fairbanks.
   - Fine-tune thêm tòa nhà lạ đem lợi về vùng lạnh (Fairbanks +3–4%).
   - Fine-tune bão hòa sau khoảng 250k bước.
4. **Các lần thử RL trên nền ApexCrown trước đây đều ra khoảng 0:** ES 5 tham số, rồi MBRL. Nhưng chúng chỉ chỉnh vài núm toàn cục. Mạng của Alex chỉnh **từng zone, từng AHU, từng plant, mỗi 5 phút**, và đã học sẵn đặc trưng trên khoảng 2800 tòa nhà.

## Các thí nghiệm ứng viên

| # | Thí nghiệm | Giả thuyết | Chi phí | Trần kỳ vọng |
|---|---|---|---|---|
| **E1** | **Residual PPO của Alex trên nền ApexCrown.** Thân mạng lấy từ ft 258k, head = 0, nên bước 0 trùng khít ApexCrown | Phần lợi của RL (2–6%) cộng được lên rule mạnh nhất | Khoảng 6 giờ, một lượt chạy | Bằng ApexCrown −2–5% ⇒ EVAL6 khoảng 0.0115, board khoảng 0.0093 |
| E2 | Như E1 nhưng giữ cả head của Alex | Correction học cho zt dùng được cho ApexCrown | 6 giờ | Thấp: head học bù lỗi của zt, có thể phá ApexCrown |
| E3 | RL chọn rule theo tòa/giờ | Các rule bù cho nhau | 2 giờ | **0** (insight 2) |
| E4 | Distill ApexCrown vào mạng residual trên nền zt, rồi PPO | Có điểm xuất phát ApexCrown trong khung của Alex | 1 ngày | Thấp hơn E1 vì sai số distill; phức tạp |
| E5 | Fine-tune tiếp trên nền zt, nhiều tòa hơn | Đa dạng thêm | 5 giờ | Thấp: đã bão hòa, và trần là rule zt |

**Chọn E1 chạy đêm nay.**
- Đây là thí nghiệm duy nhất có trần vượt ApexCrown.
- Thiết kế giữ đúng "một thay đổi" so với sb10: đổi rule nền từ zt_off_all sang ApexCrown. Thuật toán, siêu tham số và pool giữ nguyên.
- Đọc kết quả là trực tiếp: phần hơn ApexCrown chính là công của RL.

## E1: cài đặt

- **Code:**
  - `ApexFloor` trong `runs/alexft/root/skynet/base.py` (mình thêm; residual tác động lên hành động của ApexCrown ở mọi bước).
  - `--base apex` trong trainer của Alex.
- **Khởi tạo:** `runs/alexft/init_ft258k_zerohead.pt`.
  - Đã kiểm: với head = 0, policy **trùng khít ApexCrown**, sai khác 0 trên 300 bước (`rl/alexapex_equiv.py`).
  - ApexCrown tốn khoảng 10 ms mỗi bước, không làm chậm train.
- **Train:** 600k bước, 6 worker, lr 8e-5 giảm dần, bill trung thực như Alex. Lưu snapshot mỗi 150k bước.
- **Chấm:** mọi snapshot trên EVAL6 và b8, so với ApexCrown. Tóm tắt ghi ở `runs/alexft/summary_apex_res.txt`.
- **Lệnh:** `python -u rl/alexapex_overnight.py --steps 600000 --snap-every 150000` (chạy lại sẽ tự resume).

**Tiêu chí quyết định sáng mai:**
- Hơn ApexCrown trên cả EVAL6 và b8 (và thắng ít nhất 7/11 tòa) ⇒ đóng gói bản sb11 để nộp.
- Hòa hoặc thua ⇒ đó cũng là một insight: rule mạnh không còn chỗ cho residual. Khi đó thử E1 với noise thăm dò nhỏ hơn hoặc reward so cặp với ApexCrown (`paired`).

## Kết quả E1 (sáng 2026-12-08): âm

So với ApexCrown; dương là RL tốt hơn.

| Checkpoint | EVAL6 | b8 |
|---|---|---|
| 160k | −0.68% (thắng 0/6) | −3.7% (0/5) |
| 307k | −1.55% | −4.7% |
| 455k | −2.30% | −5.6% |
| 602k (cuối) | −2.76% | −5.8% |

**Chẩn đoán** (checkpoint 455k):
1. **Bill không phải nguyên nhân.**
   - Ở round 2, simulator đã sửa kẽ hở tính gas (`energy_balance=True`).
   - Chấm bằng bill của Alex thì ApexCrown ra 0.01202, bill chính thức ra 0.01196. RL thua như nhau dưới cả hai bill (−2.2% và −2.3%).
2. **RL thua cả trên tòa nhà nó đã train** (TRAIN6, `--set train6`): −4.9%, thua 6/6. Đây là **lỗi tối ưu**, không phải lỗi tổng quát hóa.
3. **RL tệ hơn ở mọi thành phần cùng lúc** (×1e3 mỗi bước, trung bình TRAIN6):

   | | Comfort | Năng lượng | Carbon |
   |---|---|---|---|
   | ApexCrown | 0.056 | 2.979 | 5.433 |
   | RL | 0.163 | 3.069 | 5.649 |

   RL không đánh đổi thành phần này lấy thành phần kia; nó bị ApexCrown trội hoàn toàn. Giả thuyết "đánh đổi để phòng nhiễu" bị loại.

**Insight:** trên nền zt (headroom khoảng 14%), PPO tìm được hướng cải thiện. Trên nền ApexCrown, phần cải thiện còn lại (vài %) nhỏ hơn mức nhiễu của ước lượng advantage, gồm nhiễu thăm dò (std 0.2–0.33) và nhiễu do trộn kịch bản. Gradient vì vậy chủ yếu là nhiễu và kéo policy đi lệch dần; càng train càng tệ. Điều này cũng khớp với ES và MBRL trên ApexCrown trước đây (khoảng 0).

**Đề xuất E1b:** sửa đúng chỗ nhiễu. Đã cài sẵn, chưa chạy.
- `--reward paired`: reward = r − r(ApexCrown chạy song song cùng kịch bản), cài trong `skynet/env.py`. Như vậy advantage chỉ còn đo phần RL hơn hay kém ApexCrown, bỏ được nhiễu do thời tiết và tòa nhà. Đổi lại tốn gấp đôi simulation.
- `--log-std -2.5` (std khoảng 0.08): giảm nhiễu thăm dò.

## Kết quả E1b (chiều 2026-12-08): vẫn âm, nhưng mức thua nhỏ hơn khoảng 10 lần

Lượt chạy dừng ở 245k bước (lần chạy tiếp chết vì `EOFError` của worker). Hai snapshot đã có được chấm so với ApexCrown; âm là RL tệ hơn.

| Snapshot | EVAL6 | b8 | TRAIN6 |
|---|---|---|---|
| 102k | −0.18% (thắng 1/6) | −0.6% (0/5) | −0.5% (1/6) |
| 205k | −0.24% (1/6) | chưa chấm | chưa chấm |

- Reward so cặp lúc train, theo update:
  - −0.00245 ở update đầu, khi mạng trùng ApexCrown và chỉ có nhiễu std 0.08;
  - xuống −0.0067 ở khoảng 50k;
  - rồi quay về khoảng −0.0029, không bao giờ vượt qua mức xuất phát.
- Kết luận: reward so cặp cộng nhiễu nhỏ chặn được việc policy trôi xa (E1 −2.8%, E1b −0.2%), nhưng **không tạo ra lợi ích nào**, kể cả trên tòa đã train.
- Hướng tiếp và các chẩn đoán (D0: kiểm bộ ước lượng so cặp; D1: nhóm actuator nhạy nhiễu; D2: oracle đo chỗ hở của ApexCrown) ở `rlstudy/KE_HOACH_CHO_GEMINI.md`.
