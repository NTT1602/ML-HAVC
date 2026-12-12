# Bàn giao cho Gemini: cải thiện phần RL, tiếp nối câu chuyện nghiên cứu

*Viết ngày 2026-12-08 bởi Claude, sau khi kết thúc E1/E1b. File này tự đủ: đọc hết trước khi chạy bất cứ thứ gì.*

Thư mục gốc của repo (mọi đường dẫn bên dưới tính từ đây):
`c:\Users\admin\Documents\sb2026\reference\sb26-stop-heating`

---

## 0. Bạn đang làm gì, cho ai

- **Người dùng** là sinh viên làm bài tập lớn về RL, dựa trên cuộc thi Kaggle NeurIPS 2026 Smart Buildings.
  - Luôn trả lời người dùng **bằng tiếng Việt**.
  - Người dùng thích hình, nên mỗi thí nghiệm phải có ít nhất 1 hình PNG kèm CSV chứa đúng các số đã vẽ.
  - Người dùng hay để máy chạy qua đêm.
- **Mục tiêu kép:**
  1. **Câu chuyện nghiên cứu** (ưu tiên chính, giáo viên chấm cái này): một thuật toán RL lõi, mỗi chương sửa **đúng một chỗ**, đo phần đóng góp của chỗ sửa đó và rút ra insight. Lộ trình gốc ở `rlstudy/LO_TRINH_NGHIEN_CUU.md`, báo cáo hiện tại ở `rlstudy/BAO_CAO.md`.
  2. **Điểm RL cao nhất** trên leaderboard, ít nhất là so với các bài RL công khai. Phần RL phải đóng góp thật: chỉ tính phần RL thêm vào **so với rule nền của chính nó**, đo bằng so cặp.
- Điểm của cuộc thi: càng **thấp** càng tốt. Bằng 0.6·comfort + 0.2·năng lượng + 0.2·carbon, lấy trung bình theo bước.

## 1. Luật bắt buộc

1. **Không ghi đè.** Mỗi phiên bản hay thí nghiệm dùng thư mục, tag hoặc slug mới. Bản trước phải còn nguyên để viết báo cáo ("mỗi bản là 1 cải tiến").
2. **Không bao giờ push hay submit lên Kaggle.** Người dùng tự làm. Bạn chỉ dựng notebook trong `kaggle/build/<slug>/`.
3. **Chỉ chạy run nặng (hơn khoảng 30 phút) khi người dùng đồng ý.** Trước khi chạy, báo lệnh, thời gian ước tính và số worker.
4. **Python:** luôn dùng venv `C:\Users\admin\Documents\sb2026\.venv\Scripts\python.exe`. Python hệ thống thiếu `gin`.
   - Mỗi worker simulator tốn khoảng 1.1 GB RAM. **Tối đa 8 worker trên toàn máy.**
   - Run có `--reward paired` chạy 2 simulator mỗi worker.
5. **Không dừng Docker container của người dùng.** Không `docker stop`.
6. **Checkpoint của bên thứ ba** (ví dụ `runs/alexft/root/skynet.pt` của Alex): luôn `torch.load(..., weights_only=True)` và chạy bằng `python -I`. Không unpickle dữ liệu không tin cậy.
7. **Không in và không commit token hay secret.** Token Kaggle nằm ở `%USERPROFILE%\.kaggle\access_token`. Commit hay push git chỉ khi người dùng yêu cầu.
8. **Kỷ luật câu chuyện:**
   - Viết **luật đọc kết quả trước khi có số liệu**, ghi vào file của thí nghiệm kèm giờ viết.
   - Mỗi thí nghiệm đổi **một** thứ so với một mốc đã có.
   - Phân tích làm sau khi thấy kết quả phải ghi rõ là **"khám phá, ngoài kế hoạch"**.
   - Một kết luận chỉ là "chắc" khi dấu của hiệu số giống nhau ở cả 3 seed (với SAC), hoặc trên cả EVAL6 lẫn b8 (với dòng Alex/ApexCrown).
9. **Báo cáo trung thực.** Thua thì ghi thua. Kết quả âm có giá trị ngang kết quả dương trong câu chuyện này.

## 2. Câu chuyện đến nay: mọi phép đo "RL so với rule nền của chính nó"

**Bộ chấm** (đều trên simulator vòng 2 `sims/corrected`, 7 ngày từ ngày 0, policy tất định):

| Bộ | Kịch bản | Ghi chú |
|---|---|---|
| **EVAL6** | 6 tòa `building_hold_*` do bộ sinh của mình tạo (fairbanks ×2, minneapolis ×2, singapore, phoenix) | Cùng bộ sinh với 64 tòa train thêm, nên **lạc quan** |
| **b8** | `building_train_8` × 5 thời tiết (atlanta_1, denver_6, fairbanks_8, phoenix_4, singapore_7) | Held-out của Alex, bộ sinh khác. **Cổng chính khi quyết định nộp** |
| **TRAIN6** | 6 kịch bản nằm trong pool train | Dùng để tách "lỗi tối ưu" khỏi "lỗi tổng quát hóa" |

**Bảng tổng hợp** (dương = RL tốt hơn base):

| Base (rule nền) | Điểm base | Phương pháp RL | RL so với base | Nguồn |
|---|---|---|---|---|
| pid_water (starter kit) | EVAL6 0.06391 | SAC nguyên bản (Ch1) | −80% | BAO_CAO Ch1 |
| | | + dữ liệu đa dạng (Ch2) | −74% | Ch2 |
| | | + comfort là ràng buộc, Lagrangian (Ch3) | −87% | Ch3 |
| | | Ch2 + 1000 quyết định đầu đi theo rule (Ch4) | **−12%** | Ch4 |
| | | PPO / CMA-ES (đối chứng Ch1) | −42% / −39% | `runs/rlstudy/report` |
| CtrlX | EVAL6 0.01202 | SAC, cùng giao diện | −23% | `fig5_base_strength.csv` |
| CtrlX | LB 0.00983 | residual PPO (sb04) | LB 0.01019 (−3.7%) | memory |
| Rule zt_off_all của Alex | EVAL6 0.01450, b8 0.00821 | Residual PPO của Alex, 7.0M bước | +1.8% / +4.9% | BAO_CAO Ch5 |
| | | + fine-tune thêm 64 tòa nhà (sb10, 258k) | **+4.3% / +5.6%** | Ch5 |
| ApexCrown (rule mạnh nhất) | EVAL6 0.01196, b8 0.00672, TRAIN6 0.00847 | CMA-ES 5 núm (sb06) | −0.03% (30 ngày, genhold6) | `runs/es/summary_es.txt` |
| | | MBRL (học lại mô hình nhiệt) | −0.17% | `runs/mbrl/summary_overnight.txt` |
| | | **E1:** residual PPO của Alex trên ApexCrown, 602k | −2.8% / −5.8% / TRAIN6 −4.9% (455k) | `rlstudy/THIET_KE_THI_NGHIEM_RL_DIEM_CAO.md` |
| | | **E1b:** E1 + reward so cặp + log-std −2.5, 102k | −0.18% / −0.6% / TRAIN6 −0.5% | `runs/alexft/eval_*apexpaired_*.json` |
| | | E1b 205k | EVAL6 −0.24% (b8, TRAIN6 chưa chấm) | như trên |

**Leaderboard vòng 2** (người dùng báo):

| Bài | Điểm LB |
|---|---|
| Top board (ngày 02/12) | ~0.00837 |
| sb06 (ApexCrown + ES) | 0.00961 |
| Bài của đồng đội (physics-MPC + residual) | 0.00963 |
| CtrlX | 0.00983 |
| **sb10 (Alex fine-tune)** | **0.01105** |
| Alex gốc | 0.01109 (tốt nhất 0.01107) |

`sb11-alexrl-original-ref`, tức checkpoint gốc của Alex đóng gói lại để chấm cùng thước đo với sb10, đã dựng xong nhưng **chưa nộp**. Khi người dùng báo điểm của bản này, hãy dùng nó làm mốc cho sb10.

## 3. Insight rút ra (kèm bằng chứng)

**I1. RL chỉ đóng góp dương khi có đủ hai điều kiện:**
- (a) RL **bắt đầu đúng tại rule**: residual khởi tạo bằng 0, hoặc buffer được đổ sẵn hành vi của rule;
- (b) rule còn **chỗ hở mà RL cảm nhận được**.

Trường hợp duy nhất có đủ cả hai là rule zt của Alex (+2–6%). Bằng chứng cho (a): Ch4 so với Ch2 là −12% so với −74%. Bằng chứng cho (b): mọi thứ đặt trên ApexCrown đều ≤ 0.

**I2. Thất bại chính khi đem sang tòa lạ là do khác biệt tòa nhà (H3), không phải thiếu mùa đông (H1) hay sai mục tiêu (H2).**
- Trên phân phối train, SAC Ch2 hơn base +24%, nhưng trên held-out lại −74%. Cùng một hành động "hạ sưởi 4 K" có lợi ở tòa train và là thảm họa ở tòa lạ.
- Fine-tune với tòa nhà đa dạng hơn (Ch5) cải thiện đúng ở vùng lạnh.
- Lợi ích bão hòa sau khoảng 250k bước.

**I3. Held-out cùng bộ sinh đánh giá lợi ích quá cao.** sb10 được +2.6% trên EVAL6, +0.8% trên b8, và chỉ +0.2–0.4% trên LB.
- Từ một điểm dữ liệu này, lợi ích trên LB chỉ khoảng 0.3–0.5 lần lợi ích trên b8.
- ⇒ **Quyết định nộp dựa trên b8, không dựa trên EVAL6.**

**I4. Phần còn lại của ApexCrown gần như toàn là năng lượng và carbon.** Trên TRAIN6, mỗi bước: comfort 0.000056 (0.7%), năng lượng 0.002979 (35%), carbon 0.005433 (64%).
- Muốn hơn ApexCrown thì phải **giảm năng lượng hoặc carbon mà không mất comfort**. Không còn gì để vớt ở phần comfort.
- Dời tải theo giờ đem lại ít:
  - carbon của điện chỉ dao động 88–105 g/kWh (thấp nhất lúc 01h, cao nhất lúc 15h);
  - giá điện ngày thường 16–20 c/kWh (16 c từ 19h đến 05h, 20 c từ 12h đến 18h);
  - carbon của gas không đổi theo giờ (`sims/corrected/smart_buildings/smart_control/reward/`).

**I5. ApexCrown rất nhạy với nhiễu thăm dò. Đây là giả thuyết, cần đo lại.**
- Ở update đầu tiên của E1b, mạng trùng khít ApexCrown, chỉ thêm nhiễu Gaussian std 0.08. Reward so cặp khi đó đã là **−0.00245 mỗi bước**.
- Base mỗi bước khoảng 0.008–0.012, nên chỉ riêng nhiễu đã làm rollout tệ đi cỡ 20–30%.
- Trong khi đó phần cải thiện RL cần tìm chỉ cỡ 1%. Tín hiệu advantage chìm trong nhiễu.
- Diễn biến reward so cặp của E1b theo update:

  | Bước train | 10k | 51k | 102k | 205k | 245k |
  |---|---|---|---|---|---|
  | Reward so cặp | −0.00245 | −0.0067 | −0.0031 | −0.0029 | −0.0029 |

  Tức là RL làm hỏng rồi tự gỡ lại về mức xuất phát, nhưng chưa bao giờ vượt qua.
- Nghi phạm: các cột "vote" bật/tắt (`ahu_a[:,3]`, `plant_a[2]`, có latch). Nhiễu nhỏ cũng có thể lật một công tắc.

**I6. Thua cả trên tòa đã train là lỗi tối ưu, không phải lỗi tổng quát hóa.**
- E1 thua ở cả 3 thành phần cùng lúc (TRAIN6: comfort 0.163 so với 0.056, năng lượng 3.069 so với 2.979, carbon 5.649 so với 5.433, ×1e3). Không có đánh đổi nào, ApexCrown trội hoàn toàn.
- E1b giảm mức thua khoảng 10 lần nhưng vẫn không thắng.

**I7. Một RL chọn rule có trần bằng 0.** ApexCrown thắng mọi biến thể của Alex trên 11/11 tòa, nên chọn rule tốt nhất cho từng tòa vẫn ra ApexCrown. Đừng làm hướng này.

## 4. Câu hỏi còn mở (các thí nghiệm bên dưới nhắm vào đây)

- **Q1.** Trên ApexCrown, chỗ hở mà RL có thể chạm tới là bao nhiêu? Nếu gần 0 thì E1/E1b thất bại là do "không còn gì để học", chứ không phải do thuật toán.
- **Q2.** Nhiễu thăm dò trên ApexCrown đắt vì nhóm actuator nào? Có phải các công tắc?
- **Q3.** SAC Ch4 trên pid_water vẫn đang đi lên ở 8000 quyết định (−112 → −70 → −29 → −12%). Train lâu hơn có vượt được base không?
- **Q4.** Cho agent biết "đang ở loại tòa nhà nào" (ngữ cảnh nhận dạng trực tuyến) có thu hẹp khoảng chênh train − held-out không? Đây là phép thử trực tiếp H3.
- **Q5.** Dòng Alex: đa dạng tòa nhà nhiều hơn và rộng hơn, hoặc ensemble checkpoint, có đẩy b8 và LB thêm không?

## 5. Kế hoạch

Mỗi việc gồm: mục đích → thay đổi duy nhất → cách làm → lệnh → chi phí → đầu ra → luật đọc viết trước → nhánh tiếp.

### Giai đoạn 0: đọc và kiểm, khoảng 1 giờ, không cần hỏi

1. Đọc theo thứ tự:
   - `rlstudy/BAO_CAO.md`
   - `rlstudy/THIET_KE_THI_NGHIEM_RL_DIEM_CAO.md`
   - `rlstudy/README.md`
   - `rlstudy/LO_TRINH_NGHIEN_CUU.md` (mục 3)
   - `kaggle/e2e/HUONG_DAN_NOP.md` (sb10, sb11)
   - docstring của `rl/alexapex_overnight.py`, `rl/alexft_eval.py`, `rl/alexft_train.py`
2. Chạy lại phép kiểm trùng khít (rẻ):
   `python rl/alexapex_equiv.py` phải in `EQUIVALENT`.
3. Xác nhận: base `apex` của `rlstudy/core.py` với u = 0 phải trùng bit với ApexCrown trong 24 giờ. README mới khẳng định điều này cho pid và CtrlX. Nếu chưa có script kiểm, viết `rlstudy/check_apex_identity.py`. **Việc này bắt buộc trước D2 và X5.**

### Giai đoạn 1: chẩn đoán quyết định hướng, rẻ và nhiều thông tin

#### D0. Kiểm bộ ước lượng so cặp (20 phút): làm đầu tiên

- **Mục đích:** nếu reward so cặp không về 0 khi không có nhiễu, thì shadow lệch với env chính, và toàn bộ E1b mất giá trị.
- **Lệnh** (run dir mới, 1 update):
  ```
  python -u rl/alexft_train.py --run d0_paired_nonoise --steps 8192 --workers 4 --base apex --init C:\Users\admin\Documents\sb2026\reference\sb26-stop-heating\runs\alexft\init_ft258k_zerohead.pt --reward paired --log-std -10
  ```
  - `--init` phải là **đường dẫn tuyệt đối**, vì launcher `chdir` vào `runs/alexft/root`.
  - 4 worker × n-steps 2048 = 8192 bước, tức đúng 1 update.
  - Log nằm ở stdout; dòng cần đọc là `u 1 | ... | r <reward_mean>`.
- **Luật đọc:**
  - `reward_mean` của update 1 có |·| < 1e-5 ⇒ bộ ước lượng đúng, và I5 (nhiễu đắt) được xác nhận.
  - Ngược lại ⇒ có bug ở shadow (`runs/alexft/root/skynet/env.py`, khoảng dòng 50–75). Sửa bug, rồi báo người dùng rằng kết luận của E1b cần chạy lại.

#### D1. Nhiễu đắt vì nhóm actuator nào (khoảng 1 giờ)

- **Mục đích:** trả lời Q2, và quyết định có nên làm X5 hay không.
- **Cách làm:** viết `rl/alexapex_noise_probe.py`, **không train**.
  - Nạp `init_ft258k_zerohead.pt`, tức mean = ApexCrown.
  - Cho từng nhóm lần lượt có std 0.08, các nhóm còn lại std ≈ 0 (log-std −10).
  - Chạy rollout so cặp trên 3 kịch bản TRAIN6, 2 ngày mỗi kịch bản.
  - Ghi chi phí so cặp trung bình mỗi bước, tách comfort / năng lượng / carbon.
- **5 nhóm** (log hiện ra `log_std z[3], ahu[4], plant[3]`):
  - zone (3 cột);
  - AHU liên tục (cột 0–2);
  - **AHU công tắc (cột 3)**;
  - plant liên tục (cột 0–1);
  - **plant công tắc (cột 2)**.
- **Chỗ cần đọc:**
  - `runs/alexft/root/skynet_train.py`, khoảng dòng 150–170: cách gọi `W.rollout(...)` và cách log_std được đặt;
  - `runs/alexft/root/skynet/env.py`: phần paired;
  - `runs/alexft/root/skynet/base.py`: class `ApexFloor`, do mình viết thêm.
- **Đầu ra:** `runs/alexft/noise_probe.csv` và hình cột, chi phí theo nhóm.
- **Luật đọc:** nhóm nào chiếm ≥ 50% tổng chi phí thì bị **che** (không residual, không nhiễu) trong X5.

#### D2. Oracle đo chỗ hở của ApexCrown (4–6 giờ, cần người dùng đồng ý)

- **Mục đích:** trả lời Q1, việc quan trọng nhất của giai đoạn này. Đây là **trần trên** cho mọi RL dùng giao diện giám sát theo giờ (u ∈ [−1, 1]³: dịch mép dưới / mép trên dải nhiệt ±4 K, nước nóng ±10 K) trên ApexCrown.
- **Cách làm:** viết `rlstudy/oracle.py`.
  - Với từng kịch bản riêng: CMA-ES trên θ ∈ R^72 (24 giờ × 3 chiều u), lặp lại mỗi ngày (open-loop), u = clip(θ[giờ]).
  - Fitness = điểm 3 ngày đầu của kịch bản, dùng `rlstudy.core` (`Building`, `run_episode`) với base `apex`.
  - Cấu hình: pop 12, khoảng 25 thế hệ, sigma 0.3, 6 worker.
  - Sau khi tối ưu, chấm θ* trên đủ 7 ngày. Ngày 4–7 không được tối ưu, nên đây là kiểm tra nhẹ cho overfit.
  - Tham khảo code ghép cặp trong `rlstudy/es.py`.
- **Kịch bản:**
  - 3 kịch bản TRAIN6: `building_train_1/fairbanks_1`, `building_train_1/denver_7`, `building_gen_014/denver_g4`;
  - **đối chứng dương:** 1 kịch bản trên base `pid`. Phải thấy chỗ hở lớn; nếu không thấy thì oracle có lỗi.
- **Đầu ra:** `runs/rlstudy/oracle/<base>_<kịch bản>/` (log, θ*, điểm) và hình:
  - (a) đường hội tụ;
  - (b) profile u*(giờ) cho 3 chiều;
  - (c) tách comfort / năng lượng / carbon, oracle so với ApexCrown.
- **Luật đọc** (h = trung bình % oracle hơn ApexCrown trên 7 ngày, 3 kịch bản):
  - **h < 1%:** đóng dòng "RL giám sát trên ApexCrown". Kết luận cho báo cáo: "rule mạnh nằm ở cực tiểu địa phương theo mọi núm RL chạm được; RL không có gì để học". Bỏ X5.
  - **1% ≤ h < 3%:** chỉ thử X5 một lần.
  - **h ≥ 3%:** chỗ hở có thật, thất bại của E1/E1b là lỗi học. Làm X5 với ưu tiên cao. Profile u* cho biết RL nên học *cái gì*.
- **Lưu ý khi diễn giải:** open-loop là cận dưới của chỗ hở thật (closed-loop còn có thể làm hơn), nhưng là cận trên của thứ một policy chỉ biết giờ trong ngày làm được.

### Giai đoạn 2: thí nghiệm cải thiện RL, mỗi cái một thay đổi

Xếp theo tiềm năng chia cho chi phí. T1 là nền bắt buộc, có thể chạy song song khi còn worker.

#### T1. Đủ 3 seed cho Ch1–4 (nền bắt buộc của câu chuyện, khoảng 10 giờ)

- Hiện mọi chương mới có seed 0. Báo cáo ghi "seed 1–2 ⏳".
- **Lệnh** (từ thư mục `C:\Users\admin\Documents\sb2026`):
  ```
  powershell -ExecutionPolicy Bypass -File .\run_story.ps1 -Chapters "1,2,3,4"
  ```
  Script làm tiếp được, không chạy lại run đã xong. Có các thư mục `_stopped_*` / `_aborted_*` cũ; giữ nguyên, đừng xóa.
- Sau đó: `python -m rlstudy.story report`, rồi cập nhật bảng trong BAO_CAO: trung bình ± độ lệch, và dấu ở 3/3 seed.

#### X1. Ch4 train lâu hơn: SAC lần đầu vượt rule trên tòa lạ? (Q3, khoảng 7–8 giờ cho seed 0)

- **Thay đổi duy nhất so với Ch4:** ngân sách 8000 → 24000 quyết định. 6 checkpoint (mỗi 4000 quyết định).
- **Cách làm:** trong `rlstudy/story.py`, thêm trường `budget` (mặc định `BUDGET`) và một chương mới, ví dụ key `ch4L_prefill_long` với args giống Ch4.
  - **Không** sửa key `ch4_prefill`.
  - Để `report` vẽ thêm đường held-out theo checkpoint của bản dài.
- **Dự đoán, viết trước:** đường held-out tiếp tục đi lên, ≥ 0% ở 16k–24k.
- **Luật đọc:**
  - held-out > 0% ở ≥ 2/3 seed ⇒ "SAC vượt pid_water trên tòa lạ". Đây là mốc lớn của câu chuyện.
  - Đi ngang quanh −10% ⇒ khoảng chênh còn lại là do H3, chuyển sang X2.
  - Nếu seed 0 hứa hẹn, chạy seed 1–2.

#### X2. Ngữ cảnh tòa nhà, nhận dạng trực tuyến (Q4, H3; khoảng 150 dòng code + 1 đêm)

- **Thay đổi duy nhất so với Ch4** (hoặc X1 nếu đã có): thêm 3–4 đặc trưng ngữ cảnh vào 18 đặc trưng hiện có, tính trực tuyến từ quan sát. Agent không thấy tham số thật của tòa nhà. Gợi ý:
  1. hệ số mất nhiệt ước lượng bằng RLS: tốc độ nhiệt độ zone giảm vào ban đêm / (T_zone − T_ngoài), khi sưởi tắt hoặc ở mức thấp;
  2. tỷ lệ thời gian sưởi ở mức tối đa trong 24 giờ qua (độ "hụt công suất");
  3. trung bình trượt 24 giờ của độ lệch comfort mà base gây ra;
  4. (tùy chọn) hằng số thời gian nhiệt ước lượng.
- **Cách làm:** đặc trưng ở `rlstudy/core.py`.
  - Thêm cờ (ví dụ `--context`) để mặc định vẫn là 18 đặc trưng cũ. **Các run cũ phải chạy lại ra y hệt.**
  - Chuẩn hóa đặc trưng về khoảng [−1, 1].
  - Khi u = 0, base không đổi, vì ngữ cảnh chỉ đi vào quan sát.
- **Đo:**
  - held-out % (EVAL6);
  - **khoảng chênh train − held-out** bằng `rlstudy/traingap.py` (Ch2 là 98 điểm, Ch4 là 20 điểm);
  - u_lạnh;
  - hình đặc trưng ngữ cảnh: tòa train so với tòa held-out (để thấy agent *có thể* phân biệt chúng).
- **Luật đọc:** so với Ch4 cùng seed, khoảng chênh giảm ≥ 10 điểm **và** held-out tốt hơn ≥ 5 điểm ⇒ H3 được ủng hộ trực tiếp. Không đạt ⇒ ghi rõ, rồi thảo luận: ngữ cảnh đến quá muộn, hoặc đặc trưng chưa đủ.

#### X3. Dòng Alex, vòng 2 đa dạng tòa nhà: ứng viên sb12 (Q5; khoảng 1 giờ sinh pool + 4–5 giờ train + 1 giờ chấm)

- **Thay đổi duy nhất so với sb10:** pool fine-tune có thêm một **lô tòa nhà mới, tham số trải rộng hơn**: vật liệu vỏ, kích thước, công suất sưởi nếu bộ sinh cho phép.
- **Cách làm:**
  - Đọc `sbx/make_pool.py`: hiện có 16 tòa `gen_train` × 4 thời tiết = 64 kịch bản, và 8 tòa `gen_hold`; vật liệu bốc bằng Latin hypercube.
  - Sinh lô mới với **tiền tố khác**, ví dụ `building_gen2_*`, **không** chạm vào `building_gen_*` và `building_hold_*` hiện có. EVAL6 phải giữ nguyên.
  - Thêm cờ `--pool-glob` vào `rl/alexft_train.py`. Hiện nó cứng `building_gen_*` ở dòng ~24.
  - Fine-tune từ `runs/alexft/root/data/skynet/ft_ourgen/ckpt_258048.pt` (sb10), khoảng 250k bước (bão hòa từ khoảng 250k), snapshot mỗi 50k. Run name mới.
- **Chấm:** mọi snapshot trên b8, EVAL6, TRAIN6 bằng `rl/alexft_eval.py --policy rl --ckpt <...> --set <...> --tag <tag mới>`.
- **Luật đọc:** b8 tốt hơn sb10 (0.00775) ít nhất 0.3% **và** EVAL6 không tệ hơn ⇒ dựng **sb12**.
  - Theo I3, kỳ vọng trên LB chỉ khoảng 0.3–0.5 lần lợi ích trên b8. Nói rõ điều này với người dùng.

#### X4. Ensemble checkpoint của dòng Alex (Q5; khoảng 40 dòng code + 30 phút chấm, rẻ nhất)

- **Thay đổi duy nhất:** policy lấy trung bình mean-action (kể cả logit của vote công tắc) của K checkpoint: Alex gốc, ft 258k, ft 504k. Thêm X3 nếu có.
- **Cách làm:** thêm `--policy rl_ens --ckpts a,b,c` vào `rl/alexft_eval.py`.
- **Luật đọc:** tốt hơn checkpoint đơn tốt nhất trên **cả** b8 và EVAL6 ⇒ ứng viên nộp. Đây vẫn là RL thật, vì là trung bình của các policy PPO.
- Nếu đóng gói: notebook phải nhúng K bộ trọng số. Kiểm kích thước dưới khoảng 1 MB; mỗi bộ khoảng 300 KB base64.

#### X5. Chỉ làm nếu D2 cho h ≥ 1%: RL trên ApexCrown ở giao diện thưa, chọn theo D1/D2

Hai lựa chọn, chọn **một** theo kết quả chẩn đoán:

- **X5a, nếu D1 chỉ ra nhóm đắt:** E1c = E1b + che nhóm đó. Không residual, không nhiễu trên nhóm này.
  - Cài trong `ApexFloor` hoặc ở mask của head.
  - Train 200k bước, `--workers 4` vì paired chạy 2 simulator mỗi worker.
  - Lệnh mẫu xem docstring `rl/alexapex_overnight.py`, với `--run` mới.
- **X5b, nếu profile u* của D2 có cấu trúc rõ:** đây là **Chương 7 của lộ trình**. Lấy cấu hình SAC tốt nhất từ Ch4/X1 đặt lên base `apex`:
  ```
  python -m rlstudy.train_sb3 --base apex --algo sac --resample-days 2 --prefill 1000 ...
  ```
  Chấm với `python -m rlstudy.evaluate`.
- **Luật đọc chung:** hơn ApexCrown trên EVAL6 **và** b8, **và** thắng ≥ 7/11 tòa ⇒ dựng sb12 hoặc sb13. Hòa hoặc thua ⇒ kết luận Chương 6/7: "RL đóng góp tỷ lệ với chỗ hở của base".
  - Hình kết luận của lộ trình: trục x = chỗ hở của base (lấy từ D2 hoặc khoảng cách tới bản tốt nhất), trục y = phần RL đóng góp. Dùng mọi điểm ở bảng mục 2.

### Giai đoạn 3: viết báo cáo và đóng gói

1. **BAO_CAO.md, thêm chương mới, không sửa số của chương cũ:**
   - **Chương 6, "RL trên rule mạnh nhất":** E1, E1b (số ở mục 2 và 3, I5, I6), D0–D2.
     - Thông điệp chính: rule càng mạnh thì chỗ hở càng nhỏ so với nhiễu của gradient. Reward so cặp giảm mức thua khoảng 10 lần nhưng không tạo ra lợi ích.
   - **Chương 7 trở đi:** X1, X2, X3/X4, X5 theo thứ tự đã chạy, mỗi chương theo khuôn của BAO_CAO: thay đổi duy nhất / bảng / đọc kết quả / đối chiếu dự đoán viết trước.
   - Cập nhật phần Tóm tắt và mục 6 "Hạn chế và hướng tiếp".
2. **Đóng gói một bản nộp mới, dòng Alex:**
   - Lệnh:
     ```
     python kaggle/stage_alexft.py --ckpt <ckpt> --out kaggle/alexft_src/<slug mới>
     python kaggle/build_notebook.py --policy kaggle/alexft_src/<slug>/alexft_policy.py:AlexFTPolicy --slug <slug>
     ```
   - Sửa `id` trong `kaggle/build/<slug>/kernel-metadata.json` thành `coderntt/<slug>`, vì `build_notebook.py` cứng tên user khác.
   - Kiểm 1: `python -u rl/alexft_equiv.py --staged kaggle/alexft_src/<slug> --ckpt <ckpt> --steps 600` phải in `EQUIVALENT`.
   - Kiểm 2, **chạy từ thư mục repo**:
     ```
     python kaggle/run_local.py kaggle/build/<slug>/submission.ipynb --competition-data ../../comp_data --max-steps 300
     ```
   - Thêm một mục vào `kaggle/e2e/HUONG_DAN_NOP.md`: điểm máy, đã kiểm gì, kỳ vọng LB theo I3.
   - Slug tiếp theo còn trống là **sb12**. sb11 đã dùng cho bản đối chứng Alex gốc.
   - Đóng gói ApexCrown + residual sẽ cần nhúng thêm các module ApexCrown (`policies/ext_apex_crown.py` và các import của nó). Bản sb06 trong `kaggle/build/sb06-apexcrown-rl-es` đã làm việc này, dùng làm mẫu.

### Thứ tự đề xuất

| Đêm / phiên | Việc | Lý do |
|---|---|---|
| Phiên 1 (ngắn) | Giai đoạn 0, **D0**, D1, X4 | Rẻ. D0 có thể làm mất giá trị E1b nên phải biết sớm. X4 có thể cho ngay một ứng viên nộp |
| Đêm 1 | **D2** (oracle), rồi T1 nếu còn thời gian | D2 quyết định có nên đầu tư tiếp vào ApexCrown hay không |
| Đêm 2 | **X1** seed 0, song song X3 nếu đủ worker (X1 dùng 2 env ≈ 3 GB; X3 dùng 4–5 worker) | X1 là ứng viên mốc lớn của câu chuyện; X3 là ứng viên điểm |
| Đêm 3 | X2, hoặc X5 nếu D2 cho phép | Theo kết quả hai đêm trước |
| Sau đó | T1 phần còn lại, seed 1–2 cho X1/X2, viết báo cáo | |

**Không làm:** RL chọn rule (I7); thêm thuật toán vào "vườn" (DQN, TD3...); MBRL học lại mô hình nhiệt (đã ≈ 0); fine-tune tiếp dòng Alex với **cùng** pool 64 tòa (đã bão hòa).

## 6. Bẫy kỹ thuật đã gặp

- **Lượt resume E1b chết lúc 15:11 ngày 08/12** với `EOFError` trong `skynet/env.py` `rollout` (một worker chết). Nghi do RAM: 5 worker × 2 simulator. Với `--reward paired`, dùng `--workers 4`.
  - `latest.pt` chỉ lưu mỗi 10 update, nên dừng giữa chừng là mất tới khoảng 100k bước.
- **`rl/alexft_eval.py` cần đường dẫn checkpoint tuyệt đối.** Script đã tự `resolve()`, vì `make_base` đổi thư mục làm việc.
- **`rl/alexft_train.py` thì không tự `resolve()`:** nó `chdir` vào `runs/alexft/root` trước khi đọc `--init`. Luôn truyền đường dẫn tuyệt đối.
- **`kaggle/build_notebook.py` cứng tên user Kaggle khác:** luôn sửa `kernel-metadata.json`.
- **`kaggle/run_local.py` phải chạy từ thư mục repo**, với `--competition-data ../../comp_data`.
- **Trên Git Bash/Windows, heredoc biến `\b`, `\1` thành ký tự điều khiển.** Viết script Python ra file rồi chạy, đừng nhét regex vào heredoc.
- **Đừng `tail -f` log.** Đọc log bằng lệnh có điểm dừng.
- **Tốc độ tham khảo:**
  - simulator khoảng 22 s mỗi ngày mô phỏng (máy bận thì chậm hơn);
  - chấm 6 kịch bản × 7 ngày với 6 worker mất 10–15 phút;
  - PPO của Alex: khoảng 20 bước/s khi paired với 5 worker, khoảng 12 bước/s khi máy bận.
- **Simulator:** `sims/corrected` là simulator vòng 2. Boiler có `energy_balance=True`, nên bill "honest" của Alex khớp bill chính thức trong khoảng 1%. Đừng nghi bill là nguyên nhân nữa; đã kiểm, xem I6.

## 7. Bản đồ file

| File / thư mục | Vai trò |
|---|---|
| `rlstudy/core.py`, `env.py`, `train_sb3.py`, `story.py`, `story_sac.py`, `evaluate.py`, `traingap.py`, `es.py` | Câu chuyện SAC trên pid_water (giao diện u ∈ [−1,1]³ mỗi giờ). Base: pid, wu, ctrlx, apex |
| `runs/rlstudy/story/` | Kết quả Ch1–4, `STORY.md`, `figs/` |
| `rl/alexft_train.py` | Launcher trainer PPO của Alex. Các cờ: `--run --steps --workers --resume --base {zt..,apex} --init --snap-every --reward {raw,paired} --log-std` |
| `rl/alexft_eval.py` | Chấm 7 ngày: `--policy {pid,rule,rl,apex} --ckpt --set {eval6,b8,train6} --bill {shipped,honest} --tag`. Ghi ra `runs/alexft/eval_<tag>.json` (có tách comfort/energy/carbon) |
| `rl/alexapex_overnight.py` | Train E1/E1b rồi chấm mọi snapshot, ghi `runs/alexft/summary_<run>.txt` |
| `rl/alexapex_equiv.py`, `rl/alexft_equiv.py` | Kiểm trùng khít |
| `runs/alexft/root/` | Bản sao code của Alex (Apache-2.0). Phần mình thêm có đánh dấu: `ApexFloor` trong `skynet/base.py`, base `apex` trong `skynet_train.py`, shadow ApexCrown trong `skynet/env.py` |
| `runs/alexft/root/data/skynet/<run>/` | Checkpoint: `ft_ourgen` (sb10), `apex_res` (E1), `apex_paired` (E1b: `ckpt_102400.pt`, `ckpt_204800.pt`, `latest.pt` ở 204.8k) |
| `runs/alexft/init_ft258k_zerohead.pt` | Khởi tạo cho E1/E1b: thân mạng của sb10, head = 0 (bằng ApexCrown) |
| `policies/ext_apex_crown.py` | ApexCrown (rule mạnh nhất, của bên thứ ba) |
| `kaggle/stage_alexft.py`, `kaggle/build_notebook.py`, `kaggle/run_local.py` | Đóng gói và chạy thử notebook |
| `kaggle/build/sb10-alexft-ourgen-258k`, `sb11-alexrl-original-ref`, `sb06-apexcrown-rl-es` | Các bản đã dựng |
| `sbx/make_pool.py`, `sbx/pools/manifest.json` | Bộ sinh tòa nhà (`building_gen_*`, `building_hold_*`) |

## 8. Cách báo kết quả cho người dùng

- **Tiếng Việt, ngắn.** Mở đầu bằng kết luận: thắng hay thua base, bao nhiêu %.
- Bảng có: base / biến thể / EVAL6 / b8 / TRAIN6 (nếu có) / % so với base / số tòa thắng.
- Nói rõ cái gì **chưa** chạy, cái gì **chưa** kiểm.
- Kèm đường dẫn hình.
- Nhắc kỳ vọng LB theo I3: lợi ích trên LB nhỏ hơn b8 nhiều.
- Với mỗi bản nộp mới: lệnh `kaggle/push.sh <slug>`. Người dùng tự chạy và tự bấm Submit.
