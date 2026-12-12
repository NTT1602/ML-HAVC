# RL cho điều khiển HVAC: khảo sát và lộ trình nghiên cứu

Ngày viết: 2026-12-06. Mục tiêu của tài liệu này không phải điểm leaderboard. Mục tiêu là một câu chuyện nghiên cứu: bắt đầu từ **một thuật toán RL lõi**, quan sát nó thất bại ở đâu, rút ra insight, rồi mỗi bước sửa **đúng một chỗ** và đo xem chỗ sửa đó đóng góp bao nhiêu.

---

## 1. Bài toán dưới góc nhìn RL: vì sao khó

| Đặc điểm của bài toán | Hệ quả cho RL |
|---|---|
| Nhiệt có quán tính: tắt sưởi thì 2–6 giờ sau phòng mới lạnh | Phạt comfort đến **muộn** hơn lợi ích tiết kiệm năng lượng. Agent học được "cắt sưởi thì có lời ngay" trước khi thấy hậu quả (bài toán gán công trạng theo thời gian) |
| Reward = 0.6 comfort + 0.2 năng lượng + 0.2 carbon | Phần năng lượng/carbon thì **dày** (có ở mọi bước), phần comfort thì **thưa** (chỉ khi có người và lệch dải) |
| Mô phỏng đắt: khoảng 22 s cho một ngày mô phỏng (75 s nếu máy bận) | Có rất ít mẫu: 8.000 quyết định theo giờ ≈ 333 ngày ≈ 2 giờ train. Văn liệu từng cần khoảng 100 tháng dữ liệu cho DQN trên một phòng ([2001.10505](https://arxiv.org/pdf/2001.10505)) |
| Chấm điểm trên **toà nhà và khí hậu chưa thấy** (6 toà × 5 trạm thời tiết) | Đây là bài toán tổng quát hoá, không phải tối ưu một môi trường cố định. Đây cũng là câu hỏi chính của ban tổ chức ([2610.18511](https://arxiv.org/pdf/2610.18511)) |
| Action lai: on/off + hàng chục setpoint liên tục, số chiều đổi theo toà | RL điều khiển trực tiếp actuator rất khó; phần lớn văn liệu đặt RL ở tầng giám sát |

Các bài tổng quan nêu cùng ba rào cản: **tốn dữ liệu, thiếu an toàn/ràng buộc, tổng quát hoá kém** ([Wang & Hong 2020](https://eta-publications.lbl.gov/bibcite/reference/34060), [tổng quan 2024](https://archivesic.ccsd.cnrs.fr/LINEACT-CESI/hal-04635092v1), [2503.19212](https://arxiv.org/pdf/2503.19212)).

---

## 2. Bản đồ: RL có thể chen chân vào đâu

Bài tổng quan [Damavandi et al. 2026 (2611.03152)](https://arxiv.org/pdf/2611.03152) xếp các cách chen RL theo **vị trí trong chồng điều khiển**:
- RL chỉnh hệ số (gain tuner);
- RL thay bộ điều khiển tầng điều tiết;
- RL lai với MPC;
- RL sinh setpoint và lịch ở tầng giám sát.

Kết luận của bài: đây không phải các trường phái cạnh tranh, mà là những **điểm gắn khác nhau trên cùng một nhà máy**. Ghép thêm các hướng khác trong văn liệu thì có bản đồ sau:

| # | RL đặt ở đâu | Ai đã làm | Ưu | Nhược | Mình đã có gì |
|---|---|---|---|---|---|
| A | **Điều khiển trực tiếp** actuator | SAC của sbsim ([Goldfeder & Sipple](https://arxiv.org/abs/2410.03756v1)) | Không cần rule, toàn quyền | Action ~97 chiều, khám phá phá comfort, cần rất nhiều mẫu | `rlstudy/pure.py` (chưa có kết quả) |
| B | **Tầng giám sát**: dịch dải nhiệt độ và nhiệt độ nước | Phổ biến nhất trong văn liệu HVAC-RL | Action nhỏ (3 chiều), dễ hiểu, rule bên dưới vẫn giữ an toàn | Bị giới hạn bởi bộ điều khiển bên dưới | **Giao diện chính của `rlstudy`** |
| C | **Residual** cộng thêm vào action của một rule | Alex Chilton (PPO, 0.01109 trên LB vòng 2); RUBICON (rule làm regularizer cho actor-critic) | Bắt đầu đúng bằng rule, chỉ học phần sửa | Base càng mạnh thì càng ít chỗ để sửa; Alex thất bại khi đặt lên Apex v8 | sb04 (residual PPO trên CtrlX) |
| D | **Chỉnh tham số** của rule hoặc MPC | Tổng quan 2611.03152; patent chỉnh PID bằng RL | Rất ít tham số, an toàn, dễ triển khai | Chỉ hiệu quả khi tham số đó thật sự có tác dụng | ES r2 trên ApexCrown (sb06): ≈0 |
| E | **RL dựa trên mô hình**: học động học rồi lập kế hoạch | MB2C (ít dữ liệu hơn 10.5×) ([2302.00725](https://arxiv.org/abs/2302.00725)), [1910.05313](https://arxiv.org/pdf/1910.05313), CLUE ([2407.12195](https://arxiv.org/pdf/2407.12195)) | Hiệu quả mẫu, có thể kiểm tra mô hình | Sai số mô hình tích luỹ theo thời gian | MBRL r1/r2 (mô hình RLS, RMSE 0.050 → 0.039) |
| F | **Policy là MPC khả vi**, khởi tạo bằng bắt chước | Gnu-RL ([OSTI](https://www.osti.gov/biblio/1576205-gnu-rl-precocial-reinforcement-learning-solution-building-hvac-control-using-differentiable-mpc-policy), [code](https://github.com/INFERLab/Gnu-RL)): giảm 16.7% năng lượng làm lạnh trên phòng thật | Bắt đầu đã tốt, có cấu trúc vật lý | Cài đặt phức tạp | Chưa có |
| G | **RL ngoại tuyến** từ log của rule | Đánh giá offline RL cho HVAC ([2408.07986](https://www.arxiv.org/pdf/2408.07986)), B2RL ([2209.15626](https://arxiv.org/pdf/2209.15626v1.pdf)) | Không cần tương tác; bộ dữ liệu sbsim làm ra chính cho mục đích này | Kém khi dữ liệu lệch phân phối; cần dữ liệu "chưa tối ưu" để học | Chưa có |
| H | **Quyết định theo sự kiện** (giờ bật sưởi buổi sáng, hạ nhiệt ban đêm) | Setback bằng batch RL tiết kiệm 4–9% ([1506.01054](https://arxiv.org/pdf/1506.01054.pdf)), [Urieli & Stone AAMAS'13](https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/AAMAS13-urieli.pdf) | Ít quyết định nên ít mẫu; dễ giải thích | Hẹp | Trace sb06 cho thấy RL chỉ đổi giờ bật sưởi buổi sáng |

**Các hướng cắt ngang** (áp dụng được cho mọi vị trí ở trên):
- **An toàn / ràng buộc:** SAC có ràng buộc dùng nhân tử Lagrange ([2409.19716](https://arxiv.org/abs/2409.19716v1)), barrier certificate, Lipschitz ([2608.17235](https://arxiv.org/pdf/2608.17235)), lớp chắn khi chạy ([Xu et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11882997)).
- **Tổng quát hoá:** domain randomization và policy hồi quy, NOMAD-RL ([2609.05822](https://arxiv.org/pdf/2609.05822)); meta-RL MetaEMS ([2210.12590](https://arxiv.org/html/2210.12590v2)); world model chuyển mùa và khí hậu ADAPT ([2608.19804](https://arxiv.org/pdf/2608.19804)); bộ benchmark Building2Building.
- **Nhận dạng trực tuyến làm ngữ cảnh:** một bài dự thi chính cuộc thi này dùng mô hình RC bậc 1 cho từng zone, cập nhật bằng RLS trực tuyến ([Shieh & Fu, 2611.33656](https://arxiv.org/abs/2611.33656)). Bỏ phần nhận dạng thì điểm tệ đi 20–42%.

**Một phát hiện đáng chú ý cho câu chuyện:** bài [2606.01665](https://arxiv.org/abs/2606.01665) chạy SAC trên chính simulator sbsim.
- 96% khoảng cách giữa SAC và mức sàn năng lượng đến từ việc **replay buffer được đổ sẵn dữ liệu của lịch rule chưa tối ưu**.
- Đổi reward, đổi horizon hay đổi cách mã hoá quan sát gần như không có tác dụng.

Bài học từ đó: **trong HVAC, chi tiết cài đặt (dữ liệu khởi đầu, phạm vi action) có thể quan trọng hơn bản thân thuật toán.** Đây đúng là kiểu insight nên đo.

---

## 3. Câu chuyện đề xuất: một thuật toán lõi, mỗi chương sửa đúng một chỗ

**Thuật toán lõi: SAC.** Lý do:
- Đây là baseline chính thức đi kèm simulator sbsim.
- Off-policy, tức là tiết kiệm mẫu, mà mẫu là thứ đắt nhất ở đây.
- Mọi bước phát triển sau đều có một biến thể SAC: SAC-Lagrangian (ràng buộc), CQL (offline, xây trên SAC), MBPO (SAC + mô hình), SAC + BC / buffer đổ sẵn (khởi đầu từ rule).

Nhờ vậy câu chuyện giữ nguyên một thuật toán, và mỗi chương chỉ đổi một yếu tố.

**Base để nghiên cứu: pid_water (starter kit), giao diện B.**
- Base này còn **nhiều chỗ để cải thiện**: 0.0639, trong khi bản tốt nhất khoảng 0.0096.
- Trên ApexCrown gần như không còn chỗ để RL cải thiện, nên không thấy được thuật toán khác nhau thế nào.
- Chỉ ở chương cuối mới đưa cấu hình tốt nhất lên các base mạnh.

**Thước đo cố định cho mọi chương:**
- 6 kịch bản held-out × 7 ngày, so cặp với chính base (u = 0).
- Tách comfort / năng lượng / carbon.
- Tách theo khí hậu.
- Xem u đã học (hình fig4).
- Nên chạy ≥ 3 seed cho mỗi so sánh chính. Đêm 1 mới chỉ có 1 seed.

### Chương 0: Đặt bài toán và mốc *(đã xong)*

- MDP: quan sát 18 đặc trưng, action u ∈ [−1, 1]³ mỗi giờ, γ = 0.97.
- pid_water đạt 0.06391; comfort chiếm 2/3 phần lỗi.
- Một rule viết tay "bật sưởi sớm 3 giờ" tệ hơn base 1.49%, tức là cải thiện bằng tay cũng không dễ.

### Chương 1: SAC nguyên bản thất bại, và thất bại như thế nào *(đã có số liệu, bản v1)*

- Kết quả SAC: **−80.3%** so với base. Comfort tệ đi 141% (0.0419 → 0.1010), trong khi năng lượng giảm 25% và carbon giảm 44%.
- Agent học cách **hạ mép dưới của dải nhiệt 4 K suốt cả ngày**, tức là cắt sưởi.
- Agent lại thắng ở khí hậu nóng (Singapore +7%, Phoenix +13%) và sụp ở khí hậu lạnh (Fairbanks, Minneapolis: −55 đến −110%).
- Chẩn đoán: 82% số ngày train là Phoenix/Singapore, còn Denver và Minneapolis là 0 ngày (fig8_coverage).

Có hai giả thuyết cạnh tranh nhau:
- **H1 (dữ liệu):** agent chưa từng thấy mùa đông.
- **H2 (mục tiêu):** phạt comfort đến muộn và thưa, nên ở đâu agent cũng học "cắt sưởi".

PPO (−42%) và CMA-ES (−39%) cũng thất bại theo cùng một kiểu. Vì vậy vấn đề nằm ở **thiết lập**, không ở thuật toán. Điều này khớp với bài 2606.01665.

### Chương 2: Sửa dữ liệu (domain randomization) để kiểm định H1

- **Thay đổi duy nhất:** môi trường v2 bốc ngẫu nhiên kịch bản và ngày bắt đầu sau mỗi 2 ngày. Code đã sẵn (`--resample-days 2`).
- **Đo:** % so với base theo từng khí hậu; số ngày train theo khí hậu; u đã học ở vùng lạnh so với vùng nóng.
- **Ngã rẽ của câu chuyện:**
  - Nếu ở vùng lạnh agent hết sụp, H1 đúng và câu chuyện là "tổng quát hoá do dữ liệu". Sang Chương 4.
  - Nếu agent **vẫn cắt sưởi** dù đã thấy mùa đông, H2 đúng. Sang Chương 3.
- Văn liệu: NOMAD-RL; tổng quan 2024 ("thiếu đa dạng điều kiện ngoại sinh khi train" là rào cản chính).

### Chương 3: Sửa mục tiêu, coi comfort là ràng buộc (SAC-Lagrangian)

- **Thay đổi duy nhất:** reward chỉ còn năng lượng + carbon. Comfort thành chi phí phải ≤ ngân sách d (lấy bằng mức comfort của base). Nhân tử λ được học bằng cập nhật đối ngẫu.
- **Đo:**
  - comfort có giữ được ngân sách không;
  - λ theo thời gian, đọc như "giá của comfort" mà agent tự tìm ra, một con số giải thích được;
  - đường Pareto comfort–năng lượng khi đổi d.
- **Insight mong đợi:** ràng buộc tường minh chặn được kiểu "đổi comfort lấy năng lượng" mà phạt trong reward không chặn được.
- Văn liệu: [2409.19716](https://arxiv.org/abs/2409.19716v1) (SAC + Lagrange cho bơm nhiệt); [2611.03152](https://arxiv.org/pdf/2611.03152) (phạt trong reward không bảo đảm an toàn ở từng bước).
- Chi phí: phải tự viết thêm critic cho chi phí và cập nhật λ trên SAC của SB3, khoảng 150 dòng.

### Chương 4: Sửa điểm xuất phát, cho agent học từ rule trước

- **Thay đổi duy nhất:** replay buffer được đổ sẵn chuyển trạng thái của base (u = 0), hoặc thêm một số hạng kéo policy về u = 0 (kiểu RUBICON).
- **Đo:**
  - đường học ở 0 / 25 / 50 / 100% ngân sách;
  - **"regret khi train"**: tổng phần thua base trong lúc học. Con số này quyết định có dám chạy trên toà nhà thật hay không.
- **Câu hỏi thú vị:** bài 2606.01665 thấy buffer đổ sẵn **làm hại** SAC, vì nó neo SAC vào lịch rule. Ở bài toán của mình thì nó giúp hay hại? Cả hai kết quả đều là insight.
- Văn liệu: RUBICON, Gnu-RL (bắt chước rồi tinh chỉnh), [Silvestri 2025](https://iris.polito.it/retrieve/handle/11583/2998194/796774), residual PPO của Alex.

### Chương 5: Sửa hiệu quả mẫu, dùng mô hình (MBPO-style)

- **Thay đổi duy nhất:** học một mô hình nhiệt theo giờ từ chính các chuyển trạng thái đã thu, rồi sinh rollout ngắn (k = 1–3 giờ) trộn vào buffer của SAC.
- **Đo:** **đường hiệu quả mẫu**, tức held-out % theo số ngày mô phỏng thật (100 / 200 / 333 ngày), có mô hình so với không có.
- Tận dụng mô hình RLS đã có từ MBRL (RMSE 0.039).
- Văn liệu: MB2C (ít dữ liệu hơn 10.5×), [1910.05313](https://arxiv.org/pdf/1910.05313).
- Hướng thay thế cho chương này là **RL ngoại tuyến** (CQL/IQL học từ log của pid / CtrlX / ApexCrown), xem dòng G ở bảng trên.

### Chương 6: Sửa tổng quát hoá sang toà nhà lạ, thêm ngữ cảnh

- **Thay đổi duy nhất:** đưa thêm vào quan sát các hệ số RC của toà nhà, được nhận dạng trực tuyến bằng RLS (giống Shieh & Fu). Phương án khác là dùng policy hồi quy (LSTM), như NOMAD-RL.
- **Đo:** khoảng cách điểm giữa toà nhà train và toà nhà held-out, trước và sau khi thêm ngữ cảnh.
- Đây chính là câu hỏi của ban tổ chức: liệu một policy có chuyển được sang toà nhà khác.

### Chương 7: Tổng hợp, đặt RL ở đâu thì có lợi

- Lấy cấu hình SAC tốt nhất từ các chương trước, đặt lên base mạnh dần: pid_water → CtrlX → ApexCrown.
- Thêm vị trí D (chỉnh tham số, ES trên ApexCrown) và vị trí C (residual).
- **Hình kết luận:** trục x là chỗ còn để cải thiện của base (khoảng cách tới bản tốt nhất), trục y là phần RL đóng góp.
- Số liệu đã có: SAC v1 −80% trên pid, −23% trên CtrlX; ES ≈ 0 trên ApexCrown; Alex −7.6% so với rule của chính anh ấy và thất bại trên Apex v8.
- **Thông điệp cuối:** phần RL đóng góp phụ thuộc vào *nơi* đặt RL và vào độ mạnh của "giàn giáo" bên dưới, hơn là vào việc chọn thuật toán nào. Câu này khớp với tổng quan 2611.03152.

---

## Cách chạy (đã cài đặt 2026-12-06)

| Thành phần | Vai trò |
|---|---|
| `rlstudy/story.py` | Chạy từng chương (3 seed mỗi chương; làm tiếp từ chỗ dở), rồi tự viết `runs/rlstudy/story/STORY.md` và hình `figs/` |
| `rlstudy/story_sac.py` | Hai biến thể SAC. Chương 3: buffer Lagrange + dual ascent cho λ. Chương 4: khởi động bằng u = 0 |
| `rlstudy/train_sb3.py` | Thêm cờ `--comfort-budget`, `--prefill`, `--note`. SAC gốc không đổi |
| `sb2026/run_story.ps1` | Script chạy qua đêm. Mặc định Chương 1 + 2; `-Chapters "3,4"` cho đêm sau |

- **Luật đọc kết quả** được viết **trước** khi có số liệu (`DECISION_RULES` trong `story.py`, in đầu STORY.md), để câu chuyện không bị kể theo kiểu thấy kết quả rồi mới giải thích.
- Với cùng một seed, các chương 2–4 đi qua đúng cùng chuỗi cửa sổ train. Vì vậy đường học của chúng so được theo từng cặp.
- Chương 1 seed 0 dùng lại run cũ `runs/rlstudy/zoo_pid/sac_s0`, không train lại.

## 4. Những thứ gác lại (không thuộc câu chuyện chính)

- Chạy cả "vườn thuật toán" (DQN, TD3, A2C, ARS, TQC, TRPO…) cùng lúc: đó là liệt kê, không phải câu chuyện. Chỉ giữ PPO và CMA-ES ở Chương 1 làm đối chứng.
- ES r3 trên ApexCrown (`rl/es_apex_wide.py`, `run_rl_best.ps1`): đây là hướng săn điểm. Có thể dùng làm một điểm dữ liệu ở Chương 7 nếu còn thời gian.
- Chạy policy của Alex: cần bạn cho phép chạy code bên thứ ba. Nó chỉ là điểm tham chiếu cho Chương 7.

## 5. Chi phí ước tính

| Chương | Code cần viết | Thời gian chạy |
|---|---|---|
| 2 | đã có | ~3 giờ cho mỗi seed (8000 quyết định, 2 worker) + chấm điểm |
| 3 | SAC-Lagrangian, ~150 dòng | 1 đêm (3 seed) |
| 4 | đổ sẵn buffer / số hạng kéo về rule, ~50 dòng | 1 đêm |
| 5 | mô hình + rollout, ~200 dòng (dùng lại mô hình RLS) | 1–2 đêm |
| 6 | đặc trưng RC trực tuyến hoặc LSTM, ~100 dòng | 1 đêm |
| 7 | chủ yếu là chấm điểm | 1 đêm |
