# Học tăng cường cho điều khiển HVAC: một thuật toán, mỗi bước sửa một chỗ

*Bản nháp, cập nhật 2026-12-07 sáng. Các mục có dấu ⏳ sẽ được điền khi các run tương ứng chạy xong. Số liệu đầy đủ và hình: `runs/rlstudy/story/STORY.md` (tự sinh). Khảo sát chi tiết: `rlstudy/LO_TRINH_NGHIEN_CUU.md`.*

## Tóm tắt

*Bản tạm theo seed 0. Sẽ viết lại khi đủ 3 seed.*

**Câu hỏi.** Một thuật toán RL chuẩn (SAC) đặt ở tầng giám sát trên rule pid_water của starter kit thất bại ở đâu khi gặp tòa nhà chưa thấy, và mỗi chỗ sửa đóng góp bao nhiêu?

**Bốn chương.** Mỗi chương đổi đúng một thứ, rồi chấm trên 6 kịch bản held-out, so cặp với rule:

| Chương | Thay đổi | So với rule |
|---|---|---|
| 1 | SAC nguyên bản | −80% |
| 2 | + dữ liệu đa dạng | −74% |
| 3 | + ràng buộc comfort | −87% |
| 4 | Chương 2 + khởi đầu từ hành vi của rule | **−12%** |

**Phát hiện chính.**
- SAC **giải được** bài toán nó được train: trên phân phối train nó hơn rule 24–32%.
- Nhưng nó học một luật, "hạ sưởi 4 K", mà luật này chỉ đúng với các tòa nhà train. Ở tòa nhà lạ cùng hành động đó gây thảm họa, kể cả khi trời ấm hơn.
- Khoảng chênh giữa train và held-out (98 điểm ở Chương 2) mới là vấn đề, không phải thiếu dữ liệu mùa đông hay sai mục tiêu.

**Bài học.**
1. **Khởi đầu từ rule** thu hẹp khoảng chênh còn 20 điểm, vì nó giữ policy gần rule. Điểm train của hai cách khởi đầu gần như như nhau, nên chỉ nhìn learning curve thì không thấy được khác biệt này.
2. **Ràng buộc kiểu Lagrangian** cần ngân sách đạt được ngay khi còn exploration. Nếu không, λ bão hòa và SAC học tệ hơn cả trên dữ liệu train.
3. **Hướng tiếp theo có cơ sở đo đạc:** randomize tham số tòa nhà, hoặc cho agent ngữ cảnh về tòa nhà.

**Triển khai.** Cả pipeline, từ train tới nộp, chạy trên Kaggle bằng 2 notebook (mục 5).

## 1. Bài toán

**Cuộc thi.** NeurIPS 2026 Smart Buildings Challenge (Kaggle).
- Điều khiển hệ HVAC của một tòa nhà văn phòng mô phỏng (simulator sbsim) trong 30 ngày, mỗi bước 5 phút (8640 bước).
- Mỗi bước có một reward là tổng có trọng số: comfort 0.6, chi phí năng lượng 0.2, carbon 0.2.
- Điểm là trung bình reward đổi dấu, càng thấp càng tốt.
- Bài nộp được chấm trên các tòa nhà và khí hậu **chưa từng thấy**.

**Vì sao khó với RL** (chi tiết ở mục 1 của lộ trình):
- **Quán tính nhiệt.** Tắt sưởi thì vài giờ sau phòng mới lạnh. Phạt comfort đến muộn, còn lợi ích năng lượng đến ngay.
- **Reward lệch.** Phần năng lượng/carbon dày (có ở mọi bước). Phần comfort thưa (chỉ khi có người và nhiệt độ lệch khỏi dải).
- **Mô phỏng đắt.** Khoảng 22 s cho một ngày mô phỏng, nên 8000 quyết định theo giờ mất 2–3 giờ.
- **Chấm trên môi trường lạ.** Đây là bài toán tổng quát hóa, không phải tối ưu một môi trường cố định.

## 2. RL có thể chen chân vào đâu (khảo sát)

Theo tổng quan của Damavandi et al. (arXiv 2611.03152), RL có thể đặt ở nhiều tầng của chồng điều khiển. Ghép thêm các hướng khác trong văn liệu thì có các vị trí sau:
- **A. Điều khiển trực tiếp actuator:** SAC của sbsim.
- **B. Tầng giám sát:** dịch setpoint, dải nhiệt độ.
- **C. Residual cộng vào action của một rule:** ví dụ PPO của Alex Chilton trong chính cuộc thi.
- **D. Chỉnh tham số của rule.**
- **E. RL dựa trên mô hình:** MB2C, CLUE.
- **F. MPC khả vi:** Gnu-RL.
- **G. RL ngoại tuyến:** từ log của rule.
- **H. Quyết định theo sự kiện:** giờ bật sưởi buổi sáng.

Ba hướng cắt ngang mọi vị trí:
- **Ràng buộc/an toàn:** SAC-Lagrangian.
- **Tổng quát hóa:** domain randomization, ví dụ NOMAD-RL.
- **Nhận dạng mô hình trực tuyến làm ngữ cảnh.**

Một phát hiện định hướng câu chuyện (arXiv 2606.01665, SAC trên chính sbsim): **chi tiết cài đặt** quan trọng hơn bản thân thuật toán. Cụ thể, 96% khoảng thua nằm ở replay buffer được đổ sẵn dữ liệu của rule.

**Lựa chọn của nghiên cứu này: vị trí B, thuật toán SAC, base pid_water.**
- **SAC:** off-policy nên tiết kiệm mẫu. Nó là baseline của sbsim, và có sẵn biến thể cho mọi bước phát triển sau (Lagrangian, CQL, MBPO, khởi đầu từ rule).
- **pid_water:** bộ điều khiển của starter kit. Nó còn nhiều chỗ để cải thiện (0.064, trong khi bài tốt nhất khoảng 0.010).

## 3. Phương pháp

**Giao diện RL.** Mỗi giờ agent nhận 18 feature, không phụ thuộc kích thước tòa nhà:
- giờ trong ngày, ngày làm việc, chế độ comfort;
- nhiệt độ ngoài trời;
- độ lệch nhiệt độ các zone so với dải comfort;
- nhiệt độ nước nóng;
- u của giờ trước.

Agent xuất u ∈ [−1, 1]³:
- dịch mép dưới dải nhiệt ±4 K;
- dịch mép trên dải nhiệt ±4 K;
- dịch setpoint nước nóng ±10 K.

pid_water biến u thành mọi lệnh actuator cho 12 bước kế tiếp. u = 0 chính là pid_water, **trùng từng bit**.

**SAC.** stable-baselines3 2.9.2, MLP 64×64, γ = 0.97, lr 3·10⁻⁴, batch 256, buffer 100k, entropy tự động. Reward = 100 × reward trung bình mỗi bước trong giờ đó. Mỗi episode dài 24 giờ (cắt bằng truncation nên vẫn bootstrap).

**Ngân sách.** 8000 quyết định (≈ 333 ngày mô phỏng), 2 môi trường song song, 3 seed cho mỗi chương.

**Đánh giá.** 6 kịch bản held-out, gồm tòa nhà và thời tiết không có trong tập train:
- 4 kịch bản lạnh: fairbanks ×2, minneapolis ×2;
- singapore;
- phoenix.

Mỗi kịch bản chạy 7 ngày từ ngày 0, **so cặp** với chính base (u = 0) trên cùng kịch bản. Kết quả báo theo % so với base, tách comfort / năng lượng / carbon và tách vùng lạnh / nóng. Có thêm u_lạnh: mức dịch mép dưới trung bình trong các giờ trời dưới 0 °C.

**Luật đọc kết quả viết trước khi có số liệu.** Ví dụ: H1 được ủng hộ nếu % vùng lạnh tăng ≥ 20 điểm VÀ u_lạnh tăng ≥ 1 K. Toàn văn ở đầu `STORY.md`. Một kết luận chỉ coi là chắc khi dấu của hiệu số giống nhau ở cả 3 seed.

**Thiết kế đối chứng.** Cùng seed thì các chương 2–4 có **cùng chuỗi cửa sổ train**. Vì vậy hiệu số giữa hai chương chỉ do thay đổi của chương gây ra.

## 4. Kết quả theo chương

| Chương | Thay đổi duy nhất | Câu hỏi |
|---|---|---|
| 1 | (mốc) SAC nguyên bản, môi trường v1: chạy liền từng kịch bản 30 ngày | SAC chuẩn học được gì? |
| 2 | + dữ liệu đa dạng: cứ 2 ngày bốc lại kịch bản và ngày bắt đầu | H1: thất bại do dữ liệu? |
| 3 | Chương 2 + comfort là **ràng buộc** (SAC-Lagrangian, RCPO); ngân sách = comfort của chính base trên phân phối train | H2: thất bại do mục tiêu? |
| 4 | Chương 2 + 1000 quyết định đầu chạy theo base thay vì ngẫu nhiên | Điểm xuất phát có quan trọng? |

### Chương 1: SAC nguyên bản thất bại, và thất bại như thế nào

Số liệu hiện có là seed 0; seed 1–2 ⏳.

- SAC tệ hơn base **80%**. Agent đổi comfort lấy năng lượng: comfort +141%, năng lượng −25%, carbon −44%.
- Vùng nóng **tốt hơn** base 10%, còn vùng lạnh **tệ hơn** 98%. Ở các giờ dưới 0 °C, agent hạ mép dưới dải nhiệt trung bình 3.95 K, tức là gần như cắt sưởi.
- **Chẩn đoán dữ liệu.** 82% số ngày train là Phoenix/Singapore. Môi trường v1 chạy liền 30 ngày một kịch bản, nên 8000 quyết định chỉ đủ khoảng 11 kịch bản. Trong khi đó 4/6 kịch bản held-out là mùa đông lạnh.
- PPO (−42%) và CMA-ES (−39%) trên cùng thiết lập cũng thất bại theo cùng kiểu. Vậy vấn đề nằm ở thiết lập, không ở riêng SAC.
- **Hai giả thuyết cạnh tranh:**
  - **H1 (dữ liệu):** agent chưa từng thấy mùa đông.
  - **H2 (mục tiêu):** phạt comfort đến muộn và thưa nên ở đâu agent cũng học cắt sưởi.

### Chương 2: sửa dữ liệu chưa đủ

Thay đổi duy nhất: cứ 2 ngày, môi trường bốc lại ngẫu nhiên kịch bản và ngày bắt đầu (`--resample-days 2`). Số liệu hiện có là seed 0; seed 1–2 ⏳.

**Dữ liệu train đã đa dạng hơn.** Phần ngày train ở Phoenix/Singapore giảm từ 82% xuống khoảng 45%. Agent đã thấy nhiều thời tiết lạnh: Fairbanks khoảng 13%, Denver khoảng 19% (hình `ch2_data.png`, panel b).

**Nhưng kết quả held-out gần như không đổi.**

| | Chương 1 | Chương 2 |
|---|---|---|
| % so với base (cả 6 kịch bản) | −80.3% | **−74.0%** |
| Vùng lạnh (4 kịch bản) | −98.0% | −91.1% |
| Vùng nóng (2 kịch bản) | +10.3% | −1.2% |
| u_lạnh (dịch mép dưới khi trời < 0 °C) | −3.95 K | −3.82 K |

Theo luật viết trước: H1 cần vùng lạnh tăng ≥ 20 điểm VÀ u_lạnh tăng ≥ 1 K. Thực tế chỉ được +6.8 điểm và +0.13 K. **H1 không được ủng hộ.**

- **Agent vẫn cắt sưởi ở mọi nhiệt độ.** Mép dưới dải nhiệt bị hạ gần sát giới hạn −4 K, từ −20 °C đến +40 °C (hình, panel c). Hành động gần như không phụ thuộc thời tiết.
- **Theo từng kịch bản, dữ liệu đa dạng có giúp vài chỗ và làm hại chỗ khác:**
  - Fairbanks tốt lên rõ, từ khoảng −110% lên khoảng −89%.
  - Minneapolis bhold_000 tệ đi, từ −98% xuống −116%.
  - Phoenix đổi dấu, từ +13% xuống −9%.
- **Điểm train và điểm held-out kể hai câu chuyện khác nhau.** Ở 50 ngày train cuối (còn exploration), điểm ×100 là 2.39, trong khi base trên cùng phân phối train là 2.48. Trên dữ liệu train agent đã ngang base, nhưng trên held-out thì tệ hơn 74%. Phép so cặp ở mục dưới cho thấy nó thực ra **tốt hơn** base trên dữ liệu train.
- **Kết luận tạm (1 seed):** chỉ thêm dữ liệu thì không chữa được. Theo luật viết trước, H2 vẫn đứng. Nhưng chẩn đoán dưới đây cho thấy H2, ở dạng ban đầu, cũng không khớp với số liệu.

### Chẩn đoán ngoài kế hoạch: agent giải được bài train, chỉ thua ở tòa nhà lạ

*Phân tích này không nằm trong luật viết trước. Nó là khám phá, làm sau khi đã thấy kết quả Chương 2 (seed 0).*

**Cách làm** (`rlstudy/traingap.py`, hình `figs/traingap.png`):
- Lấy checkpoint cuối của Chương 1 và Chương 2.
- Chấm trên chính **phân phối train**: 24 cửa sổ 2 ngày, rút theo đúng cách môi trường v2 rút. Đây cũng là 24 cửa sổ dùng để tính ngân sách của Chương 3.
- So cặp với base trên cùng từng cửa sổ.

| | Phân phối train (24 cửa sổ) | Held-out (6 kịch bản) |
|---|---|---|
| Chương 1 | **+31.9%** | −80.3% |
| Chương 2 | **+24.0%** | −74.0% |

Trên dữ liệu train, agent Chương 2 hơn base ở cả ba thành phần:

| Mỗi bước | Agent | Base |
|---|---|---|
| comfort | 0.0102 | 0.0136 |
| năng lượng | 0.0064 | 0.0068 |
| carbon | 0.0022 | 0.0044 |

**SAC đã giải được bài toán nó được train.** Nó không bị phần thưởng đánh lừa trên dữ liệu nó thấy.

**Cùng một hành động, hậu quả ngược nhau** (agent Chương 2, cả hai đều là Fairbanks):

| | Tòa nhà train, tháng 1 | Tòa nhà held-out, tháng 3 |
|---|---|---|
| Nhiệt độ ngoài trời trung bình | −21 °C | −6.5 °C |
| Agent dịch mép dưới dải nhiệt | −4.0 K | −3.9 K |
| Phạt comfort mỗi bước ×100, agent / base | 2.3 / 1.5 | 15–17 / 4.7–5.7 |
| Năng lượng mỗi bước ×100, agent / base | 0.4 / 3.0 | 0.65 / 1.6 |
| Kết quả so với base | **+61%** | **−88%, −89%** |

**Hai cách giải thích đơn giản đã bị loại:**
- **"Held-out lạnh hơn."** Sai. Cửa sổ train Fairbanks tháng 1 lạnh hơn held-out tháng 3 tới 15 K, vậy mà agent lại thắng base ở đó.
- **"Cửa sổ train chỉ 2 ngày, tòa nhà vừa reset còn ấm nên cắt sưởi không bị phạt kịp."** Sai. Trên held-out, agent đã thua base 90–170% ngay ngày 2, tức ngày làm việc đầu tiên. Mức thua không tăng dần theo tuần. (Ngày 1 và ngày 7 là cuối tuần, không có người nên comfort bằng 0.)

**Cách đọc.** Hậu quả của việc cắt sưởi phụ thuộc vào **tòa nhà**: nó mất nhiệt nhanh hay chậm, hệ sưởi còn dư công suất hay không. Ở các tòa nhà held-out, chính base đã vất vả, phạt comfort 4.3–6.5 (×100) mỗi bước trung bình 7 ngày. Mọi cửa sổ train lạnh đều có phạt comfort của base dưới 1.5.
- Mọi tòa nhà train đều chịu được việc hạ sưởi 4 K, nên agent học đúng một luật: luôn hạ sưởi.
- 18 feature không cho agent biết nó đang ở loại tòa nhà nào, cho tới khi đã quá muộn.

**Hệ quả cho câu chuyện:**
- **H1 (thiếu mùa đông): không đúng.** Agent đã thấy mùa đông, và mùa đông ở tòa nhà train thì việc cắt sưởi là đúng.
- **H2 (mục tiêu đánh lừa): cũng không đúng ở dạng ban đầu.** Trên dữ liệu agent thấy, phần thưởng của cuộc thi thực sự thưởng cho việc cắt sưởi.
- **Giả thuyết mới, H3 (khác biệt tòa nhà):** RL thua vì tập train thiếu những tòa nhà mà cắt sưởi là thảm họa, và agent không có thông tin để nhận ra chúng. Hướng sửa tương ứng:
  - randomize **tham số tòa nhà** chứ không chỉ khí hậu;
  - hoặc cho agent **ngữ cảnh** về tòa nhà, ví dụ ước lượng tốc độ mất nhiệt trực tuyến. Đây là Chương 6 trong lộ trình.

**Giới hạn của chẩn đoán:**
- Mới có 1 seed.
- Chỉ có 2 tòa nhà held-out lạnh.
- Cửa sổ train dài 2 ngày, còn held-out dài 7 ngày. Kiểm tra theo ngày ở trên cho thấy độ dài không phải nguyên nhân, nhưng hai bên vẫn chưa hoàn toàn cùng điều kiện.

### Chương 3: ràng buộc comfort làm SAC học tệ hơn, kể cả trên dữ liệu train

Thay đổi duy nhất so với Chương 2: comfort trở thành ràng buộc kiểu SAC-Lagrangian (RCPO). Ngân sách = comfort của chính base trên phân phối train, 0.0136 mỗi bước. Số liệu hiện có là seed 0; seed 1–2 ⏳. Hình: `figs/ch3_constraint.png`, `figs/traingap.png`.

| | Chương 2 | Chương 3 |
|---|---|---|
| Held-out, % so với base | −74.0% | **−87.4%** |
| Vùng lạnh / vùng nóng | −91.1% / −1.2% | −98.0% / −37.0% |
| u_lạnh | −3.82 K | −3.95 K |
| Held-out comfort / năng lượng mỗi bước ×100 (base 4.19 / 1.03) | 9.91 / 0.68 | 10.45 / 0.89 |
| **Phân phối train**, % so với base | +24.0% | **−18.9%** |
| Phân phối train, comfort mỗi bước (ngân sách 0.0136) | 0.0102 | 0.0175 |

**Đối chiếu với dự đoán viết trước** (mục dưới):
- u_lạnh > −1 K: **sai**, vẫn là −3.95 K.
- Vùng lạnh tốt hơn ≥ 20 điểm: **sai**, tệ đi 6.9 điểm.
- Năng lượng held-out tăng: **đúng**, từ 0.68 lên 0.89.

**Đọc kết quả.**
- **Ràng buộc không giữ được ở đâu cả.**
  - Trên held-out, comfort bằng 2.49× base, trong khi luật đặt trước cho phép tối đa 1.05×.
  - Ngay trên phân phối train, comfort của policy tất định (0.0175) cũng vượt ngân sách (0.0136).
- **SAC không học được mục tiêu đã đổi.** Ở cửa sổ train Fairbanks tháng 1, hạ sưởi 4 K làm phạt comfort tăng 0.85 (×100) mỗi bước. Với λ = 20, phần phạt đó thành khoảng 17, gấp 7 lần phần năng lượng tiết kiệm được (2.4). Hạ sưởi ở đây là lỗ to, vậy mà agent vẫn hạ −4.0 K.
- **Vì sao.** λ chạm trần 20 ở quyết định 1728 và nằm đó tới gần cuối (hình, panel a). Chi phí comfort lúc train (trung bình 10 ngày) chỉ chạm ngân sách một lần ở quyết định 5808, rồi mới xuống dưới hẳn sau khoảng 7800 (panel b). Hệ quả:
  - reward thành r − 20·c, biên độ lớn gấp hàng chục lần và đổi theo λ;
  - critic phải bám theo một mục tiêu vừa lớn vừa di động;
  - trên phân phối train, kết quả tệ hơn Chương 2 ở cả 5 khí hậu. Chỉ ở Fairbanks nó vẫn hơn base (+45%, Chương 2 là +52%).
- **Bài học.** Ngân sách ràng buộc phải **đạt được bởi chính hành vi lúc train**, tức là có tính cả nhiễu exploration. Nếu không, RCPO thoái hóa thành một hình phạt cố định rất lớn, và SAC tối ưu nó còn kém hơn tối ưu reward gốc.
- **Với câu hỏi H2:** Chương 3 không trả lời được H2. Lý do là thí nghiệm không thực sự đổi được thứ agent tối ưu. Cần một thiết kế khác để kiểm định H2: ngân sách khả thi, λ chặn thấp hơn, hoặc chuẩn hóa reward. Như đã viết, mình không sửa thí nghiệm giữa chừng.

**Quan sát khi đang train và dự đoán, viết lúc 2026-12-07 04:24, trước khi có kết quả held-out** (seed 0 đang ở 4000/8000 quyết định):
- **λ chạm trần 20 từ khoảng quyết định 1900 và nằm yên ở đó.**
  - Lý do: ràng buộc được đo trên hành vi lúc train, có nhiễu exploration. Chi phí comfort trung bình 10 ngày (c̄) dao động 0.03–0.07 mỗi bước.
  - Ngân sách lại là comfort của base tất định: 0.0136.
  - Chỉ riêng exploration đã vượt ngân sách, nên ràng buộc không bao giờ thỏa được lúc train và λ bão hòa.
  - Hệ quả: Chương 3 thực chất thành "**comfort nặng gấp khoảng 21 lần**" (r − 20·c, trong đó r đã chứa comfort một lần), chứ không còn là một ràng buộc đúng nghĩa.
- **Ghi chú thiết kế.** Ngân sách nên so với comfort của policy tất định, hoặc cộng thêm phần dư cho exploration. Mình không đổi thí nghiệm giữa chừng (mỗi chương một thay đổi, luật đã viết trước). Điểm này sẽ được thảo luận như một bài học.
- **Dự đoán so với Chương 2:**
  - u_lạnh > −1 K, tức agent thôi cắt sưởi;
  - vùng lạnh tốt hơn ≥ 20 điểm;
  - năng lượng trên held-out tăng.
  - Còn tổng % so với base thì không chắc: có thể gần base, có thể tệ đi vì sưởi quá tay.
### Chương 4: khởi đầu từ rule, bước tiến lớn nhất

Thay đổi duy nhất so với Chương 2: 1000 quyết định đầu (trong cùng ngân sách 8000) đi theo base, u = 0, thay vì 100 quyết định ngẫu nhiên. SAC bắt đầu học sau đó. Số liệu hiện có là seed 0; seed 1–2 ⏳. Hình: `figs/ch4_start.png`, `figs/traingap.png`.

| | Chương 2 | Chương 4 |
|---|---|---|
| Held-out, % so với base | −74.0% | **−12.0%** |
| Vùng lạnh / vùng nóng | −91.1% / −1.2% | −15.3% / +3.5% |
| u_lạnh | −3.82 K | −1.12 K |
| Mức dịch mép dưới trung bình, \|u\|, trên held-out | 3.4 K | 1.7 K |
| Held-out theo checkpoint 2000 / 4000 / 6000 / 8000 | −83 / −84 / −75 / −74% | −112 / −70 / −29 / −12% |
| **Phân phối train**, % so với base | +24.0% | +7.7% |
| Khoảng chênh train − held-out | 98 điểm | **20 điểm** |

**Đọc kết quả.**
- **+62 điểm so với Chương 2** (cặp seed 0). Đây là thay đổi duy nhất trong câu chuyện tạo ra khác biệt lớn.
- **Agent thận trọng hơn.**
  - Fairbanks held-out chỉ bị hạ mép dưới 0.6–1.2 K, Chương 2 là 3.8 K. Vùng lạnh nhờ vậy từ −91% lên −15%.
  - Minneapolis hold_003 còn hơn base 4%.
- **Nó ăn ít hơn trên tòa nhà quen, nhưng thua ít hơn nhiều trên tòa nhà lạ.**
  - Trên phân phối train, Chương 4 chỉ hơn base 7.7%, Chương 2 hơn 24%.
  - Ở cửa sổ train Fairbanks, Chương 4 không hạ sưởi và thua base 19%.
  - Khởi đầu từ rule hoạt động như một **bộ điều chuẩn ngầm kéo policy về gần base**. Nó đổi phần lợi trong phân phối lấy độ bền khi gặp tòa nhà lạ.
- **Trong lúc train, hai chương gần như không phân biệt được.** Điểm train trên cùng các cửa sổ của Chương 2 và 4 đi sát nhau sau khoảng 1500 quyết định (hình `ch4_start.png`, panel b). Vậy mà trên held-out chúng cách nhau 62 điểm. **Điểm train không cho biết policy nào an toàn để đem đi.**
- **Đường held-out của Chương 4 vẫn đang đi lên** ở 8000 quyết định. Có thể train lâu hơn thì còn tốt lên, nhưng chưa đo.
- **Ngược với văn liệu.** arXiv 2606.01665 thấy buffer đổ sẵn dữ liệu rule làm SAC kém đi trên sbsim; ở đây nó giúp nhiều nhất. Khác biệt có thể đến từ việc họ đo trên cùng tòa nhà, còn ở đây đo trên tòa nhà lạ. Điều này mới là phỏng đoán.
- **Vẫn chưa hơn base:** −12%, tệ hơn base một chút ở cả ba thành phần (comfort 4.65 so với 4.19, năng lượng 1.20 so với 1.03, carbon 1.31 so với 1.18, đều ×100 mỗi bước).

### Chương 5: kiểm chứng H3 trên một agent mạnh hơn (fine-tune residual PPO của Alex Chilton)

**Động cơ.**
- Chương 1–4 cho thấy agent thua chủ yếu vì tòa nhà lạ (H3).
- Có một bài RL công khai mạnh hơn nhiều: residual PPO của Alex Chilton (Kaggle, Apache-2.0). Nó gồm rule zt_off_all và mạng residual chung cho từng loại thiết bị, train 7.0M bước trên 2700 tòa nhà do anh ấy tự sinh.
- Trên held-out của chính anh ấy, RL hơn rule 9–17%. Trên 6 tòa held-out của mình, cùng checkpoint đó chỉ hơn rule **1.8%**. Khoảng chênh này có cùng dạng với H3.

**Thay đổi duy nhất.** Giữ nguyên code, siêu tham số và checkpoint của anh ấy. Chỉ thêm vào pool train **64 tòa nhà từ một bộ sinh thứ hai** (bộ sinh của mình, 5 khí hậu). Minneapolis không có trong pool. PPO chạy 504k bước, 6 worker, bill trung thực như anh ấy dùng (`rl/alexft_train.py`).

**Kết quả** (7 ngày, bill của cuộc thi, thấp hơn là tốt hơn; `rl/alexft_eval.py`):

| | 6 tòa held-out của mình | b8 (held-out của Alex) |
|---|---|---|
| pid_water | 0.06391 | — |
| Rule của Alex | 0.01450 | 0.00821 |
| Rule + RL của Alex | 0.01424 (+1.8% so với rule) | 0.00781 (+4.9%) |
| Fine-tune 258k | **0.01387 (+4.3%)** | **0.00775 (+5.6%)** |
| Fine-tune 504k | 0.01392 (+4.0%) | 0.00776 (+5.5%) |

**Đọc kết quả.**
- **Lần đầu tiên trong câu chuyện, RL vượt rule mạnh nhất trên tòa nhà lạ.**
  - Bản fine-tune hơn RL gốc **2.6%** trên held-out của mình.
  - Phần lợi tập trung ở tòa lạnh: Fairbanks +3.4% và +4.0%. Đây đúng là nơi SAC ở Chương 1–4 sụp đổ.
  - Minneapolis cũng +1.5% và +1.8%, dù khí hậu này không có trong pool. Singapore và Phoenix giữ nguyên.
- **Không quên.** Trên b8 (tòa nhà mà cả anh ấy lẫn mình đều không train), bản fine-tune còn nhỉnh hơn bản gốc. Thêm tòa nhà từ bộ sinh khác không làm hỏng những gì đã học.
- **Bão hòa sớm.** Từ 258k đến 504k bước không tốt thêm. Phần lợi đến nhanh, như thể mạng chỉ cần "nhìn thấy" kiểu tòa nhà mới.
- **Ủng hộ H3.** Đa dạng tòa nhà là đòn bẩy, kể cả với agent đã train trên 2700 tòa. 2700 tòa từ một bộ sinh vẫn chưa phủ được tòa nhà của bộ sinh khác.
- **Hạn chế.**
  - Held-out của mình cùng bộ sinh với 64 tòa thêm vào, nên +2.6% là ước lượng lạc quan. b8 thuộc bộ sinh khác và chỉ cho +0.8%.
  - Kết quả chỉ có 1 seed.
  - Điểm leaderboard của bản nộp `sb10-alexft-ourgen-258k` sẽ là phép thử độc lập. (Đã chấm: LB `0.01105`, nhỉnh hơn Alex gốc `0.01109`; ensemble 3 checkpoint gốc + 258k + 504k [X4] đạt EVAL6 `0.01398`, b8 `0.00776`, thua `sb10` trên cả hai tập do checkpoint gốc kéo tụt vùng lạnh — xem `runs/alexft/x4_ensemble.png`.)

### Chương 6: RL trên rule mạnh nhất (ApexCrown) — E1, E1b và chẩn đoán D0–D2

**Động cơ.** Chương 5 cho thấy residual PPO cải thiện rule `zt_off_all` của Alex tới +4.3% (EVAL6) và +5.6% (b8). Câu hỏi tự nhiên tiếp theo: nếu giữ nguyên mạng residual và quy trình PPO đó, chỉ **đổi rule nền sang rule mạnh nhất hiện có (`ApexCrown`)**, RL có cộng thêm được lợi ích hay không? Trên `ApexCrown`, các thử nghiệm trước đây ở quy mô ít tham số (CMA-ES 5 núm `sb06`: −0.03%, MBRL: −0.17%) đều ra gần 0.

**Thiết kế (mỗi biến thể đổi một thứ, xuất phát trùng khít ApexCrown):**
- **E1 (`apex_res`):** lấy thân mạng của `sb10`, đặt head = 0 (`init_ft258k_zerohead.pt`, đã kiểm `rl/alexapex_equiv.py`: `EQUIVALENT`, 0 sai khác trên 300 bước), train PPO 602k bước trên nền `ApexFloor` với reward gốc.
- **E1b (`apex_paired`):** từ E1, đổi reward sang **so cặp với shadow ApexCrown chạy song song** (`--reward paired`) và giảm nhiễu thăm dò (`--log-std -2.5`, std ≈ 0.08) để tách tín hiệu advantage khỏi phương sai kịch bản.

**Kết quả E1 và E1b** (7 ngày, bill chính thức, % so với ApexCrown — dương là RL tốt hơn):

| Biến thể | EVAL6 (base 0.01196) | b8 (base 0.00672) | TRAIN6 (base 0.00847) |
|---|---:|---:|---:|
| **E1** (602k; TRAIN6 ở 455k) | −2.76% (thắng 0/6) | −5.8% (0/5) | −4.9% (0/6) |
| **E1b** (102k, paired + std 0.08) | −0.18% (thắng 1/6) | −0.6% (0/5) | −0.5% (1/6) |
| **E1b** (205k) | −0.24% (thắng 1/6) | — | — |

- **Lỗi tối ưu, không phải lỗi tổng quát hóa (I6).** Ngay trên chính các tòa nhà đã train (`TRAIN6`), E1 thua ApexCrown đồng loạt cả 3 thành phần (×1e-3 mỗi bước): comfort `0.163` vs `0.056`, năng lượng `3.069` vs `2.979`, carbon `5.649` vs `5.433`. Không có sự đánh đổi nào — ApexCrown trội hoàn toàn.
- **Reward so cặp chặn trôi xa nhưng không tạo ra lợi ích.** E1b giảm mức thua khoảng 10 lần (từ −2.8% xuống −0.18% trên EVAL6), nhưng reward so cặp trong lúc train mở đầu ở `−0.00245/bước` (khi mạng trùng khít ApexCrown, chỉ có nhiễu `std = 0.08`), tụt xuống `−0.0067` quanh 50k rồi quay về `−0.0029` — RL tự gỡ phần nó làm hỏng nhưng không bao giờ vượt qua mốc 0.

**Ba chẩn đoán có luật đọc viết trước (D0–D2):**
1. **D0 — Kiểm bộ ước lượng so cặp (`d0_paired_nonoise_w2`):** chạy 1 update (4096 bước, `--workers 2`) với `init_ft258k_zerohead.pt` và tắt nhiễu (`--log-std -10`). Kết quả: `reward_mean = -2.79e-7` (`|·| < 1e-5`, `overrides/1k = 0.0`). **Xác nhận** bộ ước lượng so cặp không bị bug lệch shadow; kết quả E1b hợp lệ và chính nhiễu thăm dò `std = 0.08` là nguyên nhân gây sụt `−0.00245/bước` (I5).
2. **D1 — Quy kết chi phí nhiễu theo nhóm actuator (`rl/alexapex_noise_probe.py`, hình `runs/alexft/noise_probe.png`):** không train, bật lần lượt `std = 0.08` cho từng nhóm trong 5 nhóm trên 3 kịch bản TRAIN6 × 2 ngày (bill `honest`):
   - Bác bỏ nghi ngờ công tắc bật/tắt: `ahu_switch` (1.2%) và `plant_switch` (−0.3%) có `overrides/1k = 0.00` vì nhiễu `std = 0.08` nằm gọn trong vùng chết ±0.5 của latch (6.25σ).
   - Thủ phạm thực sự là **hai nhóm liên tục phía không khí**: **`ahu_cont` chiếm 54.4%** (vượt ngưỡng che 50%) và **`zone` chiếm 38.4%** (cộng lại 92.8% tổng chi phí), trong khi `plant_cont` chỉ chiếm 6.4%. Khoảng 73% chi phí nhiễu là phạt **comfort**, do ApexCrown vận hành sát biên dải nhiệt (`margin = 0.08 K`).
3. **D2 — Oracle CMA-ES 24 giờ đo chỗ hở (`rlstudy/oracle.py`, hình `runs/rlstudy/oracle/summary.png`):** tối ưu `θ ∈ R^72` (24 giờ × 3 chiều giám sát `u ∈ [-1, 1]^3`, `pop = 12`, `25` thế hệ, `sigma = 0.3`) trên 3 ngày đầu rồi chấm 7 ngày, kèm đối chứng dương trên `pid` (đã kiểm trùng bit base `apex` khi `u = 0` bằng `rlstudy/check_apex_identity.py`).

| Base | Kịch bản | Base 7d | Oracle 7d | Gain 7d | Gain d1–3 | Best cand / 300 (d1–3) |
|---|---|---:|---:|---:|---:|---:|
| `pid` (đối chứng dương) | `building_train_1/fairbanks_1` | 0.37867 | 0.36842 | **+2.71%** | **+37.47%** | +37.47% (gen 22) |
| `apex` | `building_train_1/fairbanks_1` | 0.03825 | 0.03825 | **+0.00%** | +0.00% | −3.95% (gen 16) |
| `apex` | `building_train_1/denver_7` | 0.00128 | 0.00128 | **+0.00%** | +0.00% | −121.87% (gen 9) |
| `apex` | `building_gen_014/denver_g4` | 0.00354 | 0.00354 | **+0.00%** | +0.00% | −30.57% (gen 20) |

- **Kết luận Chương 6 (theo luật viết trước `h = 0.00% < 1%`):** đóng hướng RL trên nền ApexCrown (bỏ X5). Đối chứng dương `pid` chứng minh bộ tối ưu tìm được chỗ hở lớn (+37.5% trên cửa sổ tối ưu), nhưng trên `ApexCrown`, **0/900 ứng viên** qua 3 kịch bản vượt được `u = 0` — các đường hội tụ chỉ bò dần từ vùng thua sâu (`−29%` đến `−440%`) về gần `0%` khi `sigma` co lại. Ghép cùng I4 (phần còn lại của ApexCrown gần như chỉ còn năng lượng/carbon cố định, comfort đã gần 0) và D1 (nhiễu nhỏ cũng phá biên comfort), thông điệp nhất quán hiện ra: **rule càng mạnh thì chỗ hở càng nhỏ hơn mức nhiễu của thăm dò và gradient; RL chỉ tạo ra đóng góp thực khi rule nền còn khoảng trống đủ lớn mà agent cảm nhận được.**

## 5. Triển khai end-to-end trên Kaggle

Yêu cầu: agent phải được **train trên Kaggle**, không dùng model train trên máy.

**Ràng buộc kỹ thuật.** Cuộc thi chấm bằng một gateway chạy policy trực tiếp trong simulator, không chấm một file dự đoán. Gateway chờ server tối đa 15 phút và chờ câu trả lời đầu tiên tối đa 60 phút. Vì vậy không thể train nhiều giờ trong chính notebook nộp bài.

**Pipeline 2 notebook** (`kaggle/build_e2e_notebook.py`, hướng dẫn: `kaggle/e2e/HUONG_DAN_NOP.md`):
1. **Notebook A (train):** train SAC trên Kaggle bằng simulator và 30 kịch bản train của chính cuộc thi. Output là actor (3 ma trận numpy) cùng learning curve.
2. **Notebook B (nộp):** gắn output của A làm input, nạp actor rồi phục vụ gateway. Mọi kịch bản dùng cùng một actor đã đóng băng.

**Kiểm chứng trước khi nộp:**
- **SAC tự viết bằng PyTorch thay SB3** (image Kaggle có thể không có SB3). Trên cùng bài toán thử, sau 3000 quyết định bản tự viết học ra cùng hành động với SB3: u ≈ [−0.56, −0.32, 0.0] khi f₀ = −1, [0.61, −0.31, 0.0] khi f₀ = +1.
- **Ba môi trường cho kết quả giống hệt nhau**, sai khác **0.0** ở feature, u và reward từng giờ: môi trường nghiên cứu (máy), môi trường train của notebook A, và controller của notebook B. Hành động trùng bit.
- **Với u = 0, controller trùng bit với PIDWaterResetPolicy của starter kit.**
- **Toàn bộ luồng nạp actor → server → gateway thật đã chạy được trên máy.**

**Kết quả leaderboard:** ⏳. Có hai cặp notebook, mỗi cặp ứng với một chương:
- `sb07-e2e-sac-*`: cấu hình Chương 2. Held-out ở máy −74% so với pid_water.
- `sb08-e2e-sac-prefill-*`: Chương 4, tức sb07 cộng `--prefill 1000`. Held-out ở máy −12%. **Đây là bản khuyến nghị nộp.**

Kỳ vọng trước khi nộp: cả hai nhiều khả năng vẫn tệ hơn pid_water (khoảng 0.064), sb08 tệ ít hơn nhiều. Đây là phép đo trung thực của RL train end-to-end, không phải bản tối ưu điểm.

**Một khác biệt so với nghiên cứu:** trên Kaggle chỉ có 30 kịch bản train công khai. Trên máy, pool train còn có các tòa nhà tự sinh.

## 6. Hạn chế và hướng tiếp

- **Số seed.** 3 seed là tối thiểu; các hiệu số nhỏ hơn biến thiên giữa seed thì không kết luận.
- **Ngân sách.** 8000 quyết định là nhỏ so với văn liệu. Có thể chương nào cũng còn tốt lên nếu train lâu hơn.
- **Các chương dự kiến tiếp theo.** Chẩn đoán của Chương 2 (H3: khác biệt tòa nhà) đổi thứ tự ưu tiên so với lộ trình mục 3:
  - **Ưu tiên 1, Chương 5:** randomize **tham số tòa nhà** khi train (cách nhiệt, công suất sưởi, khối nhiệt), chứ không chỉ khí hậu. Thí nghiệm này trực tiếp kiểm định H3.
  - **Ưu tiên 2, Chương 6:** cho agent **ngữ cảnh** về tòa nhà lạ: nhận dạng trực tuyến tốc độ mất nhiệt, hoặc một bộ nhớ (LSTM).
  - **Làm lại Chương 3 cho đúng:** ngân sách phải khả thi khi còn exploration, λ chặn thấp hơn, hoặc chuẩn hóa reward. Có vậy mới kiểm định được H2.
  - RL dựa trên mô hình (MBPO) để sau, vì nó không nhắm vào nguyên nhân đã đo được.
  - Chương 7: đặt cấu hình tốt nhất lên các base mạnh hơn. Giả thuyết: base càng mạnh thì RL càng ít chỗ để cải thiện; trên ApexCrown đã đo được ≈ 0.

## Phụ lục: tái lập

| Việc | Lệnh |
|---|---|
| Chạy các chương | `sb2026\run_story.ps1 -Chapters "1,2,3,4"`: chạy tiếp được, không làm lại run đã xong; log ở `sb2026\rl_story_log.txt` |
| Sinh lại báo cáo số liệu | `python -m rlstudy.story report` → `runs/rlstudy/story/STORY.md` + `figs/` |
| Notebook Kaggle | `python kaggle/build_e2e_notebook.py --base <tên>` → `kaggle/build/<tên>-train`, `<tên>-submit` |
