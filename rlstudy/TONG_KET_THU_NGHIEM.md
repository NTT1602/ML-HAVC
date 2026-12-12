# Tổng kết mọi thử nghiệm và hướng tới bản điểm cao nhất (2026-12-09)

Điểm càng **thấp** càng tốt. Điểm LB lấy từ API Kaggle của đội INT3405E1_KTV; "bench" là chấm ở máy.

## 1. Mọi bài đã nộp (đội INT3405E1_KTV)

| Ngày | Người nộp | Notebook | Nội dung | LB |
|---|---|---|---|---|
| 11-26 | coderntt | heuristic01 | CtrlX (rule của mình) | 0.00983 |
| 12-01 | coderntt | residual-rl-on-ctrlx-policy | sb04: residual PPO trên CtrlX | 0.01019 |
| 12-02 | coderntt | residual-rl-on-ctrlx-policy | sb05: CtrlX + nước nóng −8 K, không RL | 0.00983 |
| 12-02 | vinhdang2006 | physics-mpc-resid | physics-MPC + residual (đồng đội) | 0.00963 |
| 12-05 | coderntt | apex-rl | **sb06: ApexCrown + CMA-ES 5 núm** | **0.00961** |
| 12-07 | coderntt | sac-on-pid | SAC end-to-end train trên Kaggle (câu chuyện chương 2/4) | 0.07288 |
| 12-07 | coderntt | alex-crown-finetune | **sb10: PPO của Alex, fine-tune thêm tòa nhà** | **0.01105** |
| 12-07 | vinhdang2006 | physics-mpc-resid | | 0.00966 |
| 12-08 | vinhdang2006 | physics-mpc-resid | | **0.00959** (tốt nhất của đội) |
| 12-08 | coderntt | alex-crown-finetune | sb11: checkpoint gốc của Alex, để đối chứng | 0.01109 |

**Đọc nhanh:**
- sb11 ra đúng 0.01109, bằng điểm công khai của Alex. Vậy bộ chấm không đổi, và sb10 hơn bản gốc 0.4% là thật. **sb10 là bài RL (RL đóng góp thật) tốt nhất mà mình biết trên LB.**
- Điểm tốt nhất của đội là 0.00959.
- **Bảng xếp hạng ngày 08/12:** hạng 1 đạt 0.00837. Ngay sau là **một cụm hơn 10 đội ở 0.00858–0.00863**, kém mình khoảng 10%. Nhiều đội sát nhau như vậy gần như chắc chắn đang dùng chung một notebook công khai.

## 2. Mọi hướng đã thử và kết quả

| Họ phương pháp | Thử gì | So với nền của nó | Kết luận |
|---|---|---|---|
| Rule tự viết | CtrlX, CtrlY | CtrlY +0.08% so với CtrlX | Bão hòa quanh 0.0098 trên LB |
| Rule bên thứ ba | ApexCrown, Apex v8 | ApexCrown hơn CtrlX 1.4% (bench 30 ngày) | **ApexCrown là nền mạnh nhất mình đã chạy** (bench 0.01198, LB khoảng 0.0096) |
| RL residual trên CtrlX | PPO (sb04), chẩn đoán X1–X10 | −3.7% trên LB | Thua: nền mạnh, chỗ hở nhỏ |
| RL dựa trên mô hình | Học lại mô hình nhiệt (MBRL r1/r2) trên CtrlX và ApexCrown | −0.15% / −0.17% | ≈ 0 |
| Tìm tham số (ES) | CMA-ES 5 núm trên ApexCrown (sb06) | −0.03% | ≈ 0; điểm LB đến từ ApexCrown |
| SAC trên pid_water (câu chuyện chương 1–4) | gốc / dữ liệu đa dạng / ràng buộc / bắt đầu từ rule | −80 / −74 / −87 / −12% | Câu chuyện nghiên cứu, không phải bản điểm |
| PPO của Alex (chương 5) | Fine-tune thêm 64 tòa nhà | +4.3% EVAL6, +5.6% b8 so với rule của nó; LB 0.01105 | **RL có ích khi rule còn yếu** |
| PPO trên ApexCrown (chương 6) | E1, rồi E1b (reward so cặp + ít nhiễu) | −2.8%, rồi −0.2% | Âm |
| Chẩn đoán chương 6 (Gemini) | D0 so cặp, D1 nhiễu theo nhóm, D2 oracle 72 tham số theo giờ | D2: 0/900 ứng viên hơn ApexCrown | Các núm giám sát không còn gì để vắt |
| Ensemble (X4) | Trung bình 3 checkpoint của Alex | −0.8% so với sb10 | Không hơn |

**Bài học cho điểm số:** mọi thứ mình xây quanh ApexCrown/CtrlX đều kẹt ở khoảng 0.0096. Không núm nào của các rule này (dải nhiệt, nước nóng, giờ bật sưởi, residual từng thiết bị) còn chỗ hở. Muốn xuống 0.0086 thì phải **đổi họ bộ điều khiển**, không phải chỉnh thêm.

## 3. Các họ bộ điều khiển mạnh hơn (notebook công khai, mới đọc code, chưa chạy)

| Notebook | Ý chính | Điểm công khai |
|---|---|---|
| **nmindui: "Heat-Balance Dispatch + Thermal Occupancy Sensing"** (HBD, 33 vote, 01/12) | (1) Mỗi zone một phương trình cân bằng nhiệt, nhận dạng online. (2) Mỗi AHU duyệt 360 điểm vận hành (áp suất × nhiệt độ cấp × hồi lưu, hoặc tắt), giải dạng đóng công suất coil rẻ nhất, chọn điểm có chi phí nhỏ nhất. (3) **Đoán zone nào đã hết người** từ bước nhảy nhiệt khoảng 70 W/người, rồi nhả zone đó khỏi dải comfort. Reward chấm comfort theo số người *từng zone*, nhưng observation chỉ cho *tổng* số người; đây là lợi thế mà ApexCrown không có | Chưa rõ. Nhiều khả năng là nguồn của cụm 0.0086 |
| elreyleon "alifeofavibecoder" (07/12) | HBD giữ nguyên + 2 bộ hằng số đã tune (trời ôn hòa / trời lạnh, chuyển ở −16 °C) + lớp an toàn | Chưa rõ |
| vietnguyen1004 "cpu_b + occupancy" (08/12) | cpu_b của Daniel Wu (MPC + RLS) + 6 lớp, có lớp occupancy | Tự ghi LB 0.00953 |

Code HBD chỉ dùng numpy, không đọc/ghi file và không dùng mạng. Mình đã chép nguyên văn vào `policies/ext_hbd.py`, có ghi nguồn, để chấm thử.

## 4. Kế hoạch ra bản điểm cao nhất (chờ bạn đồng ý cho chạy code của notebook công khai)

1. **Bench** (khoảng 1–1.5 giờ, 6 worker): HBD, bản tune theo mùa của HBD, và cpu_b+occupancy, so với ApexCrown.
   - Bộ chấm: 30 ngày trên 6 tòa held-out (ApexCrown = 0.01198), cộng b8.
   - Tỷ lệ LB/bench quan sát được của ApexCrown là 0.0096/0.0120 ≈ 0.80. Dùng tỷ lệ này để đoán điểm LB.
2. **Chọn bản thắng.** Chỉ thêm một chỉnh sửa nhỏ nếu nó thắng trên **cả hai** bộ chấm.
3. **Đóng gói thành sb12.** Kiểm trùng khít, chạy thử qua gateway ở máy, sửa kernel id thành coderntt. Bạn tự push và Submit.
4. **Ghi công rõ ràng.** Đây là bộ điều khiển của người khác. Phần của mình là đánh giá và chọn lựa, và có thể thêm tune. Câu chuyện RL trong báo cáo giữ nguyên.

## 5. Đang làm (09/12, trưa). Đọc phần này khi bật máy lại

Bạn đã đồng ý cho chạy code HBD. Đây là những gì đã có:
- `policies/ext_hbd.py`: HBD của nmindui, nguyên văn.
- `policies/ext_hbd_regime.py`: lớp chuyển chế độ theo mùa và lớp an toàn của elreyleon (notebook "alifeofavibecoder"), nguyên văn. Chỉ đổi dòng import cho đóng gói được.
- `policies/hbd_tune.py`: `HBDFlat` và `HBDRegime`, nhận hằng số qua `--params` (code của mình).
- `rl/hbd_bench.py`: chấm HBD / regime / ApexCrown trên genhold6 và b8. **Chạy tiếp được:** chỉ chạy lại những kịch bản còn thiếu.
- `rl/es_hbd.py`: fine-tune 14 núm bằng CMA-ES. Mỗi ứng viên so cặp với cấu hình gốc trên cùng cửa sổ 7 ngày. Chỉ dùng tòa train, bỏ building_train_8. Lưu `es.pkl` sau mỗi thế hệ, nên chạy lại cùng lệnh là chạy tiếp.
- Chạy thử 1 ngày: HBD trên hold_003/fairbanks được 0.01335. Simulator mất khoảng 0.19 s/bước; policy rất nhẹ.
- cpu_b+occupancy bị bỏ: cần gói trọng số npz từ notebook khác, và tự ghi LB 0.00953, ngang mức 0.00959 của đội.
- Máy này không có trình biên dịch C, nên `--cenv` không dùng được.

**Lệnh chạy tiếp** (venv `C:\Users\admin\Documents\sb2026\.venv\Scripts\python.exe`, đứng ở thư mục repo):
```
python -m rl.hbd_bench report                                         # xem đã xong gì
python -m rl.hbd_bench run --which hbd,regime --set genhold6 --workers 6   # chạy nốt genhold6 (30 ngày)
python -m rl.hbd_bench run --which apex,hbd,regime --set b8 --workers 6    # b8 30 ngày
python -m rl.es_hbd train --out runs/es/hbd_r1 --base regime --workers 6 --max-hours 8   # fine-tune (để qua đêm)
python -m rl.es_hbd plot --out runs/es/hbd_r1
```
Nền cho fine-tune: `--base regime` nếu bản regime thắng HBD gốc trên genhold6, ngược lại dùng `--base hbd`.
Sau fine-tune: chấm `policies.hbd_tune:HBDRegime --params runs/es/hbd_r1/best_params.json` trên genhold6 và b8. Bản nào thắng cả hai bộ thì đóng gói thành sb12.

**Kết quả HBD gốc, genhold6 30 ngày (09/12, 11:35):** 0.012148. ApexCrown được 0.011981, tức **HBD kém hơn 1.4%**.

| Kịch bản | ApexCrown | HBD | Chênh |
|---|---|---|---|
| hold_000/fairbanks | 0.018078 | 0.018621 | +3.0% |
| hold_000/minneapolis | 0.008408 | 0.008403 | −0.06% |
| hold_003/fairbanks | 0.022139 | 0.022574 | +2.0% |
| hold_003/minneapolis | 0.010187 | 0.010162 | −0.25% |
| hold_003/phoenix | 0.006342 | 0.006426 | +1.3% |
| hold_007/singapore | 0.006731 | 0.006702 | −0.4% |

HBD giữ comfort tốt hơn (fairbanks: −1.8 so với −3.1), nhưng tốn thêm khoảng 3–4% năng lượng và carbon. Vì comfort chỉ chiếm khoảng 1% điểm, đây là chỗ fine-tune nên nhắm vào: giảm phạt comfort và cho hạ nhiệt sâu hơn ban đêm.

**Kết quả bản regime-tuned (elreyleon, notebook "alifeofavibecoder"), genhold6 30 ngày (09/12, 11:48): 0.011887, tốt hơn ApexCrown 0.78%.** Đây là bản đầu tiên vượt ApexCrown trên bench này.

| Kịch bản | ApexCrown | HBD gốc | HBD regime |
|---|---|---|---|
| hold_000/fairbanks | 0.018078 | 0.018621 | **0.017986** |
| hold_000/minneapolis | 0.008408 | 0.008403 | **0.008214** |
| hold_003/fairbanks | **0.022139** | 0.022574 | 0.022140 |
| hold_003/minneapolis | 0.010187 | 0.010162 | **0.009864** |
| hold_003/phoenix | **0.006342** | 0.006426 | 0.006381 |
| hold_007/singapore | 0.006731 | **0.006702** | 0.006740 |
| **Trung bình** | 0.011981 | 0.012148 (+1.4%) | **0.011887 (−0.78%)** |

Nhân với tỷ lệ LB/bench ≈ 0.80, bản regime ứng với LB khoảng 0.0095. sb06 được 0.00961. Như vậy là có cải thiện, nhưng chưa tới cụm 0.0086.
Đang chạy b8 30 ngày cho regime và ApexCrown (bắt đầu 11:49). Bước tiếp theo: fine-tune bằng `--base regime`.

**b8 30 ngày (09/12, 12:00): ApexCrown 0.008395; regime 0.008485, kém hơn 1.07%.**

| b8 | ApexCrown | Regime | Chênh |
|---|---|---|---|
| atlanta_1 | 0.003997 | 0.003859 | −3.5% |
| denver_6 | 0.002982 | 0.002940 | −1.4% |
| fairbanks_8 | **0.020353** | 0.021075 | **+3.5%** |
| phoenix_4 | 0.009454 | 0.009344 | −1.2% |
| singapore_7 | 0.005190 | 0.005208 | +0.3% |

**Kết luận tạm:**
- Bản regime thắng genhold6 (−0.78%) nhưng thua b8 (+1.07%). Gộp cả 11 kịch bản thì gần như hòa ApexCrown (khoảng −0.1%).
- Bản regime thắng ở nơi ôn hòa (atlanta, denver, phoenix, minneapolis) và thua ở nơi rất lạnh (fairbanks).
- Hướng fine-tune: nhắm vào chế độ "cold". Hoặc lai: dùng HBD regime khi trời không quá lạnh, chuyển sang ApexCrown khi rất lạnh.
- Chưa đóng gói sb12: chưa có bản nào thắng trên cả hai bộ chấm.

**Cập nhật 2026-12-09 tối: sb13 (HBD regime + CMA-ES r1) trên genhold6, 30 ngày.** Điểm 0.011866, tốt hơn ApexCrown 0.95% (regime gốc: 0.78%), thắng regime ở 4/6 kịch bản (thua nhẹ ở hold_003 fairbanks và minneapolis). b8 (30 ngày): 0.008385, tốt hơn ApexCrown 0.13% (regime gốc thua 1.07%); thắng ApexCrown 4/5, chỉ thua fairbanks_8 2.5%. sb13 là bản đầu tiên trong dòng HBD không thua ApexCrown trên cả hai bộ. Đây là tinh chỉnh tham số, không phải RL.
