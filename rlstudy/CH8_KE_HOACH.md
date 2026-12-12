# Chương 8: RL chỉnh núm **năng lượng** của rule mạnh nhất (sb13)

*Viết ngày 2026-12-09, lúc 23:55, trước khi chạy. Luật đọc kết quả ở mục 4 không được sửa sau khi có số.*

## 1. Câu hỏi và lý do

Chương 7 cho RL chỉnh 3 núm phía **comfort** của bộ tối ưu HBD: giá comfort, biên an toàn và giờ sưởi trước. Nhưng I4 đã đo được rằng với rule mạnh, gần như toàn bộ chi phí còn lại nằm ở **năng lượng + carbon**: ApexCrown trên TRAIN6 có comfort 0.7%, năng lượng 35%, carbon 64%. Như vậy núm comfort của Chương 7 chỉ tác động lên phần nhỏ nhất của chi phí.

I4 cũng cho thấy **dời tải theo giờ đem lại ít**: giá điện chỉ dao động 16–20 c/kWh, carbon lưới 88–105 g/kWh, carbon của gas không đổi. Đòn bẩy thật nằm ở **cách tạo nhiệt** (điện hay gas, nhiệt độ boiler lúc sưởi và lúc chờ). Rule hiện đặt các thứ này một lần cho mọi tòa nhà, còn RL có thể chỉnh theo từng tòa nhờ feature ngữ cảnh.

**Câu hỏi:** nếu giữ nguyên mọi thứ của Chương 7 và chỉ đổi **núm nào RL được chỉnh** (từ núm comfort sang núm năng lượng), RL có cải thiện được sb13 không, và có hơn Chương 7 không?

**Thay đổi duy nhất so với Chương 7:** bộ núm. Rule nền sb13, 18 + 3 feature, SAC, 8000 quyết định, 2 môi trường, prefill 1000, đổi kịch bản mỗi 2 ngày, `--hold-b8` đều giữ nguyên.

## 2. Ba núm năng lượng (`core._HBDEnergyKnobs`, base `hbd_e`)

Các núm được áp lên giá trị của regime hiện tại, mỗi giờ:

- `u[0]`: `ELECTRIC_WEIGHT × exp(0.5·u0)`, từ ×0.61 đến ×1.65. Đây là giá của 1 W điện so với 1 W gas trong hàm chi phí của bộ dispatch, tức nó quyết định nên dùng quạt/chiller hay coil nóng.
- `u[1]`: `HOT_WATER_ACTIVE + 6·u1` K, không nhỏ hơn `HOT_WATER_IDLE`. Đây là nhiệt độ nước nóng cấp khi đang sưởi. Nước nóng hơn thì sưởi nhanh hơn nhưng tổn thất boiler lớn hơn.
- `u[2]`: `HOT_WATER_IDLE + 3·u2` K, kẹp trong [310, 350]. Đây là nhiệt độ boiler giữ khi không zone nào cần sưởi. Giữ thấp thì đỡ tổn thất gas lúc chờ, nhưng khi cần sưởi lại thì chậm hơn.

**Sửa thiết kế trước khi train (2026-12-10, 09:25).** Thiết kế đầu dùng `u[2]` = `SETBACK_COLD + 4·u2` (mức zone trống được phép nguội). Bước kiểm tra núm cho thấy núm này **không làm đổi một hành động nào** trong 2 ngày ở bốn tòa nhà: Fairbanks, Minneapolis, Atlanta, Phoenix. Đổi sang thang nhân `× e^{1.2·u2}` (4.2–47 K) vẫn ra 0. Lý do: setback 14 K của sb13 không bao giờ bị chạm tới, vì khối nhiệt giữ zone ấm qua đêm. Một núm không làm đổi hành động thì không học được, nên `u[2]` được thay bằng `HOT_WATER_IDLE` (đổi 381–576/576 bước ở cả bốn tòa) **trước khi train**; phần train dở 5 phút đã bỏ (`sac_s0_aborted`). Hai ứng viên khác: `OCC_RELEASE_COLD` chỉ đổi 70 bước ở một tòa, `EMPTY_CONFIRM_HOURS` không đổi bước nào. Log: `runs/rlstudy/ch8_energyknobs/knob_activity.log`, script `rlstudy/knob_activity.py`.

Với u = 0, các núm nhận đúng giá trị của sb13. Kiểm tra bằng `python -u rlstudy/check_hbd_identity.py --base hbd_e`; script chạy đêm sẽ tự dừng nếu kết quả không phải IDENTICAL.

## 3. Lý thuyết đi kèm (Mệnh đề 3 trong báo cáo)

Khi RL chỉnh **trọng số** của một bộ tối ưu, nhiễu thăm dò ε chỉ tốn chi phí **bậc hai**, O(σ²). Lý do: bộ tối ưu vẫn chọn hành động tốt nhất cho hàm mục tiêu bị lệch một chút, nên sai số chỉ ở bậc ‖ε‖² (định lý bao, envelope).

Ngược lại, nhiễu trên actuator ở sát ràng buộc comfort đang hoạt động tốn chi phí **bậc nhất**, khoảng σ/√(2π) (Mệnh đề 2).

**Dự đoán kiểm tra được** (đo trong `progress.csv`, không cần chạy thêm): chi phí thăm dò của Ch7 và Ch8, tính bằng reward sau quyết định 1000 so với 1000 quyết định đầu (u = 0), phải **nhỏ hơn 5%** điểm base. Để so sánh, ApexCrown với nhiễu actuator ở E1b tốn 20–30%.

## 4. Luật đọc kết quả (viết trước)

Luật giống Chương 7, chấm trên checkpoint cuối (8000), so cặp với sb13 (u = 0).

- **"Cải thiện"**: EVAL6 ≥ +0.5% **và** b8 ≥ 0%.
- **"Trung tính"**: cả hai nằm trong ±0.5%.
- **"Thua"**: một trong hai < −0.5%.
- Mới 1 seed thì chỉ là tạm.

**So với Chương 7.** Ch8 được tính là "hơn" Ch7 nếu b8 của Ch8 cao hơn b8 của Ch7 ít nhất 0.3 điểm phần trăm. Ngưỡng 0.3 lấy từ cỡ nhiễu giữa các checkpoint của Ch4.

**Dự đoán (viết trước):**
- Ch8 ≥ Ch7 vì I4: phần chi phí lớn nằm ở năng lượng + carbon.
- Chi phí thăm dò của Ch8 < của Ch7 (Mệnh đề 3): không núm nào của Ch8 đẩy điểm vận hành vào bản lề comfort trong giờ có người, còn biên an toàn của Ch7 thì có.
- Mức lợi vẫn nhỏ, trong [−0.5%, +1.5%].
- Nếu có lợi thì `u` phải phụ thuộc vào ngữ cảnh tòa nhà nhiều hơn vào giờ trong ngày. `u2` (nước nóng lúc chờ) phải âm ở tòa ấm (ít khi phải sưởi) và ít âm hơn ở tòa lạnh.
- Nếu Ch8 thua Ch7 thì I4 không chuyển được thành chỗ hở: phần năng lượng còn lại của sb13 là năng lượng "bắt buộc" (sưởi để giữ comfort), không phải năng lượng phí.

## 5. Lệnh

Script `runs/rlstudy/ch8_energyknobs/run_ch8.sh` chạy tự động sau khi Chương 7 xong:

1. Kiểm tra trùng bit.
2. Dùng lại reference sb13 của Chương 7.
3. Train.
4. Chấm checkpoint cuối trên EVAL6 và b8.

```
python -u -m rlstudy.train_sb3 --base hbd_e --algo sac --steps 8000 --n-envs 2 --seed 0 --ckpts 4 \
    --out runs/rlstudy/ch8_energyknobs/sac_s0 --resample-days 2 --prefill 1000 --context --hold-b8
python -u -m rlstudy.evaluate ckpts --run runs/rlstudy/ch8_energyknobs/sac_s0 --workers 2 --days 7 --every 4
python -u -m rlstudy.evaluate ckpts --run runs/rlstudy/ch8_energyknobs/sac_s0 --workers 2 --days 7 --every 4 --set b8
```
