# Nghiên cứu RL (`rlstudy/`): RL đóng góp được bao nhiêu, và ở đâu

Mục tiêu ở đây không phải là điểm leaderboard. Câu hỏi là: **với cùng một bài toán điều khiển toà nhà, RL thêm được bao nhiêu so với bộ điều khiển không học, và phần thêm đó phụ thuộc vào thuật toán RL và vào cách gắn RL vào hệ thống như thế nào.**

Mọi lệnh chạy từ thư mục `sb26-stop-heating` bằng Python của venv (`..\..\.venv\Scripts\python.exe`). Script chạy qua đêm là `..\..\run_rlstudy.ps1`. Script làm theo hàng đợi, việc nào xong thì bỏ qua, nên tối sau chạy lại đúng lệnh đó là nó làm tiếp phần còn lại.

## Giao diện chung (giống nhau cho mọi thí nghiệm)

Mỗi giờ, agent nhận 18 đặc trưng không phụ thuộc kích thước toà nhà (giờ, ngày làm việc, có người, nhiệt độ ngoài trời, khoảng cách từ nhiệt độ các phòng tới dải thoải mái, nhiệt độ nước nóng, hành động trước đó). Agent trả về `u ∈ [-1, 1]^3`:

| u | Ý nghĩa | Thang |
|---|---|---|
| u[0] | dời **cận dưới** của dải nhiệt mà base sưởi tới | ±4 K |
| u[1] | dời **cận trên** (luôn ≥ cận dưới + 0.5 K) | ±4 K |
| u[2] | cộng vào **nhiệt độ nước nóng** của base khi lò hơi đang chạy | ±10 K |

Base controller biến `u` thành khoảng 100 lệnh cho thiết bị trong 12 bước (1 giờ) tiếp theo. **`u = 0` cho ra đúng base controller, trùng từng bit** (đã kiểm với pid_water và CtrlX trên 24 giờ). Vì vậy mọi chênh lệch so với base đều là phần đóng góp của RL.

Bốn base, xếp từ yếu đến mạnh:

| Base | Nguồn | Điểm 30 ngày (tham khảo) |
|---|---|---|
| `pid` | `pid_water`, baseline của starter kit cuộc thi | dev30 0.0579 |
| `wu` | bộ điều khiển vật lý thích nghi của Daniel Wu | dev30 0.0074 |
| `ctrlx` | CtrlX | dev30 0.0068 |
| `apex` | ApexCrown (Rishabh Bafna) | genhold6: tốt hơn CtrlX 1.4% |

## Cách đánh giá

- Train trên `dev30 + gen_train`; không bao giờ dùng `gen_hold` khi train.
- Chấm trên 6 kịch bản held-out `EVAL6`, mỗi kịch bản 7 ngày tính từ đầu episode (giống cách cuộc thi bắt đầu). Policy chạy tất định, không có nhiễu khám phá.
- % tốt hơn = (điểm base − điểm policy) / điểm base, gộp trên mọi bước. Kèm theo đó là % trên từng kịch bản và phần tách comfort / energy / carbon.
- Ngân sách tính bằng **số quyết định** (số giờ toà nhà đã mô phỏng) chứ không tính bằng phút, để kết quả so sánh vẫn công bằng dù máy bận hay rảnh. Thời gian train (phút) cũng được ghi lại.

## Phiên bản môi trường train (mỗi bản đúng một thay đổi, không ghi đè bản trước)

| Bản | Cách bốc dữ liệu train | Thư mục | Vì sao |
|---|---|---|---|
| v1 (05/12) | Nạp 1 kịch bản ngẫu nhiên, chạy liền 30 ngày từ ngày 0, cắt thành các episode 24 giờ, hết thì nạp kịch bản khác | `zoo_pid/`, `base_<b>/` | Rẻ nhất: mỗi lần nạp mất ~19 s |
| v2 (06/12) | Nạp kịch bản **và** ngày bắt đầu (0–27) ngẫu nhiên **mỗi 2 ngày** (`--resample-days 2`) | `zoo_pid_v2/`, `base_<b>_v2/` | Với 8000 quyết định, v1 chỉ thấy ~10 kịch bản. Lần chạy pid đầu tiên có 82% số ngày train ở phoenix/singapore, Fairbanks chỉ có tháng 7, không có ngày lạnh nào. Trong khi đó 4/6 kịch bản held-out là Fairbanks/Minneapolis cuối tháng 3. v2 thấy khoảng 160 cửa sổ khác nhau, đổi lại mất thêm 1 lần nạp cho mỗi 2 ngày mô phỏng |

CMA-ES / random search (`rlstudy/es.py`) không dùng môi trường này: mỗi thế hệ chúng tự bốc một cửa sổ (kịch bản, ngày bắt đầu) mới, nên không có phiên bản.
Hình `fig7_versions` so sánh v1 với v2 (cùng thuật toán, cùng ngân sách). Hình `fig8_coverage` cho thấy agent đã train trên những khí hậu nào.

## Thí nghiệm

| Mã | Câu hỏi | Lệnh / thư mục |
|---|---|---|
| A | Base (u = 0) và một luật tay không học ("sưởi trước 3 giờ") đạt bao nhiêu? | `runs/rlstudy/ref`, `runs/rlstudy/fixed` |
| B | **Vườn thuật toán.** Trên pid_water, cùng giao diện và cùng ngân sách 8000 quyết định: SAC, TD3, TQC, DQN (off-policy); PPO, A2C, TRPO (on-policy); CMA-ES và random search có ghép cặp, ARS (tiến hoá) | `runs/rlstudy/zoo_pid/<algo>_s0` |
| C | **Đóng góp của RL theo độ mạnh của base.** SAC và PPO giữ nguyên, chỉ đổi base: Wu → CtrlX → ApexCrown | `runs/rlstudy/base_<base>/<algo>_s0` |
| D | **RL thuần, không có base.** RL tự viết cả 97 lệnh thiết bị của một toà nhà (building_train_1). Train trên 4 dải thời tiết, chấm trên dải thứ 5 (atlanta_2). Có thêm "bậc thang" so sánh trên cùng dải: không điều khiển (mọi lệnh ở giữa dải), pid_water, Wu, CtrlX, ApexCrown | `rlstudy/pure.py`, `runs/rlstudy/pure` |
| E | **Bắt chước rồi RL.** Nhân bản CtrlX vào đúng mạng của PPO thuần (behaviour cloning), rồi tinh chỉnh bằng PPO. Thêm mốc "CtrlX nhưng giữ lệnh 1 giờ", tức mức tốt nhất mà một bản nhân bản hoàn hảo có thể đạt khi dùng giao diện theo giờ | `rlstudy/imitate.py`, `runs/rlstudy/imitate` |
| Đã làm trước đây | Residual PPO trên CtrlX (E1–E3), chẩn đoán X1–X10, MBRL (học lại mô hình nhiệt), CMA-ES trên tham số ApexCrown (sb06) | `rl/README.md`, `runs/xp`, `runs/mbrl`, `runs/es` |

Lệnh lẻ:

```powershell
python -m rlstudy.evaluate ref --bases pid                         # mốc u = 0
python -m rlstudy.train_sb3 --base pid --algo sac --steps 8000 --n-envs 3 --out runs/rlstudy/zoo_pid/sac_s0
python -m rlstudy.train_sb3 --base pid --algo sac --steps 8000 --n-envs 3 --resample-days 2 --out runs/rlstudy/zoo_pid_v2/sac_s0   # v2
python -m rlstudy.es --base pid --mode cma --steps 8000 --workers 3 --out runs/rlstudy/zoo_pid/cma_s0
python -m rlstudy.evaluate ckpts --run runs/rlstudy/zoo_pid/sac_s0 --every 2
python -m rlstudy.report                                           # hình + summary.md -> runs/rlstudy/report
```

## Các file

| File | Vai trò |
|---|---|
| `core.py` | Danh sách kịch bản, 4 base nhận residual, bộ 18 đặc trưng, hàm chạy từng giờ (`Building`, `run_episode`) |
| `env.py` | Môi trường Gymnasium. Nó chạy liền từng toà nhà 30 ngày rồi cắt thành episode 24 giờ, vì nạp một kịch bản mất khoảng 19 s, gần bằng thời gian mô phỏng một ngày |
| `agents.py` | Policy tất định dùng khi chấm: base, luật tay, tuyến tính (ES), checkpoint SB3 |
| `train_sb3.py` | Train mọi thuật toán của Stable-Baselines3 / sb3-contrib |
| `es.py` | CMA-ES / random search: các ứng viên trong cùng thế hệ được chạy trên cùng một đoạn với base (ghép cặp) |
| `evaluate.py` | Chấm held-out và lưu trace theo giờ để vẽ hình "RL đã học gì" |
| `report.py` | Hình (PNG, kèm CSV chứa đúng các số đã vẽ) và `summary.md` |
