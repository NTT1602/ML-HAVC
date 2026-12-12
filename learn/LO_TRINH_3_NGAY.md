# Lộ trình 3 ngày: hiểu dự án đến tận từng dòng code

*Bắt đầu tối 2026-12-08. Mỗi bài là một file `learn/baiN_*.md` kèm bài tập. Bài sau được sinh khi bạn học xong bài trước.*

## Thầy sẽ hỏi 3 loại câu

| Loại | Ví dụ | Cần có |
|---|---|---|
| **A. Câu chuyện** | "Em làm gì? Kết quả? Vì sao chương 4 tốt hơn chương 2?" | Nắm số liệu từng chương và lý do |
| **B. Chỉ code** | "Reward tính ở đâu? State gồm gì? Prefill nằm ở dòng nào?" | Mở đúng file, đúng hàm trong vòng 30 giây |
| **C. Cơ chế** | "Nếu bỏ `truncated` thì sao? Vì sao λ chạm trần?" | Hiểu code chạy thế nào, không chỉ biết nó ở đâu |

## Phạm vi: chỉ học "đường đi chính"

Repo có hơn 100 file Python, nhưng câu chuyện chỉ đi qua khoảng 20 file. Đừng đọc những file khác.

| Mức | File | Vì sao |
|---|---|---|
| **Học kỹ, đọc từng dòng** | `sims/corrected/smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py` (hàm `compute_reward`) | Reward, tức mục tiêu của RL |
| | `rlstudy/core.py`, `rlstudy/env.py` | Giao diện RL: state, action, reward |
| | `rlstudy/train_sb3.py`, `rlstudy/story_sac.py` | SAC, Lagrangian (Ch3), prefill (Ch4) |
| | `rlstudy/evaluate.py`, `rlstudy/traingap.py`, `rlstudy/story.py` (`CHAPTERS`, `DECISION_RULES`) | Cách chấm và cách đọc kết quả |
| | `kaggle/e2e/e2e_sac.py`, `e2e_train.py`, `e2e_policy.py` | SAC tự viết bằng PyTorch, train trên Kaggle |
| | `runs/alexft/root/skynet/nets.py`, `base.py`, `env.py`, `skynet_train.py` | PPO residual của Alex (Ch5, Ch6) |
| | `rl/alexft_train.py`, `rl/alexft_eval.py` | Phần mình thêm cho Ch5, Ch6 |
| **Đọc lướt** (biết nó làm gì, không cần từng dòng) | `sims/corrected/smart_buildings/baselines/pid_plus.py` (pid_water) | Rule nền của câu chuyện SAC |
| | `rl/sbenv.py` (`_make_env`, `ComponentTap`) | Nạp simulator, tách comfort/năng lượng/carbon |
| | `kaggle/stage_alexft.py`, `kaggle/build_e2e_notebook.py` | Đóng gói notebook |
| | `rlstudy/report.py`, `rlstudy/fig_traingap.py` | Chỉ để vẽ hình |
| **Bỏ qua** | `sbx/*`, `policies/ctrl_x*`, `policies/ext_*`, `rl/mbrl*`, `rl/es_*`, `paper/*` | Công cụ, hoặc các nhánh không nằm trong câu chuyện |

## Lịch học

Mỗi buổi gồm **đọc** (file:dòng), **bài tập**, rồi **câu hỏi tự kiểm**. Chỉ học tiếp khi trả lời được ít nhất 80% câu tự kiểm mà không cần nhìn đáp án.

| Buổi | Bài | Nội dung | Thời gian |
|---|---|---|---|
| **Tối nay** | **Bài 1: Bài toán và giao diện RL** | Cuộc thi, reward (code), simulator, pid_water, 18 feature, u, môi trường Gymnasium. Lần theo một bước từ u đến reward | 2.5–3 giờ |
| Ngày 1 sáng | Bài 2: SAC từ lý thuyết đến code | Actor-critic, entropy, replay buffer, target network, truncation và bootstrap. `train_sb3.py` từng tham số. Đọc `progress.csv` | 3 giờ |
| Ngày 1 chiều | Bài 3: Chấm điểm và Chương 1–2 | So cặp với base, EVAL6, luật viết trước. Ch1 thất bại thế nào, Ch2 đổi dữ liệu (`resample_days`). Giả thuyết H1, H2, H3 và `traingap.py` | 3 giờ |
| Ngày 1 tối | Ôn Ngày 1 | 20 câu vấn đáp; chạy bài tập có mô phỏng nếu máy rảnh | 1.5 giờ |
| Ngày 2 sáng | Bài 4: Chương 3–4 | SAC-Lagrangian (`story_sac.py`): λ, ngân sách, vì sao λ bão hòa. Prefill: vì sao bắt đầu từ rule giúp nhiều nhất | 3 giờ |
| Ngày 2 chiều | Bài 5: Pipeline Kaggle end-to-end | Gateway của cuộc thi, notebook A (train) và B (nộp), SAC tự viết. Kiểm "trùng bit" | 3 giờ |
| Ngày 2 tối | Bài 6a: PPO tối thiểu | Clip, GAE, on-policy so với off-policy | 1.5 giờ |
| Ngày 3 sáng | Bài 6b: Residual PPO của Alex và Chương 5 | Mạng theo từng thiết bị, floor + residual, latch. Fine-tune của mình, chấm EVAL6/b8, đóng gói sb10 | 3 giờ |
| Ngày 3 chiều | Bài 7: Chương 6 và hướng tiếp | ApexFloor, reward so cặp, E1/E1b âm và vì sao. Kết quả chẩn đoán của Gemini (nếu đã có). Hình kết luận "RL đóng góp theo độ mạnh của base" | 3 giờ |
| Ngày 3 tối | Bài 8: Tổng ôn vấn đáp | 40 câu thầy có thể hỏi, kèm đáp án ngắn và dòng code. Diễn tập 1 lệnh chạy thật trước thầy | 2 giờ |

## Sợi chỉ xuyên suốt (thuộc lòng trước khi vào phòng)

> Một thuật toán RL chuẩn (SAC) đặt ở tầng giám sát trên rule pid_water. Mỗi chương đổi đúng một thứ.
> - **Ch1** SAC nguyên bản: −80%.
> - **Ch2** dữ liệu đa dạng: −74%, vì thiếu dữ liệu chưa phải vấn đề.
> - **Ch3** ràng buộc comfort: −87%, vì λ bão hòa.
> - **Ch4** bắt đầu từ rule: **−12%**, bước tiến lớn nhất.
>
> Chẩn đoán: agent giải được bài train (+24%) nhưng thua ở tòa lạ, tức là **khác biệt tòa nhà (H3)**.
> - **Ch5** kiểm H3 trên agent mạnh hơn (PPO của Alex, fine-tune thêm tòa nhà đa dạng): lần đầu RL hơn rule trên tòa lạ (+4.3% trên EVAL6, +5.6% trên b8; LB 0.01105 so với 0.01109).
> - **Ch6** đặt RL lên rule mạnh nhất (ApexCrown): âm (−2.8%, rồi −0.2% khi dùng reward so cặp).
>
> **Kết luận: RL đóng góp tùy chỗ hở của rule nền và tùy việc nó bắt đầu từ đâu, hơn là tùy thuật toán.**

## Quy ước khi đọc tài liệu

- Link dạng `../rlstudy/core.py#L46` mở đúng dòng trong VS Code. Ctrl+Click ở chế độ preview (Ctrl+Shift+V).
- Số dòng đúng với code ngày 2026-12-08. Nếu ai đó sửa file sau ngày này, tìm theo tên hàm.
- Điểm số: **càng thấp càng tốt**. "% so với base": dương = tốt hơn base.
- Lệnh Python luôn dùng venv và chạy từ thư mục `sb26-stop-heating`:
  `C:\Users\admin\Documents\sb2026\.venv\Scripts\python.exe`
