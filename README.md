# Residual RL và cải tiến luật cho NeurIPS 2026 Smart Buildings Challenge

Nhóm KTV: Nguyễn Thế Trường (24021651), Đặng Quang Vinh (24021675), Nguyễn Nam Khánh (24021531). Đồ án môn Machine Learning.

Báo cáo: [`report/report_en.pdf`](report/report_en.pdf), nguồn LaTeX ở `report/report_en.tex`.

## Thí nghiệm, theo đúng thứ tự trong báo cáo

| # | Thư mục | Thí nghiệm | Mục báo cáo | Kết quả chính |
|---|---|---|---|---|
| 1 | [`experiments/1_sac_pid`](experiments/1_sac_pid) | SAC → `pid_water` | 2.1 | thua −78% trên tòa held-out (dù thắng +32% trên train): lỗi do đổi tòa nhà |
| 2 | [`experiments/2_why_rl_fails`](experiments/2_why_rl_fails) | PPO → `ApexCrown`, oracle CMA-ES | 2.2 | tách lỗi thành H − E − Δ: trên `ApexCrown` H ≈ 0 |
| 3 | [`experiments/3_ugrsac_pid`](experiments/3_ugrsac_pid) | **UGR-SAC → `pid_water`** | 2.3 | **+18.4% (12/12) / +52.1% (9/10)**, thắng luật trên LB (`sb15`) |
| 4 | [`experiments/4_ugrsac_stronger`](experiments/4_ugrsac_stronger) | UGR-SAC → `wu`, HBD | 2.4–2.5 | trên luật mạnh RL chỉ bằng luật bên dưới (−0.05% / +0.02%) |
| 5 | [`experiments/5_hbd_rule`](experiments/5_hbd_rule) | HBD → `sb12` … `sb21` | 3 | 0.00946 → **0.00934** (`sb19`) |
| 6 | [`experiments/6_submission_sb19`](experiments/6_submission_sb19) | bản nộp `sb19` | 3.4 | notebook Kaggle chạy từ trên xuống |

Mỗi thư mục có `README.md` (câu hỏi, bảng số liệu khớp với báo cáo, file code, lệnh chạy lại) và `results/` (bản sao các file tóm tắt của lần chạy: config, kết quả chấm, CSV, hình).

## Code (thư viện dùng chung, giữ nguyên chỗ để không vỡ import)

| Thư mục | Nội dung |
|---|---|
| `rlstudy/` | Phần 1: giao diện residual, môi trường, SAC thuần, UGR-SAC, oracle, script chạy và vẽ hình |
| `rl/` | môi trường gốc (`sbenv`), residual PPO (Alex Chilton) và các thăm dò trên `ApexCrown` |
| `policies/` | mọi bộ điều khiển: `pid_water`/`wu`/`ApexCrown`/HBD công khai (`ext_*`), và `sb17`–`sb21` (`hbd_super*.py`) |
| `sbx/` | bộ chạy mô phỏng song song (`sbx.evalrun`), danh sách kịch bản, bản vá simulator |
| `cenv/` | bước mô phỏng viết bằng C, trùng từng bit với bản Python (dùng cho `--cenv`) |
| `kaggle/` | script đóng gói notebook nộp Kaggle (`build_*.py`); notebook sinh ra nằm ở `kaggle/build/` |
| `ext/` | code công khai của bên thứ ba (residual PPO của Alex Chilton, Apache-2.0) |
| `data/`, `sims/` | dữ liệu thời tiết bổ sung; cây simulator (không commit, dựng lại bằng `sbx/make_sims.sh`) |
| `runs/` | đầu ra gốc của mọi lần chạy (có checkpoint). Các script ghi thẳng vào đây |
| `learn/` | bài học tự học của nhóm |
| `archive/` | những thứ không dùng trong báo cáo, xem `archive/README.md` |

Chạy mọi lệnh từ thư mục gốc repo bằng Python của `sb2026/.venv` (`..\..\.venv\Scripts\python.exe`).

## Ghi công

Repo này phát triển từ repo công khai *Stop Heating an Empty Building* của Semyon Morev (Apache-2.0; README gốc ở `archive/README_upstream.md`, giấy phép ở `LICENSE` và `NOTICE`). Code công khai được dùng:
- Heat-Balance Dispatch (nmindui);
- lớp weather-regime (elreyleon);
- `TransferPolicy` (Daniel Wu);
- `ApexCrown`;
- residual PPO và `zt_off_all` (Alex Chilton).

Chi tiết xem báo cáo, đoạn *Credits*.
