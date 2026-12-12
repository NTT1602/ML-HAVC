# 2. Vì sao RL không giúp: ba kiểu thất bại (báo cáo Mục 2.2)

Lợi ích held-out được tách thành ba phần: G_te = H − E − Δ.
- **H** (headroom): phần còn có thể cải thiện so với luật.
- **E** (optimisation error): optimiser không tìm ra phần cải thiện đó.
- **Δ** (transfer gap): phần mất đi khi sang tòa nhà mới.

Mỗi thí nghiệm dưới đây đo một phần.

| Thí nghiệm | Đo phần nào | Kết quả | Trong `results/` |
|---|---|---|---|
| SAC thuần trên `pid_water` | Δ | thắng trên tập train, thua trên held-out (xem `../1_sac_pid`) | — |
| Residual PPO trên `ApexCrown`, 600k bước | E | vẫn thua luật 4.9% ngay trên tòa train. Biến thể thưởng so cặp với bản sao luật: −0.2% đến −0.6% | `residual_ppo_apex/` |
| Thăm dò nhiễu theo từng nhóm thiết bị | E | 92.8% chi phí khám phá nằm ở 2 nhóm air-side liên tục, 73% trong đó là phạt comfort | `noise_probe*.csv`, `fig_noise_probe.png` |
| Oracle CMA-ES trên lịch residual 24 giờ (72 số) | H | `pid_water`: +37.5%. `ApexCrown`: không ứng viên nào trong 900 ứng viên thắng luật, tức H ≈ 0 | `oracle/`, `fig_oracle_summary.png` |

## Code

| File | Vai trò |
|---|---|
| `rl/alexft_train.py`, `rl/alexft_eval.py` | train và chấm residual PPO công khai của Alex Chilton (`ext/alex_residual_rl`, Apache-2.0) |
| `rl/alexapex_overnight.py` | chạy residual PPO trên `ApexCrown` qua đêm (train, rồi chấm từng snapshot) |
| `rl/alexapex_noise_probe.py` | thăm dò nhiễu theo nhóm thiết bị (Hình 2a) |
| `rlstudy/oracle.py` | oracle CMA-ES 24 giờ (Hình 2b) |

## Lệnh chạy lại

```powershell
python -u rl/alexapex_overnight.py --steps 600000 --snap-every 150000 --workers 6 --run apex_res
python -u rl/alexapex_overnight.py --run apex_paired --steps 300000 --snap-every 100000 --reward paired --log-std -2.5 --workers 4
python -u rl/alexapex_noise_probe.py --days 2 --std 0.08 --workers 3
python -u -m rlstudy.oracle      # xem docstring trong file để biết tham số
```

Kết quả gốc nằm ở `runs/alexft/` và `runs/rlstudy/oracle/`.
