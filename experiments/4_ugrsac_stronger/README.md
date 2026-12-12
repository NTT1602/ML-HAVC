# 4. UGR-SAC → luật mạnh hơn (wu, HBD): RL hết đất (báo cáo Mục 2.4–2.5)

**Câu hỏi.** UGR-SAC thắng lớn trên luật yếu `pid_water`. Trên các luật mạnh, tức các luật quyết định leaderboard, nó có còn giúp không?

**Kết quả (Bảng 4 của báo cáo; 7 ngày held-out, % so với chính base của từng hàng).**

| Base | RL đặt lên trên | EVAL6 | b8 | Trong `results/` |
|---|---|---|---|---|
| `zt_off_all` | residual PPO công khai + 64 tòa từ generator thứ hai | +4.3% | +5.6% | `zt_off_all_residual_ppo/` |
| `wu` | SAC thuần, dời dải ±4 K | −18.0% | −13.7% | `wu_sac_s0` |
| `wu` | UGR-SAC, dời dải ±4 K | −5.5% | −4.4% | `wu_ugr_s0` |
| `ApexCrown` | residual PPO, thưởng so cặp | −0.2% | −0.6% | xem `../2_why_rl_fails` |
| `sb13` (HBD) | SAC trên 3 núm comfort (`sb14`, LB 0.00954) | −0.95% | −0.67% | `ch7_hbd_comfort_knobs_sb14/` |
| `sb13` (HBD) | UGR-SAC trên 3 núm năng lượng (`sb16`, LB 0.00950 = base) | −0.05% | +0.02% | `ch8_hbd_energy_knobs_sb16/`, `hbde_ugr_s0` |

Các mốc base (u = 0) nằm trong `ref_*.json`, bảng gộp trong `base_ladder.csv`, hình trong `fig_dir1_base_ladder.png`.

**Kết luận.** Lợi ích co lại theo độ mạnh của base. Trên luật mạnh, RL chỉ bằng được luật bên dưới. Thêm nữa, một vòng UGR-SAC mất 1–2.5 giờ, còn sửa một chỗ trong luật chỉ mất vài phút. Vì vậy ba tuần cuối nhóm chuyển sang cải tiến luật trực tiếp (thí nghiệm 5).

## Code

| File | Vai trò |
|---|---|
| `rlstudy/dir1_runner.py` | các stage `wu_s0`, `wusac_s0`, `hbde_s0` |
| `rlstudy/train_sb3.py` | SAC trên núm HBD (chương 7 và 8; script chạy nằm trong `results/ch7_*/run_ch7.sh`, `results/ch8_*/run_ch8.sh`) |
| `rlstudy/knob_oracle.py`, `rlstudy/knob_activity.py` | kiểm tra headroom và mức độ hoạt động của núm HBD |
| `policies/rl_hbd_knobs.py`, `kaggle/export_hbd_knob_actor.py` | xuất actor ra bản nộp `sb14`/`sb16` |
| `kaggle/build_hbde_ugr_packaged.py` | notebook `sb16` |
| `rl/alexft_train.py`, `rl/alexft_eval.py` | residual PPO trên `zt_off_all` |

## Lệnh chạy lại

```powershell
python -u -m rlstudy.dir1_runner --stages wu_s0,wusac_s0,hbde_s0 --n-envs 4 --eval-workers 4
python -u -m rlstudy.dir1_runner --report-only
python -u rl/alexft_train.py --run ft_ourgen --steps 500000 --workers 6
```

Kết quả gốc nằm ở `runs/rlstudy/dir1_ugr/`, `runs/rlstudy/ch7_hbdknobs/`, `runs/rlstudy/ch8_energyknobs/` và `runs/alexft/`.
