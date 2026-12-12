# Residual PPO trên CtrlX (`rl/`)

Hướng dẫn này dành cho Windows PowerShell. Mọi lệnh đều chạy từ thư mục gốc `sb26-stop-heating`, tức là thư mục có sẵn `policies\`, `sbx\` và `rl\`.

`python` trong các lệnh dưới đây là Python của venv có simulator (`..\..\.venv\Scripts\python.exe` trên máy này). Python hệ thống thiếu `gin`, và khi đó trainer sẽ dừng ngay kèm thông báo lỗi.
Để chạy qua đêm có thể dùng `..\..\run_rppo_overnight.ps1`. Script này gói các bước 1 → 3 → 4 → 5 bên dưới, tự chặn máy ngủ và ghi log.

## Các file

| File | Vai trò |
|---|---|
| `policies\ctrl_x_rppo.py` | Policy `CtrlXResidual` = CtrlX + một residual `u` do mạng nhỏ (numpy) quyết định mỗi giờ. Khi `u = 0` thì policy chính là CtrlX. |
| `policies\ctrl_x_rppo_weights.py` | Trọng số của residual. Ban đầu là `WEIGHTS = None` (tức CtrlX gốc); trainer sẽ ghi đè file này khi export. |
| `rl\ppo.py` | PPO-clip + GAE viết bằng numpy, gradient tính tay. |
| `rl\sbenv.py` | Worker: dựng môi trường giống hệt `sbx/evalrun.py`, chạy warm-up bằng CtrlX rồi chạy một chunk có residual. |
| `rl\train_rppo.py` | Vòng lặp huấn luyện chạy song song, có eval ghép cặp trên `gen_hold`, checkpoint/resume và export. |
| `rl\toybuilding.py` | Toà nhà giả, chỉ dùng cho test và `--mock`. |
| `rl\test_rppo.py` | Bộ test chạy không cần simulator. |

## Các lệnh

```powershell
# 1. Test (khoảng 1 phút, không cần simulator)
python -m rl.test_rppo

# 2. Smoke test trên simulator thật (khoảng 5-10 phút): 2 iteration nhỏ, chunk dài 1 ngày
python -m rl.train_rppo --out runs/rppo_smoke --iters 2 --workers 2 --chunks 2 --chunk-days 1 --warmup-min-days 0 --warmup-max-days 0 --eval-every 1 --eval-n 2 --eval-chunk-days 1

# 3. Chạy thật (nhiều giờ). Mỗi worker cần ~1.1 GB RAM; máy 16 GB thì dùng 8.
#    --max-hours: hết giờ thì iteration cuối được eval rồi dừng gọn (sau đó học tiếp bằng --resume).
python -m rl.train_rppo --out runs/rppo --iters 40 --workers 8 --max-hours 7

# Nếu bị dừng giữa chừng: chạy lại với --resume. Lưu ý --iters là TỔNG số iteration, không phải số chạy thêm.
python -m rl.train_rppo --out runs/rppo --iters 40 --workers 8 --resume

# 4. Export bản tốt nhất (theo eval held-out) vào policies\ctrl_x_rppo_weights.py
python -m rl.train_rppo --out runs/rppo --export best

# 5. Kiểm chứng trên cả episode 30 ngày, so với CtrlX (dev30 0.00684, gen_hold 0.00472)
python -m sbx.evalrun --policy policies.ctrl_x_rppo:CtrlXResidual --set gen_hold --sim corrected --fast --workers 6 --tag my_rppo_genhold
python -m sbx.evalrun --policy policies.ctrl_x_rppo:CtrlXResidual --set dev30 --sim corrected --fast --workers 6 --tag my_rppo_dev30

# 6. Đóng gói notebook nộp Kaggle
python kaggle/build_notebook.py --policy policies/ctrl_x_rppo.py:CtrlXResidual --slug sb04-ctrlx-rppo --out kaggle/build/sb04-ctrlx-rppo
```

## Các file trong `runs\rppo\`

- `history.jsonl`: mỗi iteration một dòng, gồm score train, KL, explained variance, std, độ lớn trung bình của `u`, và kết quả eval nếu iteration đó có eval.
- `best.json`: iteration có điểm held-out tốt nhất. "% cải thiện" = (điểm trung bình của CtrlX − điểm trung bình của policy) / điểm trung bình của CtrlX, tính trên cùng các chunk. Không lấy trung bình % của từng chunk, vì chunk không có người dùng có điểm đúng bằng 0 sẽ cho ra 0/0.
  - Nếu file này không tồn tại, nghĩa là chưa có bản nào thắng CtrlX. Khi đó export sẽ ghi `WEIGHTS = None`, tức là quay về CtrlX gốc.
- `weights_itNNNN.json`: trọng số của từng bản đã được eval.
- `latest.npz`: điểm resume.
- `eval_baseline.json`: kết quả CtrlX trên các chunk eval, được tính một lần rồi dùng lại.

## Thí nghiệm cho báo cáo (E1, E2, E3)

| Thí nghiệm | Lệnh | Câu hỏi |
|---|---|---|
| E1 | `python -m rl.train_rppo --out runs/rppo ...` (đã chạy xong) | Residual PPO học bằng reward gốc |
| Chẩn đoán | `python -m rl.diagnose --out runs/diag --determinism --snr --weights runs/rppo/weights_it0005.json runs/rppo/weights_it0026.json --heldout-baseline runs/rppo/eval_baseline.json` | Simulator có tất định không? E1 thất bại vì không học được hay vì không tổng quát hoá được? Tín hiệu so với nhiễu lớn đến đâu? |
| E2 | `python -m rl.train_rppo --out runs/rppo_e2 --paired --pool-dir runs/pool --eval-baseline-from runs/rppo/eval_baseline.json ...` | Reward ghép cặp `r_policy − r_CtrlX` (cùng đoạn, cùng giờ) có giúp PPO học được không? |
| E3 | thêm `--action-mask 0,0,1` (hoặc `1,0,0`) vào lệnh E2, với `--out runs/rppo_e3` | Học ít chiều hơn, chọn theo kết quả chẩn đoán, thì có tốt hơn không? |

- `run_rppo_e2.ps1` (đặt ở thư mục `sb2026`) chạy liền một mạch: chẩn đoán → E2 → vẽ hình. Với `-SkipDiag`, script bỏ qua phần chẩn đoán và chỉ train tiếp E2.
- Vẽ hình: `python -m rl.plot_runs --runs runs/rppo runs/rppo_e2 --labels E1 E2 --diag runs/diag/diag.json --out report_figs`. Mỗi hình PNG đi kèm một file CSV chứa đúng các số dùng để vẽ.
- Hai loại "đoạn train" khác nhau:
  - `runs/pool/pool.json` cố định 94 đoạn, mỗi kịch bản train một đoạn: warm-up 1 ngày, sau đó 7 ngày.
  - `runs/pool/ctrlx_hourly.json` lưu reward theo từng giờ của CtrlX trên các đoạn đó. Mỗi đoạn chỉ cần mô phỏng một lần, sau đó `diagnose` và trainer dùng chung.
- Ý nghĩa các con số trong log E2:
  - `noisy policy vs CtrlX (train chunks)`: policy *có nhiễu khám phá* so với CtrlX, đo trên chính các đoạn của iteration đó.
  - `held-out`: so sánh policy (dùng `u` = mean) với CtrlX trên 8 đoạn của `gen_hold`, giống E1.
  - `training chunks`: so sánh tương tự nhưng trên 8 đoạn cố định của tập train. Đặt hai đường `held-out` và `training chunks` cạnh nhau là thấy được khoảng cách tổng quát hoá.

## Thí nghiệm nhỏ X1–X10 (`rl/xp.py`): vì sao residual PPO thua CtrlX

Mỗi thí nghiệm chạy 7–15 phút và xuất hình PNG kèm CSV vào `runs\xp\figs\`. Riêng `runs\xp\summary.md` gom toàn bộ số liệu.
Một "đoạn" gồm 1 ngày để CtrlX khởi động, sau đó 2 ngày làm việc có bật residual. Mỗi đoạn được so từng giờ với CtrlX chạy trên chính đoạn đó (simulator tất định).

```powershell
python -m rl.xp run X1          # mô phỏng; chạy lại thì bỏ qua những lượt đã có (runs\xp\results.jsonl)
python -m rl.xp plot X1         # vẽ hình
python -m rl.xp all             # chạy và vẽ tất cả, rồi ghi summary.md
```

| Thí nghiệm | Câu hỏi | Hình |
|---|---|---|
| X4 | PPO (E1, E2) đã học được gì? | `X4_learned_score`, `X4_learned_u` |
| X1 | Mặt reward khi giữ offset cố định trên từng chiều | `X1_landscape`, `X1_components`, `X1_by_hour` |
| X7 | Phóng to quanh u = 0: có điểm gãy không? | `X7_kink` |
| X2 | Nhiễu khám phá làm mất bao nhiêu, và vì sao PPO trôi về phía sai | `X2_noise_cost`, `X2_drift` |
| X3 | Bật offset chỉ lúc có người hoặc chỉ lúc vắng người | `X3_windows` |
| X8 | Thay vì offset, chọn tham số của CtrlX | `X8_params` |
| X5 | Trần cải thiện của không gian hành động này | `X5_headroom` |
| X6 | Các luật tốt nhất có giữ được trên held-out không? | `X6_holdout` |
| X9 | Hạ nhiệt ban đêm sâu bao nhiêu thì có lợi (train và held-out) | `X9_night_setback` |
| X10 | Các ứng viên nộp bài trên những đoạn có sưởi | `X10_candidates` |

## Các phiên bản cải tiến (mỗi phiên bản chỉ một thay đổi, không ghi đè phiên bản trước)

| Phiên bản | Thay đổi so với CtrlX | Policy | Kết quả 30 ngày |
|---|---|---|---|
| sb04-ctrlx-rppo-it26 | residual PPO E1, iteration 26 | `policies\ctrl_x_rppo.py:CtrlXResidual` | thua CtrlX (X4) |
| sb05-ctrlx-night-`<ứng viên>` | hạ cận dưới của dải khi vắng người, chỉ một thay đổi theo `runs\night\cand_<ứng viên>.json` | `policies\ctrl_x_night.py:CtrlXNight` | `results\my_night_<ứng viên>_genhold`, `..._dev30` |

Kiểm chứng qua đêm và đóng gói notebook: `..\..\run_night_submit.ps1`. Script chỉ build notebook khi ứng viên thắng CtrlX trên cả `gen_hold` lẫn `dev30`, và không tự nộp bài.
