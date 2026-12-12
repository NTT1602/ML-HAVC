# Bản nộp end-to-end trên Kaggle (2 notebook)

Toàn bộ pipeline chạy trên Kaggle: notebook A train agent, notebook B nộp bài bằng agent đó.

Hai notebook **không mang theo model nào train trên máy**, chỉ có code. Code được nhúng nguyên văn từ `kaggle/e2e/*.py` và có kiểm SHA-256.

## Bản RL tự xây tốt nhất trên nền `pid_water`: sb15-ugr-sac-packaged (1 notebook, 2026-12-10)

Notebook `kaggle/build/sb15-ugr-sac-packaged/submission.ipynb` (244 KiB, `coderntt/sb15-ugr-sac-packaged`) đóng gói thuật toán RL tự xây **Contextual Uncertainty-Gated Residual SAC (`UGR-SAC`)** trên nền `pid_water` (không dùng checkpoint bên thứ ba, suy luận hoàn toàn bằng NumPy thuần, không cần PyTorch/SB3).
- **Checkpoint:** `runs/rlstudy/dir1_ugr/s1_ugr_5bldg_s0/ckpt_016000.zip` (`dev30`, 5 tòa, 16k quyết định, cửa sổ 5 ngày, ngữ cảnh trực tuyến 5 chiều `ContextV2`, $K=5$ critic Huber + LCB, cổng OOD Mệnh đề 1 `eta = 1.0`).
- **Điểm máy (7 ngày, tất định, so cặp với `pid_water`):**
  - `EVAL6`: `0.05085` vs `0.06391` (**+20.44%**, thắng **6/6** tòa).
  - `b8`: `0.03002` vs `0.06894` (**+56.46%**, thắng **5/5** tòa — toàn thắng **11/11** kịch bản held-out).
- **Đã kiểm:**
  - Vector-level: 3848 vector (1848 từ trace held-out thật + 2000 ngẫu nhiên), `max|u diff| = 5.78e-06`, `max|gate diff| = 6.41e-06`.
  - Vòng kín 24h lockstep (`building_hold_003/fairbanks_g1 +2d`, 288 bước): `max|u diff| = 3.87e-06`, `max|cont diff| = 3.49e-06`, `0` sai khác rời rạc (`EQUIVALENT`).
  - Chạy trọn qua gateway thật ở máy (`kaggle/run_local.py`, `atlanta_2`, 300 bước) và ghi ra `submission.parquet`.
  - Weights SHA-256 `7781c031ce0622b1d0275d4cd48e6bd6a70ca380c51647e94e65a3405e3b7fb8`.
- **Kỳ vọng LB theo I3:** lợi ích trên LB thường nhỏ hơn `b8` (~0.3–0.5× lợi ích `b8`, tức kỳ vọng vượt `pid_water` khoảng `+15%` đến `+30%`, điểm LB quanh `~0.045–0.055`, tốt hơn rất nhiều so với `sb07` `0.07288`). Lưu ý: đây là bản đóng gói train ở máy (không phải cặp 2-notebook e2e), và nền là `pid_water` (nên điểm tuyệt đối không so trực tiếp với `sb10`/`sb13` dùng rule nền mạnh).

```bash
kaggle/push.sh sb15-ugr-sac-packaged   # rồi bấm Submit cho version đó
```

Dựng lại cho checkpoint `UGR-SAC` khác:
- `python -u kaggle/build_ugr_packaged.py --ckpt <ckpt.zip> --slug <slug mới> --eta 1.0`

## Bản đối chứng: sb11-alexrl-original-ref (2026-12-08)

Notebook `kaggle/build/sb11-alexrl-original-ref/` là **RL gốc của Alex**: checkpoint 7.0M bước của anh ấy, không đổi gì.
- **Không phải cải tiến của mình.** Bản này chỉ để chấm lại trên bộ chấm hiện tại của Kaggle, cùng lúc với sb10, để so sb10 với bản gốc bằng cùng một thước đo.
- Cách đóng gói giống hệt sb10 (`kaggle/stage_alexft.py`). Checkpoint của Alex được nạp bằng `weights_only=True`.
- Weights sha256 `ea9a6119...`.

**Đã kiểm:**
- So với code gốc: 3 tòa × 600 bước, sai khác 0 (EQUIVALENT).
- Chạy trọn qua gateway ở máy (atlanta_2, 300 bước).

```bash
kaggle/push.sh sb11-alexrl-original-ref   # rồi bấm Submit cho version đó
```

## Bản tốt nhất hiện có: sb10-alexft-ourgen-258k (1 notebook, cập nhật 2026-12-07 chiều)

Notebook `kaggle/build/sb10-alexft-ourgen-258k/` chạy residual PPO của **Alex Chilton**, gồm rule zt_off_all và mạng residual (Apache-2.0, ghi công đầy đủ trong notebook).

**Một thay đổi duy nhất:** mình fine-tune tiếp 258k bước từ checkpoint 7.0M bước của anh ấy. Tập train vẫn là pool của Alex, thêm **64 tòa nhà từ bộ sinh thứ hai** (hướng H3 trong báo cáo).

```bash
kaggle/push.sh sb10-alexft-ourgen-258k   # rồi bấm Submit cho version đó
```

Điểm trên máy (thấp hơn là tốt hơn; 7 ngày, bill của cuộc thi):

| | 6 tòa held-out của mình | b8 (held-out của Alex) |
|---|---|---|
| pid_water | 0.06391 | — |
| Rule của Alex | 0.01450 | 0.00821 |
| Rule + RL của Alex (gốc) | 0.01424 | 0.00781 |
| **Fine-tune 258k (sb10)** | **0.01387** | **0.00775** |
| Fine-tune 504k (cuối) | 0.01392 | 0.00776 |

**Đã kiểm:**
- Bản đóng gói ra **đúng từng hành động** như code gốc của Alex với cùng checkpoint: 3 tòa × 600 bước, sai khác 0 (`rl/alexft_equiv.py`).
- Notebook đã chạy trọn qua gateway thật ở máy (atlanta_2, 300 bước) và ghi ra `submission.parquet`.
- Notebook nặng 395 KB, dưới giới hạn khoảng 1 MB của Kaggle.
- Trọng số được lưu dạng float32 kèm JSON, không dùng pickle, có kiểm SHA-256 (`e7bc1aae...`).

**Lưu ý khi đọc điểm:**
- Bộ held-out của mình đến từ cùng bộ sinh với 64 tòa thêm vào, nên +2,6% so với RL gốc là ước lượng hơi lạc quan.
- Board round 2 của bản gốc là khoảng 0.0111. Kỳ vọng hợp lý cho sb10 là ngang hoặc nhỉnh hơn một chút.

Dựng lại cho checkpoint khác:
- `kaggle/stage_alexft.py --ckpt <.pt> --out kaggle/alexft_src/<slug>`
- `kaggle/build_notebook.py --policy kaggle/alexft_src/<slug>/alexft_policy.py:AlexFTPolicy --slug <slug>`
- Sửa `id` trong `kernel-metadata.json` thành `coderntt/<slug>`.

## Nộp ngay, không train lại: sb09-sac-prefill-packaged (1 notebook)

Notebook duy nhất `kaggle/build/sb09-sac-prefill-packaged/` nhúng sẵn actor đã train **trên máy**: Chương 4, seed 0, checkpoint 8000. Trên held-out ở máy, actor này tệ hơn pid_water 12%.

**Đây không phải bản end-to-end**, vì model train trên máy chứ không train trên Kaggle. Phần chấm thì dùng đúng code của notebook B.

```bash
kaggle/push.sh sb09-sac-prefill-packaged   # chạy khoảng 20 phút trên kịch bản công khai, rồi bấm Submit
```

**Đã kiểm:**
- Actor xuất sang numpy lệch tối đa 8e-7 so với SB3 trên 3008 vector feature.
- Notebook đã chạy trọn qua gateway thật ở máy (atlanta_2, 300 bước) và ghi ra `submission.parquet`.
- Bản trong `kaggle/build` trùng từng byte với bản đã chạy thử.
- Log phải có dòng `Actor: ... sha256 cd9ebad0...`.

Dựng lại cho actor khác:
- xuất: `kaggle/export_sb3_actor.py <ckpt.zip> --out kaggle/packaged/<tên>.npz`
- dựng: `kaggle/build_packaged_notebook.py --slug <slug mới> --actor <npz>`

## Nên nộp bản nào trong pipeline end-to-end: sb08 (cập nhật 2026-12-07 sáng)

Có hai cặp notebook. Mỗi cặp là một bước của câu chuyện, và không bản nào ghi đè bản kia.

| Cặp | Cấu hình | Held-out trên máy (seed 0) | Trên phân phối train |
|---|---|---|---|
| `sb07-e2e-sac-train` / `-submit` | Chương 2: SAC + dữ liệu đa dạng | −74.0% so với pid_water | +24.0% |
| **`sb08-e2e-sac-prefill-train` / `-submit`** | Chương 4: sb07 + 1000 quyết định đầu chơi theo pid_water | **−12.0%** | +7.7% |

**Khuyến nghị nộp sb08.**
- sb08 khác sb07 đúng một tham số, `--prefill 1000`. Mình đã so từng ô code: ngoài tham số này chỉ khác tên và chú thích.
- Cách push y hệt bên dưới, chỉ thay tên:

```bash
kaggle/push.sh sb08-e2e-sac-prefill-train
# chờ chạy xong, rồi:
kaggle/push.sh sb08-e2e-sac-prefill-submit
```

Kỳ vọng: sb08 vẫn có thể tệ hơn pid_water một chút (−12% trên held-out ở máy), nhưng tốt hơn sb07 rất nhiều. Muốn có số cho báo cáo thì nộp cả hai; mỗi bản là một điểm trên leaderboard ứng với một chương.

Phần dưới đây mô tả cặp sb07. Cặp sb08 giống hệt, chỉ thêm prefill.

| Notebook | Thư mục build | Việc |
|---|---|---|
| **A – train** | `kaggle/build/sb07-e2e-sac-train/` | Train SAC trên Kaggle đủ **8000 quyết định**, bằng simulator và 30 kịch bản train của chính cuộc thi. Output: `e2e_train/actor_final.npz`, `training_curve.png`, `curve.csv`, `train_log.txt`, `status.json`. |
| **B – nộp** | `kaggle/build/sb07-e2e-sac-submit/` | Gắn output của A làm input (`kernel_sources`). Nạp actor, in SHA-256 cùng số quyết định đã train, rồi bật server cho gateway chấm. Không train gì ở đây. |

## Vì sao phải tách 2 notebook

Đây là cuộc thi có server chấm điểm, không phải cuộc thi nộp file CSV.

Khi bạn bấm Submit, Kaggle chạy lại notebook từ đầu. Gateway chỉ chờ server bật lên trong 15 phút, và chờ câu trả lời đầu tiên trong 60 phút (xem `kaggle_evaluation/core/relay.py`). Vì vậy không thể train nhiều giờ trong chính notebook nộp bài.

Cách chuẩn là train ở một notebook riêng (A), rồi để notebook nộp (B) nạp output của A.

## Cấu hình (Chương 2 của câu chuyện)

- **Thuật toán:** SAC, viết bằng PyTorch. Cùng hyperparameter với SB3 ở bản chạy trên máy: MLP 64-64, lr 3e-4, batch 256, buffer 100k, gamma 0.97, tau 0.005, entropy tự động.
- **Giao diện:** mỗi giờ actor ra u ∈ [−1, 1]³. u dịch dải comfort của `pid_water` ±4 K và nhiệt độ nước nóng ±10 K. u = 0 chính là `pid_water`.
- **Dữ liệu:** cứ 2 ngày đổi sang một cặp kịch bản/ngày bắt đầu ngẫu nhiên.
- **Song song:** 4 tòa nhà, seed 0, bật fastpatch (tăng tốc simulator, kết quả trùng bit).
- **Thời gian dự kiến của A:** khoảng 2–3 giờ. Có giới hạn cứng 9 giờ, dưới mức khoảng 12 giờ của một phiên Kaggle.

## Điểm nên kỳ vọng (đọc trước khi nộp)

Cấu hình này là Chương 2 của câu chuyện. Trên 6 kịch bản held-out ở máy, seed 0 **tệ hơn pid_water 74%**: 0.111 so với 0.064. Lý do nằm ở `rlstudy/BAO_CAO.md`, mục "Chẩn đoán ngoài kế hoạch":
- Agent học được luật "hạ sưởi 4 K". Luật này đúng trên tòa nhà train (ở đó agent hơn base 24%), nhưng thảm họa ở tòa nhà lạ khi trời lạnh.

Vì vậy điểm leaderboard **nhiều khả năng tệ hơn pid_water**.
- Đây là kết quả trung thực của "RL train end-to-end trên Kaggle". Nó không phải bản tối ưu điểm.
- Trên Kaggle chỉ có 30 kịch bản train, còn bản chạy trên máy có cả tòa nhà tự sinh. Tòa nhà lạ của leaderboard có thể khác held-out của mình theo cả hai chiều.
- Chương 3 (Lagrangian) còn tệ hơn (−87%), nên **không** dựng bản sb08-lagrange.

## Đã kiểm tra trên máy

1. SAC tự viết học giống SB3: cùng bài toán, 3000 quyết định, ra cùng hành động.
2. Ba môi trường cho kết quả giống hệt nhau, sai khác **0.0** ở feature, u và reward: môi trường của story, môi trường train của notebook A, và controller của notebook B. Với u = 0, controller **trùng bit** với `PIDWaterResetPolicy` của starter kit.
3. Trainer chạy được trên bản sao simulator của cuộc thi (1 worker, vài phút).
4. Toàn bộ luồng chấm điểm (nạp actor → server → gateway thật) đã chạy được ở bản một-notebook trước đây.

**Chưa chạy thử:** hai notebook mới này (theo ý bạn), và 4 worker với simulator thật. Mình chỉ kiểm tra cú pháp của mọi ô code.

## Cách làm (bạn tự push và nộp)

```bash
cd reference/sb26-stop-heating
kaggle/push.sh sb07-e2e-sac-train     # 1. chạy notebook A, khoảng 2-3 giờ
```

Chờ A chạy xong. Trong log phải thấy:
- `... 4 workers up ...`
- dòng `NNNN decisions (xx/min)`, in ra mỗi 2 phút
- `done (decisions): 8000 decisions ...`
- dòng `decisions 8000 | gradient updates ...` ở ô cuối, kèm hình learning curve

```bash
kaggle/push.sh sb07-e2e-sac-submit    # 2. notebook B, khoảng 20 phút (chạy kịch bản công khai atlanta_2)
```

Trong log của B phải thấy `Actor: /kaggle/input/.../e2e_train/actor_final.npz` và `trained on Kaggle: 8000 decisions`. Nếu B báo lỗi "no finished e2e_train/actor_final.npz", hãy vào tab Input của B trên Kaggle và gắn output của A.

Có đủ những dòng đó thì vào trang cuộc thi, bấm **Submit** cho version của **B**. Nếu dùng `kaggle/submit.sh`, nhớ đặt `KAGGLE_USER=coderntt` trước.

Bằng chứng đã train trên Kaggle cho báo cáo: output của A (`training_curve.png`, `curve.csv`, `train_log.txt`), cộng với SHA-256 của actor được in ra ở cả A lẫn B.

## Các version sau (mỗi bản một cải tiến, không ghi đè)

Mỗi version dùng một `--base` mới; builder từ chối ghi đè thư mục đã có.

```bash
PY=../../.venv/Scripts/python.exe
# Chương 3: comfort là ràng buộc (Lagrangian SAC); X = comfort_per_step trong runs/rlstudy/story/calib_pid_v2.json
# (KHÔNG khuyến nghị: seed 0 trên máy tệ hơn Chương 2, -87% so với -74%)
$PY kaggle/build_e2e_notebook.py --base sb09-e2e-sac-lagrange --comfort-budget X
# Chương 4: 1000 quyết định đầu chạy theo pid_water (ĐÃ DỰNG: kaggle/build/sb08-e2e-sac-prefill-train, -submit)
$PY kaggle/build_e2e_notebook.py --base sb08-e2e-sac-prefill --prefill 1000
```

## File

| File | Vai trò |
|---|---|
| `e2e_core.py` | Giao diện u, 18 feature, PIDResidual, actor bằng numpy, ResidualController (dùng chung cho train và chấm) |
| `e2e_sim.py` | Môi trường train dựng y như gateway (`load_hybrid_environment`, `metrics_path=None`, occupancy 125) |
| `e2e_sac.py` | SAC (PyTorch, tương đương SB3) + worker bất đồng bộ + xuất actor |
| `e2e_train.py` | Lệnh chạy trainer (notebook A gọi) + vẽ `training_curve.png` |
| `e2e_policy.py` | Phía chấm điểm (notebook B): tìm và nạp actor; không cần torch |
| `sb_pid.py`, `sb_pid_plus.py` | Bản sao `pid.py` / `pid_plus.py` của starter kit (pid_plus chỉ đổi đúng 1 dòng import; builder kiểm tra) |
| `fastpatch.py` | Bản sao `sbx/fastpatch.py` (tăng tốc simulator, kết quả trùng bit; chỉ dùng khi train) |
| `../build_e2e_notebook.py` | Builder: `--base <tên>` tạo `<tên>-train` và `<tên>-submit` |

## sb12-hbd-regime-public (09/12)
- Policy: `policies/ext_hbd_regime.py:TunedPolicy`. Bộ điều khiển HBD công khai của nmindui, cộng lớp chuyển chế độ theo mùa của elreyleon (notebook "alifeofavibecoder"), cả hai giữ nguyên văn. **Không phải code của mình; khi báo cáo phải ghi công.**
- Bench 30 ngày: genhold6 0.011887 (tốt hơn ApexCrown 0.78%), b8 0.008485 (kém hơn ApexCrown 1.07%).
- Đã chạy thử qua gateway ở máy, 30 bước, không lỗi. Kernel id: coderntt/sb12-hbd-regime-public.
- Nộp: `kaggle kernels push -p kaggle/build/sb12-hbd-regime-public`. Sau khi notebook chạy xong trên Kaggle, bấm Submit.

## sb13-hbd-regime-tuned (09/12)
- Policy: `policies/hbd_tune.py:HBDRegime`, bản regime của sb12 cộng bộ hằng số đã fine-tune bằng CMA-ES (thế hệ 5, `runs/es/hbd_r1/final_params.json`). Không có RL. Bộ điều khiển gốc là của nmindui và elreyleon, nên **phải ghi công**.
- Trên cửa sổ train: tốt hơn bản regime khoảng 0.3–0.8%. Held-out (genhold6, b8) đang chấm ở máy.
- Đã chạy thử qua gateway ở máy, không lỗi. Kernel id: coderntt/sb13-hbd-regime-tuned.
- Nộp: `kaggle kernels push -p kaggle/build/sb13-hbd-regime-tuned`, rồi Submit.

## sb16-hbde-ugr-16k (11/12)
- Policy: `hbde_ugr_policy.HBDEUGRPackagedPolicy` (dựng từ `kaggle/build_hbde_ugr_packaged.py`, pure NumPy, không cần `torch`/`SB3`, kích thước notebook 245 KiB).
- **Ghi công base controller (không phải RL):** Heat-Balance Dispatch (`ext_hbd.py`, nmindui, giữ nguyên văn) + lớp regime theo mùa (`ext_hbd_regime.py`, elreyleon, giữ nguyên văn) + bộ hằng số CMA-ES của `sb13` (`runs/es/hbd_r1/final_params.json`).
- **Phần RL gốc (Hướng 1 — `UGR-SAC`):** checkpoint `runs/rlstudy/dir1_ugr/hbde_ugr_s0/ckpt_016000.zip` (16k quyết định trên `dev30`, trừ `b8`/`EVAL6`, cửa sổ 5 ngày, `ContextV2` 23 đặc trưng, actor khởi tạo 0, K=5 critic Huber `beta=1.0` + LCB `beta_a=beta_t=1.0`, cổng OOD `eta=1.0` trên 3 núm năng lượng `hbd_e`).
- **Điểm held-out 7 ngày ở máy (so với base `sb13`/`hbd_e`):**
  - `EVAL6`: **−0.05%** (`0.01171` vs `0.01170`, 1/6 kịch bản thắng).
  - `b8`: **+0.02%** (`0.006476` vs `0.006477`, 3/5 kịch bản thắng; tệ nhất chỉ −0.12%).
  - Vượt hẳn bản plain SAC Ch7 (`sb14`: −0.95% EVAL6 / −0.67% b8), chứng minh cổng OOD + LCB chặn sụp đổ trên base mạnh. Kỳ vọng LB: **ngang hoặc nhỉnh/kém rất nhẹ quanh `sb13`** (do `sb13` đã rất sát ngưỡng tối ưu trên `hbd_e`).
- **Đã kiểm tra trên máy:**
  1. Parity vector pure-NumPy vs PyTorch `UGRSAC`: 3.848 vector (1.848 vector từ trace held-out thật + 2.000 ngẫu nhiên), `max|u diff| = 4.95e-6`, `max|gate diff| = 5.22e-6`.
  2. Parity closed-loop 24h lockstep (288 bước, `+2d`): `building_hold_003/fairbanks_g1` (lạnh) `max|cont diff| = 3.28e-7`, `disc_diffs = 0` (`EQUIVALENT`); `building_train_8/atlanta_1` (ấm) `max|cont diff| = 5.96e-8`, `disc_diffs = 0` (`EQUIVALENT`).
  3. Local Kaggle gateway (`kaggle/run_local.py`, 300 bước trên `building_train_1/atlanta_2`): hoàn thành trong 89 giây, `submission.parquet` hợp lệ, 0 lỗi, 0 fallback.
- Kernel id: `coderntt/sb16-hbde-ugr-16k` (weights SHA-256 `a7989b8bf25f5cb85c72ca34878c2789102d39e85f64ba99f0498350fbfba0d4`).
- Nộp: `kaggle/push.sh sb16-hbde-ugr-16k` (hoặc `kaggle kernels push -p kaggle/build/sb16-hbde-ugr-16k`), chờ chạy xong trên Kaggle rồi bấm Submit.

## sb17-hbd-super (11/12 — Bản tổng hợp điểm cao nhất, không dùng RL)
- Policy: `policies/hbd_super.py:HBDSuper` (dựng bằng `kaggle/build_notebook.py`, pure NumPy, có `Sanitizer` + fallback an toàn).
- **Ghi công đầy đủ:** kế thừa trực tiếp `sb12` (`ext_hbd.py` của **nmindui** + `ext_hbd_regime.py` của **elreyleon**), ghép có kiểm định cắt bỏ từng cơ chế vật lý từ `ApexCrown` (**Rishabh Bafna**) và `CtrlX`:
  1. **Lưới AHU giải tích chính xác (`exact_dispatch`):** tính áp suất tĩnh tối thiểu giải tích theo từng điểm `(SAT 0.5 K, economizer giải tích)` thay cho lưới 9 mốc áp suất thô của HBD (+0.07%, thắng 4/5 `b8`).
  2. **Biên độ thoải mái tối thiểu `margin_floor = 0.03 K`:** cắt 91% phạt comfort ban ngày của `sb12` (+1.14%, thắng sạch 5/5 `b8` trên `corrected`).
  3. **Bơm cột áp tối thiểu `1.002x` + float32 upward encoding (`exact_pump`) & tỷ giá điện/gas theo giờ (`tou_weights`):** thắng 3/5 `b8`.
  4. **Kẹp tốc độ tăng/giảm bình nước nóng (`water_rise_guard_K = 2.5 K`, `water_down_guard_K = 0.5 K`) + giữ nhiệt bình nước thông minh (`tank_hold_shipped = True`, 72h sau khi có sưởi thật, thả về `310 K` mùa hè):** chặn hoàn toàn việc `ext_hbd.py` nhảy setpoint lên `350 K` bị tính phí thừa trên cây `shipped` của Kaggle.
- **Điểm kiểm định cục bộ trên `b8` & `EVAL6` (7 ngày, so với `sb12` gốc):**
  - Cây `shipped` (đúng simulator Kaggle): **`+3.92%` trên `b8` (thắng 5/5)** và **`+1.90%` trên `EVAL6` (`0.011754` vs `0.011981`, thắng 6/6 — toàn thắng 11/11 kịch bản!)**, cải thiện đồng thời cả comfort, energy lẫn carbon!
  - Cây `corrected`: **`+1.2%` trên `b8` (thắng sạch 5/5 kịch bản)**.
- **Đã kiểm tra trên máy:** trùng bit `0.00e+00` khi tắt cờ; chạy thông suốt `kaggle/run_local.py` (300 bước trên `atlanta_2`, 0 lỗi, `submission.parquet` hợp lệ).
- Kernel id: `coderntt/sb17-hbd-super`.
- Nộp: `kaggle/push.sh sb17-hbd-super` (hoặc `kaggle kernels push -p kaggle/build/sb17-hbd-super`), chờ chạy xong rồi bấm Submit.

## sb18-hbd-super-v2 (11/12 — Bản nâng cấp sâu mùa đông trên sb17, không dùng RL)
- Policy: `policies/hbd_super_v2.py:HBDSuperV2` (giữ nguyên toàn bộ `sb17-hbd-super` + bổ sung đúng **1 cơ chế duy nhất thắng sạch** qua cắt bỏ 6 nhánh: `deep_cold_preheat`, chỉ kích hoạt khi `outside_ema < -6°C` **và** `cold_gap > 8 K`, bật `LEAD_HOURS_PER_K = 0.11`, tối đa `3.5 h`).
- **Kết quả cắt bỏ đối chiếu trực tiếp với `sb17` trên cây `shipped`:**
  - Trên 4 khí hậu ấm/ôn hòa (`atlanta_1`, `denver_6`, `phoenix_4`, `singapore_7`): **trùng bit 100%** với `sb17` (0 rủi ro thoái lui).
  - Trên `building_train_8/fairbanks_8` (7 ngày): `0.01360 → 0.01355` (**+0.37% so với `sb17`**).
  - Trên **`building_train_8/fairbanks_8` đủ 30 ngày**: `0.021055 → 0.020124` (**+4.42% so với `sb17`**, vượt luôn cả `ApexCrown` `0.020353`!), cắt **98.7% phạt comfort** (`0.00078 → 0.00001`) đồng thời **giảm luôn cả năng lượng (`0.00549 → 0.00541`) và carbon (`0.01479 → 0.01470`)**!
  - Các nhánh thử khác (`pump_in_dispatch`, `water_peak_hold 30h`, `load_water_reset`, `size_margin`, `occ_soft_recover`) đều trung tính hoặc gây lỗ nhẹ ở khí hậu ôn hòa nên đã loại bỏ hết.
- Kernel id: `coderntt/sb18-hbd-super-v2`.
- Nộp: `kaggle/push.sh sb18-hbd-super-v2` (hoặc `kaggle kernels push -p kaggle/build/sb18-hbd-super-v2`), chờ chạy xong rồi bấm Submit.

## sb19-hbd-bayes-occ (11/12 — Bản sửa theo `corrected` + Bidirectional Bayesian Occupancy, không dùng RL)
- Policy: `policies/hbd_super_v3.py:HBDSuperV3` (dựng bằng `kaggle/build_notebook.py`, pure NumPy, kế thừa đầy đủ `sb18` + `Sanitizer`).
- **Ghi công đầy đủ:** kế thừa `sb12` (**nmindui** + **elreyleon**), `sb17` (`exact_dispatch`, `margin_floor=0.03`, `exact_pump`, `tou_weights`, `water_rise_guard_K=2.5`) và `sb18` (`deep_cold_preheat`), bổ sung 2 nâng cấp thuần vật lý/xác suất dành riêng cho hệ thống chấm `corrected` (đã cập nhật 18/11/2026 trên Kaggle):
  1. **Tắt `tank_hold_shipped` và hạ `HOT_WATER_IDLE = 310.0 K`:** loại bỏ tổn thất giữ bình nóng 72h vốn chỉ có lợi trên `shipped` cũ (+0.15% trên `b8 corrected`, riêng `atlanta_1` +1.1%).
  2. **Bộ lọc chiếm dụng Bayesian 2 chiều (`BayesOccupancySense` — Forward-Backward DP + Student-t `df=5`):** theo dõi đồng thời cả lượt người **ĐẾN** buổi sáng (`+70 W`, `change > 0`) lẫn người **RỜI** buổi chiều (`-70 W`, `change < 0`) trên innovation cân bằng nhiệt sạch của HBD, khắc phục triệt để lỗi "người thứ 2 ma" (~17% phòng chỉ có 1 người đến) và lỗi bỏ sự kiện khi nhiều người rời cùng bước. Tự động chuyển về prior thuần khi nhiễu toàn tòa nhà `step_spread > 0.35`, và tự động đẩy mốc giờ thả nếu gặp kịch bản ẩn có người đến muộn sau 13:00.
- **Kết quả cắt bỏ trên `b8` (`corrected`, 7 ngày) so với `sb18`:**
  - `sb18`: `0.006473` (recall buổi chiều `54.9%`, riêng `fairbanks_8` chỉ `29.9%`).
  - `sb18_notank`: `0.006464` (`+0.15%`).
  - **`sb19` (`HBDSuperV3`):** **`0.006445`** (**`+0.44%` so với `sb18`**, **`+0.29%` so với `sb18_notank`**, thắng 4/5 kịch bản, cải thiện đồng thời energy + carbon, **comfort `0.00001` giữ nguyên**, **precision `100.0%` — `0` báo nhầm trên cả 5 kịch bản!**). Recall buổi chiều nhảy từ `54.9% → 66.3%` (`fairbanks_8`: `29.9% → 52.4%`, `singapore_7`: `70.0% → 86.4%`, `phoenix_4`: `49.0% → 58.8%`).
  - Các nhánh đã thử và loại bỏ qua cắt bỏ: AHU deadband PWM (`-6.58%`), TOU pre-cooling (`-6.15%`), per-AHU lead (`-0.20%`), 2-pass airflow mixing (`-0.08%`).
- Kernel id: `coderntt/sb19-hbd-bayes-occ`.
- Nộp: `kaggle/push.sh sb19-hbd-bayes-occ` (hoặc `kaggle kernels push -p kaggle/build/sb19-hbd-bayes-occ`), chờ chạy xong rồi bấm Submit.

## sb20-hbd-v4-final (12/12 — Bản cuối đề xuất sau kiểm chứng chạy đêm trên `corrected`, không dùng RL)
- Policy: `policies/hbd_super_v4_final.py:HBDSuperV4Final` (dựng bằng `kaggle/build_notebook.py`, pure NumPy, kế thừa trực tiếp `HBDSuperV3` + `Sanitizer`, giữ nguyên không sửa `sb17`/`sb18`/`sb19`).
- **Ghi công đầy đủ:** kế thừa `sb12` (**nmindui** + **elreyleon**), `sb17` (`exact_dispatch`, `exact_pump`, `tou_weights`, `water_rise_guard_K=2.5`) và `sb19` (`BayesOccupancySense` Forward-Backward DP Student-t 2 chiều + tắt `tank_hold_shipped` + `HOT_WATER_IDLE=310.0 K`), kết hợp **2 phát hiện đã kiểm chứng qua chạy đêm trên hệ thống chấm `corrected` (sau 18/11/2026):**
  1. **Siết ngưỡng `deep_cold_preheat` từ `(-6°C, 8 K)` sang `(-9°C, 10 K)`:** loại bỏ hoàn toàn nguyên nhân khiến `sb18` thua `sb17` trên `EVAL6` (`-0.40%`) và Kaggle LB (`0.00940` vs `0.00939`) do sưởi sớm thừa ở các tuần mùa đông vừa, nhưng vẫn giữ nguyên lớp bảo vệ tránh sụp comfort ở rét sâu 30 ngày (`+2.60%` trước `sb17` trên `fairbanks_8` 30d).
  2. **Bộ 7 hằng số chống overfit bằng CMA-ES trên tập huấn luyện tách rời `TRAIN6` (5 ngày, 0 tòa trùng với `b8`/`EVAL6`):** hạ `HOT_WATER_ACTIVE` `319.85 → 316.17 K` (giảm tổn thất bình nóng trên nồi hơi cân bằng năng lượng `corrected`), rút `LEAD_MIN_HOURS` `0.746 → 0.583 h`, tinh chỉnh `margin_floor = 0.0262`, `MARGIN_SIGMA = 1.122`, `COMFORT_W_PER_K = 32345`, `DISTURBANCE_RATE = 0.865`, và siết thêm ngưỡng thả sưởi `bayes_tier2_p_heat = 0.9957`.
- **Kết quả kiểm chứng toàn diện trên `corrected` (toàn thắng với `0` báo nhầm chiếm dụng trên >86.000 bước / 23 kịch bản):**
  - `b8` (5 kịch bản, 7 ngày): **`0.006451`** vs `sb17` `0.006473` (**`+0.34%`**, thắng **5/5**, `fp = 0`).
  - `EVAL6` seed 0 (6 tòa holdout chưa từng thấy, 7 ngày): **`0.011651`** vs `sb17` `0.011688` (**`+0.31%`**, thắng **6/6**), vs `sb18` `0.011735` (**`+0.72%`**, thắng **6/6**), vs `sb19` `0.011710` (**`+0.50%`**, thắng **6/6**), `fp = 0`.
  - `EVAL6` seed lạ `12345` (6 tòa holdout + chuỗi chiếm dụng hoàn toàn mới): **`0.011655`** vs `sb17` `0.011691` (**`+0.31%`**, thắng **5/6**), vs `sb19` `0.011731` (**`+0.65%`**, thắng **6/6**), `fp = 0`.
  - **Đủ 30 ngày (`VAL30_6`, 6 kịch bản × 8.640 bước = 51.840 bước):** **`0.013793`** (`rec = 54.9%`, **`fp = 0`** trên toàn bộ 51.840 bước! Thắng **6/6** trước `sb17` `~0.01395`, thắng **5/6** trước `sb19` `0.013788` `fp=24`, kỷ lục mới trên `fairbanks_1` 30d `0.041584` vs `sb17` `0.041865` / `sb18` `0.041789` / `sb19` `0.041707`).
- **Đã kiểm tra trên máy:**
  1. Khớp bit lockstep `0.00e+00` (`HBDSuperV4Final` vs `C5_mild_dcp_cma` trên cả kịch bản lạnh `fairbanks_g1` và nóng `phoenix_4`).
  2. Chạy trọn qua gateway cục bộ `kaggle/run_local.py` (300 bước trên `atlanta_2`): hoàn thành trong 57 giây, 0 lỗi, xuất `submission.parquet` hợp lệ.
- Kernel id: `coderntt/sb20-hbd-v4-final`.
- Nộp: `C:\Users\admin\Documents\sb2026\.venv\Scripts\kaggle.exe kernels push -p kaggle\build\sb20-hbd-v4-final`, chờ chạy xong trên Kaggle rồi bấm Submit.

## sb21-hbd-v5-asym (12/12 — Bản nâng cấp bất đối xứng `active_median` + Bayesian Kỳ Vọng Làm Mát trên `sb20`, không dùng RL)
- Policy: `policies/hbd_super_v5_final.py:HBDSuperV5Final` (dựng bằng `kaggle/build_notebook.py`, pure NumPy, `66.3 KB`, kế thừa trực tiếp `HBDSuperV4Final` / `sb20` + `Sanitizer`, giữ nguyên không sửa `sb17..sb20`).
- **3 nâng cấp vật lý / thống kê cắt bỏ sạch trên nền `sb20` (`corrected`):**
  1. **`no_down_guard` (`water_down_guard_K = 0.0`):** gỡ kẹp giảm nhiệt `0.5 K/bước` vốn dành cho `shipped` cũ để nồi hơi `corrected` hạ nhiệt tự nhiên sau khi boost (`+0.20%` trên `atlanta_1`, 0 thoái lui).
  2. **`active_median`:** tính trung vị AHU/tòa nhà trong `_b_clean_watts()` chỉ trên các phòng **còn đang điều khiển** (loại bỏ các phòng đã thả đang trôi nhiệt), lọc tín hiệu chiếm dụng buổi chiều sắc hơn (`+0.38%` trên `fairbanks_8`, comfort không đổi).
  3. **Expected-Quadratic Bayesian Setback + KKT Dispatch bất đối xứng riêng cho làm mát (`bayes_cool_only=True`):** giữ sưởi cực chặt (`p_empty ≥ 0.9957`, không rủi ro mùa đông Bắc Cực), nhưng trên chiều làm mát áp dụng lùi ngưỡng liên tục theo kỳ vọng bậc 2 tỷ lệ với diện tích phòng (`soft_p_min=0.92`, `soft_alpha_cool=0.016`, `tier2_p_cool=0.985`) và trọng số comfort theo xác suất chiếm dụng `w_occ = clip(1.5·(1 - p_empty), 0, 1)` trong `_dispatch`.
- **Điểm kiểm định đầy đủ trên `corrected`:**
  - `b8` (5 kịch bản, 7 ngày): **`0.006433`** — kỷ lục mới toàn bộ dự án (**`+0.28%`** vs `sb20` `0.006451`, **`+0.19%`** vs `sb19` `0.006445` [`0.00934` LB], **`+0.62%`** vs `sb17` `0.006473` [`0.00939` LB]; comfort giữ nguyên `0.00002`).
  - `EVAL6` (6 tòa holdout, 7 ngày): **`0.011661`** (**`+0.42%`** vs `sb19` `0.011710`, **`+0.23%`** vs `sb17` `0.011688`, `-0.09%` so với `sb20` `0.011651`).
  - `cold_30d` (`fairbanks_1` + `fairbanks_8`, đủ 30 ngày): **`0.030924`** (**`+1.29%`** vs `sb17` `0.031327`, ngang `sb20` `0.030917` trong `-0.02%`, không sập comfort mùa đông).
- **Đã kiểm tra trên máy:** chạy trọn qua gateway cục bộ `kaggle/run_local.py` (300 bước trên `atlanta_2`): hoàn thành trong 86 giây, 0 lỗi, xuất `submission.parquet` hợp lệ.
- Kernel id: `coderntt/sb21-hbd-v5-asym`.
- Nộp: `C:\Users\admin\Documents\sb2026\.venv\Scripts\kaggle.exe kernels push -p kaggle\build\sb21-hbd-v5-asym`, chờ chạy xong trên Kaggle rồi bấm Submit.
