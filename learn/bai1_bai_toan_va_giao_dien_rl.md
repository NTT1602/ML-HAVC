# Bài 1: Bài toán và giao diện RL, từ simulator đến (state, action, reward)

*Thời lượng khoảng 2.5–3 giờ. Mở file này bằng preview của VS Code (Ctrl+Shift+V). Ctrl+Click vào link để nhảy tới đúng dòng code.*

## Mục tiêu

Học xong bài này, bạn tự trả lời được, **và chỉ được dòng code**, cho 6 câu sau:

1. Một episode của cuộc thi là gì, điểm được tính thế nào.
2. Reward gồm những phần nào; vì sao comfort bị phạt nặng.
3. Simulator đưa cho bộ điều khiển cái gì và nhận lại cái gì. Vì sao mình **không** cho RL điều khiển trực tiếp.
4. pid_water (rule nền) làm gì.
5. Giao diện RL của mình: state = 18 feature, action = u ∈ [−1, 1]³ mỗi giờ, reward = 100 × reward trung bình. Vì sao u = 0 cho ra đúng pid_water.
6. Lần theo một lời gọi `env.step(u)` từ đầu đến cuối.

**Thứ tự học:** đọc mục 0–6, chạy bài tập ở mục 8, rồi tự kiểm ở mục 9. Mỗi mục dài 15–30 phút.

---

## 0. Bức tranh tổng

```
                        mỗi GIỜ một lần                                mỗi 5 PHÚT một lần (12 lần / giờ)
   ┌──────────────┐   u = (u0,u1,u2)   ┌───────────────────────┐   ~100 lệnh thiết bị   ┌──────────────────────┐
   │  Agent RL    │ ─────────────────► │  pid_water + residual │ ─────────────────────► │  Simulator sbsim     │
   │  (SAC)       │                    │  (PIDResidual)        │                        │  (tòa nhà + thời tiết)│
   └──────────────┘                    └───────────────────────┘                        └──────────────────────┘
          ▲  18 feature (Featurizer)                 ▲  observation (vài trăm số)                 │
          └──────────────────────────────────────────┴────────────────────────────────────────────┤
          ▲  reward = 100 × trung bình 12 reward 5 phút                                             │
          └──────────────────────────── ComponentTap tách comfort / năng lượng / carbon ◄────────────┘
```

Ý chính:
- RL **không** điều khiển van, quạt hay lò hơi. Nó chỉ chỉnh **3 núm** của một bộ điều khiển có sẵn, mỗi giờ một lần.
- Bộ điều khiển có sẵn (pid_water) biến 3 núm đó thành mọi lệnh thiết bị.
- Đây là "vị trí B: tầng giám sát" trong bản đồ của [LO_TRINH_NGHIEN_CUU.md](../rlstudy/LO_TRINH_NGHIEN_CUU.md).

---

## 1. Cuộc thi và điểm số (15 phút)

- Mỗi **kịch bản** (scenario) = một **tòa nhà** × một **dải thời tiết 30 ngày**.
  - Ví dụ: `building_train_1/atlanta_2`, bắt đầu `2023-03-05 06:00`. Xem [config.gin dòng 253](../sims/corrected/smart_buildings/training_scenarios/building_train_1/atlanta_2/config.gin#L253).
- Mỗi bước dài 5 phút (`time_step_sec = 300`, [dòng 250](../sims/corrected/smart_buildings/training_scenarios/building_train_1/atlanta_2/config.gin#L250)). Một ngày có 288 bước; 30 ngày có 8640 bước. Trong code: [core.py dòng 41–43](../rlstudy/core.py#L41).
- **Điểm = trung bình của (−reward) qua mọi bước. Càng thấp càng tốt.**
- Bài nộp được chấm trên **tòa nhà và thời tiết chưa thấy**. Vì vậy đây là bài toán **tổng quát hóa**, không phải tối ưu một môi trường cố định.
- Để thử nghiệm nhanh, mình chấm **7 ngày đầu** thay vì 30 ngày. 7 ngày đã gồm cả cuối tuần và ngày làm việc. Cuộc thi cũng bắt đầu từ ngày 0, nên 7 ngày đầu chính là phần đầu của bài chấm thật.

**Các tập kịch bản** (thư mục [`sims/corrected/smart_buildings/training_scenarios/`](../sims/corrected/smart_buildings/training_scenarios)):

| Tập | Gồm | Dùng để |
|---|---|---|
| `dev30` | `building_train_{1,2,4,5,7,8}` × 5 thời tiết = 30 kịch bản (dữ liệu công khai của cuộc thi) | Train |
| `gen_train` | `building_gen_000..015`, 16 tòa do **mình sinh** × 4 thời tiết = 64 kịch bản | Train |
| `gen_hold` | `building_hold_000..007`, 8 tòa mình sinh | **Không bao giờ train** |
| **EVAL6** | 6 kịch bản lấy từ `gen_hold`: fairbanks ×2, minneapolis ×2, singapore, phoenix ([core.py dòng 60–65](../rlstudy/core.py#L60)) | Chấm held-out |

Tòa nhà mình sinh bằng [sbx/make_pool.py](../sbx/make_pool.py). Vật liệu vỏ nhà (độ dẫn nhiệt, khối lượng riêng, nhiệt dung) được bốc ngẫu nhiên kiểu Latin hypercube; danh sách đầy đủ ở [sbx/pools/manifest.json](../sbx/pools/manifest.json).

> **Thầy hỏi:** "Train và test có tách nhau không?"
> Có. Môi trường train loại EVAL6 và mọi `gen_hold` ngay khi khởi tạo: [env.py dòng 45–47](../rlstudy/env.py#L45).

---

## 2. Reward: đọc code (30 phút, quan trọng nhất của bài)

Reward được tính trong [setpoint_energy_carbon_regret.py](../sims/corrected/smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py), hàm `compute_reward` ([dòng 185](../sims/corrected/smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py#L185)). Trọng số đặt trong config: [config.gin dòng 299–301](../sims/corrected/smart_buildings/training_scenarios/building_train_1/atlanta_2/config.gin#L299).

**Công thức** ([dòng 333–343](../sims/corrected/smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py#L333)):

```
reward = (0.6·P − 0.2·E − 0.2·C) / (0.6 + 0.2 + 0.2)      (tổng trọng số = 1)
```

**P: comfort, viết dưới dạng "năng suất bị mất" (regret, ≤ 0).**
- Với mỗi zone ([base_setpoint_energy_carbon_reward.py dòng 105–116](../sims/corrected/smart_buildings/smart_control/reward/base_setpoint_energy_carbon_reward.py#L105)):
  ```python
  deviation = max(0, T_zone − cooling_setpoint, heating_setpoint − T_zone)   # lệch ra ngoài dải, K
  shortfall = deviation / 5                if deviation <= 5      # tuyến tính
            = 1 + ((deviation − 5) / 5)²   nếu deviation > 5      # bình phương, KHÔNG có trần
  productivity = 300 $/người·giờ × (1 − shortfall) × số người × thời gian
  ```
- Cộng mọi zone, rồi chuẩn hóa ([dòng 216–221](../sims/corrected/smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py#L216)). Kết quả: **P = −(shortfall trung bình, có trọng số theo số người)**.
- **Không có người thì P = 0.** Ban đêm và cuối tuần, comfort không bị chấm.
- Dải comfort mà reward dùng là **setpoint của chính tòa nhà**:
  - ban ngày 294–297 K (20.9–23.9 °C), ban đêm 289–298 K;
  - ngày làm việc tính từ 6h đến 19h ([config.gin dòng 124–129](../sims/corrected/smart_buildings/training_scenarios/building_train_1/atlanta_2/config.gin#L124)).

  RL có dịch dải mà *bộ điều khiển* nhắm tới thì cũng **không** dịch được dải mà *reward* chấm.

**E: chi phí năng lượng, chuẩn hóa về [0, 1].**
- E = (tiền điện + tiền gas) / (tiền điện + tiền gas ở công suất tối đa).
- Giá điện đổi theo giờ, 16–20 c/kWh ([electricity_energy_cost.py dòng 50](../sims/corrected/smart_buildings/smart_control/reward/electricity_energy_cost.py#L50)); giá gas đổi theo tháng.

**C: carbon, chuẩn hóa cùng cách.** Carbon của điện đổi theo giờ, 88–105 g/kWh ([dòng 17](../sims/corrected/smart_buildings/smart_control/reward/electricity_energy_cost.py#L17)). Carbon của gas không đổi.

**Hệ quả cho RL** (thầy rất hay hỏi phần này):
1. Phạt comfort **đến muộn**. Cắt sưởi thì tiết kiệm ngay; phòng nguội dần trong 2–6 giờ, và chỉ bị phạt khi có người.
2. Phạt comfort **thưa**: chỉ khi có người *và* nhiệt độ ra ngoài dải. Năng lượng và carbon thì **dày**, có ở mọi bước.
3. Phạt comfort **không có trần**. Lệch 10 K mất 200% năng suất, lệch 15 K mất 500%. Lệch lớn là thảm họa.
4. Với pid_water trên EVAL6, comfort chiếm **66%** điểm phạt (bài tập B).

**Tách 3 thành phần mà không phải tính lại reward:** [rl/sbenv.py `ComponentTap` dòng 117–139](../rl/sbenv.py#L117).
- Nó bọc hàm `compute_reward` của môi trường và giữ lại `response` của mỗi bước.
- Sau đó đọc ra `0.6·P`, `−0.2·E`, `−0.2·C`. Ba số này cộng lại đúng bằng reward (bài tập C kiểm điều này).

---

## 3. Simulator: bộ điều khiển thấy gì, ra lệnh gì (20 phút)

**Nạp một kịch bản:** [rl/sbenv.py `_make_env` dòng 142–165](../rl/sbenv.py#L142).

```python
env  = evaluate.load_hybrid_environment(config_path)         # đọc config.gin, dựng tòa nhà + thời tiết
meta = evaluate.create_building_meta_data(env, scenario_dir)  # tên các trường quan sát, dải comfort, ...
return env, meta, env.action_spec(), evaluate
```

- Code này là bản sao cách cuộc thi tự nạp kịch bản (module `evaluate` của starter kit), nên điểm tính ở máy giống cách chấm chính thức.
- **Mỗi lần nạp tốn khoảng 19 giây. Mô phỏng 1 ngày tốn khoảng 22 giây.** Hai con số này giải thích nhiều lựa chọn thiết kế về sau.

**Observation:** một vector **vài trăm số**. Độ dài khác nhau giữa các tòa, vì có nhiều zone thì có nhiều cảm biến. Gồm:
- nhiệt độ từng zone (`*_zone_air_temperature_sensor`), setpoint;
- cảm biến của AHU (bộ xử lý không khí);
- nhiệt độ nước nóng (`hws_supply_water_temperature_sensor`), nhiệt độ ngoài trời;
- giờ trong ngày (`hod_sin/cos`), thứ trong tuần (`dow_sin/cos`);
- chế độ comfort hiện tại và sắp tới, số người.

**Action:** một dict gồm `continuous_action` (nhiệt độ gió cấp, áp suất, % mở van gió của từng zone, % van gia nhiệt, setpoint nước nóng…) và `discrete_action` (bật/tắt AHU, bơm). Tòa `building_train_1` có 97 lệnh. Tòa lớn như `building_gen_000` (84 zone, 9 AHU) có vài trăm lệnh.

**Vì sao không cho RL ra lệnh trực tiếp?**
- Số chiều lớn, lại khác nhau giữa các tòa. Một mạng không dùng chung được cho tòa nhà lạ.
- Khám phá ngẫu nhiên trên 100 van thì phá comfort ngay.
- Mô phỏng đắt (mục trên), nên không đủ mẫu.

⇒ Mình dùng **giao diện giám sát**: một rule lo phần thiết bị, RL chỉ chỉnh vài núm.

---

## 4. pid_water: rule nền của câu chuyện SAC (20 phút, đọc lướt)

File [pid_plus.py](../sims/corrected/smart_buildings/baselines/pid_plus.py) của starter kit. Đọc docstring đầu file ([dòng 1–37](../sims/corrected/smart_buildings/baselines/pid_plus.py#L1)): nó là một chuỗi kế thừa, mỗi lớp thêm một ý:

```
pid → PIDWorstZonePolicy → PIDEconomizerPolicy → PIDProportionalReheatPolicy → PIDWaterResetPolicy ("pid_water")
```

`get_action` ([dòng 184–](../sims/corrected/smart_buildings/baselines/pid_plus.py#L184)) làm việc theo trình tự:
1. **Chọn dải** ([dòng 189–191](../sims/corrected/smart_buildings/baselines/pid_plus.py#L189)): ngày làm việc từ 6h đến 19h thì dùng `comfort_temp_window`; ngoài giờ thì dùng `eco_temp_window`, dải rộng hơn để tiết kiệm.
2. **Mỗi AHU** chạy một vòng PID trên sai số của **zone tệ nhất** so với dải đó: Kp·e + Ki·∫e + Kd·Δe ra nhiệt độ gió cấp và áp suất. Nếu mọi zone đã trong dải thì AHU nghỉ.
3. **Mỗi zone:** van gió mở theo độ lệch, van gia nhiệt bật khi zone lạnh.
4. **Nước nóng** (`PIDWaterResetPolicy`, [dòng 516–](../sims/corrected/smart_buildings/baselines/pid_plus.py#L516)): nhiệt độ nước đặt theo *mức thiếu nhiệt trung bình* của các zone, lấy lớn hơn với mức "AHU đã chạy hết sức chưa" (`_water_fraction`, [dòng 545](../sims/corrected/smart_buildings/baselines/pid_plus.py#L545)).

**Điều cần nhớ:** pid_water được điều khiển bởi **một dải nhiệt độ (low, high)** và **một mức nước nóng**. Ba thứ này là ba "núm" mà RL sẽ dịch.

> Điểm pid_water trên EVAL6 (7 ngày): **0.06391**. Bản tốt nhất trên leaderboard khoảng 0.008–0.010. Vì vậy pid_water còn **rất nhiều chỗ hở**, nên được chọn làm nền cho câu chuyện SAC.

---

## 5. Giao diện RL: đọc kỹ `rlstudy/core.py` (40 phút)

### 5.1 Action: u ∈ [−1, 1]³

[core.py dòng 46–49](../rlstudy/core.py#L46):
```python
LOW_K, HIGH_K, WATER_K = 4.0, 4.0, 10.0      # u = ±1 nghĩa là dịch ±4 K, ±4 K, ±10 K
MIN_GAP_K = 0.5                              # mép trên luôn cao hơn mép dưới ít nhất 0.5 K
```

| u | Dịch cái gì | Biên độ |
|---|---|---|
| u[0] | mép **dưới** của dải mà pid_water sưởi tới | ±4 K |
| u[1] | mép **trên** (luôn ≥ mép dưới + 0.5 K) | ±4 K |
| u[2] | setpoint **nước nóng**, chỉ khi lò đang chạy | ±10 K |

**Cài đặt:** class `PIDResidual`, [dòng 134–161](../rlstudy/core.py#L134). Đọc kỹ từng dòng:
- `set_u` ([dòng 137–138](../rlstudy/core.py#L137)) chỉ cắt u về [−1, 1], nhân với thang (4, 4, 10) rồi lưu lại.
- `get_action`:
  - **[dòng 142–143](../rlstudy/core.py#L142): nếu u = 0 thì gọi thẳng pid_water.** Đây là lý do "u = 0 trùng từng bit với pid_water". Không có phép tính nào chen vào.
  - [dòng 144–154](../rlstudy/core.py#L144): tạm dịch cả `comfort_temp_window` lẫn `eco_temp_window`, gọi pid_water, rồi **trả lại dải cũ** trong `finally`. Như vậy pid_water không biết mình bị dịch dải, và lỗi giữa chừng cũng không làm hỏng trạng thái.
  - [dòng 155–160](../rlstudy/core.py#L155): cộng u[2]·10 K vào nước nóng. Lệnh nước dùng thang [−1, 1] ứng với 310–350 K, nên phải đổi sang K, cộng, cắt, rồi đổi lại. Chỉ cộng khi lò đang chạy (`c[i] > −1`).
- **Các base khác** (Wu, CtrlX, ApexCrown) dùng chung mixin `_WuResidual` ([dòng 101–128](../rlstudy/core.py#L101)) với cùng ý tưởng. `base_class` ([dòng 166–177](../rlstudy/core.py#L166)) ghép mixin vào class gốc bằng `type(...)`, nên không sửa một dòng nào của rule gốc.

### 5.2 State: 18 feature không phụ thuộc kích thước tòa nhà

Danh sách ở [dòng 51–55](../rlstudy/core.py#L51). Công thức ở `Featurizer.__call__`, [dòng 221–244](../rlstudy/core.py#L221):

| # | Feature | Công thức (dòng 237–243) | Ý nghĩa |
|---|---|---|---|
| 0–1 | hour_sin, hour_cos | sin, cos(2π·giờ/24) | Giờ trong ngày, mã hóa vòng tròn để 23h nằm cạnh 0h |
| 2 | workday | 1 nếu thứ 2–6 | |
| 3–4 | comfort_now, comfort_soon | lấy từ observation | Đang hoặc sắp tới giờ comfort |
| 5 | to_start_frac | ((6 − giờ) mod 24)/24 | Còn bao lâu tới giờ làm việc, để sưởi trước |
| 6 | occupied | số người > 0 | |
| 7 | outside_T | (T_ngoài − 283.15)/15 | 0 ứng với 10 °C |
| 8–9 | gap_low_mean, gap_low_min | (T_zone − mép dưới)/3, trung bình và nhỏ nhất | Âm là zone lạnh hơn mép dưới |
| 10–11 | gap_high_mean, gap_high_max | (T_zone − mép trên)/3 | Dương là zone nóng hơn mép trên |
| 12–13 | frac_below_low, frac_above_high | tỷ lệ zone ngoài dải | |
| 14 | water_T | (T_nước − 330)/20 | |
| 15–17 | prev_u | u của giờ trước | Cho agent biết nó vừa làm gì |

**Vì sao không phụ thuộc kích thước?** Mọi thông tin về zone đều được **gộp** (trung bình, nhỏ nhất, lớn nhất, tỷ lệ). Tòa 10 zone hay 84 zone đều ra đúng 18 số. Nhờ vậy một mạng dùng được cho mọi tòa.

> **Ghi nhớ cho Bài 3:** 18 feature này **không cho agent biết đang ở loại tòa nhà nào** (mất nhiệt nhanh hay chậm, lò mạnh hay yếu). Đây chính là gốc của giả thuyết H3 ở Chương 2.

Hàm phụ:
- `_native` ([dòng 202–210](../rlstudy/core.py#L202)): một số cảm biến trả về giá trị đã chuẩn hóa, một số trả về Kelvin thật. Hàm đoán theo khoảng 150–450 K, rồi đổi ngược theo mean/std có trong `meta`.
- `hour` ([dòng 216–219](../rlstudy/core.py#L216)): tính giờ bằng `atan2(sin, cos)`.

### 5.3 Một giờ quyết định: `Building.hour`

[dòng 269–287](../rlstudy/core.py#L269):
```python
self.policy.set_u(u)                          # đặt 3 núm cho cả giờ
for _ in range(12):                           # 12 bước 5 phút
    act = self.ev.validate_action(self.ev.get_policy_action(self.policy, self.obs), self.spec)
    self.obs, r, term, trunc, _ = self.env.step(act)
    c, e, k = self.tap.read()                 # comfort, năng lượng, carbon của bước này
    R += r; C += c; E += e; K += k
```
- `get_policy_action` và `validate_action` là **hàm của chính cuộc thi** ([evaluate.py dòng 503, 512](../sims/corrected/smart_buildings/evaluate.py#L503)). Mình đi đúng đường mà gateway chấm bài đi.
- **u được giữ nguyên trong 12 bước** (giữ hành động, "action repeat"). Agent ra 1 quyết định mỗi giờ: ít quyết định hơn, mỗi quyết định có tác dụng rõ hơn.

### 5.4 Chạy cả một episode để chấm: `run_episode`

[dòng 290–313](../rlstudy/core.py#L290). Vòng lặp: lấy feature → `agent(f)` ra u (u = 0 nếu `agent is None`) → `hour(u)` → cộng dồn. Điểm = `−tổng reward / số bước` ([dòng 310](../rlstudy/core.py#L310)), đúng định nghĩa điểm của cuộc thi. Với `record=True`, hàm lưu u, feature và reward **của từng giờ**. Bài tập C đọc chính dữ liệu này.

---

## 6. Môi trường Gymnasium: `rlstudy/env.py` (30 phút)

Đây là lớp mà SAC (stable-baselines3) nói chuyện trực tiếp. Toàn file chỉ 93 dòng, hãy đọc **hết**: [env.py](../rlstudy/env.py).

| Thành phần | Dòng | Giá trị |
|---|---|---|
| `observation_space` | [48](../rlstudy/env.py#L48) | Box(−20, 20, (18,)) |
| `action_space` | [49–50](../rlstudy/env.py#L49) | Box(−1, 1, (3,)); bản rời rạc 27 hành động dùng cho DQN |
| reward | [79](../rlstudy/env.py#L79) | `100 × R / n`, tức điểm ×100 đổi dấu. pid_water khoảng −6, CtrlX khoảng −0.6 |
| độ dài episode | [30](../rlstudy/env.py#L30), [81](../rlstudy/env.py#L81) | 24 quyết định (1 ngày), kết thúc bằng **truncated**, không phải terminated |
| γ (trong SAC) | [train_sb3.py dòng 39](../rlstudy/train_sb3.py#L39) | 0.97 mỗi giờ, tầm nhìn khoảng 1/(1−γ) ≈ 33 giờ |

**`truncated` khác `terminated` thế nào?** (thầy rất hay hỏi)
- `terminated = True` nghĩa là "thế giới kết thúc", giá trị trạng thái sau đó là 0.
- `truncated = True` nghĩa là "mình cắt cho tiện, thế giới vẫn chạy tiếp". SAC vẫn **bootstrap**, tức target = r + γ·V(s′).
- Tòa nhà không "kết thúc" sau 24 giờ; ngày mai phòng vẫn lạnh. Nếu dùng `terminated`, agent sẽ học rằng cắt sưởi lúc 23h là miễn phí. Vì vậy [dòng 80–81](../rlstudy/env.py#L80) đặt `terminated = False` luôn.

**Phát kịch bản: v1 (Chương 1) và v2 (Chương 2)**
- `reset` ([dòng 66–72](../rlstudy/env.py#L66)) **không** nạp tòa mới mỗi episode, vì nạp mất 19 s. Nó chạy tiếp tòa đang có; chỉ nạp tòa mới khi `_used_up()` ([dòng 61–64](../rlstudy/env.py#L61)).
- **v1** (`resample_days=None`): chạy liền một kịch bản hết 30 ngày rồi mới đổi. Với 8000 quyết định, agent chỉ thấy khoảng 11 kịch bản, 82% là Phoenix/Singapore. Đây là "chẩn đoán dữ liệu" của Chương 1.
- **v2** (`resample_days=2`): cứ 2 ngày lại bốc **kịch bản và ngày bắt đầu** ngẫu nhiên ([dòng 55–59](../rlstudy/env.py#L55)), nên thấy khoảng 166 cửa sổ khác nhau. Đây là **thay đổi duy nhất của Chương 2**.
- `make_env_fn` ([dòng 87–93](../rlstudy/env.py#L87)) tạo môi trường trong tiến trình con. SB3 chạy 2 môi trường song song (`SubprocVecEnv`), vì mô phỏng chậm.

### Tóm tắt MDP (thuộc lòng)

| | |
|---|---|
| **S** | 18 feature (mục 5.2), tính lại mỗi giờ |
| **A** | u ∈ [−1, 1]³: dịch mép dưới / mép trên dải nhiệt ±4 K, nước nóng ±10 K; giữ trong 1 giờ |
| **R** | 100 × trung bình của (0.6·P − 0.2·E − 0.2·C) trong 12 bước |
| **Chuyển trạng thái** | simulator sbsim + pid_water (agent không biết mô hình) |
| **γ** | 0.97 mỗi giờ |
| **Episode** | 24 giờ, truncated (vẫn bootstrap) |
| **Mốc so sánh** | u = 0 ≡ pid_water, trùng từng bit |

---

## 7. Lần theo một `env.step(u)` từ đầu đến cuối (10 phút, tự làm)

Giả sử SAC trả về `u = [−0.5, 0, 0.2]`. Hãy tự lần theo chuỗi dưới đây, Ctrl+Click từng link:

1. [env.py:74 `step`](../rlstudy/env.py#L74) → [dòng 76](../rlstudy/env.py#L76) gọi `self.b.hour(u)`.
2. [core.py:271](../rlstudy/core.py#L271): cắt u, rồi [dòng 272](../rlstudy/core.py#L272) `set_u` → [core.py:138](../rlstudy/core.py#L138) lưu `d = (−2 K, 0, +2 K)`.
3. 12 lần lặp: [core.py:278](../rlstudy/core.py#L278) → `PIDResidual.get_action` ([core.py:140](../rlstudy/core.py#L140)):
   - dải ngày (294, 297) K thành (292, 297);
   - pid_water tính mọi lệnh với dải mới;
   - nước nóng +2 K nếu lò đang chạy.
4. [core.py:279](../rlstudy/core.py#L279): simulator chạy 5 phút, trả về reward → [core.py:280](../rlstudy/core.py#L280): ComponentTap tách ra 3 phần.
5. [env.py:78–79](../rlstudy/env.py#L78): tính 18 feature mới; reward = 100 × R/12.
6. [env.py:81](../rlstudy/env.py#L81): hết 24 giờ hoặc hết cửa sổ thì `truncated = True`.

**Câu hỏi:** dải đã bị hạ 2 K, nhưng reward vẫn chấm theo dải gốc 294–297 K (mục 2). Điều gì xảy ra với P nếu zone được giữ ở đúng 292.5 K lúc có người? *(Đáp: lệch 1.5 K, nên shortfall = 0.3, mất 30% năng suất.)*

---

## 8. Bài tập

### Bài tập A–C: không cần simulator, chạy được ngay (vài giây)

```powershell
C:\Users\admin\Documents\sb2026\.venv\Scripts\python.exe learn/bai1_baitap.py
```

| Phần | Làm gì | Hình |
|---|---|---|
| A | Chép đúng công thức shortfall của cuộc thi, in bảng và vẽ đường cong | `learn/out/bai1_A_shortfall.png` |
| B | Tách điểm 7 ngày của pid_water trên EVAL6 thành comfort / năng lượng / carbon | `learn/out/bai1_B_pid_thanh_phan.png` |
| C | Giải mã một giờ của SAC Chương 1 trên tòa lạ Fairbanks: 18 feature ra đơn vị thật, u ra Kelvin, kiểm reward | (in ra màn hình) |

![Phạt comfort](out/bai1_A_shortfall.png)
![pid_water theo thành phần](out/bai1_B_pid_thanh_phan.png)

**Kết quả phần C** (trích):
- Trưa thứ Hai, có người, ngoài trời khoảng 0 °C.
- 84% zone đã dưới mép dải: trung bình lệch 3.7 K, zone lạnh nhất lệch 10.8 K.
- Vậy mà SAC chọn u = [−0.99, −0.56, −0.98]: **hạ mép dưới 4 K và hạ nước nóng 10 K**, tức là cắt sưởi.
- Reward giờ đó là −5.55; trong đó comfort chiếm −5.02.

Đây là hình ảnh thu nhỏ của Chương 1, mà Bài 3 sẽ giải thích.

**Tự làm thêm** (sửa trong `learn/bai1_baitap.py`):
1. Trong `part_c`, đổi `i = 30` thành `i = 2` (2h sáng Chủ nhật). Phạt comfort còn không? Vì sao?
2. Đổi `sid` sang `building_hold_007/singapore_g1`. SAC có còn hạ mép dưới không? Ở Singapore thì có hại gì không?

### Bài tập D: cần simulator, chạy khi máy rảnh (khoảng 1.1 GB RAM, 3–5 phút)

```powershell
C:\Users\admin\Documents\sb2026\.venv\Scripts\python.exe learn/bai1_baitap.py --sim
```

Chạy pid_water 1 ngày trên `building_train_1/fairbanks_1`, so sánh u = 0 với u = [−1, 0, 0]. Đoán trước kết quả rồi mới chạy:
- Thành phần nào giảm, thành phần nào tăng?
- Ngày đầu là Chủ nhật. Điều đó ảnh hưởng gì?

⚠️ Tối nay máy đang chạy thí nghiệm oracle của Gemini, RAM chỉ còn khoảng 0.6 GB trống. **Để bài D sang lúc máy rảnh.**

---

## 9. Câu hỏi tự kiểm

Trả lời thành tiếng, rồi mới mở đáp án. Đạt từ 12/15 thì sang Bài 2.

<details><summary>1. Điểm của cuộc thi là gì? Cao hay thấp là tốt?</summary>
Trung bình của −reward qua mọi bước 5 phút (core.py dòng 310). Thấp là tốt.</details>

<details><summary>2. Ba thành phần của reward và trọng số của chúng?</summary>
Comfort (productivity regret) 0.6, chi phí năng lượng 0.2, carbon 0.2 (config.gin dòng 299–301). Công thức ở setpoint_energy_carbon_regret.py dòng 333–343.</details>

<details><summary>3. Lệch 1 K và lệch 10 K bị phạt bao nhiêu? Vì sao bình phương mà không có trần?</summary>
Lệch 1 K: shortfall 0.2. Lệch 10 K: 1 + 1² = 2. Không có trần để phân biệt "hơi khó chịu" với "không dùng được". Nếu có trần, một policy bỏ mặc comfort vẫn có thể ghi điểm tốt (docstring của file reward giải thích điều này).</details>

<details><summary>4. Ban đêm không có người thì comfort bị phạt bao nhiêu? Hệ quả cho RL?</summary>
0 (dòng 216–221). Cắt sưởi ban đêm được lợi năng lượng ngay, còn phạt chỉ đến khi sáng có người, tức là trễ vài giờ. Đây là bài toán gán công trạng theo thời gian, và là cám dỗ "cắt sưởi" của agent.</details>

<details><summary>5. RL dịch dải nhiệt thì dải mà reward dùng có đổi không?</summary>
Không. Reward chấm theo setpoint của tòa nhà (heating/cooling setpoint trong RewardInfo). RL chỉ đổi dải mà pid_water nhắm tới.</details>

<details><summary>6. Vì sao không cho RL điều khiển trực tiếp ~100 van?</summary>
Số chiều lớn và khác nhau giữa các tòa (không dùng chung được); khám phá phá comfort; mô phỏng đắt nên thiếu mẫu. Vì vậy dùng tầng giám sát: 3 núm trên một rule.</details>

<details><summary>7. u[0], u[1], u[2] nghĩa là gì, biên độ bao nhiêu? Ở dòng nào?</summary>
Dịch mép dưới ±4 K, mép trên ±4 K (luôn ≥ mép dưới + 0.5 K), nước nóng ±10 K khi lò chạy. core.py dòng 46–48, cài đặt ở dòng 134–161.</details>

<details><summary>8. Chứng minh u = 0 cho ra đúng pid_water.</summary>
core.py dòng 142–143: nếu d toàn 0 thì `return super().get_action(obs)`, gọi thẳng pid_water, không có phép tính nào khác. Kiểm bằng chạy song song 24 giờ: trùng từng bit.</details>

<details><summary>9. Vì sao `get_action` dùng try/finally?</summary>
Để trả lại dải gốc cho pid_water ngay cả khi có lỗi. Dải bị dịch chỉ tồn tại trong một lần gọi, không rò sang bước sau.</details>

<details><summary>10. Kể 18 feature theo nhóm. Vì sao chúng không phụ thuộc kích thước tòa nhà?</summary>
Thời gian (giờ sin/cos, ngày làm việc, comfort now/soon, thời gian tới giờ làm, có người); thời tiết (T ngoài); trạng thái zone (gap low mean/min, gap high mean/max, tỷ lệ zone dưới/trên dải); nước nóng; u giờ trước. Mọi thông tin zone đều được gộp (mean/min/max/tỷ lệ).</details>

<details><summary>11. Feature nào cho agent biết "tòa nhà này mất nhiệt nhanh"? Hệ quả?</summary>
Không có feature nào. Agent không phân biệt được tòa dễ với tòa khó, nên học một luật chung cho mọi tòa. Đây là gốc của H3 (Bài 3).</details>

<details><summary>12. Vì sao 1 quyết định mỗi giờ mà không phải mỗi 5 phút?</summary>
Nhiệt có quán tính, nên đổi mỗi 5 phút ít tác dụng. Ít quyết định thì mỗi quyết định có ảnh hưởng rõ hơn và horizon ngắn hơn (24 thay vì 288 bước mỗi ngày). Mô phỏng đắt nên cần ít quyết định.</details>

<details><summary>13. Vì sao episode kết thúc bằng truncated mà không phải terminated?</summary>
Tòa nhà vẫn tồn tại sau 24 giờ. Truncated thì SAC vẫn bootstrap V(s′). Nếu dùng terminated, cắt sưởi cuối ngày trông như miễn phí (env.py dòng 80–81).</details>

<details><summary>14. Khác nhau giữa v1 và v2 của môi trường? Ở dòng nào?</summary>
v1 chạy liền một kịch bản 30 ngày, nên thấy ít kịch bản và lệch về khí hậu nóng. v2 (`resample_days=2`) cứ 2 ngày bốc kịch bản + ngày bắt đầu ngẫu nhiên (env.py dòng 55–59, 61–64). v2 là thay đổi duy nhất của Chương 2.</details>

<details><summary>15. Reward mà SAC thấy có thang thế nào? Vì sao nhân 100?</summary>
100 × reward trung bình mỗi bước của giờ đó (env.py dòng 79). pid_water khoảng −6, CtrlX khoảng −0.6. Nhân 100 để reward có độ lớn cỡ 1–10, hợp với mạng neural và hệ số entropy tự động của SAC. Reward gốc chỉ cỡ 0.01.</details>

---

## Chuẩn bị cho Bài 2 (SAC)

Ôn trước một vài khái niệm: policy, value function Q(s, a), Bellman target r + γ·Q(s′, a′), replay buffer. Bài 2 sẽ đi từ các khái niệm này tới từng tham số trong [rlstudy/train_sb3.py dòng 31–43](../rlstudy/train_sb3.py#L31).
