# 5. HBD → sb12 … sb21: cải tiến trực tiếp một luật mạnh (báo cáo Phần 2, Mục 3)

**Base.** Heat-Balance Dispatch (HBD, notebook công khai của nmindui) cộng lớp weather-regime (elreyleon) cho ra `sb12`, LB 0.00946.

**Phương pháp.** Mỗi phiên bản giữ nguyên lõi và thêm một nhóm cơ chế, tìm ra bằng cách đọc trace lỗi. Mỗi cơ chế nằm sau một cờ; tắt mọi cờ mới thì phiên bản đó cho ra đúng phiên bản trước, trùng từng bit. Thứ tự đánh giá: `b8` (7 ngày), rồi `EVAL6`, rồi nếu cơ chế nhắm vào thời tiết lạnh thì chạy Fairbanks 30 ngày.

| Phiên bản | Thay đổi | File policy | b8 | EVAL6 | LB | Notebook Kaggle |
|---|---|---|---|---|---|---|
| `sb12` | HBD + weather regime (công khai) | `policies/ext_hbd.py` + `policies/ext_hbd_regime.py` (`policies.hbd_tune:HBDRegime`) | 0.006556 | 0.011725 | 0.00946 | `sb12-hbd-regime-public` |
| `sb13` | CMA-ES trên 14 hằng số | `policies/hbd_tune.py` | 0.00648 | 0.01170 | 0.00950 | `sb13-hbd-regime-tuned` |
| `sb17` | sàn biên comfort 0.03 K, dispatch AHU chính xác, cột áp bơm, giá điện/gas theo giờ, hạ bồn khi rỗi | `policies/hbd_super.py` (`HBDSuper`) | 0.006473 | 0.011688 | 0.00939 | `sb17-hbd-super` |
| `sb18` | + chặn sưởi trước khi lạnh sâu (−6 °C, 8 K) | `policies/hbd_super_v2.py` (`HBDSuperV2`) | 0.006473 | 0.011735 | 0.00940 | `sb18-hbd-super-v2` |
| **`sb19` (nộp)** | + bộ lọc chiếm dụng Bayes, bỏ giữ lò 72 giờ, nước nóng khi rỗi 310 K | `policies/hbd_super_v3.py` (`HBDSuperV3`) | 0.006445 | 0.011710 | **0.00934** | `sb19-hbd-readable` (xem `../6_submission_sb19`) |
| `sb20` (không nộp) | + guard −9 °C / 10 K, 7 hằng số tune bằng CMA-ES trên kịch bản tách rời | `policies/hbd_super_v4_final.py` | 0.006451 | 0.011651 | 0.00933 | `sb20-hbd-v4-final`, `sb20-e2e-tune` + `sb20-e2e-submit` |
| `sb21` (không nộp) | + boiler coast-down, trung vị vùng hoạt động, setback Bayes chỉ khi làm mát | `policies/hbd_super_v5_final.py` | 0.006433 | 0.011661 | 0.00934 | `sb21-hbd-v5-asym` |

Lý do nộp `sb19` thay vì `sb20` nằm ở báo cáo Mục 3.4. Tóm tắt: điểm hai bản nằm trong độ phân giải của leaderboard, còn code `sb20`/`sb21` làm trong mấy giờ cuối nên chưa được kiểm tra kỹ bằng các bản trước.

**Kết quả trong `results/`.** Đây là các bench 30 ngày của các bản đầu tiên:
- `ext_hbd_genhold6`: HBD gốc.
- `ext_hbdregime_b8`, `ext_hbdregime_genhold6`: `sb12`.
- `hbd_tuned_r1_*`: `sb13`.

Số 7 ngày của `sb17`–`sb21` trong bảng lấy từ báo cáo (Bảng 4, 5, 6, 8, 9). File chấm gốc của các lần chạy đó không được lưu lại trong repo; muốn có lại thì chạy lệnh bên dưới. Nhật ký các lần nộp nằm ở `kaggle/e2e/HUONG_DAN_NOP.md`.

## Lệnh chấm một phiên bản (ví dụ `sb19` trên `b8`, 7 ngày)

```powershell
python -m sbx.evalrun --policy policies.hbd_super_v3:HBDSuperV3 --sim corrected --steps 2016 --workers 4 `
  --scenario building_train_8/atlanta_1 building_train_8/denver_6 building_train_8/fairbanks_8 building_train_8/phoenix_4 building_train_8/singapore_7 `
  --tag sb19_b8 --out experiments/5_hbd_rule/results/sb19_b8
```

Đổi `--policy` thành class của phiên bản khác: `policies.hbd_super:HBDSuper`, `policies.hbd_super_v2:HBDSuperV2`, `policies.hbd_super_v4_final:HBDSuperV4Final`, `policies.hbd_super_v5_final:HBDSuperV5Final`. Danh sách kịch bản `EVAL6` nằm ở `rlstudy/core.py`.

Tune `sb20` (CMA-ES, chọn guard, kiểm tra trên b8): `kaggle/sb20e2e/sb20_tune.py`, đóng gói bằng `kaggle/build_sb20_e2e.py`.
