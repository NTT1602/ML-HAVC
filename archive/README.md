# archive/

Những thứ không dùng trong báo cáo, giữ lại để tra cứu. Không có code nào đang dùng import từ đây.

| Thư mục | Là gì |
|---|---|
| `README_upstream.md`, `paper/`, `docs/` | README, bài báo và ghi chú của repo upstream *Stop Heating an Empty Building* (Semyon Morev) |
| `diffsim/`, `fastsim/`, `gpu/` | twin khả vi, mô hình rút gọn và thử nghiệm GPU của upstream |
| `results/` | kết quả bench cũ (thời CtrlW/CtrlX/ApexCrown, trước báo cáo này). `sbx.evalrun` mặc định ghi vào `results/<tag>` ở thư mục gốc, nên lần chạy mới sẽ tạo lại thư mục đó |

Các docstring cũ trong `policies/ctrl_*.py` nhắc tới `results/...` thì giờ tìm ở `archive/results/...`.
