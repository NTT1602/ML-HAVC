# 6. Bản nộp: sb19 (LB 0.00934)

`notebook.ipynb` là notebook nộp Kaggle, gồm một file duy nhất chạy từ trên xuống. Nó định nghĩa toàn bộ bộ điều khiển trong các cell thường: HBD công khai, lớp weather-regime, rồi `sb17` → `sb18` → `sb19`. Notebook không import gì ngoài numpy, thư viện chuẩn và dữ liệu cuộc thi, và chạy trong vài phút (CPU, không cần GPU, tắt internet).

- **Kiểm tra:** `submission.parquet` do notebook này tạo ra trùng từng byte với file của bản `sb19` đã nộp trước đó (notebook `sb19-hbd-bayes-occ`).
- **Nguồn:** sinh bằng `kaggle/build_sb19_readable.py` từ `policies/hbd_super_v3.py` và các file cha của nó.

## Đẩy lên Kaggle và nộp

```powershell
python kaggle/build_sb19_readable.py                      # sinh lại kaggle/build/sb19-hbd-readable/
..\..\.venv\Scripts\kaggle.exe kernels push -p kaggle\build\sb19-hbd-readable
```

Khi lần chạy trên Kaggle báo **Successful** và trong Output có `submission.parquet`, bấm **Submit to Competition**.

`notebook.ipynb` và `kernel-metadata.json` ở đây là bản sao của `kaggle/build/sb19-hbd-readable/`. Thư mục `kaggle/build/` nằm trong `.gitignore`, nên bản sao này giữ notebook lại trong repo.
