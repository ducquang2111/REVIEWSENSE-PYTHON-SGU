# Kiểm thử tự động

Pytest và kiểm thử live kiểm tra chức năng thực tế. Unit tests dùng predictor giả khi phù hợp; smoke test tải mô hình thật.

[← Tài liệu tổng dự án](../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `__init__.py` | Package tests. |
| `conftest.py` | Thiết lập import path. |
| `test_normalizer.py` | Teencode, emoji, rút gọn, dấu. |
| `test_preprocess.py` | Tách câu/vế, số, dấu câu, xóa thông tin liên hệ, đầu vào rỗng. |
| `test_api.py` | 8 ca API, lỗi 400/422/503, skipped. |
| `test_browser_model.py` | 3 ca Node.js so khớp chuẩn hóa, tách vế, shape dự đoán JS. |
| `test_report.py` | Khía cạnh, thuật ngữ, JSON an toàn, endpoint báo cáo. |
| `test_summarize.py` | MMR, tương phản, phân bố, mẫu trống. |
| `smoke_live.py` | Khởi chạy API tạm, gửi request và dùng Streamlit AppTest, xuất báo cáo. |

```bash
python -m pytest tests -q
python -m tests.smoke_live baseline
python -m tests.smoke_live phobert
```
Kết quả Colab: 57/57 đạt, 7,52s. Mac: 54 đạt, 3 skipped do thiếu Node.js, 1 cảnh báo StarletteDeprecationWarning, 28,51s; không có failure. Kiểm thử thật trên Mac cả hai predictor: 4 POST endpoint HTTP 200, Streamlit single/summary pass, dashboard generated.
Để chạy toàn bộ trên Mac, kích hoạt môi trường, cài Node.js nếu muốn kiểm tra JS, chạy bash scripts/verify_mac.sh. Cần artifact/dữ liệu hợp lệ.
