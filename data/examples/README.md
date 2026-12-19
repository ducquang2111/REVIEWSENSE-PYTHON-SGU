# Dữ liệu demo

File đầu vào mẫu để thử nhanh chức năng phân tích theo lô.

[← Tài liệu tổng dự án](../../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `ex1.csv` | 100 dòng, chỉ có cột comment. |

## Sử dụng
Trong Streamlit chọn tải CSV/TXT, tải ex1.csv rồi phân tích. Hoặc nếu đã có predictor:
```bash
python -m src.report_html --input data/examples/ex1.csv --output reports/demo.html --predictor phobert
```
Đây là dữ liệu demo, không dùng để báo cáo chỉ số mô hình. File CSV được công khai theo xác nhận quyền của chủ repository.
