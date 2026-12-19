# Ứng dụng và Dashboard

Streamlit là giao diện tương tác gọi API. Dashboard HTML là báo cáo offline, được sinh bởi src/report_html.py.

[← Tài liệu tổng dự án](../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `streamlit_app.py` | Nhập một bình luận hoặc tải CSV/TXT, phân tích theo lô, tóm tắt, biểu đồ và xuất CSV/HTML. |
| `report_template.html` | Template HTML chứa các thành phần báo cáo, lọc, biểu đồ, chi tiết sắc thái/khía cạnh. |
| `rs_engine.js` | Engine offline: chuẩn hóa, tách từ gần đúng, TF-IDF/LR, phân tích khía cạnh và vế. |
| `fonts/` | Be Vietnam Pro, nhúng trong HTML để hiển thị offline. |

## Khởi động (hai terminal, cùng môi trường)
```bash
python -m uvicorn api.main:app --port 8000
```
```bash
python -m streamlit run app/streamlit_app.py
```
Mở http://localhost:8501. `API_URL` mặc định là http://localhost:8000.

## Phân biệt hai cách chạy
- Streamlit gọi predictor đang chạy tại API (mặc định PhoBERT v2).
- Dashboard đã xuất: số liệu lô được tính bằng predictor lúc tạo file; ô nhập bình luận mới offline dùng baseline JS, không phải PhoBERT. Khi chạy bản Mac mới, lô test đã được phân tích bởi PhoBERT v2.
- JavaScript không có underthesea; khớp dài nhất từ ghép là xấp xỉ. Mức cùng nhãn Python 96,32% trong phép đo lưu ở reports/browser_model_check.json.
- Dashboard thật có thể nhúng nội dung bình luận. Bộ hiện tại được công khai theo xác nhận quyền của chủ repository.
