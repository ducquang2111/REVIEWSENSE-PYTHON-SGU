# API — FastAPI

Lớp dịch vụ HTTP dùng mô hình Python đã huấn luyện. Mô hình được nạp ở lần gọi đầu và giữ trong tiến trình API.

[← Tài liệu tổng dự án](../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `__init__.py` | Khởi tạo package. |
| `main.py` | FastAPI app; request schema Pydantic; get_predictor, require_predictor và endpoint. |

## Giao diện dịch vụ
| Method | Route | Dữ liệu vào / kết quả |
|---|---|---|
| GET | `/` | Thông tin dịch vụ, version, model_loaded |
| GET | `/health` | status, model_loaded, predictor |
| POST | `/predict` | {"text":"..."} → nhãn, xác suất, văn bản xử lý hoặc skipped |
| POST | `/predict_batch` | {"reviews":[...]} → results, skipped |
| POST | `/summarize` | {"reviews":[...],"num_sentences":3} → thống kê và câu đại diện |
| POST | `/report` | reviews, title, subtitle, stars/dates tùy chọn (cùng chiều dài) → HTML |

## Chạy và gọi thử
```bash
python -m uvicorn api.main:app --port 8000
# hoặc dùng baseline:
REVIEWSENSE_PREDICTOR=baseline python -m uvicorn api.main:app --port 8000
```
Swagger: http://localhost:8000/docs

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict   -H 'Content-Type: application/json'   -d '{"text":"Điện thoại chạy mượt và pin rất tốt"}'
```
Giới hạn mặc định 2.000 bình luận/lần; văn bản dưới hai từ sau chuẩn hóa được bỏ qua. API trả 400 nếu đầu vào trống, 413 vượt giới hạn, 422 khi không đủ đầu vào hợp lệ cho tóm tắt hoặc sai chiều dài metadata báo cáo, 503 khi chưa nạp được mô hình. `/health` có thể trả status ok ngay cả khi model_loaded=false, cần kiểm tra cả hai.

Kiểm thử thật trên Mac và Colab: 4 endpoint POST trả HTTP 200 với cả baseline/PhoBERT. Xem [reports/mac](../reports/mac/README.md).
