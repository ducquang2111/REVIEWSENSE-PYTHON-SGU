# Mô hình đã huấn luyện

Thư mục quản lý các artifact mô hình; trọng số lớn được quản lý bằng Git LFS.

[← Tài liệu tổng dự án](../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `baseline_tfidf.pkl` | Baseline v2 balanced huấn luyện trên Mac, scikit-learn 1.9.1. |
| `phobert_sentiment_final/` | PhoBERT v2 Weighted seed 43 đang triển khai. |
| `v1/phobert_sentiment_final/` | Trọng số v1 lịch sử lưu nguyên bản. |
| `.gitkeep` | Giữ thư mục khi clone. |

## Chuẩn bị sau khi clone
Repo công khai bao gồm cả baseline pickle và hai checkpoint PhoBERT qua Git LFS. Cài Git LFS, chạy git lfs install và git lfs pull để tải trọng số. Mỗi bộ PhoBERT nặng khoảng 515 MiB. Nếu không có v2, tái train baseline từ dữ liệu đã xử lý:
```bash
python -m src.baseline_sentiment --class-weight balanced
REVIEWSENSE_PREDICTOR=baseline python -m uvicorn api.main:app --port 8000
```
Không mở pickle từ nguồn không tin cậy. Fine-tune lại xem notebook. Không thay mô hình v1 bằng v2; pipeline v1 lịch sử khác v2.
