# Dữ liệu đã xử lý

Các tập cố định dùng thực nghiệm; không trộn test vào huấn luyện hoặc lựa chọn checkpoint.

[← Tài liệu tổng dự án](../../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `train.csv` | 5.450 dòng, nhãn 1.910 negative / 363 neutral / 3.177 positive. |
| `val.csv` | 1.168 dòng, nhãn 410 / 78 / 680; chọn checkpoint, bias, nhiệt độ. |
| `test.csv` | 1.168 dòng, nhãn 409 / 78 / 681; đánh giá cuối. |
| `error_cases.csv` | 154 lỗi PhoBERT v1 lịch sử; label/predicted_label là mã số; có product_id và clean_comment, không dùng để fine-tune v2. |
| `.gitkeep` | Giữ thư mục khi clone không có CSV. |

## Schema
Train/val/test: index, comment, n_star, date_time, label, label_id, aspect_label, source, source_split và clean_comment. Cột clean_comment được tạo bởi src/preprocess.py.

```bash
python -m src.split_data --keep-duplicates
python -m src.build_lexicon
python -m src.preprocess
```
Chỉ học khôi phục dấu từ train; không chỉnh test để cải thiện điểm. error_cases.csv là artifact riêng từ v1, không sinh bởi chuỗi lệnh trên. Nếu so sánh v1/v2, sử dụng cùng tập test và ghi rõ trạng thái lịch sử của v1.
