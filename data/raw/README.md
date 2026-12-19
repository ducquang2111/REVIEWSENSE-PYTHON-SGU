# Dữ liệu thô

Đầu vào cho quy trình chia tập và tiền xử lý.

[← Tài liệu tổng dự án](../../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `raw_reviews.csv` | 7.786 dòng, 9 cột: index, comment, n_star, date_time, label, label_id, aspect_label, source, source_split. |
| `.gitkeep` | Giữ cấu trúc thư mục khi dữ liệu không đi kèm Git. |

## Cách sinh
```bash
python -m src.load_dataset
# hoặc với ZIP có sẵn, thay đường dẫn thật:
python -m src.load_dataset --zip /path/to/UIT-ViSFD.zip
```
Nhãn đoạn văn dựa vào lớp có nhiều khía cạnh nhất; nếu hòa/không có thì số sao >=4 tích cực, 3 trung lập, <=2 tiêu cực. Cột comment là văn bản nguồn, chưa có clean_comment. CSV được công khai theo xác nhận của chủ repository; giữ ghi công nguồn UIT-ViSFD.
