# Dữ liệu và tài nguyên NLP

Dữ liệu tại máy là 7.786 đánh giá điện thoại lấy từ tệp train gốc của UIT-ViSFD; nhãn mức bình luận được suy từ nhãn khía cạnh và số sao khi hòa/thiếu nhãn.

[← Tài liệu tổng dự án](../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `raw/` | Dữ liệu nguồn trước chia tập. |
| `processed/` | Tập train/validation/test đã chuẩn hóa và lỗi v1 lịch sử. |
| `lexicon/` | Emoji, teencode và mô hình khôi phục dấu. |
| `examples/` | 100 bình luận cho demo. |

## Phân bố các tập
| Tập | Tổng | Tiêu cực | Trung lập | Tích cực |
|---|---:|---:|---:|---:|
| Raw | 7.786 | 2.729 | 519 | 4.538 |
| Train | 5.450 | 1.910 | 363 | 3.177 |
| Validation | 1.168 | 410 | 78 | 680 |
| Test | 1.168 | 409 | 78 | 681 |
Nhãn: negative=0, neutral=1, positive=2. Lớp neutral nhỏ (khoảng 6,7%).

## Tái tạo
```bash
python -m src.load_dataset
python -m src.split_data --keep-duplicates
python -m src.build_lexicon
python -m src.preprocess
```
Nguồn dữ liệu được khai báo tại src/config.py: [UIT-ViSFD](https://github.com/LuongPhan/UIT-ViSFD). Chạy mặc định lấy train gốc, không phải toàn bộ các split gốc. Dùng keep-duplicates để giữ đúng phép chia đối chứng lịch sử; mặc định split_data có loại trùng.

## Quyền dữ liệu
Chủ repository đã xác nhận quyền chia sẻ công khai bộ dữ liệu và artifact; giữ ghi công UIT-ViSFD và các điều khoản nguồn khi sử dụng lại.
