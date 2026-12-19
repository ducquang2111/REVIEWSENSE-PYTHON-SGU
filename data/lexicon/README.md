# Từ điển chuẩn hóa tiếng Việt

Các tài nguyên JSON được nạp bởi src/normalizer.py và xuất vào engine offline.

[← Tài liệu tổng dự án](../../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `emoji_vi.json` | emoji, emoticon → từ tiếng Việt mang sắc thái; ký tự ngoài bảng bị loại. |
| `teencode.json` | v2.0; nhóm negation, function_words, pronouns_people, sentiment_words, commerce, device_terms, phrases; khóa viết thường. |
| `diacritic_model.json` | candidates, bigram, rare_plain; metadata: học từ train.csv, min_count=2, 193.247 token, 2.450 dạng, 328 rare_plain. |

## Cập nhật
Token đa nghĩa như k, bt, mh xử lý qua CONTEXT_RULES thay vì thêm ánh xạ cố định. Chạy `python -m src.build_lexicon` để sinh lại mô hình dấu từ train; chạy pytest kiểm tra và tái tiền xử lý/huấn luyện khi thay đổi quy tắc. Không học từ validation/test. Nếu xuất bản công khai, rà soát quyền của dữ liệu dẫn xuất.
