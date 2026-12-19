# Mã nguồn lõi — ReviewSense

Các module Python thực hiện dữ liệu, NLP, huấn luyện, suy luận, tóm tắt và xuất dashboard. Cả API, giao diện và thực nghiệm gọi lại các module này.

[← Tài liệu tổng dự án](../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `__init__.py` | Đánh dấu package src. |
| `config.py` | Đường dẫn, biến môi trường .env, nhãn, tham số và giới hạn API; ROOT xác định từ vị trí module. |
| `load_dataset.py` | Tải/đọc UIT-ViSFD ZIP, suy nhãn mức bình luận từ số nhãn khía cạnh, hòa/không có nhãn thì dùng số sao. |
| `split_data.py` | Chia phân tầng 70/15/15 với seed cố định, tùy chọn giữ trùng; chia trước khi học từ điển. |
| `build_lexicon.py` | Học unigram/bigram cho khôi phục dấu trên train, ghi diacritic_model.json. |
| `normalizer.py` | EmojiMapper, TeencodeNormalizer, DiacriticRestorer (Viterbi); luật xử lý token đa nghĩa. |
| `preprocess.py` | Unicode NFC, bỏ URL/email/SĐT, emoji, tách câu, chuẩn hóa, khôi phục dấu, underthesea. Thêm clean_comment. |
| `baseline_sentiment.py` | TF-IDF unigram/bigram + Logistic Regression; plain hoặc balanced; lưu pickle và báo cáo. |
| `baseline_predictor.py` | Nạp pickle hoặc fit từ train nếu thiếu; cùng interface với PhoBERT. |
| `phobert_sentiment.py` | Fine-tune, class weights, nhiều seed, early stopping theo val Macro-F1; SentimentPredictor, inference config. |
| `evaluate.py` | Accuracy, precision, recall, F1, confusion matrix, neutral bias, temperature scaling, ECE. |
| `summarize_extractive.py` | Tách câu/vế tương phản, dự đoán từng vế rồi chọn câu đại diện bằng TF-IDF + MMR. |
| `summarize_abstractive.py` | ViT5 thử nghiệm chưa fine-tune cho đề tài; không thuộc luồng chính. |
| `browser_model.py` | Xuất từ điển + TF-IDF/LR dạng JSON cho JS; đo khớp nhãn với Python qua Node. |
| `report_html.py` | Phân tích từng bình luận/vế, khía cạnh bằng từ khóa, log-odds từ đặc trưng và HTML tự chứa. |

## Luồng xử lý
```text
UIT-ViSFD → load_dataset → split_data → build_lexicon → preprocess
→ baseline_sentiment / phobert_sentiment → evaluate → API → UI / report_html
```
Mã xử lý chính dùng chung khi train và predict. Các chỉ số v1 lịch sử không được tái tạo bằng cách đưa checkpoint v1 qua pipeline v2.

## Chạy từ thư mục gốc (đã kích hoạt môi trường Python)
```bash
python -m src.load_dataset
python -m src.split_data --keep-duplicates
python -m src.build_lexicon
python -m src.preprocess
python -m src.baseline_sentiment --class-weight balanced
python -m src.report_html --input data/processed/test.csv --output reports/mac/dashboard.html --predictor phobert
```
Các lệnh trên tạo/ghi lại dữ liệu, baseline và báo cáo; không cần chạy lại nếu đã có artifact. Fine-tune xem [notebooks](../notebooks/README.md). Đánh giá xem [reports](../reports/README.md).
