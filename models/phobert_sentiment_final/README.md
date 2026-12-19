# PhoBERT v2 — checkpoint triển khai

PhoBERT-base fine-tune trên Colab T4, Weighted seed 43, lựa chọn theo validation Macro-F1 70,49%.

[← Tài liệu tổng dự án](../../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `model.safetensors` | Tensor trọng số mô hình phân loại ba lớp (~515 MiB). |
| `config.json` | Kiến trúc và ánh xạ nhãn. |
| `vocab.txt` | Từ vựng tokenizer. |
| `bpe.codes` | Quy tắc BPE PhoBERT. |
| `tokenizer_config.json` | Thiết lập tokenizer. |
| `special_tokens_map.json` | Token đặc biệt. |
| `added_tokens.json` | Token bổ sung. |
| `inference_config.json` | neutral_bias=0,3; temperature=1,1; max_len=256; preprocess_version=2.0; seed=43. |
| `training_args.bin` | Tham số huấn luyện được Transformers lưu. |

## Đặc trưng và kết quả
Config: RobertaForSequenceClassification, 12 lớp, 12 attention heads, hidden_size=768, vocab_size=64.001; label2id negative=0, neutral=1, positive=2.
Test trước hiệu chỉnh: Accuracy 84,67%, Macro-F1 69,77%, F1 Neutral 29,52%; sau hiệu chỉnh lần lượt 82,96%, 69,24%, 29,72%.
SHA-256 model.safetensors: `2a852848f93f774ec82d6b42c11f3a9583e61a14121ac2205f1798205a06c118`.

API mặc định đọc thư mục này. Chạy `python -m uvicorn api.main:app --port 8000`. Trọng số được quản lý qua Git LFS, tokenizer qua Git thông thường; chạy git lfs pull để tải trọng số. Không thay bằng model v1.
