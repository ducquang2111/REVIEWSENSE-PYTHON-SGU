# PhoBERT v1 — checkpoint lịch sử

Bộ 7 file từ bản huấn luyện gốc được bảo toàn, phục vụ đối chiếu.

[← Tài liệu tổng dự án](../../../README.md)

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

SHA-256 model.safetensors: `915e0c19c47f191f7e87ca3a35b49f52bb3ee2df9706c800445eba2a3b2ca8de`.
Không có inference_config.json của v2 ở đây. Dùng báo cáo lịch sử tại reports/phobert_v1_error_analysis.json và dữ liệu lỗi v1 để đối chiếu đúng số liệu. Không fine-tune đè vào thư mục này. Trọng số v1 được quản lý qua Git LFS; không huấn luyện đè.
