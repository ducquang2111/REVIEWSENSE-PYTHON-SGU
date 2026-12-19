# Báo cáo lịch sử v1

Snapshot tài liệu trước khi fine-tune v2, không thay thế bằng kết quả sau cập nhật.

[← Tài liệu tổng dự án](../../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `ablation.json` | Độ phủ teencode, phục hồi dấu, phân loại cổ điển; ablation gốc. |
| `baseline_balanced.json` | Chỉ số baseline v2 cân bằng tại môi trường tương ứng. |
| `browser_model_check.json` | n, label_agreement, text_identical, js_accuracy; 96,32% nhãn khớp. |
| `dashboard.html` | Báo cáo HTML tự chứa tại môi trường tương ứng. |
| `phobert_v1_error_analysis.json` | Chỉ số v1 lịch sử, confusion matrix, phân tích 154 lỗi và McNemar v1-baseline. |

PhoBERT v1 lịch sử: Accuracy 86,82%, Macro-F1 65,89%, F1 Neutral 18,02%, 154 lỗi trên 1.168 test. Bản dashboard.html v1 được tạo bằng TF-IDF + LR. baseline_balanced.json/ablation.json tại snapshot là tài liệu đã có trước cập nhật, không đồng nghĩa mọi thực nghiệm trong thư mục đều sử dụng preprocessing v1. Đối chứng mới tại reports/baseline_v1_v2_retest.json. Không sửa các file này để có vẻ là kết quả v2.
