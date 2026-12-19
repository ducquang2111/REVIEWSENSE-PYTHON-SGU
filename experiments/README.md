# Thực nghiệm và đối chứng

Tách riêng các script phục vụ báo cáo, không phải API runtime.

[← Tài liệu tổng dự án](../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `__init__.py` | Package thực nghiệm. |
| `preprocess_v1.py` | Bản tiền xử lý gốc dùng đối chứng. |
| `run_ablation.py` | Độ phủ teencode, khôi phục dấu, thử nghiệm phân loại cổ điển và mất cân bằng. |
| `analyze_phobert_errors.py` | Tái dựng dự đoán v1 từ lỗi, phân tích nhóm lỗi và McNemar với baseline trên cùng test. |
| `phobert_v1_errors.txt` | 154 lỗi dạng index:nhãn đúng/nhãn dự đoán từ lần v1. |

```bash
python -m experiments.run_ablation
python -m experiments.analyze_phobert_errors
```
Kết quả đi vào reports/ablation.json và reports/phobert_v1_error_analysis.json; không tự suy ra kiểm định ý nghĩa v1/v2 mới từ các kiểm định v1-baseline trước đây. Dữ liệu lỗi v1 dùng phân tích, không huấn luyện.
