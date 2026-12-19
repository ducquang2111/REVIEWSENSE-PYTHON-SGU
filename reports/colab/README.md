# Thực nghiệm Google Colab (GPU T4)

Bản lưu kết quả Colab, hoàn thành 2 cấu hình × 3 seed. Đây là kết quả thực thi, không phải số liệu ước tính.

[← Tài liệu tổng dự án](../../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `ablation.json` | Độ phủ teencode, phục hồi dấu, phân loại cổ điển; ablation gốc. |
| `baseline_balanced.json` | Chỉ số baseline v2 cân bằng tại môi trường tương ứng. |
| `baseline_v1_v2_retest.json` | Thực nghiệm đối chứng baseline v1/v2, plain/balanced trên cùng test. |
| `browser_model_check.json` | n, label_agreement, text_identical, js_accuracy; 96,32% nhãn khớp. |
| `dashboard.html` | Báo cáo HTML tự chứa tại môi trường tương ứng. |
| `dashboard_engine_retest.json` | Counts và mẫu chi tiết kiểm tra engine; có thể chứa văn bản bình luận. |
| `dashboard_v2.html` | Dashboard PhoBERT v2 được tạo trên Colab. |
| `phobert_plain.json` | 3 seed không trọng số lớp; epoch, val/test, hiệu chỉnh, mean/std. |
| `phobert_v1_error_analysis.json` | Chỉ số v1 lịch sử, confusion matrix, phân tích 154 lỗi và McNemar v1-baseline. |
| `phobert_v1_v2_comparison.csv` | So sánh v1 lịch sử, từng seed v2, các giá trị mean (raw test). |
| `phobert_weighted.json` | 3 seed trọng số lớp; epoch, val/test, bias, temperature, mean/std. |
| `smoke_baseline.json` | Health, endpoint, Streamlit và dashboard smoke bằng baseline. |
| `smoke_baseline_dashboard.html` | HTML sinh trong kiểm thử baseline. |
| `smoke_baseline_server.log` | Log uvicorn kiểm thử baseline. |
| `smoke_phobert.json` | Health, endpoint, Streamlit và dashboard smoke bằng PhoBERT. |
| `smoke_phobert_dashboard.html` | HTML sinh trong kiểm thử PhoBERT. |
| `smoke_phobert_server.log` | Log uvicorn kiểm thử PhoBERT. |

## Sáu lượt huấn luyện (test trước hiệu chỉnh)
| Cấu hình | Seed | Accuracy | Macro-F1 | F1 Neutral |
|---|---:|---:|---:|---:|
| Plain | 42 | 86,90% | 68,02% | 23,36% |
| Plain | 43 | 85,96% | 64,86% | 14,29% |
| Plain | 44 | 86,30% | 69,61% | 29,53% |
| Weighted | 42 | 85,27% | 70,12% | 30,30% |
| Weighted | 43 | 84,67% | 69,77% | 29,52% |
| Weighted | 44 | 79,88% | 68,28% | 29,77% |
Weighted trung bình Accuracy 83,28 ± 2,96%, Macro-F1 69,39 ± 0,97% (độ lệch chuẩn mẫu). Chọn seed 43 theo validation Macro-F1 70,49%, bias +0,3 và temperature 1,1. Baseline Colab balanced 81,42%/65,98%/27,27%.

## Kiểm thử
Notebook Colab: 57/57 pytest, 7,52s; 4 endpoint POST HTTP 200 với cả hai predictor; Streamlit single/summary pass; HTML generated. Báo cáo/export preserves kết quả này, không ghi đè bằng Mac. Kết quả và artifact được chia sẻ theo xác nhận quyền của chủ repository.
