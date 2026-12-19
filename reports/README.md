# Kết quả thực nghiệm và báo cáo

Bằng chứng đánh giá mô hình, đối chứng, kiểm thử và Dashboard. Không nhầm kết quả gốc, Colab và Mac.

[← Tài liệu tổng dự án](../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `ablation.json` | Độ phủ teencode, phục hồi dấu, phân loại cổ điển; ablation gốc. |
| `baseline_balanced.json` | Chỉ số baseline v2 cân bằng tại môi trường tương ứng. |
| `baseline_local_reference.json` | Bản tham chiếu baseline huấn luyện tại Mac trước tích hợp. |
| `baseline_v1_v2_retest.json` | Thực nghiệm đối chứng baseline v1/v2, plain/balanced trên cùng test. |
| `browser_model_check.json` | n, label_agreement, text_identical, js_accuracy; 96,32% nhãn khớp. |
| `dashboard.html` | Báo cáo HTML tự chứa tại môi trường tương ứng. |
| `dashboard_engine_retest.json` | Counts và mẫu chi tiết kiểm tra engine; có thể chứa văn bản bình luận. |
| `dashboard_v1_snapshot.html` | Bản lưu Dashboard v1, baseline. |
| `dashboard_v2.html` | Dashboard PhoBERT v2 được tạo trên Colab. |
| `phobert_plain.json` | 3 seed không trọng số lớp; epoch, val/test, hiệu chỉnh, mean/std. |
| `phobert_v1_error_analysis.json` | Chỉ số v1 lịch sử, confusion matrix, phân tích 154 lỗi và McNemar v1-baseline. |
| `phobert_v1_v2_comparison.csv` | So sánh v1 lịch sử, từng seed v2, các giá trị mean (raw test). |
| `phobert_weighted.json` | 3 seed trọng số lớp; epoch, val/test, bias, temperature, mean/std. |
| `v1/` | Bản lưu trước cập nhật v2. |
| `colab/` | Kết quả nguyên bản thu từ GPU T4. |
| `mac/` | Kết quả sau tích hợp, kiểm thử trên máy Mac. |

## Kết quả test (n=1.168)
| Mô hình | Accuracy | Macro-F1 | F1 Neutral |
|---|---:|---:|---:|
| Baseline v1 Plain | 83,73% | 57,27% | 0,00% |
| Baseline v1 Balanced | 79,02% | 62,76% | 22,09% |
| Baseline v2 Plain | 83,90% | 58,24% | 2,53% |
| Baseline v2 Balanced (Mac) | 81,34% | 65,52% | 25,99% |
| Baseline v2 Balanced (Colab) | 81,42% | 65,98% | 27,27% |
| PhoBERT v1 lịch sử | 86,82% | 65,89% | 18,02% |
| PhoBERT v2 Plain (mean) | 86,39% | 67,50% | 22,39% |
| PhoBERT v2 Weighted (mean) | 83,28% | 69,39% | 29,87% |
So với v1 lịch sử, weighted mean tăng Macro-F1 3,50 và F1 Neutral 11,85 điểm phần trăm; giảm Accuracy 3,54 điểm. Mean không phải model triển khai. Mô hình seed 43 được chọn theo validation. Không khẳng định chênh lệch có ý nghĩa thống kê nếu chưa có kiểm định.

## Nguồn số liệu và Dashboard
JSON/CSV số liệu và log từ từng môi trường. Dashboard mới nhất là mac/dashboard.html, được tạo bằng PhoBERT v2; công cụ kiểm tra offline vẫn dùng baseline JS. HTML, JSON mẫu chi tiết và log được công khai theo xác nhận quyền của chủ repository; không thêm thông tin đăng nhập hoặc token.
