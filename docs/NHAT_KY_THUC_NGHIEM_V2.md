# Nhật ký thực nghiệm ReviewSense v2 — 20/12/2026

## Phạm vi và dữ liệu

- 7.786 bình luận UIT-ViSFD; split cố định train/val/test = 5.450/1.168/1.168.
- Test: 409 tiêu cực, 78 trung lập, 681 tích cực. Không dùng test chọn checkpoint.
- Tiền xử lý v2; PhoBERT-base ban đầu lấy từ Drive, SHA-256 của pytorch_model.bin: `a0b0f0912c710147fbaac015b0a4011216a0061a56c03b840b639e40d3bb49cc`.
- Colab GPU T4; batch 16, max_len 256, LR 2e-5; tối đa 6 epoch, early stopping.
- Chạy hai cấu hình cross-entropy, có/không class weights, mỗi cấu hình seed 42/43/44.

## Nhật ký thao tác

| Hạng mục | Môi trường | Kết quả | Bằng chứng |
|---|---|---|---|
| Baseline đối chứng v1/v2 | Mac | Hoàn thành | reports/baseline_v1_v2_retest.json |
| Baseline v2 cân bằng | Colab | Acc 81,42%, Macro-F1 65,98%, Neutral F1 27,27% | reports/colab/baseline_balanced.json |
| PhoBERT Plain 3 seeds | Colab T4 | Hoàn thành | reports/colab/phobert_plain.json |
| PhoBERT Weighted 3 seeds | Colab T4 | Hoàn thành | reports/colab/phobert_weighted.json |
| Pytest | Colab | 57/57, 7,52s | notebook Colab, output thực thi |
| FastAPI, Streamlit, Dashboard | Colab | 4 endpoint 200; single/summary pass; HTML generated, cả hai predictor | reports/colab/smoke_*.json |
| Export | Colab | ZIP 439 MB, CRC đạt | ReviewSense_v2_results.zip tại Downloads |
| Baseline v2 chạy lại | Mac | Acc 81,34%, Macro-F1 65,52%, Neutral F1 25,99% | reports/mac/baseline_balanced.json và log |
| Kiểm tra cú pháp | Mac | compileall đạt | Python 3.14 |
| Pytest / API / Streamlit / PhoBERT live | Mac | Chưa chạy đầy đủ: thiếu dependencies; pip không truy cập mạng trong phiên | reports/mac/pytest_mac.log |
| Dashboard v2 | Mac | HTML Colab đã lưu; kiểm thử trực tiếp chưa thực hiện | reports/dashboard_v2.html |

## Kết quả PhoBERT — chỉ số test trước hiệu chỉnh

| Phiên bản | Seed | Accuracy (%) | Macro-F1 (%) | Neutral F1 (%) |
|---|---:|---:|---:|---:|
| v1 lịch sử | — | 86,82 | 65,89 | 18,02 |
| Plain | 42 | 86,90 | 68,02 | 23,36 |
| Plain | 43 | 85,96 | 64,86 | 14,29 |
| Plain | 44 | 86,30 | 69,61 | 29,53 |
| Plain | Mean | 86,39 | 67,50 | 22,39 |
| Weighted | 42 | 85,27 | 70,12 | 30,30 |
| Weighted | 43 | 84,67 | 69,77 | 29,52 |
| Weighted | 44 | 79,88 | 68,28 | 29,77 |
| Weighted | Mean | 83,28 | 69,39 | 29,87 |

Weighted mean ± sample SD (%): Accuracy 83,28 ± 2,96; Macro-F1 69,39 ± 0,97;
Macro-P 69,39 ± 0,24; Macro-R 72,59 ± 1,35.
So với v1 lịch sử: -3,54 điểm % Accuracy; +3,50 điểm % Macro-F1; +11,85 điểm % Neutral F1.
Không có kiểm định ý nghĩa thống kê v1-v2 mới; dữ liệu tiền xử lý v1 lịch sử chưa chắc đồng nhất.

## Mô hình triển khai

- Weighted seed 43, validation macro-F1 70,49%, checkpoint-682 (epoch 2).
- Inference config: bias trung lập +0,3, temperature 1,1, max_len 256.
- Test trước bias: Acc 84,67%; Macro-F1 69,77%; Neutral F1 29,52%.
- Test sau bias: Acc 82,96%; Macro-F1 69,24%; Neutral F1 29,72%.
- Ma trận nhầm lẫn sau bias (hàng thực tế, cột dự đoán; negative, neutral, positive):
  [[349,52,8],[22,37,19],[16,82,583]].
- Neutral recall tăng từ 39,74% lên 47,44%; precision giảm từ 23,48% xuống 21,64%.
- Hiệu chỉnh không cải thiện Macro-F1 test và không được tối ưu lại trên test.
- Browser JS baseline: accuracy 81,59%, nhãn khớp Python 96,32%, văn bản tách từ giống 38,18%.

## Tái lập và lưu trữ

Notebook thực thi: https://colab.research.google.com/drive/1Ek58YBbc7e5GlZm9jRyqAkqtGfsd2QEb
Notebook trong repo là bản tái lập không có output, có thêm tải và xác minh base model.
Bản v1 nguyên trạng giữ trong models/v1/ và báo cáo cũ trong reports/v1/.
Mô hình v2 đã xuất không có toàn bộ optimizer/checkpoint của sáu lượt; có trọng số cuối cùng và số liệu đầy đủ.
Kiểm thử Mac: chạy scripts/setup_mac.sh trong thư mục dự án khi có mạng; không ghi nhận thành công nếu chưa chạy.
