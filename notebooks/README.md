# Notebook huấn luyện và nghiên cứu

Notebook được phân biệt theo thời điểm và mục đích.

[← Tài liệu tổng dự án](../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `train_phobert_colab.ipynb` | Notebook Colab trước cập nhật, 11 cell, lưu để tham khảo. |
| `train_phobert_colab_v2.ipynb` | Bản tái lập 14 cell: tải source ZIP, xác minh pretrained, baseline, sáu lượt fine-tune, so sánh và smoke test, xuất ZIP. |
| `legacy/` | 6 notebook gốc: EDA, tiền xử lý, baseline, PhoBERT, phân tích lỗi. |

## Tái lập v2
Chọn GPU T4 trên Colab. Chuẩn bị source ZIP có cấu trúc ReviewSense/, đổi tên thành ReviewSense_colab_source.zip khi được hỏi. Notebook dùng pretrained PhoBERT-base (không warm-start từ v1), chạy Plain và Weighted với seed 42,43,44; tối đa 6 epoch, batch 16, LR 2e-5; chọn theo validation. Xuất mô hình và reports ZIP. Trọng số cần quyền truy cập; không để token trong notebook.

Kết quả đã chạy: [reports/colab](../reports/colab/README.md). Bản notebook local là bản tái lập không kèm output thực thi đầy đủ; không yêu cầu train lại để chạy demo nếu đã có mô hình.
