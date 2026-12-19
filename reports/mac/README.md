# Kết quả kiểm thử trên Mac

Bằng chứng tích hợp và chạy thực tế ngày 20/12/2026. Dữ liệu test và PhoBERT v2 đã được tích hợp local.

[← Tài liệu tổng dự án](../../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `baseline_balanced.json` | Chỉ số baseline v2 cân bằng tại môi trường tương ứng. |
| `baseline_mac.log` | Log huấn luyện baseline v2 Mac. |
| `baseline_smoke.log` | Kết quả chạy live baseline. |
| `dashboard.html` | Báo cáo HTML tự chứa tại môi trường tương ứng. |
| `phobert_smoke.log` | Kết quả chạy live PhoBERT. |
| `pytest.log` | Pytest Mac mới: 54 pass, 3 skipped, 1 warning, 28,51s. |
| `pytest_mac.log` | Lần thử cũ trước khi cài dependency; không phải kết quả cuối. |
| `smoke_baseline.json` | Health, endpoint, Streamlit và dashboard smoke bằng baseline. |
| `smoke_baseline_dashboard.html` | HTML sinh trong kiểm thử baseline. |
| `smoke_baseline_server.log` | Log uvicorn kiểm thử baseline. |
| `smoke_phobert.json` | Health, endpoint, Streamlit và dashboard smoke bằng PhoBERT. |
| `smoke_phobert_dashboard.html` | HTML sinh trong kiểm thử PhoBERT. |
| `smoke_phobert_server.log` | Log uvicorn kiểm thử PhoBERT. |

## Tóm tắt kết quả mới nhất
| Hạng mục | Kết quả |
|---|---|
| Baseline v2 balanced | Accuracy 81,34%; Macro-F1 65,52%; F1 Neutral 25,99% |
| Pytest | 54 pass, 3 skipped (Node.js chưa có), 1 warning, 0 fail, 28,51s |
| API baseline | model_loaded=true, 4 POST endpoint HTTP 200 |
| API PhoBERT | model_loaded=true, 4 POST endpoint HTTP 200 |
| Streamlit | single và summary pass cho cả hai |
| Dashboard | dashboard.html sinh 02:39 ngày 20/12/2026 |

Cảnh báo StarletteDeprecationWarning không phải lỗi kiểm thử. pytest_mac.log phản ánh lần chạy cũ trước cài dependencies; kết quả cuối là pytest.log. 
```bash
source "$HOME/.venvs/reviewsense-v2/bin/activate"
bash scripts/verify_mac.sh
open reports/mac/dashboard.html
```
Dashboard có thể mở offline; phân tích lô bằng PhoBERT v2, ô kiểm tra bình luận mới bằng baseline JS. Log và HTML là bằng chứng thực nghiệm được công khai theo xác nhận quyền của chủ repository.
