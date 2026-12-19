# Script hỗ trợ chạy trên Mac

Tiện ích thiết lập môi trường và chạy kiểm thử, không phải mã huấn luyện lõi.

[← Tài liệu tổng dự án](../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `setup_mac.sh` | Tạo .venv bằng python3.12, cài requirements-dev.txt, gọi verify_mac.sh; hiện lỗi nếu đường dẫn dự án chứa dấu hai chấm. |
| `verify_mac.sh` | pytest, smoke test baseline/PhoBERT, xuất dashboard Mac; lưu log trong reports/mac. |

## Mac: dự án trong đường dẫn có dấu hai chấm
Không sử dụng setup_mac.sh bản hiện tại nếu thư mục cha có dấu `:`. Dùng môi trường ngoài dự án:
```bash
mkdir -p "$HOME/.venvs"
python3.12 -m venv "$HOME/.venvs/reviewsense-v2"
source "$HOME/.venvs/reviewsense-v2/bin/activate"
python -m pip install -r requirements-dev.txt
bash scripts/verify_mac.sh
```
Nếu python3.12 không có trong PATH, chỉ định đường dẫn trình thông dịch đã cài. Node.js tùy chọn cho ba bài kiểm thử JS. Không cần tái fine-tune nếu đã có model.
