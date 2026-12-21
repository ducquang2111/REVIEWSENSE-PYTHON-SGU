# Báo cáo đồ án — nguồn LaTeX

Báo cáo Lập trình Python nâng cao; nguồn đã cập nhật thực nghiệm v2, giữ lại v1 lịch sử.

[Báo cáo PDF hiện có](../ReviewSense.pdf) (52 trang, bản trước thực nghiệm PhoBERT v2) được lưu tại thư mục cha `docs/`; thư mục này dành cho mã nguồn báo cáo.

[← Tài liệu tổng dự án](../../README.md)

## Nội dung thư mục

| Tệp / thư mục | Vai trò |
|---|---|
| `main.tex` | Bản báo cáo đầy đủ có bìa, mục lục, bảng và hình; dùng XeLaTeX. |
| `body.md` | Nguồn nội dung Markdown, bổ sung mục 5.10 và kết luận v2. |
| `cover.tex` | Trang bìa, thông tin học phần và nhóm; chứa mã sinh viên. |
| `header.tex` | Thiết lập định dạng/preamble bổ sung. |
| `build.sh` | Pandoc sinh main.tex từ body.md; XeLaTeX 3 lượt. |
| `README.txt` | Hướng dẫn biên dịch gốc. |
| `figures/` | 4 hình hệ thống. |

## Biên dịch tại chỗ
```bash
cd docs/report_latex
xelatex main.tex
xelatex main.tex
xelatex main.tex
```
Hoặc tải bộ nguồn đã được quyền chia sẻ lên Overleaf, chọn XeLaTeX, font TeX Gyre Termes. build.sh dùng Pandoc và sẽ ghi đè main.tex; chỉ dùng khi muốn tái sinh từ body.md. Kiểm tra mục lục, bảng dài và số liệu. PDF hiện có trong `docs/` chưa phản ánh kết quả fine-tune PhoBERT v2. Chưa xác minh PDF biên dịch từ nguồn v2 hiện tại; cập nhật trạng thái Mac mới nhất trước khi biên dịch/nộp.

Bộ nguồn LaTeX và hình ảnh được công khai theo xác nhận quyền của chủ repository; không công khai thêm thông tin cá nhân ngoài tài liệu đã được duyệt.
