# Báo cáo đồ án — nguồn LaTeX

Báo cáo Lập trình Python nâng cao; đã cập nhật thực nghiệm v2, giữ lại v1 lịch sử.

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
Hoặc tải bộ nguồn đã được quyền chia sẻ lên Overleaf, chọn XeLaTeX, font TeX Gyre Termes. build.sh dùng Pandoc và sẽ ghi đè main.tex; chỉ dùng khi muốn tái sinh từ body.md. Kiểm tra mục lục, bảng dài và số liệu. Chưa có PDF v2 đã biên dịch kiểm chứng; cập nhật trạng thái Mac mới nhất trước nộp.

Bộ nguồn LaTeX và hình ảnh được công khai theo xác nhận quyền của chủ repository; không công khai thêm thông tin cá nhân ngoài tài liệu đã được duyệt.
