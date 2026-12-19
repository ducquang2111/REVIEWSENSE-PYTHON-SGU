BÁO CÁO REVIEWSENSE - MÃ NGUỒN LATEX

Biên dịch (TeX Live 2022 trở lên hoặc Overleaf, trình biên dịch XeLaTeX):
    xelatex main.tex   (chạy 3 lần để có mục lục và số trang)

Trên Overleaf: tải tệp zip lên, vào Menu > Compiler, chọn XeLaTeX.

Tệp:
    main.tex      báo cáo đầy đủ (đã gồm trang bìa), sửa trực tiếp tệp này
    figures/      4 hình: kiến trúc, dashboard, khía cạnh, kiểm tra câu mới
    body.md, cover.tex, header.tex, build.sh
                  nguồn gốc dạng Markdown; ./build.sh sinh lại main.tex bằng pandoc
                  (chỉ dùng nếu muốn sửa trên Markdown, nếu không thì bỏ qua)

Phông: TeX Gyre Termes (có sẵn trong TeX Live và Overleaf).
