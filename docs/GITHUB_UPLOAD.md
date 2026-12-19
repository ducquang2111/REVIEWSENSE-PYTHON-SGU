# GitHub — bản công khai đầy đủ

Repository cá nhân dự kiến: https://github.com/ducquang2111/REVIEWSENSE-PYTHON-SGU
Chủ repository xác nhận quyền chia sẻ công khai toàn bộ nội dung dự án; giữ ghi công nhóm và nguồn dữ liệu. Không công khai .env, token, môi trường ảo, cache, khóa riêng hoặc file tạm.

## Trọng số
Hai checkpoint khoảng 515 MiB mỗi file cần Git LFS; không add/commit trước khi track.
```bash
brew install git-lfs
git lfs install --local
git lfs track "*.safetensors"
git add .gitattributes
git add --dry-run .
git add .
git lfs ls-files
git diff --cached --stat
```
Phải thấy cả model.safetensors v1 và v2 trong git lfs ls-files. Repo con ReviewSense phải là Git root. Xem xét giới hạn LFS và quota tài khoản trước push.

## Commit và remote
```bash
git commit -m "Publish ReviewSense v2 complete project with Git LFS"
git remote add origin https://github.com/ducquang2111/REVIEWSENSE-PYTHON-SGU.git
git push -u origin main
```
Tạo repo public rỗng trước, kiểm tra remote cá nhân; nếu origin đã có thì kiểm tra không thêm trùng. Sau clone, dùng git lfs install và git lfs pull để tải checkpoint thật.
