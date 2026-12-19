# ReviewSense v2 — Phân tích sắc thái và tóm tắt đánh giá sản phẩm tiếng Việt

Dự án NLP phục vụ phân tích đánh giá thương mại điện tử: chuẩn hóa ngôn ngữ mạng tiếng Việt, phân loại ba sắc thái, tóm tắt trích rút theo từng câu/vế, phân tích khía cạnh và trực quan hóa. Mô hình chính là PhoBERT fine-tuned; TF-IDF + Logistic Regression làm baseline và engine offline.

## Thông tin đồ án và ghi công
- **Học phần:** Lập trình Python nâng cao, Trường Đại học Sài Gòn – Khoa Toán – Ứng dụng.
- **Giảng viên:** Trịnh Tấn Đạt.
- **Nhóm thực hiện theo bìa báo cáo:** Nguyễn Quốc Kỳ, Nguyễn Hiếu Ngân, Nguyễn Đức Quang, Trần Đoàn Phương Quyên.
- Repository cá nhân của Nguyễn Đức Quang lưu và trình bày đồ án nhóm; không đồng nghĩa tác giả duy nhất. Metadata gốc pyproject.toml ghi Trần Đoàn Phương Quyên; phạm vi đóng góp từng thành viên chưa được xác nhận nên không tự gán vai trò.
- Chủ repository xác nhận quyền chia sẻ công khai các tài liệu và artifact dự án; giữ nguyên ghi công và điều khoản nguồn dữ liệu/mô hình, không tự gán giấy phép mã nguồn mới.

## Chức năng chính
- Phân tích một bình luận, nhiều bình luận CSV/TXT, trả nhãn và độ tin cậy (negative/neutral/positive).
- Chuẩn hóa teencode, emoji, từ không dấu, tách câu/vế, underthesea.
- Fine-tune PhoBERT với/không trọng số lớp; baseline TF-IDF + LR.
- Tóm tắt trích rút TF-IDF + MMR theo sắc thái từng vế, tránh đồng nhất sắc thái cả bình luận với từng ý.
- FastAPI và Streamlit; Dashboard HTML tự chứa theo sắc thái, khía cạnh, xu hướng và từ khóa.

## Kiến trúc
```mermaid
flowchart LR
 A[UIT-ViSFD / đánh giá mới] --> B[Tiền xử lý tiếng Việt]
 B --> C[PhoBERT v2 hoặc TF-IDF + LR]
 C --> D[FastAPI]
 D --> E[Streamlit]
 C --> F[Tóm tắt TF-IDF + MMR]
 C --> G[Dashboard HTML]
 F --> D
 G --> H[Engine offline JS baseline]
```

## Cấu trúc và tài liệu từng thư mục
| Thư mục | Nội dung |
|---|---|
| [src/](src/README.md) | 15 module Python xử lý NLP, train, evaluate, tóm tắt và report |
| [api/](api/README.md) | FastAPI, schema, endpoint |
| [app/](app/README.md) | Streamlit, HTML template, JavaScript và phông chữ |
| [data/](data/README.md) | Raw, processed, lexicon và ví dụ |
| [models/](models/README.md) | Checkpoint PhoBERT v1/v2 và baseline |
| [notebooks/](notebooks/README.md) | Notebook Colab và notebook gốc |
| [experiments/](experiments/README.md) | Ablation, đối chứng v1/v2, phân tích lỗi |
| [reports/](reports/README.md) | Số liệu, dashboard, báo cáo v1/Colab/Mac |
| [tests/](tests/README.md) | Unit tests và smoke test thực tế |
| [scripts/](scripts/README.md) | Thiết lập và kiểm thử Mac |
| [docs/](docs/README.md) | Báo cáo LaTeX, sơ đồ, nhật ký và manifest |
| [demos/](demos/README.md) | HTML dashboard baseline lịch sử |

Tệp cấu hình gốc: `.env.example` biến môi trường mẫu; `.gitignore` loại dữ liệu riêng và trọng số; `requirements.txt` runtime, `requirements-dev.txt` thêm pytest/httpx/scipy/ruff; `pyproject.toml` metadata 2.0.0; `Makefile` lệnh hỗ trợ; `Dockerfile` và `docker-compose.yml` cấu hình API/UI (chưa xác nhận chạy Docker trên Mac).

## Dữ liệu
UIT-ViSFD: 7.786 bình luận điện thoại từ tệp train gốc, chia train 5.450, validation 1.168, test 1.168. Test gồm 409 tiêu cực, 78 trung lập, 681 tích cực. Nhãn suy ra từ nhãn khía cạnh; hòa hoặc thiếu nhãn dùng số sao. [Chi tiết dữ liệu](data/README.md).

## Cài đặt và chạy

Python 3.12 trên Mac đã được kiểm chứng. Từ thư mục gốc repo:
```bash
mkdir -p "$HOME/.venvs"
python3.12 -m venv "$HOME/.venvs/reviewsense-v2"
source "$HOME/.venvs/reviewsense-v2/bin/activate"
python -m pip install -r requirements-dev.txt
```
Nếu đường dẫn có dấu hai chấm, dùng môi trường ngoài như trên. Node.js tùy chọn cho kiểm thử JavaScript. Repo công khai gồm dữ liệu, notebook, báo cáo và mô hình; hai file safetensors được quản lý bằng Git LFS. Cài Git LFS, chạy git lfs install và git lfs pull sau clone để tải trọng số thật.

```bash
# Chỉ khi thiếu dữ liệu/artifact, không cần train lại nếu đã có:
python -m src.load_dataset
python -m src.split_data --keep-duplicates
python -m src.build_lexicon
python -m src.preprocess
python -m src.baseline_sentiment --class-weight balanced
```
PhoBERT v2 cần checkpoint được phép chia sẻ đặt tại models/phobert_sentiment_final/ hoặc huấn luyện theo [notebook](notebooks/README.md). Không có trọng số PhoBERT, có thể chạy API bằng baseline.

Terminal 1:
```bash
python -m uvicorn api.main:app --port 8000
# hoặc REVIEWSENSE_PREDICTOR=baseline python -m uvicorn api.main:app --port 8000
```
Terminal 2 (kích hoạt cùng môi trường):
```bash
python -m streamlit run app/streamlit_app.py
```
Streamlit: http://localhost:8501 · Swagger: http://localhost:8000/docs · Health: http://localhost:8000/health

### Dashboard và API
```bash
python -m src.report_html --input data/processed/test.csv --output reports/mac/dashboard.html --predictor phobert
```
HTML mở offline; dữ liệu lô do PhoBERT phân tích lúc tạo, ô thử câu mới do TF-IDF/LR JS phân tích. Dashboard không chạy PhoBERT trực tiếp trong trình duyệt.

| Method | Endpoint | Mục đích |
|---|---|---|
| GET | / | Thông tin dịch vụ |
| GET | /health | Trạng thái, model_loaded và predictor |
| POST | /predict | Một đánh giá |
| POST | /predict_batch | Danh sách đánh giá |
| POST | /summarize | Phân bố và câu đại diện |
| POST | /report | Xuất HTML |
Chi tiết request/response và ví dụ: [API](api/README.md).

## Kết quả đã đo (test, n = 1.168)

| Mô hình | Accuracy | Macro-F1 | F1 Neutral |
|---|---:|---:|---:|
| Baseline v1 Plain (đối chứng) | 83,73% | 57,27% | 0,00% |
| Baseline v1 Balanced (đối chứng) | 79,02% | 62,76% | 22,09% |
| Baseline v2 Plain (đối chứng) | 83,90% | 58,24% | 2,53% |
| Baseline v2 Balanced (Mac, scikit-learn 1.9.1) | 81,34% | 65,52% | 25,99% |
| Baseline v2 Balanced (Colab) | 81,42% | 65,98% | 27,27% |
| PhoBERT v1 (lịch sử) | 86,82% | 65,89% | 18,02% |
| PhoBERT v2 Plain (3 seeds, trung bình) | 86,39% | 67,50% | 22,39% |
| PhoBERT v2 Weighted (3 seeds, trung bình) | 83,28% | 69,39% | 29,87% |
| PhoBERT v2 Weighted seed 43 (raw) | 84,67% | 69,77% | 29,52% |
| PhoBERT v2 Weighted seed 43 (triển khai có bias) | 82,96% | 69,24% | 29,72% |

PhoBERT v2 được fine-tune trên GPU T4, 2 cấu hình × 3 hạt giống (42/43/44),
epoch tối đa 6, batch size 16, LR 2e-5, max_len 256. Mô hình phục vụ là
Weighted seed 43 (validation macro-F1 70,49%, tốt nhất trong cấu hình Weighted),
không chọn theo điểm test. Hiệu chỉnh bias 0,3 và temperature 1,1.
So với v1 lịch sử, Weighted mean tăng Macro-F1 3,50 điểm %, F1 Neutral 11,85
điểm %, giảm Accuracy 3,54 điểm %. Không kết luận vượt trội mọi chỉ số.


## Kiểm thử và bằng chứng
| Môi trường | Pytest | API (4 POST endpoint) | Streamlit | Dashboard |
|---|---|---|---|---|
| Colab T4 | 57/57, 7,52s | 200, cả hai predictor | single/summary pass | generated |
| Mac | 54 pass, 3 skipped, 1 warning, 28,51s | 200, cả hai predictor | single/summary pass | generated |
Ba skipped trên Mac do thiếu Node.js, không phải failure. Dashboard Mac sinh ngày 20/12/2026 lúc 02:39.
```bash
python -m pytest tests -q
bash scripts/verify_mac.sh
```
Xem [Mac](reports/mac/README.md) và [Colab](reports/colab/README.md). Kết quả dashboard JS nhãn khớp Python 96,32%, không đồng nhất hoàn toàn.

## Phạm vi và hạn chế
- Lớp trung lập ít và khó nhận diện; dữ liệu chỉ điện thoại, chưa kiểm chứng ngành hàng khác.
- Nhãn mức bình luận suy diễn; v1 là kết quả lịch sử với pipeline có thể khác v2.
- Weighted tăng F1 trung lập và Macro-F1, giảm Accuracy; chưa kiểm định ý nghĩa mới v1-v2, không nói vượt trội mọi chỉ số.
- Tóm tắt chính là trích rút; ViT5 chỉ thử nghiệm chưa fine-tune riêng. Chưa đánh giá định lượng chất lượng tóm tắt và tải hệ thống.
- Dữ liệu, HTML, báo cáo và trọng số được đưa lên theo xác nhận quyền công khai; môi trường ảo, secret và cache luôn bị loại trừ. Trọng số lớn dùng Git LFS. [Hướng dẫn GitHub](docs/GITHUB_UPLOAD.md).

## Tài liệu tham khảo
- Phan, L. L. và cộng sự (2021), SA2SL: From Aspect-Based Sentiment Analysis to Social Listening System for Business Intelligence. KSEM 2021; [UIT-ViSFD](https://github.com/LuongPhan/UIT-ViSFD).
- Nguyen, D. Q., & Nguyen, A. T. (2020), PhoBERT: Pre-trained language models for Vietnamese. Findings of EMNLP 2020.
- Be Vietnam Pro: giấy phép kèm tại app/fonts/OFL-BeVietnamPro.txt.
