# ReviewSense – Kiểm kê và hướng dẫn dự án

Rà soát ngày 19/12/2026. Dự án gốc: `/Users/ducquang/Documents/PYTHON:4/ReviewSense 2`.
Đây là bản sao được phân loại; không xóa hoặc thay đổi thư mục gốc. 78 file nội dung được sao chép nguyên byte; bảng đối chiếu tên và SHA-256 nằm ở `docs/FILE_MANIFEST.tsv`. Không sao chép .DS_Store, __pycache__, .pytest_cache và .ruff_cache vì chúng là dữ liệu tạm. Thư mục models/ được thêm với .gitkeep, chưa có trọng số mô hình.

## 1. Giới thiệu

Tên đề tài theo bìa báo cáo: Hệ thống phân tích sắc thái và tóm tắt đánh giá sản phẩm thương mại điện tử tiếng Việt bằng mô hình PhoBERT. Học phần Lập trình Python nâng cao, GV Trịnh Tấn Đạt, Khoa Toán – Ứng dụng, Trường Đại học Sài Gòn. Nhóm: Nguyễn Quốc Kỳ, Nguyễn Hiếu Ngân, Nguyễn Đức Quang, Trần Đoàn Phương Quyên. README và pyproject chỉ ghi Trần Đoàn Phương Quyên; chưa sửa tác giả vì cần nhóm xác nhận phạm vi đóng góp.

Ứng dụng giúp người dùng đọc nhanh hàng loạt đánh giá: gán một trong ba nhãn tiêu cực, trung lập, tích cực; trích các câu đại diện; phân tích khía cạnh điện thoại; trực quan hóa tỷ lệ, xu hướng, từ khóa, độ tin cậy; xuất báo cáo HTML hoặc CSV. Dữ liệu thực tế chỉ thuộc ngành điện thoại, chưa đủ bằng chứng tổng quát hóa sang mọi mặt hàng.

## 2. Bố cục sau phân loại

```
ReviewSense/
├── README.md                    Hướng dẫn nhanh nguyên gốc
├── .env.example, .gitignore     Cấu hình mẫu và loại trừ Git
├── requirements*.txt            Thư viện runtime/phát triển
├── pyproject.toml, Makefile      Metadata, lệnh chuẩn
├── Dockerfile, docker-compose.yml
├── src/                        Mã xử lý và học máy
├── api/                        FastAPI
├── app/                        Streamlit, HTML template, JS, fonts
├── data/
│   ├── raw/                    raw_reviews.csv
│   ├── processed/              train.csv, val.csv, test.csv
│   ├── lexicon/                Bộ từ điển, mô hình khôi phục dấu
│   └── examples/               ex1.csv (100 bình luận demo)
├── models/                     Đích lưu trọng số mới (hiện trống)
├── experiments/                Đối chứng, ablation, phân tích lỗi
├── notebooks/                  train_phobert_colab.ipynb
├── tests/                      Kiểm thử tự động
├── reports/                    Kết quả JSON + dashboard.html bản gốc
├── demos/                      ReviewSense Dashboard-2.html (bản nâng cấp)
└── docs/
    ├── report_latex/           Báo cáo LaTeX + 4 hình minh họa
    ├── archive/                ZIP LaTeX nguyên gốc để nộp/backup
    ├── Pipeline ReviewSense.pdf  Sơ đồ một trang
    ├── FILE_MANIFEST.tsv
    └── HUONG_DAN_DU_AN.md
```

Giữ nguyên đường dẫn src, api, app, reports, data/processed, data/lexicon để không làm hỏng import và cấu hình. Cả hai dashboard được giữ vì khác chức năng. ZIP LaTeX và thư mục đã giải nén giống hệt từng file; một bản dùng chỉnh sửa, một bản dùng lưu trữ. Không xóa một trong hai.

## 3. Dữ liệu

Nguồn theo mã: UIT-ViSFD, mặc định chỉ lấy Train.csv gốc. Có 7.786 dòng. Nhãn ban đầu là mức khía cạnh; mã đếm nhãn theo đa số, hòa hoặc không có nhãn dùng số sao (4–5 tích cực, 3 trung lập, 1–2 tiêu cực).

| Tập | Tổng | Negative | Neutral | Positive |
|---|---:|---:|---:|---:|
| Raw | 7786 | 2729 | 519 | 4538 |
| Train | 5450 | 1910 | 363 | 3177 |
| Val | 1168 | 410 | 78 | 680 |
| Test | 1168 | 409 | 78 | 681 |

Cột: index (ID), comment (văn bản), n_star (sao), date_time (thời điểm), label, label_id (0/1/2 lần lượt negative/neutral/positive), aspect_label, source, source_split. Ba file processed có thêm clean_comment. Không có comment rỗng hoặc clean_comment rỗng trong các tập đọc được. ex1.csv có 100 dòng và chỉ cột comment, dùng thử app, không dùng đo accuracy.

Chia phân tầng 70/15/15 seed 42. Theo kiểm tra khóa chữ thường bỏ dấu câu, 8 dòng trùng trong raw, 6 dòng trùng nội bộ train và 2 khóa trùng giữa train/val; không thấy trùng train/test hoặc val/test theo khóa này. Do hướng dẫn báo cáo dùng --keep-duplicates, có nguy cơ rò rỉ giữa train và val; cần chia lại không trùng và chạy lại toàn bộ khi cải thiện, không dùng số liệu cũ để so trực tiếp.

## 4. Luồng và vai trò file

### src – xử lý và mô hình
| File | Chức năng |
|---|---|
| __init__.py | Khai báo package |
| config.py | Đường dẫn, .env, nhãn, seed, MAX_REVIEWS 2000, MIN_WORDS 2 |
| load_dataset.py | Tải ZIP dataset, ánh xạ nhãn khía cạnh/sao |
| split_data.py | Chia phân tầng, tùy chọn giữ trùng |
| build_lexicon.py | Học unigram/bigram cho khôi phục dấu từ train |
| normalizer.py | Emoji/emoticon, teencode, luật ngữ cảnh, sửa chữ kéo dài, khôi phục dấu Viterbi |
| preprocess.py | NFC, viết thường, xóa URL/email/điện thoại, tách câu, xử lý ký tự, tách từ underthesea |
| baseline_sentiment.py | TF-IDF unigram/bigram tối đa 10.000 đặc trưng + Logistic Regression; lưu pickle và kết quả |
| baseline_predictor.py | Suy luận baseline; thiếu pickle thì fit từ train có sẵn |
| phobert_sentiment.py | Fine-tuning, class weights, early stopping, đánh giá, xuất checkpoint/inference_config, predictor |
| evaluate.py | Accuracy, macro/weighted precision/recall/F1, confusion matrix, neutral bias, temperature, ECE |
| summarize_extractive.py | Tách vế tương phản, phân loại từng vế, chọn MMR |
| summarize_abstractive.py | Thử nghiệm ViT5, chưa fine-tune tóm tắt đánh giá, ngoài luồng chính |
| report_html.py | Nhận diện 9 khía cạnh bằng từ khóa + chung; trích từ khóa; tạo HTML nhúng dữ liệu/phông/engine |
| browser_model.py | Đóng gói TF-IDF, hệ số LR, từ điển cho JavaScript; so nhãn với Python qua Node |

Ví dụ: “Máy đẹppp, pin trâu nhưng loa hơi nhỏ” → chuẩn hóa “máy đẹp...” → mô hình cho xác suất ba lớp. Tóm tắt tách phần khen và chê theo liên từ, không nhất thiết gán nhãn toàn bình luận cho mỗi vế. MMR cân bằng độ đại diện và tính đa dạng (lambda 0,7). Từ khóa dùng log-odds với prior Dirichlet, ngưỡng z > 1,96.

### Data lexicon
- teencode.json: từ điển phủ định, hư từ, xưng hô, sắc thái, mua bán, thiết bị, cụm từ (332 mục) + 24 luật trong Python.
- emoji_vi.json: ánh xạ emoji và emoticon.
- diacritic_model.json: metadata thực tế n_tokens=193247, n_forms=2450, n_rare_plain=328; 1.222 nhóm ứng viên và 2.424 khóa bigram. Có khác nhẹ số báo cáo/pipeline (193.291/2.452/329).

### api, app
- api/main.py: GET /, /health, POST /predict, /predict_batch, /summarize, /report. API trả 400/413/422/503 tùy lỗi. API lười nạp mô hình ở yêu cầu đầu tiên.
- app/streamlit_app.py: UI 3 tab, nhập câu hoặc CSV/TXT, tóm tắt nhóm, dashboard, tải CSV/HTML. UI gọi API chứ không tự nạp PhoBERT.
- app/report_template.html: khuôn dashboard HTML, bộ lọc, biểu đồ, bảng, báo cáo.
- app/rs_engine.js: tiền xử lý, phân loại TF-IDF + LR, nhận diện khía cạnh offline. Tách từ thay underthesea bằng ghép từ dài nhất.
- app/fonts: 6 tệp WOFF2 Be Vietnam Pro (3 độ đậm cho Latin/Việt), OFL license.

### experiments, notebooks, tests, reports
- experiments/preprocess_v1.py: tiền xử lý cũ đối chứng.
- experiments/run_ablation.py: độ phủ teencode, khôi phục dấu, TF-IDF LR/SVM, bỏ từng thành phần, CV5 và t ghép cặp.
- experiments/phobert_v1_errors.txt: ID và cặp nhãn của mẫu dự đoán sai.
- experiments/analyze_phobert_errors.py: dựng lại dự đoán v1, McNemar và lỗi theo nhóm.
- notebooks/train_phobert_colab.ipynb: giải nén ZIP ReviewSense_source.zip, dùng Colab GPU, 2 cấu hình PhoBERT (thường/cân bằng), seed 42/43/44, 6 epoch, tải trọng số và kết quả.
- tests/test_normalizer.py (24 ca), test_preprocess.py (9), test_summarize.py (5), test_api.py (8), test_report.py (8), test_browser_model.py (3); conftest.py bổ sung import path; __init__.py package. Tổng 57 ca đếm tĩnh gồm tham số; README ghi 46, Pipeline PDF ghi 59. Chưa chạy lại pytest.
- reports/ablation.json: kết quả CPU và CV5.
- reports/baseline_balanced.json: chi tiết LR v2 có trọng số.
- reports/phobert_v1_error_analysis.json: kết quả PhoBERT v1 và phân tích lỗi.
- reports/browser_model_check.json: mức khớp browser/Python.
- reports/dashboard.html: dashboard bản 00:48 ngày 17/12/2026.
- demos/ReviewSense Dashboard-2.html: dashboard bản 09:47 cùng ngày; thêm nhập CSV/TSV/TXT và xuất kết quả, cùng gói dữ liệu 1.168 bình luận và 3.329 vế. Hai bản dùng baseline chứ không phải PhoBERT.

### Tài liệu, cấu hình
- docs/Pipeline ReviewSense.pdf: sơ đồ một trang gồm huấn luyện offline, tiền xử lý v2 và phục vụ online; có mô tả nhập file offline.
- docs/report_latex/main.tex: bản báo cáo đầy đủ; chọn XeLaTeX trên Overleaf, chạy 3 lần nếu biên dịch cục bộ.
- body.md: nguồn nội dung 6 chương, tài liệu tham khảo/phụ lục; cover.tex: bìa; header.tex: gói định dạng; build.sh: sinh main.tex bằng Pandoc rồi XeLaTeX; README.txt hướng dẫn.
- figures/kien_truc.png, dashboard_tong_quan.png, khia_canh.png, kiem_tra_cau.png: hình minh họa trong báo cáo.
- requirements.txt: pandas/numpy, scikit-learn, matplotlib, dotenv, emoji, underthesea, torch/transformers/datasets/accelerate, FastAPI/Streamlit.
- requirements-dev.txt: thêm pytest/httpx/scipy/ruff.
- .gitignore: loại dữ liệu raw/processed, model, môi trường ảo, cache. Nếu push Git, dữ liệu không tự lên; phải bổ sung cách tải hoặc gói dữ liệu phù hợp và kiểm tra quyền chia sẻ.
- Dockerfile/docker-compose.yml: hai dịch vụ API/UI, mount models cho API; Dockerfile chỉ copy lexicon vào container, thiếu train.csv nếu baseline tự fit, nên cần model pickle hoặc mount data/processed khi dùng baseline.
- pyproject.toml: version 2.0.0, python >=3.10, config Ruff/pytest; Makefile: shortcut cài thư viện, data, train, test, chạy app.

## 5. Kết quả lưu trong JSON

| Mô hình | Accuracy | Macro-F1 | F1 trung lập |
|---|---:|---:|---:|
| LR v1 | 84.42% | .5859 | .0253 |
| LR balanced v1 | 79.71% | .6451 | .2623 |
| LR balanced v2 | 81.42% | .6598 | .2727 |
| SVM word-char v2 | 83.82% | .6089 | .0935 |
| PhoBERT v1 | 86.82% | .6589 | .1802 |

Test n=1.168. PhoBERT v1 tốt hơn accuracy; baseline balanced v2 tốt hơn nhẹ macro-F1 và neutral. Tránh gọi PhoBERT v2 đã đạt 86,8%: hiện chưa có checkpoint hay báo cáo chạy lại v2. PhoBERT v1 nhận đúng 10/78 lớp trung lập; LR balanced v2 24/78. Lỗi PhoBERT v1: 154; với bình luận khen chê xen lẫn tỷ lệ lỗi 23,5% so 9,8% chỉ một chiều. V2 xử lý 14.415 token teencode; 74% bình luận bị tác động (độ phủ, không phải accuracy); khôi phục dấu bigram 94,46% mức từ với bài test bỏ dấu nhân tạo. V2 không cải thiện mọi mô hình; p của CV5 ghép cặp đều > .05. Baseline bỏ khôi phục dấu đạt .6637 Macro-F1 nhưng đây chỉ là ablation một phép chia. Browser so với Python khớp nhãn 96,32%, accuracy 81,59%, văn bản sau tách từ giống 38,18%. Khía cạnh: precision 82,7%, recall 85,4%, polarity agreement 76,4% trên 2.354 cặp. Những tỷ lệ này không phải đo chất lượng tóm tắt.

## 6. Cách chạy

### Cách nhanh nhất – không cài Python, không cần mạng
Mở `demos/ReviewSense Dashboard-2.html` bằng Chrome/Safari. Chọn Cả tệp CSV/TSV, tải `data/examples/ex1.csv` để thử 100 bình luận (hoặc một câu). Có thể mở `reports/dashboard.html` xem bản cũ. Dashboard offline dùng TF-IDF + LR, không cần checkpoint PhoBERT.

### VS Code – API + Streamlit
Mở thư mục ReviewSense bằng File > Open Folder. Tạo môi trường riêng; khuyến nghị Python 3.11 hoặc 3.12 nếu Python 3.14 không tương thích với thư viện NLP:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
pip install -r requirements-dev.txt
REVIEWSENSE_PREDICTOR=baseline python -m uvicorn api.main:app --port 8000
```

Terminal mới:
```bash
source .venv/bin/activate
python -m streamlit run app/streamlit_app.py
```

API http://localhost:8000/docs ; UI http://localhost:8501.
Nếu muốn lưu baseline thay vì fit lại mỗi khi chạy: `python -m src.baseline_sentiment --class-weight balanced`.
Không cần chạy lại tải dữ liệu/preprocess vì đã có CSV được xử lý. Lưu ý chạy preprocess ghi đè file split.

### Huấn luyện PhoBERT thực sự
Có thể tải ZIP có tên ReviewSense_source.zip lên Colab và chạy notebook (GPU). Khi có checkpoint đã tải xuống, giải nén đúng `models/phobert_sentiment_final/` và chạy:
```bash
REVIEWSENSE_PREDICTOR=phobert python -m uvicorn api.main:app --port 8000
```

### Tái lập có chủ đích
```bash
python -m src.load_dataset
python -m src.split_data --keep-duplicates
python -m src.build_lexicon
python -m src.preprocess
python -m experiments.run_ablation
python -m experiments.analyze_phobert_errors
python -m src.browser_model --check
pytest tests -q
```
Node.js cần cho kiểm tra browser; lệnh tái lập có thể ghi đè data, reports. Nếu bỏ trùng lặp hoặc đổi split thì không dùng phân tích lỗi PhoBERT v1 cũ vì ID tập test có thể khác.

## 7. Việc nên cải thiện
1. Fine-tune PhoBERT v2 trên GPU, có/không trọng số lớp, 3 seed; lưu trọng số và JSON thực tế.
2. Loại trùng trước khi chia, cố định tập test và sử dụng gốc Test UIT-ViSFD nếu cần so với công bố. CV mô hình khôi phục dấu cũng cần học lại từ train của từng fold để tránh nhìn thấy fold validation.
3. Ưu tiên macro-F1 và recall/F1 neutral; đánh giá độ tin cậy, không đánh đồng confidence với accuracy.
4. Gán nhãn teencode và bản tóm tắt bằng người đọc; ROUGE chỉ khi có tóm tắt tham chiếu.
5. Hợp nhất tính năng upload của dashboard v2 vào app/report_template.html để báo cáo mới không mất tính năng. Hiện chức năng v2 chỉ thấy trong HTML độc lập.
6. Đồng bộ README, pyproject, bìa, số kiểm thử, metadata mô hình dấu, và số epoch (config mặc định 3, notebook dùng 6).
7. Thêm phiên bản thư viện khóa, Docker baseline, kiểm tra giới hạn 2000 bình luận và chạy test khi có đủ dependencies. Giữ nguyên báo cáo cũ để đối chiếu.

## 8. Trạng thái kiểm chứng
- Đã kiểm kê 107 file tính cả cache; sao chép và kiểm SHA-256 78 file cần lưu.
- Đã parse cú pháp mọi file Python, kiểm tra CSV, JSON, cấu trúc notebook, ZIP LaTeX và dữ liệu nhúng hai dashboard. PDF pipeline được trích xuất nội dung qua PDFKit.
- Chưa chạy API, Streamlit, toàn bộ pytest hoặc huấn luyện PhoBERT do môi trường Python 3.14 hiện thiếu underthesea, emoji, transformers, fastapi, uvicorn, streamlit, pytest và Node. Không thay đổi môi trường của máy gốc.
- Đã chạy lại riêng TF-IDF + LR balanced từ clean_comment của train/test có sẵn, không qua tiền xử lý runtime và không ghi đè báo cáo. scikit-learn 1.9.1 cho accuracy 0,813356 và macro-F1 0,655201, ma trận [[350,34,25],[27,23,28],[62,42,577]]. Gần nhưng không trùng kết quả đã lưu (0,814212 và 0,659813). Chưa xác định nguyên nhân; phiên bản thư viện/cấu hình môi trường cần khóa để tái lập chính xác.
