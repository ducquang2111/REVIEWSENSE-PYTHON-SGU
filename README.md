# ReviewSense v2 — Phân tích sắc thái và tóm tắt đánh giá sản phẩm thương mại điện tử tiếng Việt bằng PhoBERT

[Repository GitHub](https://github.com/ducquang2111/REVIEWSENSE-PYTHON-SGU) · [Chạy nhanh](#chay-nhanh) · [Kiến trúc hệ thống](#phan-iv) · [Kết quả thực nghiệm](#phan-ix) · [Demo Dashboard](#phan-xiii) · [Báo cáo PDF](docs/ReviewSense.pdf)

ReviewSense là hệ thống NLP end-to-end chuyển các đánh giá sản phẩm tiếng Việt dạng văn bản thành thông tin có cấu trúc: **sắc thái, câu đại diện, khía cạnh được nhận xét và báo cáo trực quan**. Dự án kết hợp TF-IDF + Logistic Regression, PhoBERT fine-tuning, xử lý tiếng Việt, tóm tắt trích rút MMR, FastAPI, Streamlit và Dashboard HTML tự chứa.

| Điểm nổi bật | Kết quả thực tế |
|---|---|
| Dữ liệu nghiên cứu | 7.786 bình luận điện thoại UIT-ViSFD, 3 lớp |
| Quy trình thực nghiệm | Chia 70/15/15; 6 lượt fine-tune v2 trên GPU T4 |
| PhoBERT v2 Weighted (trung bình 3 seed, test raw) | Macro-F1 **69,39%**, F1 Neutral **29,87%** |
| So với PhoBERT v1 lịch sử | Macro-F1 +3,50 điểm %, F1 Neutral +11,85 điểm %, Accuracy −3,54 điểm % |
| Mô hình triển khai | Weighted seed 43, chọn theo validation trong cấu hình Weighted |
| Kiểm thử | Colab 57/57; Mac 54 pass, 3 skipped do thiếu Node.js, 0 fail |
| Sản phẩm | FastAPI, Streamlit, Dashboard HTML offline |

> Không khẳng định v2 vượt trội mọi chỉ số: dự án ưu tiên phân loại cân bằng ba lớp. Kết quả trung bình nhiều seed, kết quả một checkpoint và kết quả sau hiệu chỉnh được phân biệt xuyên suốt tài liệu.

## Mục lục

- [Chạy nhanh](#chay-nhanh)
- [I. Tổng quan về đề tài](#phan-i)
- [II. Logic hình thành bài toán](#phan-ii)
- [III. Mục tiêu và phạm vi](#phan-iii)
- [IV. Kiến trúc và logic hệ thống](#phan-iv)
- [V. Dữ liệu và quá trình xử lý](#phan-v)
- [VI. Quy trình tiền xử lý tiếng Việt](#phan-vi)
- [VII. Xây dựng mô hình Baseline](#phan-vii)
- [VIII. Xây dựng mô hình PhoBERT](#phan-viii)
- [IX. Đánh giá mô hình](#phan-ix)
- [X. Logic tóm tắt đánh giá](#phan-x)
- [XI. Phân tích khía cạnh sản phẩm](#phan-xi)
- [XII. Triển khai hệ thống](#phan-xii)
- [XIII. Dashboard HTML](#phan-xiii)
- [XIV. Thực nghiệm và phân tích lỗi](#phan-xiv)
- [XV. Kiểm thử phần mềm](#phan-xv)
- [XVI. Vai trò thư mục và file](#phan-xvi)
- [XVII. Phát triển từ v1 đến v2](#phan-xvii)
- [XVIII. Công nghệ sử dụng](#phan-xviii)
- [XIX. Đóng góp, hạn chế và hướng phát triển](#phan-xix)
- [XX. Trình diễn dự án](#phan-xx)
- [XXI. Kết luận](#phan-xxi)
- [Tài liệu tham khảo và ghi công](#tai-lieu-tham-khao)

<a name="chay-nhanh"></a>
## Chạy nhanh

### Tải dự án kèm trọng số

Hai checkpoint PhoBERT lớn được quản lý bằng Git LFS. Cần cài Git LFS và Python 3.12 (phiên bản đã dùng trên Mac). Với macOS có Homebrew:

```bash
brew install git-lfs
git lfs install
git clone https://github.com/ducquang2111/REVIEWSENSE-PYTHON-SGU.git
cd REVIEWSENSE-PYTHON-SGU
git lfs pull
git lfs ls-files
```

Nếu đã có thư mục dự án, không clone hoặc fine-tune lại. Kiểm tra các mô hình tại `models/`. Nếu clone chỉ thấy pointer thay cho trọng số thật, chạy `git lfs pull` sau khi cài Git LFS.

### Cài môi trường

```bash
mkdir -p "$HOME/.venvs"
python3.12 -m venv "$HOME/.venvs/reviewsense-v2"
source "$HOME/.venvs/reviewsense-v2/bin/activate"
python -m pip install -r requirements-dev.txt
```

Môi trường ngoài dự án cũng tránh lỗi khi đường dẫn chứa dấu `:`. Node.js là tùy chọn nếu muốn chạy đủ ba ca kiểm thử JavaScript. Có thể sao chép `.env.example` thành `.env` nếu cần đổi cấu hình; không commit `.env` hoặc token.

### Chạy ứng dụng (hai terminal, cùng môi trường)

Terminal 1 — API:

```bash
source "$HOME/.venvs/reviewsense-v2/bin/activate"
python -m uvicorn api.main:app --port 8000
# Nếu chỉ muốn dùng baseline:
# REVIEWSENSE_PREDICTOR=baseline python -m uvicorn api.main:app --port 8000
```

Terminal 2 — giao diện:

```bash
source "$HOME/.venvs/reviewsense-v2/bin/activate"
python -m streamlit run app/streamlit_app.py
```

- Streamlit: <http://localhost:8501/>
- Swagger API: <http://localhost:8000/docs>
- Health: <http://localhost:8000/health>
- Dashboard offline mới nhất: [reports/mac/dashboard.html](reports/mac/dashboard.html) (tải HTML về và mở trực tiếp trong trình duyệt).

### Kiểm thử và tạo Dashboard

```bash
python -m pytest tests -q
bash scripts/verify_mac.sh
python -m src.report_html --input data/processed/test.csv --output reports/mac/dashboard.html --predictor phobert
```

Không cần chạy lại quy trình huấn luyện nếu dữ liệu và mô hình đã đầy đủ. Dockerfile/Compose có trong dự án nhưng chưa xác nhận một lần triển khai Docker hoàn chỉnh. Chi tiết từng phần xem [src](src/README.md), [models](models/README.md), [api](api/README.md), [app](app/README.md), [scripts](scripts/README.md).

---

<a name="phan-i"></a>
## PHẦN I. TỔNG QUAN VỀ ĐỀ TÀI

### 1. Giới thiệu dự án

ReviewSense là hệ thống xử lý ngôn ngữ tự nhiên (Natural Language Processing — NLP) được xây dựng nhằm tự động phân tích, tổng hợp và trực quan hóa các đánh giá sản phẩm bằng tiếng Việt.

Dự án không chỉ thực hiện phân loại cảm xúc đơn thuần, mà hướng tới một hệ thống hoàn chỉnh từ tiếp nhận dữ liệu thô đến cung cấp thông tin có giá trị cho người sử dụng:

1. **Phân tích sắc thái:** Xác định đánh giá mang tính tích cực, tiêu cực hay trung lập.
2. **Tóm tắt đánh giá:** Trích xuất các ý kiến đại diện từ nhiều bình luận.
3. **Phân tích khía cạnh:** Phát hiện người dùng đang nhận xét về pin, camera, hiệu năng, giá cả hoặc các đặc điểm khác.
4. **Trực quan hóa dữ liệu:** Tổng hợp kết quả thành Dashboard tương tác, hỗ trợ khám phá thông tin.

Trọng tâm là ứng dụng PhoBERT kết hợp quy trình tiền xử lý tiếng Việt được nhóm xây dựng, cải tiến cho ngôn ngữ đánh giá trực tuyến.

### 2. Thông tin đồ án

| Nội dung | Thông tin |
|---|---|
| Tên dự án | ReviewSense |
| Phiên bản | 2.0 |
| Học phần | Lập trình Python nâng cao |
| Trường | Trường Đại học Sài Gòn |
| Khoa | Toán – Ứng dụng |
| Ngành | Khoa học dữ liệu |
| Giảng viên | Trịnh Tấn Đạt |
| Lĩnh vực | NLP, Machine Learning, Deep Learning, Data Visualization |
| Ngôn ngữ chính | Python |
| Mô hình chính | PhoBERT-base |

**Thành viên thực hiện:** Nguyễn Quốc Kỳ, Nguyễn Hiếu Ngân, Nguyễn Đức Quang, Trần Đoàn Phương Quyên.

Repository cá nhân lưu và trình bày đồ án nhóm, không đồng nghĩa tác giả duy nhất.

---

<a name="phan-ii"></a>
## PHẦN II. LOGIC HÌNH THÀNH BÀI TOÁN

### 3. Bối cảnh thực tế

Khách hàng thường tham khảo đánh giá của người mua trước khi quyết định mua hàng. Một sản phẩm có thể nhận hàng trăm hoặc hàng nghìn bình luận, ví dụ:

- Máy chạy mượt, pin rất tốt.
- Camera đẹp nhưng máy khá nóng.
- Giá hơi cao so với cấu hình.
- Nhân viên nhiệt tình, giao hàng nhanh.
- Máy dùng cũng bình thường.

Chỉ dựa vào số sao trung bình, người dùng khó xác định sản phẩm tốt ở điểm nào, điều gì bị phàn nàn, pin và camera được khen hay chê, hoặc những ý kiến nào xuất hiện phổ biến.

Giả sử một sản phẩm có 1.000 bình luận; người mua khó đọc hết. ReviewSense hướng tới quy trình:

```text
1.000 bình luận dạng văn bản
              ↓
Phân tích sắc thái tự động
              ↓
Tổng hợp ý kiến quan trọng
              ↓
Phân tích theo khía cạnh sản phẩm
              ↓
Báo cáo trực quan hỗ trợ ra quyết định
```

Mục tiêu cuối cùng không chỉ là dự đoán nhãn cảm xúc mà là **chuyển dữ liệu văn bản phi cấu trúc thành thông tin có thể khai thác**.

### 4. Những khó khăn của bài toán

#### 4.1. Ngôn ngữ tiếng Việt không chuẩn

Bình luận trực tuyến chứa viết tắt, teencode, sai chính tả, từ không dấu, emoji, ký tự kéo dài và từ đa nghĩa. Ví dụ: `Dt đẹp, pin trâu, ko lag, sp okkkkk 👍`. Các dạng `dt`, `ko`, `sp`, `okkkkk` gây khó khăn cho hệ thống xử lý thông thường. Vì vậy nhóm xây dựng bộ tiền xử lý riêng thay vì chỉ đưa văn bản thô vào mô hình.

#### 4.2. Một bình luận có nhiều sắc thái

> Camera chụp ảnh rất đẹp nhưng pin nhanh hết và máy thường xuyên nóng.

| Khía cạnh | Sắc thái minh họa |
|---|---|
| Camera | Tích cực |
| Pin | Tiêu cực |
| Nhiệt độ, hiệu năng | Tiêu cực |

Một nhãn chung có thể làm mất thông tin từng đặc điểm. ReviewSense bổ sung phân tích mức câu/vế.

#### 4.3. Mất cân bằng dữ liệu

Lớp tích cực lớn hơn lớp trung lập đáng kể; mô hình có thể đạt Accuracy cao nhưng nhận diện trung lập kém. Nhóm chia phân tầng, sử dụng trọng số lớp, Macro-F1, hiệu chỉnh logit trung lập và phân tích lỗi từng lớp.

#### 4.4. Khó tổng hợp nhiều bình luận

Sau phân loại hàng nghìn bình luận, người dùng vẫn cần bản tổng hợp. Nhóm xây dựng thuật toán chọn câu đại diện bằng **TF-IDF, Cosine Similarity và Maximal Marginal Relevance (MMR)**.

---

<a name="phan-iii"></a>
## PHẦN III. MỤC TIÊU VÀ PHẠM VI CỦA DỰ ÁN

### 5. Mục tiêu tổng quát

Xây dựng hệ thống phân tích sắc thái và tóm tắt đánh giá tiếng Việt: tiền xử lý ngôn ngữ đánh giá thực tế, phân loại ba lớp, tổng hợp nội dung, trích xuất theo khía cạnh, trực quan hóa, và cung cấp giao diện độc lập với quá trình huấn luyện.

### 6. Mục tiêu cụ thể

| Mục tiêu | Phương pháp thực hiện |
|---|---|
| Chuẩn hóa tiếng Việt | Từ điển, luật ngữ cảnh, emoji, khôi phục dấu, underthesea |
| Mô hình cơ sở | TF-IDF + Logistic Regression |
| Mô hình học sâu | Fine-tune PhoBERT |
| Xử lý mất cân bằng | Class Weight, Neutral Bias |
| Đánh giá | Accuracy, Precision, Recall, F1-score |
| Tóm tắt | TF-IDF + MMR |
| Phân tích khía cạnh | Từ điển từ khóa và sắc thái từng vế |
| Triển khai | FastAPI, Streamlit |
| Trực quan hóa | Dashboard HTML, CSS, JavaScript |
| Kiểm thử | Pytest, kiểm thử API và app trực tiếp |

**Phạm vi:** 7.786 bình luận điện thoại từ UIT-ViSFD; chưa chứng minh tổng quát hóa sang mọi ngành hàng. Bài toán chính phân loại văn bản ba lớp, tóm tắt trích rút và phân tích khía cạnh bằng luật kết hợp mô hình sắc thái, không phải mô hình ABSA đa nhiệm riêng.

---

<a name="phan-iv"></a>
## PHẦN IV. KIẾN TRÚC TỔNG THỂ VÀ LOGIC HỆ THỐNG

### 7. Hai luồng hoạt động chính

#### 7.1. Training Pipeline

```mermaid
flowchart TD
    A["UIT-ViSFD"] --> B["Thu thập và suy ra nhãn"]
    B --> C["Dữ liệu thô"]
    C --> D["Chia Train / Validation / Test"]
    D --> E["Học mô hình khôi phục dấu từ Train"]
    E --> F["Tiền xử lý tiếng Việt v2"]
    F --> G["TF-IDF + Logistic Regression"]
    F --> H["Fine-tune PhoBERT"]
    G --> I["Đánh giá mô hình"]
    H --> I
    I --> J["Lựa chọn và hiệu chỉnh mô hình"]
    J --> K["Lưu checkpoint"]
    I --> L["Báo cáo thực nghiệm"]
```

Luồng huấn luyện tạo mô hình. Sau khi hoàn thành, nhóm không cần huấn luyện lại mỗi lần mở ứng dụng.

#### 7.2. Inference Pipeline

```mermaid
flowchart TD
    A["Người dùng nhập hoặc tải đánh giá"] --> B["Streamlit"]
    B --> C["FastAPI"]
    C --> D["Tiền xử lý dùng chung"]
    D --> E["Mô hình đã huấn luyện"]
    E --> F["Phân loại sắc thái"]
    F --> G["Thống kê cảm xúc"]
    F --> H["Tóm tắt từng nhóm"]
    F --> I["Phân tích khía cạnh"]
    G --> J["Streamlit"]
    H --> J
    I --> K["Dashboard HTML"]
```

Giao diện không tự huấn luyện và không trực tiếp quản lý mô hình học sâu. FastAPI nhận yêu cầu, gọi mô hình, trả kết quả. Sự phân tách giúp dễ bảo trì, kiểm thử và mở rộng.

### 8. Cấu trúc dự án

| Thư mục | Vai trò |
|---|---|
| [data/](data/README.md) | Dữ liệu và tài nguyên tiền xử lý |
| [src/](src/README.md) | Mã nguồn NLP và mô hình |
| [models/](models/README.md) | Trọng số đã huấn luyện |
| [notebooks/](notebooks/README.md) | Nghiên cứu và huấn luyện thực nghiệm |
| [experiments/](experiments/README.md) | Đối chứng và phân tích lỗi |
| [api/](api/README.md) | Dịch vụ HTTP |
| [app/](app/README.md) | Giao diện và Dashboard |
| [reports/](reports/README.md) | Thực nghiệm và kiểm thử |
| [tests/](tests/README.md) | Kiểm thử tính đúng đắn |
| [scripts/](scripts/README.md) | Tự động hóa thiết lập và vận hành |
| [demos/](demos/README.md) | Bản trình diễn |
| [docs/](docs/README.md) | Báo cáo PDF, nguồn LaTeX, tài liệu và nhật ký |

```text
data → src → models → api → app
         ↓
    experiments → reports → docs

tests → kiểm tra src, api, app và Dashboard
```

Mỗi thư mục là một tầng trong quy trình phát triển, không phải phần độc lập. Tất cả 28 thư mục nội dung có README riêng (tính cả README gốc).

---

<a name="phan-v"></a>
## PHẦN V. DỮ LIỆU VÀ QUÁ TRÌNH XỬ LÝ

### 9. Nguồn dữ liệu

Nhóm sử dụng **UIT-ViSFD**, chọn 7.786 bình luận về điện thoại từ tập huấn luyện gốc. Đây không phải bộ dữ liệu toàn bộ do nhóm tự thu thập.

File [data/raw/raw_reviews.csv](data/raw/raw_reviews.csv) được tạo bởi [src/load_dataset.py](src/load_dataset.py).

#### 9.1. Cấu trúc dữ liệu thô

| Cột | Ý nghĩa |
|---|---|
| `index` | Định danh bình luận |
| `comment` | Nội dung đánh giá |
| `n_star` | Số sao đánh giá |
| `date_time` | Thời gian đánh giá |
| `label` | Nhãn sắc thái |
| `label_id` | Nhãn dạng số |
| `aspect_label` | Nhãn khía cạnh và sắc thái |
| `source` | Nguồn dữ liệu |
| `source_split` | Tập dữ liệu gốc |

### 10. Chuyển bài toán khía cạnh thành phân loại bình luận

UIT-ViSFD chứa thông tin sắc thái theo từng khía cạnh. Ví dụ minh họa: «Camera đẹp, pin yếu» có CAMERA Positive và BATTERY Negative. Mô hình chính lại cần một nhãn cho toàn bộ bình luận.

Quy tắc suy ra nhãn trong `load_dataset.py`:

1. Đếm số khía cạnh Positive, Negative và Neutral.
2. Chọn lớp có số lượng khía cạnh lớn nhất nếu duy nhất.
3. Nếu hòa hoặc không có khía cạnh mang sắc thái phù hợp thì dùng số sao.

| Số sao | Nhãn dự phòng |
|---|---|
| 1–2 | Tiêu cực |
| 3 | Trung lập |
| 4–5 | Tích cực |

| Label | Label ID |
|---|---:|
| Negative | 0 |
| Neutral | 1 |
| Positive | 2 |

Ánh xạ dùng thống nhất qua `src/config.py`. Nhãn mức bình luận là nhãn suy diễn, không phải toàn bộ được con người gán trực tiếp cho mục tiêu phân loại tổng thể; đây là hạn chế khi phân tích lỗi.

### 11. Phân tích dữ liệu

| Sắc thái | Số lượng | Tỷ lệ |
|---|---:|---:|
| Tiêu cực | 2.729 | 35,05% |
| Trung lập | 519 | 6,67% |
| Tích cực | 4.538 | 58,28% |
| **Tổng** | **7.786** | **100%** |

```mermaid
pie showData
    title Phân bố nhãn toàn bộ dữ liệu
    "Tiêu cực" : 2729
    "Trung lập" : 519
    "Tích cực" : 4538
```

Lớp trung lập chỉ chiếm 6,67%, do đó Accuracy không đủ phản ánh khả năng nhận diện các lớp thiểu số.

### 12. Chia tập dữ liệu

File [src/split_data.py](src/split_data.py) sử dụng Stratified Split (phân tầng) theo tỷ lệ xấp xỉ 70/15/15, seed cố định.

| Tập | Tổng | Tiêu cực | Trung lập | Tích cực |
|---|---:|---:|---:|---:|
| Train | 5.450 | 1.910 | 363 | 3.177 |
| Validation | 1.168 | 410 | 78 | 680 |
| Test | 1.168 | 409 | 78 | 681 |
| **Tổng** | **7.786** | **2.729** | **519** | **4.538** |

- Train: học tham số mô hình, xây dựng mô hình khôi phục dấu.
- Validation: lựa chọn checkpoint, early stopping và hiệu chỉnh.
- Test: đánh giá sau lựa chọn, không dùng để chọn checkpoint hoặc tham số.

Nhóm chia dữ liệu trước khi học thành phần khôi phục dấu để tránh học từ test:

```text
Dữ liệu thô → Chia Train/Validation/Test
→ Học mô hình khôi phục dấu từ Train
→ Áp dụng tiền xử lý lên cả ba tập
```

**Hạn chế:** split lịch sử sử dụng `--keep-duplicates` để duy trì đối chứng v1. Kiểm tra khóa bình luận chuẩn hóa cho thấy hai khóa trùng giữa train và validation; không phát hiện khóa trùng giữa train và test hoặc validation và test theo khóa này. Thực nghiệm tương lai nên loại trùng trước khi chia và kiểm tra near-duplicate.

Dữ liệu đã xử lý nằm trong [data/processed](data/processed/README.md). File `error_cases.csv` là 154 lỗi v1 lịch sử, không dùng để fine-tune v2.

Tái lập khi cần (các lệnh sẽ ghi lại dữ liệu, không chạy nếu muốn giữ artifact hiện tại):

```bash
python -m src.load_dataset
python -m src.split_data --keep-duplicates
python -m src.build_lexicon
python -m src.preprocess
```

---

<a name="phan-vi"></a>
## PHẦN VI. QUY TRÌNH TIỀN XỬ LÝ TIẾNG VIỆT

### 13. Vì sao tiền xử lý là một đóng góp quan trọng?

Ngôn ngữ đánh giá trực tuyến khác văn bản tiếng Việt chuẩn. Tiền xử lý giúp giảm nhiễu, đồng nhất cách biểu diễn từ, bảo toàn tín hiệu cảm xúc, hỗ trợ hiểu từ viết tắt và hạn chế khác biệt giữa train/suy luận.

File chính: [src/preprocess.py](src/preprocess.py), [src/normalizer.py](src/normalizer.py), [src/build_lexicon.py](src/build_lexicon.py).

### 14. Pipeline tiền xử lý v2

```text
Văn bản đầu vào
→ Chuẩn hóa Unicode và chữ thường
→ Loại thông tin liên hệ và URL
→ Chuẩn hóa Emoji / Emoticon
→ Tách câu
→ Xử lý dấu câu và ký tự nhiễu
→ Chuẩn hóa Teencode theo ngữ cảnh
→ Khôi phục dấu tiếng Việt
→ Tách từ bằng underthesea
→ Văn bản chuẩn hóa
```

#### 14.1. Chuẩn hóa Unicode

Unicode NFC đồng nhất các chuỗi tiếng Việt có thể giống nhau về hiển thị nhưng khác cách biểu diễn; chuyển thành chữ thường.

#### 14.2. Loại thông tin không cần thiết

Xóa URL, email, số điện thoại và ký tự nhiễu; giữ những dấu có ý nghĩa thích hợp như ! và ?. Mục tiêu giảm nhiễu trước phân loại, không phải một hệ thống ẩn danh tuyệt đối cho mọi dữ liệu.

#### 14.3. Chuẩn hóa Emoji

File [emoji_vi.json](data/lexicon/emoji_vi.json). Thay vì xóa toàn bộ emoji, nhóm chuyển một số emoji/emoticon thành từ tiếng Việt cùng sắc thái.

| Emoji | Biểu diễn |
|---|---|
| 👍 | tốt |
| 👎 | tệ |
| 😭 | buồn |
| ❤️ | yêu thích |
| 😂 | cười |
| 😡 | tức giận |

#### 14.4. Chuẩn hóa Teencode

File [teencode.json](data/lexicon/teencode.json).

| Ví dụ văn bản gốc | Dạng chuẩn minh họa |
|---|---|
| ko | không |
| dc | được |
| sp | sản phẩm |
| dt | điện thoại (tùy ngữ cảnh) |
| rùi | rồi |

Từ điển v2 mở rộng và bổ sung luật ngữ cảnh. Token k có thể là “không” hoặc đơn vị tiền/số lượng; không thể thay mọi token đa nghĩa bằng ánh xạ cứng bất kể ngữ cảnh. Luật nằm tại `normalizer.py`, từ điển ở [data/lexicon](data/lexicon/README.md).

### 15. Đánh giá bộ chuẩn hóa v1 và v2

Nguồn: [reports/ablation.json](reports/ablation.json).

| Cấu hình | Token Teencode xử lý | Bình luận chịu tác động | Tỷ lệ |
|---|---:|---:|---:|
| Từ điển v1 | 7.819 | 4.162 | 53,5% |
| V2 Dictionary Only | 12.198 | 5.304 | 68,1% |
| V2 Full | 14.415 | 5.760 | 74,0% |

```mermaid
xychart-beta
    title "Ty le binh luan chiu tac dong (%)"
    x-axis ["V1", "V2 Dictionary", "V2 Full"]
    y-axis "Phan tram" 0 --> 100
    bar [53.5, 68.1, 74.0]
```

Số mục từ điển trong thực nghiệm tăng 56 → 356. Độ phủ cao không tự động đồng nghĩa với độ chính xác phân loại cao; cần đo tác động từng cấu hình.

### 16. Khôi phục dấu tiếng Việt

Ví dụ `may dep pin tot` có thể tương ứng nhiều dạng tiếng Việt có dấu. Nhóm xây dựng mô hình thống kê Unigram, Bigram và Viterbi.

#### 16.1. Unigram

Xét khả năng xuất hiện của một từ riêng lẻ: $P(w_i)$. Hạn chế: không xét từ đứng trước.

#### 16.2. Bigram

Xét xác suất từ hiện tại khi biết từ đứng trước: $P(w_i\mid w_{i-1})$.

Kết hợp Bigram và Unigram:

$$
P(w_i\mid w_{i-1})=
\lambda P_{\text{bigram}}(w_i\mid w_{i-1})+
(1-\lambda)P_{\text{unigram}}(w_i)
$$

Trong code, $\lambda=0.7$; xác suất unigram được tính cho các ứng viên của dạng không dấu, nhằm hỗ trợ khi ngữ cảnh bigram hiếm/thiếu.

#### 16.3. Viterbi

Nếu mỗi từ có nhiều ứng viên dấu, thử mọi tổ hợp rất tốn kém. Viterbi dùng quy hoạch động để chọn chuỗi ứng viên có tổng điểm log-xác suất tốt nhất và truy vết đường đi. Bộ khôi phục dấu cũng hạn chế thay đổi văn bản đã có dấu (chỉ xét vị trí đủ điều kiện).

Tài nguyên [data/lexicon/diacritic_model.json](data/lexicon/diacritic_model.json):

- Học từ tập train.
- 193.247 token trong metadata.
- 2.450 dạng từ không dấu có ứng viên.
- 328 dạng rare_plain.

#### 16.4. Kết quả khôi phục dấu

| Phương pháp | Word Accuracy |
|---|---:|
| Không khôi phục dấu | 17,46% |
| Unigram | 84,61% |
| Bigram + Viterbi | **94,46%** |

Bài thử trên 5.629 câu, 80.584 token, tạo đầu vào bằng cách bỏ dấu của văn bản có dấu. Đây là **Word Accuracy của bài kiểm tra khôi phục dấu**, không phải Accuracy phân loại cảm xúc. Tỷ lệ thay đổi sai trên văn bản có dấu khoảng 0,403%.

### 17. Tách từ tiếng Việt

Khoảng trắng không luôn là ranh giới từ hoàn chỉnh (điện thoại, sản phẩm, hài lòng, hiệu năng). Nhóm dùng underthesea, ví dụ minh họa `điện thoại có hiệu năng rất tốt` → `điện_thoại có hiệu_năng rất tốt`.

Sau tiền xử lý, dữ liệu lưu cột `clean_comment`. Baseline và PhoBERT dùng cùng quy trình thống nhất khi huấn luyện/suy luận.

---

<a name="phan-vii"></a>
## PHẦN VII. XÂY DỰNG MÔ HÌNH BASELINE

### 18. Tại sao cần Baseline?

Nhóm xây dựng mô hình ML truyền thống để có mức tham chiếu, đánh giá tiền xử lý, so sánh với học sâu, chạy khi thiếu PhoBERT và cung cấp mô hình nhẹ cho JavaScript offline.

File [src/baseline_sentiment.py](src/baseline_sentiment.py).

### 19. Phương pháp TF-IDF

Văn bản không thể đưa thẳng vào Logistic Regression; TF-IDF biểu diễn văn bản thành vector số.

- Term Frequency: mức độ xuất hiện của từ trong văn bản.
- Inverse Document Frequency: giảm trọng số từ xuất hiện phổ biến nhiều văn bản.

$$
\operatorname{TFIDF}(t,d)=\operatorname{TF}(t,d)\times\operatorname{IDF}(t)
$$

| Tham số | Giá trị |
|---|---|
| n-gram | Unigram + Bigram |
| max_features | 10.000 |
| Dấu câu đặc biệt | ! và ? |
| Classifier | Logistic Regression |
| max_iter | 1.000 |

Bigram giúp học cụm như “không tốt”, “pin yếu”, “rất đẹp”, “không lag”, thay vì chỉ từng từ.

### 20. Logistic Regression

```text
clean_comment → TF-IDF Vectorizer → Vector đặc trưng
→ Logistic Regression → Xác suất Negative / Neutral / Positive
```

Mô hình lưu ở `models/baseline_tfidf.pkl`, gồm cả vectorizer và classifier trong Pipeline. [src/baseline_predictor.py](src/baseline_predictor.py) nạp mô hình và cung cấp API predictor tương thích PhoBERT.

### 21. Kết quả Baseline

Thực nghiệm đối chứng Mac; nguồn [reports/baseline_v1_v2_retest.json](reports/baseline_v1_v2_retest.json).

| Mô hình | Accuracy | Macro-F1 | F1 Neutral |
|---|---:|---:|---:|
| Baseline v1 Plain | 83,73% | 57,27% | 0,00% |
| Baseline v1 Balanced | 79,02% | 62,76% | 22,09% |
| Baseline v2 Plain | 83,90% | 58,24% | 2,53% |
| Baseline v2 Balanced | 81,34% | **65,52%** | **25,99%** |

Baseline v1 Plain có Accuracy khá cao nhưng F1 trung lập bằng 0: không nhận diện đúng lớp trung lập trong lần đối chứng này. Class balancing nâng F1 Neutral rõ rệt; đây là cơ sở để thử tiếp class weight cho PhoBERT.

Baseline v2 Balanced trên Colab riêng biệt đạt Accuracy 81,42%, Macro-F1 65,98%, F1 Neutral 27,27%. Không trộn với số liệu đối chứng trên Mac.

---

<a name="phan-viii"></a>
## PHẦN VIII. XÂY DỰNG MÔ HÌNH PHOBERT

### 22. Tại sao lựa chọn PhoBERT?

TF-IDF biểu diễn qua sự xuất hiện của từ/cụm từ. Sắc thái của từ lại phụ thuộc ngữ cảnh: “Máy tốt”, “Máy không tốt”, “Tưởng máy tốt nhưng dùng khá thất vọng”. PhoBERT dùng Transformer để tạo biểu diễn ngữ cảnh tiếng Việt; nhóm chọn để khai thác ngữ nghĩa so với mô hình túi từ.

### 23. Kiến trúc mô hình

PhoBERT-base với đầu phân loại ba lớp; cấu hình từ checkpoint.

| Thành phần | Giá trị |
|---|---|
| Kiến trúc | RoBERTa Sequence Classification |
| Transformer layers | 12 |
| Hidden size | 768 |
| Attention heads | 12 |
| Vocabulary size | 64.001 |
| Số lớp đầu ra | 3 |
| Độ dài đầu vào tối đa thực nghiệm | 256 token |

```text
Văn bản chuẩn hóa → PhoBERT Tokenizer (BPE)
→ Input IDs + Attention Mask → 12 Transformer Layers
→ Classification Head → 3 logits → Softmax
→ 3 xác suất sắc thái → Nhãn dự đoán
```

File [src/phobert_sentiment.py](src/phobert_sentiment.py), notebook [train_phobert_colab_v2.ipynb](notebooks/train_phobert_colab_v2.ipynb).

### 24. Fine-tuning là gì trong dự án?

Không huấn luyện mô hình ngôn ngữ mới từ đầu. Nhóm nạp pretrained PhoBERT-base, bổ sung đầu phân loại, dùng bình luận có nhãn, cập nhật tham số, chọn checkpoint theo validation và lưu trọng số suy luận. Đây là Transfer Learning qua Fine-tuning. V2 được fine-tune từ pretrained base, không warm-start từ checkpoint v1.

### 25. Cấu hình huấn luyện v2

| Tham số | Giá trị |
|---|---|
| Mô hình nền | PhoBERT-base |
| GPU | NVIDIA Tesla T4 |
| Batch size train | 16 |
| Learning rate | 2 × 10⁻⁵ |
| Max length | 256 |
| Epoch tối đa | 6 |
| Early stopping patience | 2 |
| Random seeds | 42, 43, 44 |
| Hàm mất mát | Plain và Weighted Cross-Entropy |
| Chọn checkpoint | Validation Macro-F1 |

$$
2\ \text{cấu hình}\times 3\ \text{seed}=6\ \text{lượt huấn luyện}
$$

Nhiều seed giúp đo mức biến động kết quả thay vì chỉ một lần huấn luyện.

### 26. Giải quyết mất cân bằng bằng Class Weight

Plain dùng Cross-Entropy thông thường; Weighted dùng trọng số theo nghịch đảo tần suất lớp:

$$
w_c=\frac{N}{K N_c}
$$

Trong đó N là tổng mẫu train, K là số lớp, N_c là số mẫu lớp c.

| Lớp | Số mẫu | Trọng số xấp xỉ |
|---|---:|---:|
| Tiêu cực | 1.910 | 0,95 |
| Trung lập | 363 | 5,00 |
| Tích cực | 3.177 | 0,57 |

Lớp trung lập có trọng số lớn nhất; lỗi của mẫu lớp đó góp phần nhiều hơn vào loss. Mục tiêu là tăng khả năng phân loại lớp thiểu số thay vì chỉ tối ưu lớp đa số.

### 27. Hiệu chỉnh kết quả dự đoán

#### Neutral Bias

Cộng vào logit của lớp trung lập:

$$
z'_{\text{neutral}}=z_{\text{neutral}}+b
$$

Checkpoint triển khai dùng b = 0,3 để hỗ trợ tăng khả năng dự đoán trung lập.

#### Temperature Scaling

$$
p_i=\frac{\exp(z_i'/T)}{\sum_j\exp(z_j'/T)}
$$

Sử dụng T = 1,1. Temperature scaling điều chỉnh phân bố xác suất; không thay đổi nhãn argmax nếu giữ nguyên các logit đã hiệu chỉnh và T > 0. Tham số nằm trong `models/phobert_sentiment_final/inference_config.json`; tìm trên validation, không tối ưu lại trên test.

---

<a name="phan-ix"></a>
## PHẦN IX. ĐÁNH GIÁ MÔ HÌNH

### 28. Các chỉ số

File [src/evaluate.py](src/evaluate.py).

$$
\operatorname{Accuracy}=\frac{\text{Số mẫu dự đoán đúng}}{\text{Tổng số mẫu}}
$$

$$
\operatorname{Precision}=\frac{TP}{TP+FP}
$$

$$
\operatorname{Recall}=\frac{TP}{TP+FN}
$$

$$
F1=2\frac{\operatorname{Precision}\times\operatorname{Recall}}{\operatorname{Precision}+\operatorname{Recall}}
$$

$$
\operatorname{MacroF1}=\frac{F1_{negative}+F1_{neutral}+F1_{positive}}{3}
$$

Macro-F1 cho mỗi lớp mức ảnh hưởng như nhau, phù hợp để đánh giá mất cân bằng. Đây là tiêu chí trọng tâm của nghiên cứu.

### 29. Kết quả PhoBERT v2

Tập test 1.168 mẫu; kết quả sau huấn luyện **trước Neutral Bias**. Nguồn: [reports/colab/phobert_plain.json](reports/colab/phobert_plain.json) và [reports/colab/phobert_weighted.json](reports/colab/phobert_weighted.json).

| Cấu hình | Seed | Accuracy | Macro-F1 | F1 Neutral |
|---|---:|---:|---:|---:|
| Plain | 42 | 86,90% | 68,02% | 23,36% |
| Plain | 43 | 85,96% | 64,86% | 14,29% |
| Plain | 44 | 86,30% | 69,61% | 29,53% |
| Weighted | 42 | 85,27% | **70,12%** | **30,30%** |
| Weighted | 43 | 84,67% | 69,77% | 29,52% |
| Weighted | 44 | 79,88% | 68,28% | 29,77% |

### 30. So sánh tổng thể các mô hình

| Mô hình | Accuracy | Macro-F1 | F1 Neutral |
|---|---:|---:|---:|
| Baseline v1 Balanced | 79,02% | 62,76% | 22,09% |
| Baseline v2 Balanced — Mac | 81,34% | 65,52% | 25,99% |
| PhoBERT v1 lịch sử | **86,82%** | 65,89% | 18,02% |
| PhoBERT v2 Plain — Mean | 86,39% | 67,50% | 22,39% |
| PhoBERT v2 Weighted — Mean | 83,28% | **69,39%** | **29,87%** |

```mermaid
xychart-beta
    title "So sanh Macro-F1 (%)"
    x-axis ["LR v1 Bal", "LR v2 Bal", "PhoBERT v1", "V2 Plain", "V2 Weighted"]
    y-axis "Macro-F1 (%)" 0 --> 100
    bar [62.76, 65.52, 65.89, 67.50, 69.39]
```

```mermaid
xychart-beta
    title "So sanh F1 Neutral (%)"
    x-axis ["LR v1 Bal", "LR v2 Bal", "PhoBERT v1", "V2 Plain", "V2 Weighted"]
    y-axis "F1 Neutral (%)" 0 --> 100
    bar [22.09, 25.99, 18.02, 22.39, 29.87]
```

Weighted mean ± sample SD: Accuracy 83,28 ± 2,96%; Macro-F1 69,39 ± 0,97%; Macro Precision 69,39 ± 0,24%; Macro Recall 72,59 ± 1,35%. Mean của ba seed không phải kết quả một checkpoint cụ thể.

### 31. V2 có thực sự tốt hơn V1 không?

| Chỉ số (Weighted mean so với v1 lịch sử) | Thay đổi |
|---|---:|
| Accuracy | −3,54 điểm % |
| Macro-F1 | +3,50 điểm % |
| F1 Neutral | +11,85 điểm % |

PhoBERT v2 Weighted phân loại cân bằng hơn giữa ba lớp, cải thiện F1 trung lập nhưng đánh đổi Accuracy tổng thể. Không khẳng định vượt trội ở mọi mặt hoặc chênh lệch có ý nghĩa thống kê khi chưa có kiểm định v1–v2 mới. V1 là số liệu lịch sử; pipeline tiền xử lý lần huấn luyện lịch sử có thể khác v2.

### 32. Tại sao chọn Weighted seed 43 để triển khai?

| Seed trong cấu hình Weighted | Validation Macro-F1 |
|---|---:|
| 42 | 69,79% |
| 43 | **70,49%** |
| 44 | 69,23% |

Weighted seed 42 có test Macro-F1 cao hơn seed 43, nhưng không chọn dựa trên điểm test. Weighted seed 43 được chọn theo validation trong cấu hình Weighted và mục tiêu ưu tiên lớp thiểu số.

Lưu ý: Plain seed 43 có Validation Macro-F1 khoảng 71,12%. Do đó, Weighted seed 43 không phải checkpoint có Validation Macro-F1 cao nhất trong cả sáu lượt, mà là lựa chọn trong phương án Weighted. Không đánh tráo tiêu chí này khi báo cáo.

### 33. Hiệu quả của mô hình triển khai

| Chỉ số test — Weighted seed 43 | Trước hiệu chỉnh | Sau hiệu chỉnh |
|---|---:|---:|
| Accuracy | 84,67% | 82,96% |
| Macro-F1 | 69,77% | 69,24% |
| F1 Neutral | 29,52% | 29,72% |
| Recall Neutral | 39,74% | 47,44% |

Hiệu chỉnh tăng Recall trung lập, nhưng giảm Accuracy và Macro-F1 trên test. Precision Neutral giảm từ 23,48% xuống 21,64%.

Ma trận nhầm lẫn sau hiệu chỉnh (hàng thực tế, cột dự đoán):

| Thực tế / Dự đoán | Tiêu cực | Trung lập | Tích cực |
|---|---:|---:|---:|
| Tiêu cực | 349 | 52 | 8 |
| Trung lập | 22 | 37 | 19 |
| Tích cực | 16 | 82 | 583 |

Trong 78 bình luận trung lập có 37 dự đoán đúng, 22 bị dự đoán tiêu cực và 19 tích cực. Lớp trung lập vẫn là thách thức lớn nhất. Temperature scaling riêng cho Weighted seed 43 cũng không cho thấy cải thiện ECE trên test (xấp xỉ 0,04994 → 0,05102).

Xem bảng so sánh đầy đủ tại [reports/phobert_v1_v2_comparison.csv](reports/phobert_v1_v2_comparison.csv), [nhật ký thực nghiệm](docs/NHAT_KY_THUC_NGHIEM_V2.md) và [README báo cáo](reports/README.md).

---

<a name="phan-x"></a>
## PHẦN X. LOGIC TÓM TẮT ĐÁNH GIÁ

### 34. Tóm tắt trong ReviewSense là gì?

Hệ thống dùng **Extractive Summarization (tóm tắt trích rút)**: chọn câu/vế có sẵn trong bình luận làm nội dung đại diện, không dùng mô hình chính để sinh đoạn văn hoàn toàn mới.

File [src/summarize_extractive.py](src/summarize_extractive.py).

### 35. Quy trình tóm tắt

```mermaid
flowchart TD
    A["Nhiều bình luận"] --> B["Phân loại sắc thái toàn bình luận"]
    B --> C["Tách câu và vế tương phản"]
    C --> D["Dự đoán sắc thái từng vế"]
    D --> E["Nhóm tích cực"]
    D --> F["Nhóm trung lập"]
    D --> G["Nhóm tiêu cực"]
    E --> H["TF-IDF trong từng nhóm"]
    F --> H
    G --> H
    H --> I["Cosine Similarity"]
    I --> J["MMR"]
    J --> K["Các câu đại diện theo từng nhóm"]
```

Ví dụ “Camera rất tốt nhưng pin khá yếu”: thay vì đưa mọi ý vào nhóm sắc thái chung, hệ thống tách và phân tích hai vế. Điều này giúp tóm tắt thể hiện cả ưu và nhược điểm.

Phân bố tổng thể tính theo bình luận hợp lệ, còn câu đại diện lấy theo nhãn của từng vế. Hai đơn vị phân tích khác nhau, nên không đồng nhất tỷ lệ bình luận và tỷ lệ câu/vế.

### 36. Cosine Similarity

Sau biểu diễn câu bằng TF-IDF, đo tương đồng:

$$
\operatorname{sim}(A,B)=\frac{A^\top B}{\lVert A\rVert\lVert B\rVert}
$$

“Pin dùng được rất lâu” và “Thời lượng pin rất tốt” có thể cùng nói đến ưu điểm. Nếu chọn cả hai, nội dung có thể lặp; Cosine Similarity giúp đo mức độ giống nhau (dựa trên đặc trưng từ/cụm từ, không phải bảo đảm hiểu mọi diễn đạt đồng nghĩa).

### 37. Thuật toán MMR

MMR cân bằng 2 tiêu chí: câu có tính đại diện và ít trùng với các câu đã chọn.

$$
MMR(i)=\lambda\operatorname{Centrality}(i)-
(1-\lambda)\max_{j\in S}\operatorname{sim}(i,j)
$$

- i: câu đang xét; S: tập câu đã chọn.
- Centrality: tương đồng trung bình với các câu khác.
- Hệ số mặc định λ = 0,7.
- Mặc định chọn ba câu đại diện mỗi nhóm cảm xúc, hoặc ít hơn nếu không đủ vế hợp lệ.

Nhóm ưu tiên tính đại diện nhưng phạt sự trùng lặp; lựa chọn câu gốc nên dễ giải thích và không cần huấn luyện thêm mô hình sinh.

**ViT5:** [src/summarize_abstractive.py](src/summarize_abstractive.py) là thành phần thử nghiệm; ViT5 chưa fine-tune riêng cho bài toán tóm tắt đánh giá này, không nằm trong luồng triển khai chính.

---

<a name="phan-xi"></a>
## PHẦN XI. PHÂN TÍCH KHÍA CẠNH SẢN PHẨM

### 38. Aspect Analysis

Phân loại tổng thể hỏi “đánh giá tích cực hay tiêu cực?”, còn phân tích khía cạnh hỏi “người dùng khen/chê đặc điểm nào?”.

Chín nhóm khía cạnh chuyên biệt và một nhóm chung:

| Mã | Ý nghĩa |
|---|---|
| BATTERY | Pin và sạc |
| CAMERA | Camera |
| PERFORMANCE | Hiệu năng |
| SCREEN | Màn hình |
| DESIGN | Thiết kế |
| PRICE | Giá |
| FEATURES | Tính năng |
| STORAGE | Bộ nhớ |
| SER&ACC | Dịch vụ và phụ kiện |
| GENERAL | Đánh giá chung |

Từ điển được khai báo trong [src/report_html.py](src/report_html.py).

### 39. Ví dụ thực tế từ Dashboard Mac

Bình luận có trong báo cáo Mac:

> Sài hơn 2 tháng thấy khá là tuyệt vời sạc nhanh pin trâu. Cấu hình thì ổn thôi không mạnh lắm nhưng vẫn cho 5 sao vì phục vụ

Mô hình phân loại tổng thể **tích cực — confidence 94,11%**.

| Vế nhận xét | Khía cạnh | Sắc thái dự đoán | Confidence |
|---|---|---|---:|
| Sài hơn 2 tháng thấy khá là tuyệt vời sạc nhanh pin trâu | Pin và sạc | Tích cực | 94,80% |
| Cấu hình thì ổn thôi không mạnh lắm | Hiệu năng | Trung lập | 80,80% |
| nhưng vẫn cho 5 sao vì phục vụ | Dịch vụ | Tích cực | 84,00% |

Các kết quả lấy từ `reports/mac/dashboard.html`, không phải số liệu minh họa tự tạo. Một bình luận tích cực vẫn có thể chứa nhận xét trung lập/tiêu cực ở khía cạnh cụ thể.

### 40. Phương pháp thực hiện

Kết hợp luật nhận diện từ khóa khía cạnh và mô hình PhoBERT phân loại từng vế. Với câu “Pin rất tốt”: phát hiện từ pin; gán BATTERY; dự đoán sắc thái vế; gắn sắc thái cho khía cạnh. Một vế có thể nhắc đến nhiều khía cạnh.

Đây là phương pháp lai ghép luật + Deep Learning, chưa phải mô hình ABSA được fine-tune riêng đa nhiệm cho từng khía cạnh.

| Đối chiếu metadata `aspect_check` của Dashboard Mac | Kết quả |
|---|---:|
| Precision nhận diện khía cạnh | 82,7% |
| Recall nhận diện khía cạnh | 85,4% |
| Mức đồng thuận sắc thái trong kiểm tra khía cạnh | 77,5% |
| Số cặp ghi nhận | 2.354 |

---

<a name="phan-xii"></a>
## PHẦN XII. TRIỂN KHAI HỆ THỐNG

### 41. FastAPI — Backend

Thư mục [api/](api/README.md): `main.py`, `__init__.py`, README. FastAPI trung gian giữa mô hình ML/DL và giao diện; mô hình nạp tại lần gọi đầu, giữ trong tiến trình.

```text
Request giao diện → Kiểm tra dữ liệu
→ Nạp/gọi predictor → Tiền xử lý → Dự đoán
→ Đóng gói kết quả → Response JSON hoặc HTML
```

| Endpoint | Method | Chức năng |
|---|---|---|
| / | GET | Thông tin dịch vụ |
| /health | GET | Trạng thái, model_loaded, predictor |
| /predict | POST | Phân tích bình luận đơn |
| /predict_batch | POST | Phân tích hàng loạt |
| /summarize | POST | Phân bố sắc thái, câu đại diện |
| /report | POST | Xuất báo cáo HTML |

Ví dụ request:

```json
{
  "text": "Điện thoại chạy rất mượt và pin tốt."
}
```

Các trường trả về gồm `original_text`, `processed_text`, `label`, `confidence`, `probabilities`, `num_words`, `skipped`. Nếu văn bản sau tiền xử lý dưới hai từ, đánh dấu skipped. Giới hạn mặc định 2.000 bình luận/lần. Kiểm tra đầu vào trống, vượt giới hạn, thiếu mô hình và sai độ dài metadata. Khi gọi health, xem cả `model_loaded` chứ không chỉ status.

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{"text":"Điện thoại chạy rất mượt và pin tốt."}'
```

### 42. Streamlit — Frontend

File [app/streamlit_app.py](app/streamlit_app.py). Giao diện chỉ gọi API và chia ba nhóm chức năng:

| Tab | Chức năng |
|---|---|
| Phân tích sắc thái | Nhập một bình luận hoặc tải CSV/TXT, xem nhãn và confidence, tải kết quả CSV |
| Tóm tắt đánh giá | Phân bố sắc thái, câu đại diện từng nhóm |
| Dashboard | Thống kê, biểu đồ, từ khóa, mẫu cần xem lại, lọc dữ liệu và tải HTML |

Streamlit: <http://localhost:8501/>. FastAPI: <http://localhost:8000/>. Hướng dẫn ở [Chạy nhanh](#chay-nhanh).

---

<a name="phan-xiii"></a>
## PHẦN XIII. DASHBOARD HTML

### 43. Tại sao có Dashboard riêng?

Streamlit yêu cầu tiến trình Python đang chạy. Nhóm muốn có báo cáo có thể mở trực tiếp, chia sẻ, khám phá dữ liệu tương tác và xem kết quả đã tính trước mà không cần khởi động API/UI. Do đó xây dựng Dashboard HTML tự chứa.

| File | Chức năng |
|---|---|
| [src/report_html.py](src/report_html.py) | Phân tích dữ liệu, các vế, khía cạnh, từ khóa; sinh HTML |
| [app/report_template.html](app/report_template.html) | Khung giao diện |
| [app/rs_engine.js](app/rs_engine.js) | Chuẩn hóa và dự đoán offline |
| [src/browser_model.py](src/browser_model.py) | Xuất mô hình baseline và tài nguyên cho JS |
| [app/fonts/](app/fonts/README.md) | Be Vietnam Pro, nhúng phông tiếng Việt offline |

Khung Dashboard tính từ đặc trưng bằng log-odds có tiên nghiệm Dirichlet theo nhóm/bộ lọc; phân tích xu hướng nếu có thời gian và đánh dấu mẫu confidence thấp để người dùng xem lại.

### 44. Dữ liệu Dashboard thực tế

Bản [reports/mac/dashboard.html](reports/mac/dashboard.html), sinh lúc 02:39 ngày 20/12/2026, từ 1.168 bình luận test.

| Nội dung | Số lượng |
|---|---:|
| Bình luận đầu vào | 1.168 |
| Bình luận được phân tích | 1.168 |
| Bình luận bỏ qua | 0 |
| Câu/vế được phân tích | 3.329 |
| Thuật ngữ nhúng | 1.326 |
| Nhóm khía cạnh | 10 |

Phân bố nhãn dự đoán (không phải nhãn thật):

| Sắc thái | Nhãn thật | PhoBERT v2 dự đoán |
|---|---:|---:|
| Tiêu cực | 409 | 387 |
| Trung lập | 78 | 171 |
| Tích cực | 681 | 610 |

```mermaid
xychart-beta
    title "Nhan thuc te va du doan PhoBERT v2"
    x-axis ["Tieu cuc", "Trung lap", "Tich cuc"]
    y-axis "So binh luan" 0 --> 750
    bar [409, 78, 681]
    bar [387, 171, 610]
```

Thanh thứ nhất mỗi nhóm là nhãn thật, thanh thứ hai là dự đoán. Mô hình triển khai dự đoán nhiều mẫu trung lập hơn nhãn thật, phù hợp với Recall tăng nhưng Precision Neutral thấp.

### 45. Hai chế độ của Dashboard

**Chế độ 1 — Phân tích lô khi tạo Dashboard:**

```text
CSV → PhoBERT v2 (Python) → Kết quả → Dashboard HTML
```

Dữ liệu/biểu đồ đã tính bằng predictor lúc tạo, kết quả nhúng HTML.

**Chế độ 2 — Nhập đánh giá mới ngay trong Dashboard offline:**

```text
Bình luận mới → JavaScript → TF-IDF + Logistic Regression
```

PhoBERT **không** chạy trực tiếp trên trình duyệt hiện tại. Muốn dự đoán bình luận mới bằng đúng PhoBERT v2 thì dùng Streamlit/API.

| Đánh giá JavaScript (so với baseline Python) | Kết quả |
|---|---:|
| Tỷ lệ nhãn trùng | 96,32% |
| Accuracy JS | 81,59% |
| Văn bản tách từ giống hệt Python | 38,18% |

JavaScript tách từ xấp xỉ theo từ ghép dài nhất thay cho underthesea nên chưa đồng nhất hoàn toàn. Mức đồng thuận nhãn cao không có nghĩa hai pipeline giống hệt hoặc JavaScript đang dùng PhoBERT.

Dashboard cũ [demos/ReviewSense Dashboard-2.html](demos/ReviewSense%20Dashboard-2.html) dùng baseline, còn [reports/colab/dashboard_v2.html](reports/colab/dashboard_v2.html) là bản Colab v2. Dashboard Mac là bản sinh sau tích hợp.

---

<a name="phan-xiv"></a>
## PHẦN XIV. THỰC NGHIỆM VÀ PHÂN TÍCH LỖI

### 46. Thư mục experiments

| File | Nhiệm vụ |
|---|---|
| [preprocess_v1.py](experiments/preprocess_v1.py) | Giữ pipeline gốc làm đối chứng |
| [run_ablation.py](experiments/run_ablation.py) | Đo đóng góp thành phần tiền xử lý |
| [analyze_phobert_errors.py](experiments/analyze_phobert_errors.py) | Phân tích dự đoán sai v1 và kiểm định McNemar v1-baseline |
| [phobert_v1_errors.txt](experiments/phobert_v1_errors.txt) | Thông tin 154 lỗi v1 |

Ablation Study trả lời câu hỏi: nếu loại một thành phần, chất lượng thay đổi thế nào? Nhóm kiểm tra nhiều cấu hình về Teencode, emoji, dấu, class weight, neutral bias và một số mô hình cổ điển khác (bao gồm SVM word/char).

Một điểm đáng chú ý: trong ablation lịch sử, Baseline Balanced khi bỏ khôi phục dấu có Macro-F1 66,37%, nhỉnh hơn v2 full 65,98% ở cùng báo cáo. Pipeline phức tạp hơn không chắc tốt hơn tất cả chỉ số; cần đánh giá khách quan từng thành phần. Đừng trộn số liệu ablation lịch sử với lần retest Mac.

```bash
python -m experiments.run_ablation
python -m experiments.analyze_phobert_errors
```

### 47. Phân tích lỗi PhoBERT v1

Mô hình v1 có 154 lỗi trên 1.168 test. Nguồn [reports/phobert_v1_error_analysis.json](reports/phobert_v1_error_analysis.json).

| Nhóm bình luận | Tỷ lệ dự đoán sai |
|---|---:|
| Có cả sắc thái tích cực và tiêu cực | 23,53% |
| Sắc thái đơn | 9,78% |
| Nhãn khác nhãn suy từ số sao | 24,26% |
| Nhãn khớp nhãn suy từ số sao | 10,87% |
| Văn bản dài hơn trung vị | 14,72% |
| Văn bản ngắn hơn hoặc bằng trung vị | 11,75% |

Bình luận nhiều sắc thái khó hơn; số sao không luôn phản ánh nội dung; lớp trung lập cần được xử lý riêng; nên phân tích câu/vế. Đây là cơ sở thúc đẩy các cải tiến v2. Kiểm định McNemar lịch sử chỉ so v1 với baseline, không thay thế kiểm định v1-v2 mới.

---

<a name="phan-xv"></a>
## PHẦN XV. KIỂM THỬ PHẦN MỀM

### 48. Tại sao cần kiểm thử ngoài đánh giá mô hình?

Mô hình Accuracy cao chưa chắc tạo sản phẩm tốt. Ứng dụng có thể gặp bình luận trống/quá ngắn, CSV sai định dạng, thiếu mô hình, lỗi API, nguy cơ HTML không an toàn, lỗi tải báo cáo hay giao diện không xử lý được kết quả.

Thư mục [tests/](tests/README.md):

| File | Chức năng |
|---|---|
| test_normalizer.py | Teencode, emoji, khôi phục dấu |
| test_preprocess.py | Tiền xử lý, dấu câu, tách câu/vế |
| test_api.py | Endpoint và xử lý lỗi |
| test_summarize.py | Tóm tắt và MMR |
| test_report.py | Khía cạnh và Dashboard, nhúng JSON an toàn |
| test_browser_model.py | Engine JavaScript; ba ca cần Node.js |
| smoke_live.py | Nạp mô hình thật, API và Streamlit AppTest |
| conftest.py | Thiết lập cho pytest |

| Hạng mục | Colab | Mac |
|---|---|---|
| Pytest | 57/57 đạt, 7,52s | 54 pass, 3 skipped, 1 warning, 0 fail, 28,51s |
| Baseline API (4 POST) | HTTP 200 | HTTP 200 |
| PhoBERT API (4 POST) | HTTP 200 | HTTP 200 |
| Phân tích đơn Streamlit | Pass | Pass |
| Tóm tắt Streamlit | Pass | Pass |
| Dashboard | Generated | Generated |

Ba ca trên Mac skipped vì chưa có Node.js, không phải lỗi mô hình; warning StarletteDeprecationWarning không phải failure. Kết quả Mac mới nhất ở [reports/mac/pytest.log](reports/mac/pytest.log), [smoke_baseline.json](reports/mac/smoke_baseline.json), [smoke_phobert.json](reports/mac/smoke_phobert.json).

```bash
python -m pytest tests -q
python -m tests.smoke_live baseline
python -m tests.smoke_live phobert
bash scripts/verify_mac.sh
```

---

<a name="phan-xvi"></a>
## PHẦN XVI. GIẢI THÍCH VAI TRÒ CÁC THƯ MỤC VÀ FILE

### 49. src/ — Trái tim hệ thống

| File | Vai trò |
|---|---|
| config.py | Đường dẫn, nhãn, tham số và biến môi trường |
| load_dataset.py | Dữ liệu nguồn, suy nhãn mức bình luận |
| split_data.py | Chia train/val/test |
| build_lexicon.py | Học mô hình khôi phục dấu từ train |
| normalizer.py | Ngôn ngữ mạng, từ điển và luật ngữ cảnh |
| preprocess.py | Pipeline tiền xử lý dùng chung |
| baseline_sentiment.py | Train TF-IDF + LR |
| baseline_predictor.py | Suy luận baseline |
| phobert_sentiment.py | Fine-tune và suy luận PhoBERT |
| evaluate.py | Đánh giá và hiệu chỉnh |
| summarize_extractive.py | Tóm tắt trích rút |
| summarize_abstractive.py | ViT5 thử nghiệm, ngoài luồng chính |
| browser_model.py | Xuất baseline cho trình duyệt |
| report_html.py | Khía cạnh, từ khóa và Dashboard |

[README chi tiết src/](src/README.md).

### 50. models/ — Trọng số mô hình

```text
models/
├── baseline_tfidf.pkl
├── phobert_sentiment_final/
└── v1/
    └── phobert_sentiment_final/
```

Baseline v2 là mô hình tham chiếu/fallback, checkpoint v2 là mô hình mặc định triển khai, v1 lưu nguyên bản đối chứng. Hai bộ PhoBERT được upload bằng Git LFS.

| File PhoBERT | Mục đích |
|---|---|
| model.safetensors | Trọng số đã huấn luyện (~515 MiB mỗi model) |
| config.json | Kiến trúc và nhãn mô hình |
| vocab.txt | Từ vựng |
| bpe.codes | Quy tắc subword |
| tokenizer_config.json | Cấu hình tokenizer |
| special_tokens_map.json | Token đặc biệt |
| added_tokens.json | Token bổ sung |
| inference_config.json | Cấu hình hiệu chỉnh của v2 |
| training_args.bin | Tham số huấn luyện lưu ở v2 |

Checkpoint v1 không có inference_config/training_args của v2. Dùng bản v1 để đối chứng lịch sử; không đè bằng v2. Việc nạp từ thư mục checkpoint cho phép chạy ứng dụng không cần fine-tune lại. Không mở pickle từ nguồn không tin cậy.

- [models/README](models/README.md)
- [Checkpoint v2](models/phobert_sentiment_final/README.md)
- [Checkpoint v1](models/v1/phobert_sentiment_final/README.md)

### 51. notebooks/ — Nghiên cứu và huấn luyện

| Notebook | Chức năng |
|---|---|
| legacy/00_template.ipynb | Khung nghiên cứu ban đầu |
| legacy/01_explore_data.ipynb | EDA |
| legacy/02_preprocess_demo.ipynb | Tiền xử lý |
| legacy/03_baseline_experiment.ipynb | Baseline |
| legacy/04_phobert_finetune.ipynb | Fine-tune PhoBERT gốc |
| legacy/05_error_analysis.ipynb | Phân tích lỗi |
| train_phobert_colab.ipynb | Notebook trước cập nhật |
| train_phobert_colab_v2.ipynb | Tái lập thực nghiệm v2 |

Notebook phục vụ nghiên cứu/huấn luyện, chức năng vận hành chính được đưa vào module Python. Notebook v2 trong Git là bản tái lập không kèm toàn bộ output thực thi; số liệu lưu tại reports. Chạy lại cần quyền truy cập pretrained base và dữ liệu phù hợp, GPU T4; không cần với demo đã có model.

[README notebooks/](notebooks/README.md) · [notebook Colab v2](notebooks/train_phobert_colab_v2.ipynb)

### 52. reports/ — Bằng chứng thực nghiệm

| Thành phần | Nội dung |
|---|---|
| ablation.json | Tiền xử lý và mô hình cổ điển |
| baseline_v1_v2_retest.json | Đối chứng trên cùng test (Mac) |
| phobert_plain.json | PhoBERT không trọng số |
| phobert_weighted.json | PhoBERT trọng số lớp |
| phobert_v1_v2_comparison.csv | Bảng so sánh v1/v2 |
| browser_model_check.json | Đánh giá JavaScript |
| dashboard_engine_retest.json | Kiểm tra engine |
| v1/ | Báo cáo lịch sử |
| colab/ | Thực nghiệm Colab |
| mac/ | Kiểm thử và triển khai Mac |

[README reports/](reports/README.md) · [Colab](reports/colab/README.md) · [Mac](reports/mac/README.md) · [V1](reports/v1/README.md)

### 53. docs/ — Tài liệu học thuật

- [Báo cáo đồ án PDF](docs/ReviewSense.pdf): 52 trang, gồm 7 chương, tài liệu tham khảo và phụ lục tái lập; bản báo cáo trước thực nghiệm PhoBERT v2.
- [Nguồn báo cáo LaTeX cập nhật v2](docs/report_latex/README.md): main.tex, body.md, cover/header, figures.
- [Nhật ký thực nghiệm v2](docs/NHAT_KY_THUC_NGHIEM_V2.md).
- [Sơ đồ pipeline PDF](docs/Pipeline%20ReviewSense.pdf).
- [Tài liệu kiểm kê](docs/HUONG_DAN_DU_AN.md): nguồn lịch sử; manifest theo thời điểm đóng gói.
- [Hướng dẫn GitHub](docs/GITHUB_UPLOAD.md).
- [Bản lưu báo cáo cũ](docs/archive/README.md).

PDF được bổ sung ngày 21/12/2026. Phần kết luận và phụ lục của PDF vẫn ghi PhoBERT chưa được huấn luyện lại; vì vậy không dùng PDF này làm nguồn số liệu v2 mới nhất. Nguồn LaTeX v2 đã có mục 5.10 thực nghiệm bổ sung; xem [nhật ký v2](docs/NHAT_KY_THUC_NGHIEM_V2.md), [kết quả Colab](reports/colab/README.md) và [kết quả Mac](reports/mac/README.md) để đối chiếu. Chưa xác minh bản PDF biên dịch tương ứng với nguồn LaTeX v2. Nhật ký lịch sử phản ánh thời điểm trước khi kiểm thử Mac hoàn tất; đọc kết quả Mac mới nhất ở reports/mac, không ghi nhận lần chạy cũ là trạng thái hiện tại. Khi biên dịch, dùng XeLaTeX; `build.sh` tùy chọn sinh lại main.tex từ Markdown bằng Pandoc (có thể ghi đè nội dung LaTeX).

Ngoài ra, [scripts/](scripts/README.md) hỗ trợ cài/verify trên Mac, [demos/](demos/README.md) giữ bản HTML cũ, [data/](data/README.md) giữ dữ liệu và tài nguyên. Các file gốc `.env.example`, `.gitignore`, `.gitattributes`, requirements, pyproject.toml, Makefile, Dockerfile và docker-compose.yml quản lý cấu hình, phụ thuộc, Git LFS và triển khai.

---

<a name="phan-xvii"></a>
## PHẦN XVII. QUÁ TRÌNH PHÁT TRIỂN TỪ V1 ĐẾN V2

### 54. Những cải tiến chính

| Thành phần | Phiên bản ban đầu | Phiên bản v2 |
|---|---|---|
| Chuẩn hóa Teencode | Từ điển nhỏ hơn | Từ điển mở rộng, luật ngữ cảnh |
| Emoji | Hạn chế | Ánh xạ sang từ có sắc thái |
| Văn bản không dấu | Hạn chế | Unigram, Bigram, Viterbi |
| PhoBERT | Một kết quả lịch sử | Hai cấu hình, ba seed mỗi cấu hình |
| Mất cân bằng | Hạn chế lớp trung lập | Class weight, neutral bias |
| Đánh giá | Kết quả ban đầu | Đối chứng và nhiều lượt thực nghiệm |
| Tóm tắt | Cách tiếp cận ban đầu | Tách câu/vế, MMR |
| Triển khai | Bản gốc | API, Streamlit và Dashboard v2 |
| Kiểm thử | Trước tích hợp | Unit tests, smoke tests trên Mac/Colab |
| Quản lý dự án | Nguồn phân tán | Repository, tài liệu từng thư mục, Git LFS |

---

<a name="phan-xviii"></a>
## PHẦN XVIII. CÔNG NGHỆ SỬ DỤNG

### 55. Technology Stack

| Nhóm | Công nghệ |
|---|---|
| Ngôn ngữ | Python, JavaScript |
| Xử lý dữ liệu | Pandas, NumPy |
| NLP tiếng Việt | underthesea, PhoBERT Tokenizer |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| Transformer | Transformers |
| Huấn luyện GPU | Google Colab, NVIDIA T4 |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit |
| Dashboard | HTML, CSS, JavaScript |
| Kiểm thử | Pytest, Streamlit AppTest |
| Quản lý cấu hình | Biến môi trường, JSON |
| Đóng gói cấu hình | Dockerfile, Docker Compose |
| Báo cáo | LaTeX |
| Quản lý phiên bản | Git, GitHub, Git LFS |

Luồng chạy bằng môi trường Python trên Mac đã được kiểm thử thành công. Dockerfile và Compose là cấu hình có sẵn, chưa xác nhận chạy Docker đầy đủ trên Mac.

---

<a name="phan-xix"></a>
## PHẦN XIX. ĐÁNH GIÁ ĐÓNG GÓP VÀ HẠN CHẾ

### 56. Những đóng góp thực tế

#### 56.1. NLP

- Pipeline chuẩn hóa tiếng Việt đánh giá sản phẩm; từ điển teencode mở rộng.
- Xử lý emoji, từ đa nghĩa, khôi phục dấu bằng mô hình thống kê/Viterbi.
- Kết hợp chuẩn hóa với PhoBERT.

#### 56.2. Thực nghiệm ML/DL

- Baseline tham chiếu, ablation study và nhiều seed.
- So sánh class weight và không class weight.
- Đánh giá lớp trung lập, phân tích 154 lỗi v1.

#### 56.3. Hệ thống phần mềm

- Tách NLP khỏi UI; FastAPI, Streamlit.
- Predictor PhoBERT và Baseline giao diện tương thích.
- Kiểm thử tự động, kiểm thử live, dashboard offline.

#### 56.4. Phân tích dữ liệu

- Thống kê sắc thái, khía cạnh, từ khóa.
- Tóm tắt ý kiến đại diện và Dashboard tương tác.

#### 56.5. Khả năng tái lập

- Giữ v1/v2, trọng số và cấu hình.
- Notebook thực nghiệm, JSON/CSV kết quả, 28 README.
- GitHub và Git LFS.

### 57. Hạn chế và hướng phát triển

| Hạn chế | Hướng khắc phục |
|---|---|
| Dữ liệu chủ yếu điện thoại | Bổ sung nhiều ngành hàng, kiểm tra ngoài miền |
| Lớp trung lập ít, F1 thấp | Thêm mẫu gán nhãn tốt, thử loss khác, phân tích lỗi |
| Nhãn tổng thể suy từ khía cạnh/sao | Xây dựng tập nhãn thủ công |
| V2 Weighted giảm Accuracy | Tìm cân bằng Accuracy/Macro-F1 trên validation |
| Hiệu chỉnh không tăng Macro-F1 test | Nghiên cứu calibration trên validation độc lập |
| Hai khóa trùng train/validation ở split lịch sử | Loại trùng và kiểm tra near-duplicate trước chia |
| Nhận diện khía cạnh dựa từ khóa | Fine-tune mô hình ABSA chuyên biệt |
| Chưa đánh giá định lượng đầy đủ tóm tắt | Đánh giá người đọc và bộ tóm tắt tham chiếu |
| JS và Python chưa đồng nhất | Đồng bộ tiền xử lý và engine |
| Chưa kiểm thử tải lớn | Load testing, tối ưu batch inference |
| Chưa có web service triển khai công khai xác nhận | Triển khai Backend/Frontend trên máy chủ phù hợp |

Nêu hạn chế làm tăng độ tin cậy của nghiên cứu. Repository đã công khai, nhưng không đánh đồng việc công khai mã nguồn với việc đã triển khai một dịch vụ web public.

---

<a name="phan-xx"></a>
## PHẦN XX. CÁCH TRÌNH DIỄN DỰ ÁN

### 58. Thứ tự demo hợp lý khi bảo vệ

1. **Giới thiệu bài toán:** Có nhiều đánh giá sản phẩm, người mua/doanh nghiệp khó đọc và tổng hợp thủ công.
2. **Dữ liệu:** Giới thiệu nguồn, ba lớp, sự mất cân bằng, quy trình chuẩn hóa.
3. **Mô hình:** Lý do dùng Baseline và PhoBERT; Class Weight; Macro-F1; so sánh v1/v2.
4. **Một bình luận:** Mở Streamlit tại <http://localhost:8501/>, nhập bình luận có cả khen/chê, giải thích nhãn, xác suất và văn bản đã xử lý.
5. **Nhiều bình luận:** Tải [data/examples/ex1.csv](data/examples/ex1.csv), trình bày kết quả phân tích và tóm tắt hàng loạt.
6. **Dashboard:** Mở `reports/mac/dashboard.html` (macOS: `open reports/mac/dashboard.html`); giải thích tỷ lệ sắc thái, khía cạnh, từ khóa, mẫu cần xem lại, bộ lọc. Phân biệt dữ liệu lô PhoBERT và thử câu mới baseline JS.
7. **FastAPI:** Mở <http://localhost:8000/docs>, trình bày API cung cấp mô hình cho ứng dụng khác.
8. **GitHub:** [REVIEWSENSE-PYTHON-SGU](https://github.com/ducquang2111/REVIEWSENSE-PYTHON-SGU), xem cấu trúc, README, mã nguồn, notebook, trọng số, số liệu, kiểm thử.

---

<a name="phan-xxi"></a>
## PHẦN XXI. KẾT LUẬN

ReviewSense là hệ thống E-commerce Review Analytics tiếng Việt. Nhóm xây dựng quy trình hoàn chỉnh từ dữ liệu văn bản, chuẩn hóa, Baseline, fine-tune PhoBERT, xử lý mất cân bằng và đánh giá đến triển khai API, giao diện và Dashboard.

Trong phiên bản v2, nhóm thực hiện sáu lượt fine-tune PhoBERT theo hai cấu hình loss và ba seed. Weighted đạt Macro-F1 trung bình 69,39%, so với 65,89% của v1 lịch sử; F1 trung lập tăng 18,02% → 29,87%. Đổi lại Accuracy giảm, do đó không nói v2 vượt trội mọi chỉ số.

Bên cạnh mô hình, nhóm phát triển tóm tắt trích rút TF-IDF + MMR, phân tích theo câu/vế, nhận diện khía cạnh và trực quan hóa. Hệ thống được kiểm thử trên Colab và Mac. Mã nguồn, dữ liệu, báo cáo, README và các trọng số được quản lý trong repository với Git LFS.

Giá trị lớn nhất không nằm ở PhoBERT riêng lẻ, mà là kết hợp quy trình Khoa học dữ liệu thành sản phẩm:

```text
Data Collection → Data Processing & NLP → Machine Learning
→ Deep Learning → Model Evaluation → Backend & Frontend
→ Data Analytics → Data Visualization
→ Ứng dụng hỗ trợ khai thác đánh giá sản phẩm
```

Dự án thể hiện kỹ năng Data Science, Machine Learning, NLP và Data Visualization, phù hợp để trình bày portfolio khi ứng tuyển thực tập Data Science, Data Analyst định hướng NLP hoặc Machine Learning.

---

<a name="tai-lieu-tham-khao"></a>
## Tài liệu tham khảo và ghi công

- Phan, L. L. và cộng sự (2021). *SA2SL: From Aspect-Based Sentiment Analysis to Social Listening System for Business Intelligence*. KSEM 2021 — [UIT-ViSFD](https://github.com/LuongPhan/UIT-ViSFD).
- Nguyen, D. Q., & Nguyen, A. T. (2020). *PhoBERT: Pre-trained language models for Vietnamese*. Findings of EMNLP 2020.
- Maximal Marginal Relevance (MMR): phương pháp lựa chọn nội dung cân bằng độ liên quan và dư thừa.
- Monroe và cộng sự (2008): log-odds có tiên nghiệm Dirichlet dùng trong thống kê từ đặc trưng.
- Be Vietnam Pro: giấy phép phông chữ tại [OFL-BeVietnamPro.txt](app/fonts/OFL-BeVietnamPro.txt).
- [Báo cáo đồ án PDF](docs/ReviewSense.pdf) (trước thực nghiệm PhoBERT v2), [Nguồn báo cáo LaTeX v2](docs/report_latex/README.md), [Nhật ký thực nghiệm v2](docs/NHAT_KY_THUC_NGHIEM_V2.md), [Kết quả Mac](reports/mac/README.md), [Kết quả Colab](reports/colab/README.md).

Các số liệu được tổng hợp từ artifact lưu trong repository, phân biệt rõ kết quả lịch sử, thực nghiệm v2, kiểm thử và checkpoint triển khai. Toàn bộ dự án duy trì ghi công nhóm và nguồn dữ liệu, mô hình. Không có tuyên bố giấy phép mã nguồn mới được tự thêm.
