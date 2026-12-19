## Lời cảm ơn

Nhóm chúng em xin cảm ơn Thầy Trịnh Tấn Đạt đã giảng dạy học phần Lập trình Python nâng cao và góp ý cho đề tài trong suốt học kỳ. Nhóm cũng cảm ơn nhóm tác giả bộ dữ liệu UIT-ViSFD và nhóm tác giả PhoBERT đã công bố tài nguyên cho cộng đồng nghiên cứu. Báo cáo khó tránh khỏi thiếu sót; nhóm mong nhận được nhận xét của Thầy để hoàn thiện đề tài.

\newpage
\tableofcontents
\newpage

## Tóm tắt

Báo cáo trình bày ReviewSense, một hệ thống phân tích sắc thái ba lớp (tiêu cực, trung lập, tích cực) và tóm tắt trích rút đánh giá sản phẩm tiếng Việt. Hệ thống gồm năm phần: bộ chuẩn hóa ngôn ngữ mạng, mô hình PhoBERT-base tinh chỉnh, mô-đun tóm tắt theo sắc thái từng câu, ứng dụng FastAPI kèm giao diện Streamlit, và dashboard HTML tự chứa.

Dữ liệu là 7.786 bình luận về điện thoại trong tệp huấn luyện của bộ UIT-ViSFD, chia 70/15/15 có phân tầng. Lớp trung lập chỉ chiếm 6,7% dữ liệu.

Đóng góp chính về phương pháp là bộ chuẩn hóa teencode gồm 356 mục (bản đầu có 56 mục), 24 luật ngữ cảnh cho từ viết tắt đa nghĩa, và một mô hình bigram dự đoán dấu tiếng Việt. Bộ chuẩn hóa mới xử lý 14.415 token viết tắt so với 7.819 của bản đầu. Mô hình khôi phục dấu đạt độ chính xác 94,5% mức từ trên câu kiểm thử.

Trên tập kiểm thử 1.168 bình luận, PhoBERT v1 lịch sử đạt accuracy 86,82% và macro-F1 65,89%. PhoBERT v2 có trọng số lớp, trung bình ba seed, đạt accuracy 83,28%, macro-F1 69,39% và F1 trung lập 29,87% (v1: 18,02%). Baseline v2 cân bằng trên Mac đạt accuracy 81,34%, macro-F1 65,52%. Mô hình v2 cân bằng tốt hơn giữa các lớp nhưng đánh đổi accuracy; lớp trung lập còn khó nhận diện.

Dashboard HTML nhận diện chín khía cạnh sản phẩm trên từng vế câu bằng từ điển. So với nhãn khía cạnh gán tay của UIT-ViSFD, 82,7% khía cạnh nhận ra là đúng, 85,4% khía cạnh có thật được tìm thấy, và sắc thái khớp ở 76,4% số cặp. Trang có ô kiểm tra bình luận mới chạy hoàn toàn trong trình duyệt, cho cùng nhãn với hệ thống Python ở 96,3% bình luận kiểm thử.

Ngày 20/12/2026, sáu lượt fine-tune PhoBERT v2 đã hoàn thành trên Colab T4, gồm hai cấu hình với ba seed mỗi cấu hình. API, Streamlit và dashboard được kiểm thử thành công trên Colab; kiểm thử đầy đủ trên Mac còn chờ cài thư viện.

**Từ khóa:** phân tích sắc thái, PhoBERT, chuẩn hóa teencode, khôi phục dấu tiếng Việt, tóm tắt trích rút, phân tích khía cạnh, đánh giá sản phẩm.

\newpage

## Chương 1. Mở đầu

### 1.1 Bối cảnh và lý do chọn đề tài

Thương mại điện tử Việt Nam năm 2025 ước đạt quy mô 31 tỷ USD, tăng 25,5% so với năm trước và chiếm khoảng 10% tổng mức bán lẻ hàng hóa và dịch vụ tiêu dùng \[1\]. Đi cùng quy mô đó là một lượng lớn đánh giá do người mua viết. Người mua dựa vào đánh giá để giảm rủi ro khi chọn sản phẩm. Người bán dựa vào đó để biết sản phẩm được khen và bị chê ở điểm nào.

Đọc thủ công không theo kịp khối lượng này. Một sản phẩm phổ biến có thể có hàng nghìn đánh giá, kết quả tổng hợp phụ thuộc người đọc và nhanh chóng lỗi thời khi đánh giá mới xuất hiện.

Xử lý tự động đánh giá tiếng Việt gặp ba khó khăn riêng:

-   **Ngôn ngữ mạng.** Bình luận chứa nhiều từ viết tắt và teencode (“ko”, “dc”, “sp”), chữ kéo dài (“đẹpppp”), emoji và câu viết không dấu. Trong dữ liệu của đề tài, 74% bình luận có ít nhất một hiện tượng như vậy (Mục 5.2).

-   **Sắc thái lẫn lộn.** 25,2% bình luận vừa khen vừa chê các khía cạnh khác nhau của sản phẩm (Mục 4.2).

-   **Mất cân bằng lớp.** Bình luận trung lập hiếm hơn nhiều so với bình luận khen hoặc chê.

PhoBERT \[3\] là mô hình ngôn ngữ tiền huấn luyện cho tiếng Việt và là lựa chọn tự nhiên cho bài toán phân loại. Tuy vậy PhoBERT được huấn luyện trên văn bản chuẩn (Wikipedia và báo chí), nên chất lượng chuẩn hóa đầu vào ảnh hưởng trực tiếp tới kết quả. Đề tài vì vậy đặt trọng tâm vào cả hai phần: chuẩn hóa ngôn ngữ mạng và tinh chỉnh mô hình.

### 1.2 Mục tiêu

Mục tiêu tổng quát là xây dựng và đánh giá một hệ thống tự động phân loại sắc thái và tóm tắt đánh giá sản phẩm tiếng Việt, chạy được từ dữ liệu thô đến giao diện người dùng.

Bốn mục tiêu cụ thể:

1.  Xây dựng quy trình tiền xử lý cho bình luận thương mại điện tử, gồm chuẩn hóa teencode, emoji và khôi phục dấu, và đo độ phủ của từng thành phần.

2.  Tinh chỉnh PhoBERT-base cho phân loại ba lớp và so sánh với mô hình cơ sở TF-IDF + hồi quy logistic trên cùng tập kiểm thử.

3.  Xây dựng mô-đun tóm tắt trích rút tách riêng ý khen và ý chê ở mức câu.

4.  Đóng gói thành API và giao diện web, có kiểm thử tự động.

### 1.3 Đối tượng và phạm vi

Đối tượng nghiên cứu là bình luận đánh giá sản phẩm viết bằng tiếng Việt trên sàn thương mại điện tử.

Phạm vi của đề tài được giới hạn như sau:

-   **Dữ liệu:** tệp huấn luyện của bộ UIT-ViSFD \[2\], gồm 7.786 bình luận về điện thoại thông minh. Đề tài không thu thập thêm dữ liệu từ các sàn.

-   **Nhiệm vụ phân loại:** sắc thái tổng thể của bình luận, ba lớp. Phân tích theo khía cạnh nằm ngoài phạm vi.

-   **Nhiệm vụ tóm tắt:** tóm tắt trích rút. Tóm tắt tóm lược bằng ViT5 \[12\] chỉ có mã thử nghiệm, không được đánh giá.

-   **Ngôn ngữ:** tiếng Việt, kể cả viết tắt và viết không dấu.

### 1.4 Đóng góp

-   **Bộ chuẩn hóa ngôn ngữ mạng** gồm từ điển 356 mục, 24 luật ngữ cảnh, ánh xạ emoji sang từ tiếng Việt và mô hình bigram khôi phục dấu, kèm số liệu đo độ phủ và độ chính xác.

-   **So sánh có kiểm soát** giữa PhoBERT và mô hình cổ điển trên cùng phép chia dữ liệu, có kiểm định chéo 5 lần và báo cáo riêng lớp trung lập.

-   **Hệ thống chạy được**: API FastAPI sáu đường dẫn có suy luận theo lô, giao diện Streamlit, dashboard HTML tự chứa có phân tích khía cạnh và kiểm tra câu mới ngay trong trình duyệt, 57 ca kiểm thử tự động, cấu hình Docker.

-   **Mã nguồn tái lập được**: mọi con số do đề tài đo trong Chương 5 được sinh từ một lệnh và lưu ở reports/ablation.json.

\newpage

## Chương 2. Nghiên cứu liên quan

### 2.1 Phân tích sắc thái văn bản tiếng Việt

Phân tích sắc thái là bài toán xác định thái độ của người viết đối với một đối tượng \[7\]. Bài toán thường được đặt ở ba mức: mức văn bản (một nhãn cho cả bình luận), mức câu, và mức khía cạnh (một nhãn cho từng đặc tính như pin, màn hình, giá).

Các hướng tiếp cận chia thành ba nhóm.

\needspace{6\baselineskip}

**Bảng 1.** Ba hướng tiếp cận bài toán phân tích sắc thái

| Hướng tiếp cận          | Cách làm                         | Ưu điểm                  | Hạn chế                               |
|----------------|--------------------|-----------------|---------------------|
| Dựa trên từ điển        | Cộng điểm các từ mang sắc thái   | Đơn giản, dễ giải thích  | Không xét ngữ cảnh, phủ định          |
| Học máy cổ điển         | TF-IDF + bộ phân loại tuyến tính | Nhanh, cần ít tài nguyên | Không nắm được quan hệ xa giữa các từ |
| Mô hình tiền huấn luyện | Tinh chỉnh BERT, PhoBERT         | Biểu diễn theo ngữ cảnh  | Tốn tài nguyên huấn luyện             |

Với tiếng Việt, hai bộ dữ liệu có nhãn được dùng nhiều là UIT-VSFC (phản hồi của sinh viên) \[11\] và UIT-ViSFD (bình luận về điện thoại) \[2\]. UIT-ViSFD gồm 11.122 bình luận, gán nhãn theo 10 khía cạnh và 3 sắc thái. Nhóm tác giả báo cáo F1 84,48% cho nhận diện khía cạnh và 63,06% cho nhận diện sắc thái theo khía cạnh với mô hình Bi-LSTM \[2\]. Con số thứ hai cho thấy phân loại sắc thái trên dữ liệu này là bài toán khó.

### 2.2 PhoBERT

PhoBERT \[3\] là mô hình ngôn ngữ tiền huấn luyện đơn ngữ cho tiếng Việt, dùng kiến trúc và quy trình huấn luyện của RoBERTa \[6\]. Mô hình được huấn luyện trên khoảng 20 GB văn bản đã tách từ, có hai phiên bản base và large. Trong công bố gốc, PhoBERT cho kết quả tốt hơn mô hình đa ngữ XLM-R trên bốn nhiệm vụ: gán nhãn từ loại, phân tích cú pháp phụ thuộc, nhận dạng thực thể và suy luận ngôn ngữ tự nhiên \[3\].

PhoBERT yêu cầu đầu vào đã tách từ, trong đó các tiếng của một từ ghép nối với nhau bằng dấu gạch dưới (“sản_phẩm”).

### 2.3 Chuẩn hóa văn bản mạng xã hội

Văn bản do người dùng viết lệch khỏi chuẩn chính tả theo nhiều cách: viết tắt, bỏ dấu, kéo dài ký tự, dùng emoji. Chuẩn hóa từ vựng (lexical normalization) là bước đưa các dạng này về dạng chuẩn trước khi phân tích. ViLexNorm \[13\] là bộ dữ liệu chuẩn hóa từ vựng đầu tiên cho tiếng Việt, cho thấy hiện tượng này đủ phổ biến để được nghiên cứu như một bài toán riêng.

Cách làm phổ biến trong các hệ thống ứng dụng là tra từ điển ánh xạ. Cách này có hai điểm yếu: độ phủ phụ thuộc kích thước từ điển, và một từ viết tắt có thể có nhiều nghĩa (“bt” là “biết” hoặc “bình thường”). Đề tài xử lý điểm yếu thứ hai bằng luật ngữ cảnh (Mục 4.3).

### 2.4 Tóm tắt ý kiến

Tóm tắt văn bản có hai hướng. Tóm tắt trích rút chọn nguyên văn các câu quan trọng. Tóm tắt tóm lược sinh câu mới, thường bằng mô hình seq2seq như ViT5 \[12\].

TextRank \[9\] xếp hạng câu bằng đồ thị tương đồng. MMR \[8\] chọn câu vừa liên quan vừa ít trùng với các câu đã chọn. Với đánh giá sản phẩm, bản tóm tắt cần thể hiện cả ý khen lẫn ý chê, nên việc gom câu theo sắc thái trước khi chọn là cần thiết.

### 2.5 Khoảng trống và định hướng

Ba điểm chưa được giải quyết trong phiên bản đầu của đề tài, và là định hướng của báo cáo này:

-   Bước chuẩn hóa teencode chỉ dùng một từ điển nhỏ, không đo độ phủ và không xử lý từ đa nghĩa.

-   Mô hình được đánh giá chủ yếu bằng accuracy, trong khi dữ liệu mất cân bằng mạnh.

-   Tóm tắt gom câu theo nhãn của cả bình luận, nên ý chê trong một bình luận khen bị xếp nhầm nhóm.

\newpage

## Chương 3. Cơ sở lý thuyết

### 3.1 Transformer và tinh chỉnh PhoBERT

Transformer \[4\] biểu diễn mỗi từ bằng cách cho nó “chú ý” tới mọi từ khác trong câu qua cơ chế tự chú ý nhiều đầu. BERT \[5\] chỉ dùng phần mã hóa của Transformer và được tiền huấn luyện bằng nhiệm vụ dự đoán từ bị che. RoBERTa \[6\] giữ kiến trúc đó, bỏ nhiệm vụ dự đoán câu kế tiếp và che từ động.

\needspace{6\baselineskip}

**Bảng 2.** Thông số của mô hình PhoBERT-base

| Thuộc tính của PhoBERT-base | Giá trị                                          |
|-------------------------------|-----------------------------------------|
| Kiến trúc                   | RoBERTa-base: 12 lớp, 12 đầu chú ý, chiều ẩn 768 |
| Số tham số                  | 135 triệu                                        |
| Dữ liệu tiền huấn luyện     | Khoảng 20 GB văn bản tiếng Việt đã tách từ       |
| Độ dài chuỗi tối đa         | 256 token                                        |
| Đơn vị đầu vào              | Từ đã tách, mã hóa BPE                           |

Để phân loại, một lớp tuyến tính được đặt lên vector của token đầu chuỗi \<s\>, cho ra ba giá trị logit. Toàn bộ tham số được cập nhật bằng hàm mất mát cross-entropy:

$$\mathcal{L} = - \frac{1}{N}\sum_{i = 1}^{N}w_{y_{i}}\text{ }\log\frac{e^{z_{i,y_{i}}}}{\sum_{c = 1}^{3}e^{z_{i,c}}}$$

Trong đó z là logit, y là nhãn đúng, w là trọng số lớp (bằng 1 nếu không dùng trọng số).

### 3.2 Xử lý mất cân bằng lớp

Khi một lớp hiếm, mô hình tối ưu cross-entropy thường có xu hướng bỏ qua lớp đó. Đề tài dùng hai kỹ thuật không làm thay đổi dữ liệu.

**Trọng số nghịch tần suất.** Lớp c có n_c mẫu trong N mẫu nhận trọng số:

$$w_{c} = \frac{N}{3\text{ }n_{c}}$$

**Dịch ngưỡng quyết định.** Sau khi huấn luyện, cộng một hằng số b vào điểm của lớp trung lập rồi mới lấy argmax. Giá trị b được chọn để macro-F1 trên tập xác thực lớn nhất.

### 3.3 Hiệu chỉnh độ tin cậy

Xác suất softmax của mạng nơ-ron thường cao hơn tỉ lệ đúng thực tế. Temperature scaling \[10\] chia logit cho một hệ số T \> 0 trước khi lấy softmax. T được chọn để negative log-likelihood trên tập xác thực nhỏ nhất. Phép chia không đổi nhãn dự đoán, chỉ đổi độ tin cậy.

Sai số hiệu chỉnh kỳ vọng (ECE) đo độ lệch giữa độ tin cậy và tỉ lệ đúng, tính trên M khoảng độ tin cậy B_m:

$$ECE = \sum_{m = 1}^{M}\frac{|B_{m}|}{N}\text{ }\left| acc(B_{m}) - conf(B_{m}) \right|$$

### 3.4 Mô hình ngôn ngữ n-gram và giải mã Viterbi

Bài toán khôi phục dấu nhận một dãy từ không dấu s_1 … s_n và tìm dãy từ có dấu w_1 … w_n có xác suất lớn nhất, với ràng buộc bỏ dấu w_i thì được s_i. Mô hình bigram xấp xỉ xác suất của dãy bằng tích xác suất có điều kiện, nội suy với unigram để tránh xác suất bằng 0:

$${\widehat{w}}_{1:n} = \arg{\max_{w_{1:n}}{\sum_{i = 1}^{n}{\log\left\lbrack \lambda\text{ }P(w_{i} \mid w_{i - 1}) + (1 - \lambda)\text{ }P(w_{i}) \right\rbrack}}}$$

Thuật toán Viterbi tìm dãy tối ưu bằng quy hoạch động, độ phức tạp tuyến tính theo độ dài câu.

### 3.5 Chọn câu bằng MMR

MMR \[8\] chọn lần lượt từng câu. Ở mỗi bước, câu được chọn là câu có điểm cao nhất, trong đó cen là độ tương đồng cosine trung bình với các câu còn lại, S là tập câu đã chọn:

$$score(i) = \lambda\text{ }cen(i) - (1 - \lambda)\text{ }\max_{j \in S}{sim}(i,j)$$

### 3.6 Độ đo đánh giá

Với mỗi lớp c, gọi TP, FP, FN là số dự đoán đúng, số dự đoán thừa và số bỏ sót:

$$P_{c} = \frac{TP_{c}}{TP_{c} + FP_{c}},\text{\quad\quad}R_{c} = \frac{TP_{c}}{TP_{c} + FN_{c}},\text{\quad\quad}F1_{c} = \frac{2\text{ }P_{c}\text{ }R_{c}}{P_{c} + R_{c}}$$

Accuracy là tỉ lệ dự đoán đúng trên toàn bộ mẫu. Macro-F1 là trung bình cộng F1 của ba lớp, coi mỗi lớp quan trọng như nhau.

Với dữ liệu của đề tài, một mô hình không bao giờ dự đoán lớp trung lập vẫn có thể đạt accuracy trên 84% (Bảng 13). Vì vậy macro-F1 và F1 của lớp trung lập là hai chỉ số chính; accuracy chỉ là chỉ số phụ.

\newpage

## Chương 4. Phương pháp và thiết kế hệ thống

### 4.1 Kiến trúc tổng thể

Hệ thống gồm hai luồng dùng chung một quy trình tiền xử lý: luồng huấn luyện (dữ liệu → mô hình) và luồng phục vụ (bình luận của người dùng → nhãn và bản tóm tắt).

![Luồng xử lý của hệ thống: luồng huấn luyện và luồng phục vụ dùng chung mô-đun tiền xử lý](figures/kien_truc.png){width=100%}


Mô-đun tiền xử lý được gọi ở cả hai luồng, nên văn bản lúc suy luận được chuẩn hóa đúng như lúc huấn luyện.

\needspace{6\baselineskip}

**Bảng 3.** Các khối chức năng và mô-đun tương ứng

| Khối       | Chức năng                                          | Mô-đun                                                     |
|-------------|---------------------------|---------------------------------|
| Dữ liệu    | Tải UIT-ViSFD, suy ra nhãn mức bình luận, chia tập | src/load_dataset.py, src/split_data.py                     |
| Tiền xử lý | Emoji, teencode, khôi phục dấu, tách từ            | src/normalizer.py, src/build_lexicon.py, src/preprocess.py |
| Phân loại  | Mô hình cơ sở và PhoBERT                           | src/baseline_sentiment.py, src/phobert_sentiment.py        |
| Đánh giá   | Chỉ số, dò ngưỡng, hiệu chỉnh                      | src/evaluate.py, experiments/run_ablation.py               |
| Tóm tắt    | Trích rút theo sắc thái từng câu                   | src/summarize_extractive.py                                |
| Phục vụ    | API và giao diện                                   | api/main.py, app/streamlit_app.py                          |
| Báo cáo    | Dashboard HTML, khía cạnh, mô hình chạy trong trình duyệt | src/report_html.py, src/browser_model.py, app/rs_engine.js |

Mọi đường dẫn và siêu tham số nằm trong src/config.py, đọc từ tệp .env.

### 4.2 Dữ liệu

**Nguồn.** UIT-ViSFD \[2\] gồm 11.122 bình luận về điện thoại thông minh, do nhóm nghiên cứu của Trường Đại học Công nghệ Thông tin, ĐHQG-HCM công bố, chia sẵn thành ba tệp: Train (7.786), Dev (1.112) và Test (2.224). Đề tài chỉ dùng tệp Train, rồi tự chia lại thành ba tập. Mã nguồn có tùy chọn dùng đủ cả ba tệp.

**Nhãn mức bình luận.** UIT-ViSFD gán nhãn theo khía cạnh, ví dụ {BATTERY#Negative}; {GENERAL#Positive}. Đề tài cần một nhãn cho cả bình luận, nên suy ra nhãn theo quy tắc sau:

1.  Đếm số khía cạnh tích cực, tiêu cực và trung lập của bình luận.

2.  Nếu một sắc thái có số khía cạnh nhiều nhất và duy nhất, đó là nhãn của bình luận.

3.  Nếu hòa hoặc không khía cạnh nào mang sắc thái, dùng số sao: từ 4 sao là tích cực, 3 sao là trung lập, từ 2 sao trở xuống là tiêu cực.

Bước 3 được dùng cho 1.256 bình luận (16,1%). Nhãn thu được trùng với nhãn suy từ số sao ở 82,8% bình luận.

**Chia tập.** Dữ liệu được chia ngẫu nhiên có phân tầng theo nhãn, tỉ lệ 70/15/15, hạt giống 42.

\needspace{6\baselineskip}

**Bảng 4.** Số bình luận theo lớp và theo tập

| Lớp       | Huấn luyện | Xác thực | Kiểm thử | Tổng  | Tỉ lệ |
|-----------|------------|----------|----------|-------|-------|
| Tích cực  | 3.177      | 680      | 681      | 4.538 | 58,3% |
| Tiêu cực  | 1.910      | 410      | 409      | 2.729 | 35,0% |
| Trung lập | 363        | 78       | 78       | 519   | 6,7%  |
| Tổng      | 5.450      | 1.168    | 1.168    | 7.786 | 100%  |

**Đặc điểm.** Một bình luận dài trung bình 36,3 từ (trung vị 30, lớn nhất 194). 25,2% bình luận có cả khía cạnh tích cực lẫn tiêu cực; riêng lớp trung lập tỉ lệ này là 38,9%. Có 298 bình luận chứa emoji.

**Trùng lặp.** Có 8 cặp bình luận gần trùng nhau (giống nhau sau khi bỏ dấu câu và chữ hoa). Hai cặp nằm ở hai tập khác nhau (huấn luyện và xác thực); không cặp nào chạm tập kiểm thử. Để giữ đúng tập kiểm thử của lần huấn luyện PhoBERT, báo cáo giữ nguyên phép chia này. Mã nguồn mặc định loại trùng trước khi chia.

### 4.3 Tiền xử lý

Quy trình mới (gọi là v2) thay cho quy trình ban đầu (v1). Điểm khác chính là tách câu trước khi bỏ dấu câu, và thay ba bước xử lý ngôn ngữ mạng.

\needspace{7\baselineskip}

**Bảng 5.** So sánh hai quy trình tiền xử lý v1 và v2

| Bước                | v1                                                      | v2                                                                                   |
|-------------------|-----------------------|------------------------------|
| 1\. Chuẩn hóa ký tự | NFC, viết thường; bỏ URL, email, số điện thoại          | Như v1                                                                               |
| 2\. Emoji           | Đổi sang tên tiếng Anh (“smiling face with heart-eyes”) | Đổi sang từ tiếng Việt cùng sắc thái (“yêu thích”); emoji không mang sắc thái bị xóa |
| 3\. Dấu câu         | Xóa toàn bộ, rồi mới tách từ                            | Tách câu trước; giữ “!” và “?”; giữ số thập phân; “%” thành “phần trăm”              |
| 4\. Teencode        | Từ điển 56 mục, tra từng từ                             | Từ điển 356 mục, luật ngữ cảnh, rút gọn chữ kéo dài                                  |
| 5\. Viết không dấu  | Không xử lý                                             | Mô hình bigram dự đoán dấu                                                           |
| 6\. Tách từ         | underthesea, trên cả bình luận                          | underthesea \[16\], trên từng câu                                                    |

Trong v1, việc xóa dấu chấm trước khi tách từ làm hai câu liền nhau bị ghép sai. Ví dụ “Khá là bực. Mong Xiaomi…” thành “bực_mong”. Tách câu trước loại bỏ lỗi này.

#### 4.3.1 Ánh xạ emoji

115 emoji được chia thành 10 nhóm, mỗi nhóm ứng với một từ tiếng Việt: tốt, tệ, yêu thích, vui, cười, buồn, chán, tức giận, lo lắng, cảm ơn. Các emoticon dạng ký tự như “:))” hay “:(” được xử lý tương tự. Cách này giữ tín hiệu sắc thái của emoji ở dạng mà PhoBERT đã gặp khi tiền huấn luyện.

#### 4.3.2 Chuẩn hóa teencode

Bộ chuẩn hóa gồm bốn lớp, áp dụng theo thứ tự.

**Từ cảm thán.** Tiếng cười (“kkk”, “haha”, “hihi”) thành “cười”; tiếng khóc (“huhu”, “hic”) thành “buồn”. Bước này phải chạy trước bước rút gọn ký tự, nếu không “kkk” bị rút thành “k” rồi thành “không”.

**Đơn vị sau chữ số.** “500k” thành “500 nghìn”, “3tr5” thành “3 triệu 5”, “9h” thành “9 giờ”.

**Rút gọn ký tự kéo dài.** Ký tự lặp từ ba lần trở lên được rút về hai, rồi về một, cho đến khi gặp một từ đã biết. “đẹppppp” thành “đẹp”; “goood” thành “good” rồi thành “tốt”.

**Từ điển và luật ngữ cảnh.** Từ điển lưu ở data/lexicon/teencode.json, chia sáu nhóm.

\needspace{7\baselineskip}

**Bảng 6.** Cấu trúc bộ chuẩn hóa teencode (356 mục)

| Nhóm                  | Ví dụ                                             | Số mục |
|------------------------|--------------------------------------|-----------|
| Phủ định              | ko, hk, hok, khg → không                          | 13     |
| Hư từ                 | dc → được, j → gì, r → rồi, vs → với              | 99     |
| Xưng hô, con người    | mk → mình, nv → nhân viên, mn → mọi người         | 29     |
| Từ mang sắc thái      | ok → ổn, thik → thích, good → tốt                 | 72     |
| Mua bán               | sp → sản phẩm, đt → điện thoại, rep → trả lời     | 49     |
| Thiết bị, thương hiệu | bin → pin, wf → wifi, tgdd → thế giới di động     | 53     |
| Cụm từ                | “sam sung” → samsung, “trãi nghiệm” → trải nghiệm | 17     |
| Luật ngữ cảnh         | k, bt, mh, cam, bn… (xem bảng dưới)               | 24     |

24 từ viết tắt đa nghĩa không nằm trong từ điển mà được xử lý bằng luật, dựa vào từ đứng trước và từ đứng sau.

\needspace{7\baselineskip}

**Bảng 7.** Một số luật ngữ cảnh cho từ viết tắt đa nghĩa

| Từ   | Luật                                                         | Ví dụ                                              |
|-------|-------------------------------------|-----------------------------|
| k    | Sau số có tối đa 3 chữ số → “nghìn”; còn lại → “không”       | “500 k” → 500 nghìn; “pin 4000 k hao” → không      |
| bt   | Sau “không”, “chưa”, “ai”… → “biết”; còn lại → “bình thường” | “không bt sao” → biết; “máy cũng bt” → bình thường |
| mh   | Trước “đẹp”, “nét”, “sáng”… → “màn hình”; còn lại → “mình”   | “mh đẹp” → màn hình; “mh mua” → mình               |
| cam  | Trước “ơn” → “cảm”; sau “màu” → giữ; còn lại → “camera”      | “cam ơn” → cảm ơn; “cam đẹp” → camera              |
| bn   | Sau “giá”, “hết”, “mất”… → “bao nhiêu”; còn lại → “bạn”      | “giá bn” → bao nhiêu; “các bn” → bạn               |
| free | Trước “fire” → giữ; còn lại → “miễn phí”                     | “free fire” giữ nguyên                             |
| c    | Sau “type” hoặc cạnh chữ số → giữ; còn lại → “chị”           | “type c”, “32 c” giữ nguyên                        |

Các luật được xây dựng bằng cách đọc mẫu ngẫu nhiên các lần xuất hiện của từng từ trong dữ liệu. Ba ánh xạ sai của v1 được sửa: “vk” (v1: “vậy”, đúng: “vợ”), “mai” (v1: “ngày mai”, làm hỏng cụm “ngày mai” có sẵn), và “bt” (v1 luôn là “biết”).

#### 4.3.3 Khôi phục dấu

Mô hình bigram ở Mục 3.4 được ước lượng từ các câu có dấu của tập huấn luyện (193.291 token, 2.452 dạng từ). Tập xác thực và kiểm thử không được dùng. Tham số nội suy λ = 0,7.

Mô hình được áp dụng ở hai mức:

-   **Mức câu.** Câu có từ 4 từ trở lên và tối đa 10% số từ mang dấu được coi là viết không dấu. Toàn bộ câu được giải mã bằng Viterbi.

-   **Mức từ.** Trong câu có dấu, chỉ xét những từ không dấu mà dạng không dấu hiếm gặp trong tập huấn luyện (tối đa 5% tần suất của cả họ từ, 329 từ). Ví dụ “khong”, “duoc”. Từ được xét vẫn giải mã theo ngữ cảnh hai bên, nên “thông minh” hay “gia đình” không bị sửa thành “thông mình”, “giá đình”.

### 4.4 Mô hình phân loại

**Mô hình cơ sở.** TF-IDF trên unigram và bigram, giữ 10.000 đặc trưng, kết hợp hồi quy logistic, cài đặt bằng scikit-learn \[14\]. Hai biến thể: không trọng số lớp và có trọng số nghịch tần suất. Một mô hình cổ điển mạnh hơn cũng được thử: SVM tuyến tính trên TF-IDF từ kết hợp TF-IDF ký tự (2 đến 5 ký tự).

**PhoBERT.** PhoBERT-base với một lớp phân loại ba đầu ra (Mục 3.1), huấn luyện bằng thư viện Transformers \[15\]. Bảng dưới ghi cấu hình của lần huấn luyện có kết quả trong Chương 5 và cấu hình của mã nguồn hiện tại.

\needspace{7\baselineskip}

**Bảng 8.** Siêu tham số tinh chỉnh PhoBERT

| Siêu tham số        | Lần huấn luyện đã báo cáo | Mã nguồn hiện tại                              |
|--------------------|-----------------|------------------------------------|
| Mô hình nền         | vinai/phobert-base        | vinai/phobert-base                             |
| Độ dài chuỗi tối đa | 256 token                 | 256 token                                      |
| Kích thước lô       | 16                        | 16                                             |
| Số epoch            | 3                         | Tối đa 6, dừng sớm sau 2 epoch không cải thiện |
| Tốc độ học          | 2e-5, giảm tuyến tính     | 2e-5, khởi động 10% rồi giảm tuyến tính        |
| Bộ tối ưu           | AdamW                     | AdamW, weight decay 0,01                       |
| Hàm mất mát         | Cross-entropy             | Cross-entropy, tùy chọn trọng số lớp           |
| Chọn mô hình        | Epoch cuối                | Epoch có macro-F1 xác thực cao nhất            |
| Sau huấn luyện      | Không                     | Dò độ lệch lớp trung lập, temperature scaling  |
| Tiền xử lý          | v1                        | v2                                             |

### 4.5 Tóm tắt đánh giá

Mô-đun tóm tắt nhận một tập bình luận và trả về phân bố sắc thái cùng vài câu đại diện cho mỗi nhóm. Quy trình gồm bốn bước:

1.  Phân loại sắc thái từng bình luận để tính phân bố. Bình luận dưới 2 từ bị bỏ qua và được đếm riêng.

2.  Tách mỗi bình luận thành câu, rồi tách câu thành vế tại các liên từ tương phản (“nhưng”, “tuy nhiên”, “có điều”, “bù lại”…).

3.  Phân loại sắc thái từng vế bằng cùng mô hình.

4.  Trong mỗi nhóm sắc thái, chọn n vế đại diện bằng MMR trên vector TF-IDF (λ = 0,7). Kết quả hiển thị là câu gốc của người viết.

Bước 2 và 3 là điểm khác với bản đầu. Với bình luận “Máy đẹp chụp ảnh tốt nhưng pin rất kém”, vế “nhưng pin rất kém” được xếp vào nhóm tiêu cực dù cả bình luận mang nhãn tích cực.

### 4.6 API và giao diện

API viết bằng FastAPI, có sáu đường dẫn.

\needspace{6\baselineskip}

**Bảng 9.** Các đường dẫn của API

| Phương thức | Đường dẫn      | Chức năng                                     |
|----------------|-----------------|----------------------------------------|
| GET         | /              | Thông tin dịch vụ                             |
| GET         | /health        | Trạng thái dịch vụ và mô hình                 |
| POST        | /predict       | Sắc thái một bình luận                        |
| POST        | /predict_batch | Sắc thái nhiều bình luận, suy luận theo lô 32 |
| POST        | /summarize     | Phân bố sắc thái và câu đại diện              |
| POST        | /report        | Dashboard HTML tự chứa cho một lô bình luận   |

API trả mã 400 khi đầu vào rỗng, 413 khi vượt 2.000 bình luận, 422 khi không bình luận nào đủ dài, và 503 khi mô hình chưa nạp được.

Giao diện Streamlit có ba thẻ: phân tích một bình luận hoặc một tệp, tóm tắt, và bảng điều khiển (biểu đồ phân bố, từ khóa đặc trưng, danh sách bình luận có độ tin cậy dưới 60%, nút tạo dashboard HTML). Giao diện chỉ gọi API và không tự nạp mô hình.

### 4.7 Dashboard HTML

Dashboard là một tệp HTML duy nhất, sinh từ một lô bình luận đã phân loại. Tệp nhúng sẵn dữ liệu, phông chữ, mã vẽ biểu đồ và một bản thu gọn của mô hình, nên mở được trên máy không có mạng và gửi đi như một tài liệu. Có ba cách tạo: nút “Tạo báo cáo” trong giao diện Streamlit, đường dẫn POST /report của API, hoặc lệnh python -m src.report_html. Với 1.168 bình luận kiểm thử, tệp nặng khoảng 2,2 MB.

![Phần đầu của dashboard: chỉ số chính, xu hướng theo tháng và tỉ lệ sắc thái trên 1.168 bình luận kiểm thử](figures/dashboard_tong_quan.png){width=100%}

Trang gồm các phần sau, tất cả cập nhật theo bộ lọc chung (sắc thái, khía cạnh, độ tin cậy, số sao, ô tìm kiếm):

-   **Chỉ số chính:** số đánh giá, chỉ số cảm xúc ròng (tỉ lệ khen trừ tỉ lệ chê, từ −100 đến +100), tỉ lệ tích cực và tiêu cực, số sao trung bình, số bình luận cần xem lại.

-   **Xu hướng theo tháng:** khen và trung lập phía trên trục, chê phía dưới trục. Bình luận chỉ ghi ngày tương đối (“2 tuần trước”) được đếm riêng.

-   **Khía cạnh được nhắc đến**, **câu đại diện** cho điểm được khen và bị chê (chọn bằng MMR, Mục 4.5), **từ khóa đặc trưng** và **phân bố độ tin cậy**.

-   **Bảng bình luận** có thẻ “Cần xem lại” (độ tin cậy dưới 60%); bấm một dòng để xem xác suất từng lớp và nhãn của từng vế câu. Dữ liệu đang lọc xuất được ra CSV.

#### 4.7.1 Nhận diện khía cạnh

Mỗi bình luận được tách thành vế như ở Mục 4.5. Mỗi vế được chuẩn hóa (không tách từ) rồi so khớp với từ điển khóa của chín khía cạnh trong UIT-ViSFD: pin và sạc, camera, hiệu năng, màn hình, thiết kế, giá, tính năng, bộ nhớ, dịch vụ và phụ kiện. Vế không khớp khía cạnh nào được tính vào “đánh giá chung”. Sắc thái của một khía cạnh là sắc thái mà mô hình gán cho vế nhắc tới nó; khi nhiều vế nhắc cùng một khía cạnh, lấy nhãn chiếm đa số, hòa thì lấy vế có độ tin cậy cao nhất.

Hai luật tránh khớp sai thường gặp: “giá” trong “đánh giá” không được tính là khía cạnh giá, và “đẹp” chỉ được tính là thiết kế khi vế không nhắc tới camera hay màn hình (“chụp đẹp”, “màn hình đẹp”). Kết quả đối chiếu với nhãn gán tay ở Mục 5.8.

![Khen chê theo khía cạnh (trái) và các vế câu đại diện (phải)](figures/khia_canh.png){width=100%}

#### 4.7.2 Từ khóa đặc trưng

Đếm tần suất thô làm các từ chung như “máy”, “mua”, “pin” đứng đầu ở mọi nhóm sắc thái. Dashboard thay bằng log-odds có tiên nghiệm Dirichlet \[17\]. Gọi $y_w^a$ là số bình luận nhóm a chứa từ w, $n^a$ là tổng số lượt từ của nhóm a, b là phần còn lại, $\alpha_w = \alpha_0 f_w$ với $f_w$ là tần suất tương đối của w trên toàn bộ dữ liệu và $\alpha_0 = 500$:

$$\delta_w = \log\frac{y_w^a+\alpha_w}{n^a+\alpha_0-y_w^a-\alpha_w} - \log\frac{y_w^b+\alpha_w}{n^b+\alpha_0-y_w^b-\alpha_w},\qquad z_w = \frac{\delta_w}{\sqrt{\frac{1}{y_w^a+\alpha_w}+\frac{1}{y_w^b+\alpha_w}}}$$

Dashboard hiển thị các từ có $z_w > 1{,}96$ và xuất hiện trong ít nhất ba bình luận của nhóm. Đơn vị đếm gồm từ đơn và cặp từ liền nhau, có giữ từ phủ định đứng trước (“không lag”). Trên tập kiểm thử, nhóm tích cực nổi lên “tốt”, “đẹp”, “pin trâu”, “nhiệt tình”; nhóm tiêu cực nổi lên “lỗi”, “tệ”, “đơ”, “thất vọng”.

#### 4.7.3 Kiểm tra câu mới trong trình duyệt

Dashboard có ô nhập một bình luận bất kỳ và trả kết quả ngay khi gõ, không cần máy chủ. Để làm được việc này, toàn bộ quy trình tiền xử lý (emoji, teencode cùng 24 luật ngữ cảnh, khôi phục dấu bằng Viterbi) và mô hình TF-IDF + hồi quy logistic có trọng số lớp được chuyển sang JavaScript (app/rs_engine.js). Từ điển, mô hình dấu, từ vựng TF-IDF và hệ số hồi quy được đóng gói bởi src/browser_model.py.

Trình duyệt không chạy được bộ tách từ underthesea. Bước này được thay bằng khớp dài nhất trên danh sách từ ghép mà underthesea đã tạo ra trên tập huấn luyện; chỉ giữ những từ ghép được nối ở ít nhất 35% số lần các âm tiết của nó đứng liền nhau, để loại các lần nối lẻ tẻ như “máy_đẹp”. Mức khớp với hệ thống Python được báo cáo ở Mục 5.8.

Ngoài nhãn và xác suất, ô kiểm tra hiển thị văn bản sau chuẩn hóa, nhãn của từng vế câu kèm khía cạnh, và các từ ảnh hưởng nhiều nhất. Đóng góp của đặc trưng j vào nhãn k được tính bằng $x_j\left(\beta_{k,j} - \tfrac{1}{2}\sum_{k' \ne k}\beta_{k',j}\right)$, với $x_j$ là giá trị TF-IDF đã chuẩn hóa và $\beta$ là hệ số hồi quy.

![Ô kiểm tra câu mới: câu viết không dấu được khôi phục dấu, tách hai vế và gán nhãn từng vế](figures/kiem_tra_cau.png){width=100%}

### 4.8 Kiểm thử

Bộ kiểm thử gồm 57 ca chạy bằng pytest, chia sáu nhóm: luật teencode và emoji (24 ca), quy trình tiền xử lý (9 ca), tóm tắt (5 ca), API (8 ca), dashboard và nhận diện khía cạnh (8 ca), so khớp bản JavaScript với bản Python (3 ca, cần Node.js). Kiểm thử API, tóm tắt và dashboard dùng một bộ dự đoán giả theo từ khóa, nên chạy được mà không cần mô hình PhoBERT. Nhóm so khớp kiểm tra rằng bản JavaScript chuẩn hóa ra đúng từng ký tự như bản Python trên các câu mẫu có teencode, emoji, đơn vị và câu không dấu.

\newpage

## Chương 5. Thực nghiệm và kết quả

### 5.1 Thiết lập

Các thực nghiệm chia làm hai nhóm theo nơi chạy.

\needspace{6\baselineskip}

**Bảng 10.** Hai nhóm thực nghiệm và môi trường chạy

| Nhóm | Nội dung                                                                                        | Môi trường                                                                                          |
|--------|------------------------------|-----------------------------------|
| A    | Chuẩn hóa teencode, khôi phục dấu, mô hình cổ điển, phân tích lỗi (Mục 5.2, 5.3, 5.4, 5.6, 5.7) | CPU; Python 3.13, scikit-learn 1.9, underthesea 9.5                                                 |
| B    | Tinh chỉnh PhoBERT (Mục 5.5)                                                                    | Máy tính cá nhân, không dùng GPU; PyTorch, Transformers; thời gian huấn luyện 15.877 giây (4,4 giờ) |

Nhóm A được sinh bởi hai lệnh python -m experiments.run_ablation và python -m experiments.analyze_phobert_errors. Nhóm B lấy từ nhật ký của lần huấn luyện đã thực hiện với quy trình tiền xử lý v1.

Mọi mô hình được đánh giá trên cùng tập kiểm thử 1.168 bình luận (409 tiêu cực, 78 trung lập, 681 tích cực). Tập kiểm thử không được dùng để chọn siêu tham số hay ngưỡng.

\newpage

### 5.2 Độ phủ của bộ chuẩn hóa teencode

Bộ chuẩn hóa v2 xử lý 14.415 token viết tắt trên 7.786 bình luận, gần gấp đôi v1 (7.819), và nhận ra 273 dạng viết tắt khác nhau so với 40 của v1.

\needspace{13\baselineskip}

**Bảng 11.** Độ phủ của bộ chuẩn hóa trên toàn bộ dữ liệu

| Chỉ số (trên 7.786 bình luận, 282.797 token) | v1            | v2, chỉ từ điển | v2 đầy đủ     |
|------------------------------|-------------|-----------------|-------------|
| Số mục trong bộ chuẩn hóa                    | 56            | 332             | 356           |
| Token viết tắt được chuẩn hóa                | 7.819         | 12.198          | 14.415        |
| Số dạng viết tắt khác nhau gặp trong dữ liệu | 40            | 253             | 273           |
| Token kéo dài được rút gọn                   | 0             | 0               | 68            |
| Token được khôi phục dấu                     | 0             | 0               | 1.107         |
| Emoji đổi sang từ tiếng Việt                 | 0             | 639             | 639           |
| Emoticon ký tự được đổi                      | 0             | 175             | 175           |
| Bình luận có ít nhất một thay đổi            | 4.162 (53,5%) | 5.304 (68,1%)   | 5.760 (74,0%) |

Cột “chỉ từ điển” tắt luật ngữ cảnh, rút gọn ký tự và khôi phục dấu. Chênh lệch giữa hai cột v2 (2.217 token) là phần đóng góp của luật ngữ cảnh, chủ yếu đến từ chữ “k” (1.223 lần).

Mười dạng viết tắt gặp nhiều nhất là: ko (2.071), ok (1.965), k (1.223), đc (1.039), sài (820), dc (502), đt (457), tgdd (415), cam (364), e (246). Năm trong số này không có trong từ điển v1: sài, đt, tgdd, cam, e.

Thực nghiệm này đo độ phủ, không đo độ đúng của từng phép thay thế. Độ đúng mới được kiểm tra bằng 24 ca kiểm thử và bằng cách đọc mẫu khi xây dựng luật; chưa có tập gán nhãn tay để tính độ chính xác.

### 5.3 Khôi phục dấu

Mô hình bigram khôi phục đúng 94,5% số từ, so với 84,6% của cách chọn dạng có dấu phổ biến nhất.

Cách đo: lấy 5.629 câu có dấu của tập xác thực và kiểm thử (80.584 từ, mô hình chưa từng thấy), bỏ toàn bộ dấu, cho mô hình dự đoán lại, rồi so với câu gốc.

\needspace{6\baselineskip}

**Bảng 12.** Độ chính xác khôi phục dấu trên câu chưa từng thấy

| Phương pháp                            | Độ chính xác mức từ | Trên các từ vốn có dấu (66.514 từ) |
|---------------------------------|---------------------|------------------|
| Không khôi phục                        | 17,5%               | 0%                                 |
| Unigram (dạng phổ biến nhất)           | 84,6%               | 84,1%                              |
| Bigram + Viterbi (dùng trong hệ thống) | 94,5%               | 94,5%                              |

Khi chạy trên các câu vốn đã có dấu, mô hình thay đổi 0,40% số token. Con số này là cận trên của tỉ lệ sửa sai, vì một phần trong đó là sửa đúng các từ người viết bỏ dấu.

Trong dữ liệu thật, chỉ 16 câu được nhận diện là viết hoàn toàn không dấu. Phần lớn trong 1.107 token được khôi phục là từ không dấu lẻ loi trong câu có dấu.

### 5.4 Mô hình cổ điển

Trọng số lớp là yếu tố có tác động lớn nhất: macro-F1 tăng từ 0,586 lên 0,645 và F1 lớp trung lập từ 0,03 lên 0,26, đổi lại accuracy giảm 4,7 điểm phần trăm.

\needspace{7\baselineskip}

**Bảng 13.** Kết quả các mô hình cổ điển trên tập kiểm thử (n = 1.168)

| Mô hình                       | Tiền xử lý | Accuracy | Macro-P | Macro-R | Macro-F1 | F1 tiêu cực | F1 trung lập | F1 tích cực |
|----------------|-------|---------|--------|--------|--------|-------|-------|-------|
| TF-IDF + LR                   | v1         | 0,844    | 0,893   | 0,601   | 0,586    | 0,840       | 0,025        | 0,892       |
| TF-IDF + LR                   | v2         | 0,838    | 0,888   | 0,598   | 0,582    | 0,831       | 0,025        | 0,888       |
| TF-IDF + LR, trọng số lớp     | v1         | 0,797    | 0,638   | 0,658   | 0,645    | 0,809       | 0,262        | 0,864       |
| TF-IDF + LR, trọng số lớp     | v2         | 0,814    | 0,653   | 0,671   | 0,660    | 0,830       | 0,273        | 0,876       |
| SVM, từ + ký tự, trọng số lớp | v1         | 0,835    | 0,636   | 0,616   | 0,612    | 0,827       | 0,115        | 0,894       |
| SVM, từ + ký tự, trọng số lớp | v2         | 0,838    | 0,620   | 0,616   | 0,609    | 0,834       | 0,093        | 0,899       |

Mô hình LR không trọng số có macro-precision cao (0,89) vì nó chỉ dự đoán lớp trung lập đúng 1 lần trên 1.168 mẫu, và lần đó đúng. Đây là lý do không dùng accuracy hay precision riêng lẻ để so sánh.

**Ảnh hưởng của tiền xử lý v2.** Trên tập kiểm thử, v2 cải thiện LR có trọng số (macro-F1 +0,015, accuracy +0,017) nhưng không cải thiện LR thường và SVM. Để biết chênh lệch có vượt quá dao động ngẫu nhiên không, đề tài chạy kiểm định chéo 5 lần trên 6.618 bình luận của tập huấn luyện và xác thực.

\needspace{6\baselineskip}

**Bảng 14.** Kiểm định chéo 5 lần: tiền xử lý v1 so với v2

| Mô hình                   | Macro-F1 v1 (TB ± ĐLC) | Macro-F1 v2 (TB ± ĐLC) | Chênh lệch | p (t ghép cặp) |
|----------------|----------------|----------------|------------|--------------|
| TF-IDF + LR               | 0,586 ± 0,006          | 0,589 ± 0,007          | +0,004     | 0,094          |
| TF-IDF + LR, trọng số lớp | 0,651 ± 0,011          | 0,657 ± 0,006          | +0,006     | 0,232          |
| SVM, từ + ký tự           | 0,630 ± 0,016          | 0,634 ± 0,015          | +0,004     | 0,052          |

V2 cho trung bình cao hơn ở cả ba mô hình, nhưng không chênh lệch nào đạt mức ý nghĩa 0,05. Kết luận thận trọng là: với mô hình túi từ, tiền xử lý v2 không làm giảm chất lượng và có thể cải thiện nhẹ. Mô hình túi từ tự học được rằng “ko” và “không” đều báo hiệu phủ định, nên ít hưởng lợi từ việc gộp chúng. PhoBERT v2 được đánh giá bổ sung tại Mục 5.10; chưa thể tách riêng tác động của tiền xử lý khỏi các thay đổi về huấn luyện.

**Đóng góp của từng thành phần.** Bảng dưới bỏ lần lượt từng thành phần của v2, dùng LR có trọng số lớp, trên tập kiểm thử.

\needspace{6\baselineskip}

**Bảng 15.** Đóng góp của từng thành phần tiền xử lý (LR có trọng số lớp)

| Cấu hình tiền xử lý             | Accuracy | Macro-F1 | F1 trung lập |
|---------------------------------|----------|----------|--------------|
| v2 đầy đủ                       | 0,814    | 0,660    | 0,273        |
| v2, emoji bị xóa thay vì ánh xạ | 0,812    | 0,651    | 0,251        |
| v2, dùng từ điển teencode v1    | 0,804    | 0,642    | 0,240        |
| v2, không khôi phục dấu         | 0,816    | 0,664    | 0,282        |
| v2, bỏ dấu “!” và “?”           | 0,813    | 0,655    | 0,260        |

Thay từ điển v2 bằng từ điển v1 làm macro-F1 giảm nhiều nhất (0,018). Bỏ khôi phục dấu không làm giảm kết quả; thành phần này chỉ tác động tới 1.107 token trong toàn bộ dữ liệu nên ảnh hưởng nằm trong mức nhiễu. Các chênh lệch trong bảng đều nhỏ và đo trên một phép chia, nên chỉ có giá trị tham khảo.

**Dịch ngưỡng lớp trung lập.** Với LR có trọng số lớp (v2), độ lệch tối ưu trên tập xác thực là −0,3. Áp dụng lên tập kiểm thử, macro-F1 giảm từ 0,660 xuống 0,635. Tập xác thực chỉ có 78 mẫu trung lập nên ngưỡng tìm được không ổn định. Kỹ thuật này vì vậy không được bật mặc định cho mô hình cơ sở.

### 5.5 PhoBERT v1 (kết quả lịch sử)

PhoBERT-base đạt accuracy 0,868 và macro-F1 0,659 trên tập kiểm thử, sau 3 epoch huấn luyện với tiền xử lý v1 và không dùng trọng số lớp.

\needspace{6\baselineskip}

**Bảng 16.** Quá trình tinh chỉnh PhoBERT qua ba epoch

| Epoch | Loss huấn luyện (lần ghi cuối epoch) | Loss xác thực | Accuracy xác thực | Macro-P | Macro-R | Macro-F1 xác thực |
|-------|----------------|----------|-----------|---------|---------|-----------|
| 1     | 0,419                                | 0,400         | 0,857             | 0,565   | 0,616   | 0,588             |
| 2     | 0,340                                | 0,369         | 0,857             | 0,681   | 0,664   | 0,670             |
| 3     | 0,243                                | 0,403         | 0,868             | 0,702   | 0,675   | 0,682             |

Loss xác thực giảm ở epoch 2 rồi tăng lại ở epoch 3 trong khi loss huấn luyện tiếp tục giảm. Đây là dấu hiệu bắt đầu quá khớp. Macro-F1 xác thực vẫn tăng nhẹ ở epoch 3 nên mô hình cuối được giữ lại.

Kết quả trên tập kiểm thử theo từng lớp:

\needspace{6\baselineskip}

**Bảng 17.** Kết quả PhoBERT theo từng lớp trên tập kiểm thử

| Lớp              | Precision | Recall | F1    | Số mẫu |
|------------------|-----------|--------|-------|--------|
| Tiêu cực         | 0,847     | 0,917  | 0,880 | 409    |
| Trung lập        | 0,303     | 0,128  | 0,180 | 78     |
| Tích cực         | 0,909     | 0,924  | 0,916 | 681    |
| Trung bình macro | 0,686     | 0,656  | 0,659 | 1.168  |

Ma trận nhầm lẫn (hàng là nhãn thật, cột là nhãn dự đoán):

\needspace{6\baselineskip}

**Bảng 18.** Ma trận nhầm lẫn của PhoBERT

| Thực tế \\ Dự đoán | Tiêu cực | Trung lập | Tích cực |
|--------------------|----------|-----------|----------|
| Tiêu cực           | 375      | 7         | 27       |
| Trung lập          | 32       | 10        | 36       |
| Tích cực           | 36       | 16        | 629      |

Mô hình dự đoán sai 154 trên 1.168 mẫu (13,2%). Chỉ 10 trên 78 bình luận trung lập được nhận đúng; 68 bình luận còn lại bị chia gần đều cho hai lớp kia.

### 5.6 So sánh PhoBERT v1 với mô hình cơ sở (lịch sử)

PhoBERT hơn mô hình cơ sở về accuracy và về hai lớp lớn, nhưng không hơn về macro-F1 và kém hơn ở lớp trung lập.

\needspace{6\baselineskip}

**Bảng 19.** So sánh PhoBERT với mô hình cơ sở trên cùng tập kiểm thử

| Mô hình                               | Accuracy | Macro-F1 | F1 tiêu cực | F1 trung lập | F1 tích cực |
|------------------------|----------|----------|------------|---------|---------|
| TF-IDF + LR (v2)                      | 0,838    | 0,582    | 0,831       | 0,025        | 0,888       |
| TF-IDF + LR, trọng số lớp (v2)        | 0,814    | 0,660    | 0,830       | 0,273        | 0,876       |
| PhoBERT-base (v1, không trọng số lớp) | 0,868    | 0,659    | 0,880       | 0,180        | 0,916       |

So sánh từng cặp dự đoán trên cùng 1.168 mẫu bằng kiểm định McNemar:

-   PhoBERT đúng mà LR có trọng số sai ở 113 mẫu; ngược lại ở 50 mẫu (p \< 0,001).

-   PhoBERT đúng mà LR thường sai ở 72 mẫu; ngược lại ở 37 mẫu (p = 0,001).

Chênh lệch accuracy vì vậy có ý nghĩa thống kê. Macro-F1 của PhoBERT (0,659) và của LR có trọng số (0,660) coi như bằng nhau.

Hai mô hình đạt cùng macro-F1 theo hai cách khác nhau. PhoBERT phân biệt khen với chê tốt hơn (F1 cao hơn 4 đến 5 điểm ở hai lớp lớn). LR có trọng số bắt được nhiều bình luận trung lập hơn (24 so với 10 trên 78) nhờ được huấn luyện với trọng số lớp. Vì PhoBERT trong lần chạy này chưa dùng trọng số lớp, so sánh ở lớp trung lập chưa công bằng cho PhoBERT.

### 5.7 Phân tích lỗi của PhoBERT v1

Lỗi tập trung ở hai nhóm bình luận: có cả ý khen lẫn ý chê, và có nhãn lệch với số sao.

\needspace{6\baselineskip}

**Bảng 20.** Tỉ lệ lỗi của PhoBERT theo nhóm bình luận

| Nhóm bình luận trong tập kiểm thử    | Số mẫu | Số lỗi | Tỉ lệ lỗi |
|--------------------------------------|--------|--------|-----------|
| Có cả khía cạnh tích cực và tiêu cực | 289    | 68     | 23,5%     |
| Chỉ một chiều sắc thái               | 879    | 86     | 9,8%      |
| Nhãn khác với nhãn suy từ số sao     | 202    | 49     | 24,3%     |
| Nhãn trùng với nhãn suy từ số sao    | 966    | 105    | 10,9%     |
| Dài hơn trung vị (29 từ)             | 564    | 83     | 14,7%     |
| Không dài hơn trung vị               | 604    | 71     | 11,8%     |

Ba nhận xét rút ra:

-   **Sắc thái lẫn lộn là nguồn lỗi chính.** Bình luận vừa khen vừa chê có tỉ lệ lỗi gấp 2,4 lần phần còn lại. Một nhãn duy nhất cho cả bình luận không mô tả được loại này. Ví dụ, “Mọi thứ đều ổn. Camer hơi xấu. Và tệ nhât loa ngoài quá nhỏ” mang nhãn tích cực nhưng mô hình dự đoán trung lập.

-   **Lớp trung lập khó ngay từ cách định nghĩa.** 43,6% bình luận trung lập trong tập kiểm thử chứa cả khía cạnh khen và chê. Nhãn trung lập ở đây thường nghĩa là “khen chê ngang nhau” chứ không phải “không có sắc thái”.

-   **Độ dài ảnh hưởng ít.** Tỉ lệ lỗi của bình luận dài chỉ cao hơn 2,9 điểm phần trăm.

### 5.8 Đánh giá các thành phần của dashboard

Phần này đo ba thành phần mới của dashboard trên tập kiểm thử 1.168 bình luận, với mô hình phân loại là TF-IDF + hồi quy logistic có trọng số lớp.

\needspace{8\baselineskip}

**Bảng 21.** Kết quả đo các thành phần của dashboard trên tập kiểm thử

| Thành phần                         | Chỉ số                                                   | Giá trị                  |
|---------------------|------------------------------------|---------------|
| Nhận diện khía cạnh                | Khía cạnh nhận ra là đúng (precision)                    | 82,7%                    |
|                                    | Khía cạnh có thật được tìm thấy (recall)                 | 85,4%                    |
|                                    | Sắc thái khía cạnh khớp nhãn gán tay (2.354 cặp)         | 76,4%                    |
| Bộ phân tích trong trình duyệt     | Văn bản chuẩn hóa (chưa tách từ) giống bản Python        | 100%                     |
|                                    | Văn bản sau tách từ giống hệt bản Python                 | 38,2%                    |
|                                    | Nhãn trùng với bản Python                                | 96,3%                    |
|                                    | Accuracy so với nhãn thật                                | 81,6% (bản Python 81,4%) |
| Hàng “cần xem lại” (tin cậy < 60%) | Số bình luận                                             | 391 (33,5%)              |
|                                    | Accuracy trong nhóm / ngoài nhóm                         | 57,3% / 93,6%            |
|                                    | Tỉ lệ lỗi của mô hình nằm trong nhóm                     | 77,0%                    |

Nhận diện khía cạnh được đối chiếu ở mức cặp (bình luận, khía cạnh) với nhãn của UIT-ViSFD, không tính “đánh giá chung” và “khác”. Từ điển khóa đúng ở khoảng 4 trên 5 lần nhận diện. Sắc thái khía cạnh khớp thấp hơn (76,4%) vì nó phụ thuộc thêm vào việc tách vế và vào bộ phân loại vốn được huấn luyện ở mức cả bình luận. Kết quả này cho thấy hướng phân tích theo khía cạnh (Mục 6.3) khả thi ngay cả với cách làm đơn giản.

Bản JavaScript chuẩn hóa văn bản giống hệt bản Python trên cả 1.168 bình luận; mọi khác biệt đến từ bước tách từ gần đúng. Dù chỉ 38,2% văn bản sau tách từ giống hệt từng ký tự, nhãn vẫn trùng ở 96,3% bình luận và accuracy không giảm, vì phần lớn khác biệt nằm ở các từ ghép ít ảnh hưởng tới quyết định của mô hình.

Ngưỡng 60% độ tin cậy tách được phần lớn lỗi: người dùng chỉ cần đọc lại một phần ba số bình luận để bắt 77% số lỗi của mô hình.

### 5.9 Các yếu tố ảnh hưởng tới độ tin cậy của kết quả

-   **Kết quả PhoBERT v1 đến từ một lần chạy.** V2 đã có ba seed mỗi cấu hình, nhưng chưa có kiểm định ý nghĩa mới giữa v1 và v2.

-   **Trạng thái dữ liệu của lần chạy PhoBERT.** Trong thư mục dự án ở thời điểm rà soát, tệp huấn luyện đã tách từ còn tệp xác thực và kiểm thử chưa tách từ. Không xác định được lần huấn luyện PhoBERT dùng trạng thái nào. Nếu là trạng thái lệch này thì kết quả đã báo cáo thấp hơn khả năng thật của mô hình. Quy trình v2 loại bỏ khả năng lệch vì cả ba tệp được xử lý bằng một lệnh.

-   **Nhãn suy diễn.** Nhãn mức bình luận được suy từ nhãn khía cạnh và số sao (Mục 4.2), không do người gán trực tiếp.

-   **Tách từ.** PhoBERT được tiền huấn luyện với bộ tách từ của VnCoreNLP \[3\]; đề tài dùng underthesea. Hai bộ tách từ có thể cho kết quả khác nhau ở một số từ ghép.

-   **Một lĩnh vực.** Toàn bộ dữ liệu là bình luận về điện thoại. Từ điển teencode và luật ngữ cảnh được xây dựng trên chính dữ liệu này.

-   **Chưa đánh giá tóm tắt.** Mô-đun tóm tắt mới được kiểm thử về mặt chức năng; chưa có đánh giá định lượng (ROUGE) hay đánh giá bởi người đọc.

### 5.10 Thực nghiệm bổ sung ReviewSense v2 (20/12/2026)

Cấu hình T4: PhoBERT-base, dữ liệu 5.450/1.168/1.168, batch 16, max length 256, learning rate 2e-5, tối đa 6 epoch và dừng sớm. Hai cấu hình cross-entropy, có và không trọng số lớp, mỗi cấu hình dùng seed 42, 43, 44. Chọn checkpoint theo macro-F1 tập validation. Không sử dụng test để chọn checkpoint.

| Cấu hình | Accuracy (%) | Macro-F1 (%) | F1 trung lập (%) |
|---|---:|---:|---:|
| Baseline v1 Plain (đối chứng) | 83,73 | 57,27 | 0,00 |
| Baseline v1 Balanced (đối chứng) | 79,02 | 62,76 | 22,09 |
| Baseline v2 Plain (đối chứng) | 83,90 | 58,24 | 2,53 |
| Baseline v2 Balanced (Mac) | 81,34 | 65,52 | 25,99 |
| Baseline v2 Balanced (Colab) | 81,42 | 65,98 | 27,27 |
| PhoBERT v1 lịch sử | 86,82 | 65,89 | 18,02 |
| PhoBERT v2 Plain mean | 86,39 | 67,50 | 22,39 |
| PhoBERT v2 Weighted mean | 83,28 | 69,39 | 29,87 |

| PhoBERT v2 | Seed | Accuracy (%) | Macro-F1 (%) | F1 trung lập (%) |
|---|---:|---:|---:|---:|
| Plain | 42 | 86,90 | 68,02 | 23,36 |
| Plain | 43 | 85,96 | 64,86 | 14,29 |
| Plain | 44 | 86,30 | 69,61 | 29,53 |
| Weighted | 42 | 85,27 | 70,12 | 30,30 |
| Weighted | 43 | 84,67 | 69,77 | 29,52 |
| Weighted | 44 | 79,88 | 68,28 | 29,77 |

Weighted mean ± độ lệch chuẩn mẫu: accuracy 83,28 ± 2,96%, macro-F1 69,39 ± 0,97%; so với v1 lịch sử macro-F1 tăng 3,50 điểm phần trăm, F1 trung lập tăng 11,85 điểm phần trăm, accuracy giảm 3,54 điểm phần trăm. Chưa có kiểm định ý nghĩa v1-v2 mới. V1 là số liệu lịch sử, nên không quy toàn bộ khác biệt cho một yếu tố duy nhất.

Mô hình triển khai là Weighted seed 43 theo validation macro-F1 70,49%. Sau hiệu chỉnh neutral bias 0,3 và temperature 1,1, accuracy test 82,96%, macro-F1 69,24%, F1 trung lập 29,72%. Trước hiệu chỉnh lần lượt là 84,67%, 69,77%, 29,52%. Vì vậy hiệu chỉnh tăng nhẹ F1 trung lập nhưng giảm accuracy và macro-F1.

Kiểm thử Colab: 57/57 pytest đạt; bốn endpoint /predict, /predict_batch, /summarize, /report trả 200, Streamlit single/summary đạt và dashboard HTML được xuất với cả hai predictor. Dashboard JS vẫn là baseline, mức đồng ý nhãn 96,32% với Python, accuracy 81,59%. Mac tái huấn luyện baseline và kiểm tra cú pháp đạt; chưa xác nhận API/Streamlit/PhoBERT live vì thiếu thư viện và mạng bị hạn chế trong phiên. Kết quả nguồn: reports/colab và reports/mac; không đánh đồng hai môi trường.

\newpage

## Chương 6. Kết luận, hạn chế và hướng phát triển

### 6.1 Kết luận

Đề tài đã xây dựng được một hệ thống chạy từ dữ liệu thô đến giao diện người dùng, và đo được từng thành phần của nó. Đối chiếu với bốn mục tiêu ở Mục 1.2:

1.  **Tiền xử lý.** Bộ chuẩn hóa v2 xử lý 14.415 token viết tắt (v1: 7.819) và tác động tới 74,0% bình luận (v1: 53,5%). Mô hình khôi phục dấu đạt độ chính xác 94,5% mức từ. Với mô hình túi từ, lợi ích trên chất lượng phân loại là nhỏ và chưa đạt ý nghĩa thống kê.

2.  **Phân loại.** PhoBERT v2 Weighted cải thiện macro-F1 trung bình từ 65,89% lên 69,39% và F1 trung lập từ 18,02% lên 29,87% so với v1 lịch sử, nhưng accuracy giảm từ 86,82% xuống 83,28%. Không khẳng định vượt trội trên mọi chỉ số.

3.  **Tóm tắt.** Mô-đun tóm tắt phân loại sắc thái ở mức vế câu nên tách được ý chê khỏi bình luận khen. Chất lượng bản tóm tắt chưa được đánh giá định lượng.

4.  **Hệ thống.** API, giao diện Streamlit, dashboard HTML và 57 ca kiểm thử đã hoàn thành; sáu lượt huấn luyện PhoBERT đã chạy trên GPU T4, kiểm thử API và Streamlit với trọng số thật thành công trên Colab. Dashboard nhận diện khía cạnh khớp nhãn gán tay ở 82,7% lần nhận diện, và cho phép kiểm tra câu mới ngay trong trình duyệt.

Lớp trung lập vẫn là điểm yếu: F1 tốt nhất trong sáu lượt trước hiệu chỉnh là 30,30%. Cần nghiên cứu thêm chất lượng nhãn và mất cân bằng.

### 6.2 Hạn chế

-   PhoBERT v2 đã huấn luyện nhưng hiệu chỉnh bias làm giảm macro-F1 test ở seed triển khai; chưa có kiểm định ý nghĩa v1-v2 và kiểm thử trực tiếp trên Mac đầy đủ.

-   Chưa có tập gán nhãn tay để đo độ đúng của từng phép chuẩn hóa teencode.

-   Luật ngữ cảnh viết tay chỉ xét một từ đứng trước và một từ đứng sau.

-   Mô hình khôi phục dấu học từ 193 nghìn token nên chỉ biết 2.452 dạng từ; từ ngoài danh sách được giữ nguyên.

-   Dữ liệu chỉ thuộc một ngành hàng và nhãn mức bình luận là nhãn suy diễn.

-   Tóm tắt chưa được đánh giá; tóm tắt tóm lược bằng ViT5 chưa được tinh chỉnh.

-   Luật ngữ cảnh chạy trước bước khôi phục dấu, nên câu viết không dấu như “mh dep” bị chuẩn hóa thành “mình đẹp” thay vì “màn hình đẹp”.

-   Ô kiểm tra câu mới trong trình duyệt chỉ dùng mô hình TF-IDF + hồi quy logistic và tách từ gần đúng; 3,7% bình luận kiểm thử nhận nhãn khác bản Python.

-   Nhận diện khía cạnh dựa trên từ điển khóa, nên bỏ sót cách diễn đạt không có từ khóa và không tách được sắc thái của hai khía cạnh nằm trong cùng một vế.

-   Hệ thống chưa được đo tải và chưa triển khai công khai.

### 6.3 Hướng phát triển

1.  **Tối ưu PhoBERT v2:** nghiên cứu loss và hiệu chỉnh trên validation độc lập, đánh giá đa seed và kiểm định thống kê; không dùng test để tối ưu.

2.  **Chuyển sang phân tích theo khía cạnh.** Dashboard đã có bước đầu bằng từ điển khóa (Mục 4.7.1). UIT-ViSFD có sẵn nhãn 10 khía cạnh để huấn luyện một mô hình có giám sát. Một mô hình dự đoán sắc thái cho từng khía cạnh giải quyết trực tiếp nhóm bình luận khen chê lẫn lộn, vốn chiếm 25% dữ liệu và 44% số lỗi.

3.  **Đánh giá bộ chuẩn hóa** trên một tập khoảng 500 câu gán nhãn tay, và so sánh với ViLexNorm \[13\].

4.  **Dùng đủ 11.122 bình luận** của UIT-ViSFD và báo cáo trên tệp Test gốc để so sánh được với các công bố khác.

5.  **Đánh giá tóm tắt** bằng ROUGE trên khoảng 50 nhóm đánh giá có bản tóm tắt viết tay, kết hợp chấm điểm bởi người đọc.

6.  **Tối ưu suy luận** bằng lượng tử hóa hoặc ONNX Runtime để API đáp ứng nhanh trên CPU.

\newpage

## Tài liệu tham khảo

\[1\] Tạp chí Công Thương (2025). [Hoàn thiện thể chế, khơi thông thị trường, thúc đẩy thương mại điện tử bứt phá](https://tapchicongthuong.vn/hoan-thien-the-che--khoi-thong-thi-truong--thuc-day-thuong-mai-dien-tu-but-pha-369931.htm). Số liệu của Cục Thương mại điện tử và Kinh tế số, Bộ Công Thương.

\[2\] Phan, L. L., Pham, P. H., Nguyen, K. T.-T., Huynh, S. K., Nguyen, T. T., Nguyen, L. T., Huynh, T. V., & Nguyen, K. V. (2021). SA2SL: From Aspect-Based Sentiment Analysis to Social Listening System for Business Intelligence. *Knowledge Science, Engineering and Management (KSEM 2021)*, LNCS 12816, tr. 647–658. Springer. Dữ liệu: [github.com/LuongPhan/UIT-ViSFD](https://github.com/LuongPhan/UIT-ViSFD).

\[3\] Nguyen, D. Q., & Nguyen, A. T. (2020). PhoBERT: Pre-trained language models for Vietnamese. *Findings of the Association for Computational Linguistics: EMNLP 2020*, tr. 1037–1042.

\[4\] Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems 30*, tr. 5998–6008.

\[5\] Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *Proceedings of NAACL-HLT 2019*, tr. 4171–4186.

\[6\] Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692.

\[7\] Liu, B. (2012). *Sentiment Analysis and Opinion Mining*. Morgan & Claypool.

\[8\] Carbonell, J., & Goldstein, J. (1998). The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries. *Proceedings of SIGIR 1998*, tr. 335–336.

\[9\] Mihalcea, R., & Tarau, P. (2004). TextRank: Bringing Order into Texts. *Proceedings of EMNLP 2004*, tr. 404–411.

\[10\] Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *Proceedings of ICML 2017*, tr. 1321–1330.

\[11\] Nguyen, K. V., Nguyen, V. D., Nguyen, P. X. V., Truong, T. T. H., & Nguyen, N. L.-T. (2018). UIT-VSFC: Vietnamese Students' Feedback Corpus for Sentiment Analysis. *10th International Conference on Knowledge and Systems Engineering (KSE 2018)*, tr. 19–24.

\[12\] Phan, L., Tran, H., Nguyen, H., & Trinh, T. H. (2022). ViT5: Pretrained Text-to-Text Transformer for Vietnamese Language Generation. *Proceedings of NAACL 2022: Student Research Workshop*, tr. 136–142.

\[13\] Nguyen, T.-N., Le, T.-P., & Nguyen, K. V. (2024). ViLexNorm: A Lexical Normalization Corpus for Vietnamese Social Media Text. *Proceedings of EACL 2024*.

\[14\] Pedregosa, F., và cộng sự (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, tr. 2825–2830.

\[15\] Wolf, T., và cộng sự (2020). Transformers: State-of-the-Art Natural Language Processing. *Proceedings of EMNLP 2020: System Demonstrations*, tr. 38–45.

\[16\] Underthesea: bộ công cụ xử lý ngôn ngữ tự nhiên tiếng Việt. [github.com/undertheseanlp/ underthesea](https://github.com/undertheseanlp/underthesea).

\[17\] Monroe, B. L., Colaresi, M. P., & Quinn, K. M. (2008). Fightin' Words: Lexical Feature Selection and Evaluation for Identifying the Content of Political Conflict. *Political Analysis*, 16(4), tr. 372–403.

\newpage

## Phụ lục. Tái lập kết quả

Mã nguồn nằm trong tệp ReviewSense_source.zip. Sau khi giải nén và cài thư viện bằng pip install -r requirements-dev.txt:

\needspace{6\baselineskip}

**Bảng 22.** Lệnh tái lập từng kết quả

| Kết quả                            | Lệnh                                                                      | Tệp kết quả                            |
|-------------|---------------------------|--------------------------|
| Dữ liệu và phép chia (Mục 4.2)     | python -m src.load_dataset rồi python -m src.split_data --keep-duplicates | data/raw, data/processed               |
| Mô hình khôi phục dấu              | python -m src.build_lexicon                                               | data/lexicon/diacritic_model.json      |
| Tiền xử lý v2                      | python -m src.preprocess                                                  | cột clean_comment                      |
| Mục 5.2, 5.3, 5.4                  | python -m experiments.run_ablation                                        | reports/ablation.json                  |
| Mục 5.6, 5.7                       | python -m experiments.analyze_phobert_errors                              | reports/phobert_v1_error_analysis.json |
| Huấn luyện PhoBERT v2 (đã chạy Colab) | notebooks/train_phobert_colab_v2.ipynb                                       | reports/phobert_weighted.json          |
| Dashboard HTML (Mục 4.7)           | python -m src.report_html --input data/processed/test.csv --predictor baseline | reports/dashboard.html            |
| Mục 5.8, bản trình duyệt           | python -m src.browser_model --check                                       | reports/browser_model_check.json       |
| Kiểm thử                           | pytest tests -q                                                           | 57 ca đạt                              |

Nhãn mức bình luận sinh bởi src/load_dataset.py trùng khớp từng dòng với tệp dữ liệu của phiên bản đầu (so sánh bằng mã băm SHA-256 trên 7.786 nhãn), và phép chia trùng khớp cả ba tập.
