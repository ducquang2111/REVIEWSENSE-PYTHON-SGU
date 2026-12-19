"""Giao diện Streamlit của ReviewSense. Giao diện chỉ gọi API (không tự nạp mô hình).

    uvicorn api.main:app            # cửa sổ 1
    streamlit run app/streamlit_app.py   # cửa sổ 2
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="ReviewSense - Phân tích sắc thái & tóm tắt đánh giá", page_icon="📊", layout="wide")

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
CHUNK = 200
LABEL_VI = {"negative": "Tiêu cực", "neutral": "Trung lập", "positive": "Tích cực"}
LABEL_COLOR = {"negative": "#e74c3c", "neutral": "#f1c40f", "positive": "#2ecc71"}
LABEL_ORDER = ["positive", "neutral", "negative"]
STOPWORDS = {
    "và", "là", "của", "có", "không", "rất", "thì", "mà", "cho", "với", "này", "đã", "được", "các", "một",
    "những", "nhưng", "cũng", "khi", "vì", "để", "em", "mình", "tôi", "nó", "thấy", "như", "nên", "lại",
    "ra", "vào", "còn", "hơi", "quá", "lắm", "cái", "the", "and",
}


def call_api(path: str, payload: dict | None = None, timeout: int = 300):
    """Gọi API, trả về (dữ liệu, lỗi)."""
    try:
        if payload is None:
            resp = requests.get(f"{API_URL}{path}", timeout=10)
        else:
            resp = requests.post(f"{API_URL}{path}", json=payload, timeout=timeout)
    except requests.RequestException as exc:
        return None, f"Không kết nối được API tại {API_URL}. Hãy chạy `uvicorn api.main:app`. ({exc})"
    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        return None, f"API trả về lỗi {resp.status_code}: {detail}"
    return resp.json(), None


def find_comment_column(df: pd.DataFrame):
    for col in df.columns:
        if any(k in str(col).lower() for k in ("comment", "review", "text")):
            return col
    return None


def read_reviews_from_file(uploaded, key: str) -> list[str]:
    if uploaded.name.lower().endswith(".txt"):
        text = uploaded.read().decode("utf-8", errors="ignore")
        return [ln.strip() for ln in text.splitlines() if ln.strip()]
    df = pd.read_csv(uploaded)
    st.dataframe(df.head(10), use_container_width=True)
    cols = list(df.columns)
    default = find_comment_column(df)
    col = st.selectbox("Cột chứa bình luận:", cols, index=cols.index(default) if default in cols else 0, key=f"col_{key}")
    return df[col].dropna().astype(str).str.strip().loc[lambda s: s != ""].tolist()


def analyze_reviews(texts: list[str]):
    """Phân loại sắc thái theo lô qua API. Trả về (DataFrame, danh sách bị bỏ qua) hoặc (None, None) nếu lỗi."""
    rows, skipped = [], []
    bar = st.progress(0.0, text="Đang phân tích...")
    for start in range(0, len(texts), CHUNK):
        data, err = call_api("/predict_batch", {"reviews": texts[start:start + CHUNK]})
        if err:
            bar.empty()
            st.error(err)
            return None, None
        for item in data["results"]:
            if item["skipped"]:
                skipped.append(item["original_text"])
            else:
                rows.append({"comment": item["original_text"], "sentiment": item["label"],
                             "sentiment_vi": LABEL_VI[item["label"]], "confidence": item["confidence"]})
        bar.progress(min(1.0, (start + CHUNK) / len(texts)), text=f"Đã phân tích {min(start + CHUNK, len(texts))}/{len(texts)}")
    bar.empty()
    return pd.DataFrame(rows), skipped


def show_skipped(skipped: list[str]) -> None:
    if skipped:
        st.warning(f"Đã bỏ qua {len(skipped)} đánh giá quá ngắn vì không đủ thông tin để xác định sắc thái.")
        with st.expander("Xem các đánh giá bị bỏ qua"):
            for s in skipped:
                st.markdown(f"- {s}")


def _words(comment) -> set[str]:
    return {w for w in re.findall(r"\w+", str(comment).lower().replace("_", " "))
            if len(w) >= 2 and not w.isdigit() and w not in STOPWORDS}


def distinctive_words(df: pd.DataFrame, label: str, n: int = 8):
    """Từ đặc trưng của một nhóm so với phần còn lại: log-odds có tiên nghiệm Dirichlet (Monroe và cs., 2008).
    Đếm thô làm "máy", "mua", "pin" đứng đầu mọi nhóm; điểm z chỉ giữ từ lệch hẳn về nhóm này."""
    ya: Counter = Counter()
    yb: Counter = Counter()
    for c, lab in zip(df["comment"], df["sentiment"]):
        (ya if lab == label else yb).update(_words(c))
    na, nb = sum(ya.values()), sum(yb.values())
    if not na or not nb:
        return [(w, c) for w, c in ya.most_common(n)]
    total, a0, out = na + nb, 500.0, []
    for w in ya:
        a, b = ya[w], yb[w]
        if a < 3:
            continue
        ai = a0 * (a + b) / total
        delta = math.log((a + ai) / (na + a0 - a - ai)) - math.log((b + ai) / (nb + a0 - b - ai))
        z = delta / math.sqrt(1 / (a + ai) + 1 / (b + ai))
        if z > 1.96:
            out.append((w, a, z))
    return [(w, a) for w, a, _ in sorted(out, key=lambda x: -x[2])[:n]]


st.title("📱 Hệ thống phân tích sắc thái & tóm tắt đánh giá sản phẩm")
status, status_err = call_api("/health")
if status_err:
    st.error(status_err)
elif not status.get("model_loaded"):
    st.warning("API đang chạy nhưng chưa nạp được mô hình. Kiểm tra thư mục models/phobert_sentiment_final.")
st.markdown("---")

tab1, tab2, tab3 = st.tabs(["🔍 Phân tích sắc thái", "📝 Tóm tắt đánh giá", "📊 Dashboard"])

with tab1:
    st.subheader("Phân tích sắc thái đánh giá")
    mode1 = st.radio("Nguồn dữ liệu:", ["Nhập một bình luận", "Tải lên tệp (.csv / .txt)"], horizontal=True, key="mode1")
    if mode1 == "Nhập một bình luận":
        user_text = st.text_area("Nhập bình luận:", height=150, key="single_text")
        if st.button("🔍 Phân tích", use_container_width=True, key="btn_single"):
            if not user_text.strip():
                st.warning("Vui lòng nhập bình luận!")
            else:
                with st.spinner("Đang phân tích..."):
                    result, err = call_api("/predict", {"text": user_text})
                if err:
                    st.error(err)
                elif result["skipped"]:
                    st.warning(result["reason"])
                    st.caption(f"Văn bản sau tiền xử lý: {result['processed_text']}")
                else:
                    lab = result["label"]
                    st.success(f"Sắc thái: **{LABEL_VI[lab]}** | Độ tin cậy: {result['confidence']:.2%}")
                    for col, k in zip(st.columns(3), ("negative", "neutral", "positive")):
                        col.metric(LABEL_VI[k], f"{result['probabilities'][k]:.2%}")
                    st.caption(f"Văn bản sau tiền xử lý: {result['processed_text']}")
    else:
        up1 = st.file_uploader("Chọn tệp", type=["csv", "txt"], key="up1")
        if up1 is not None:
            reviews = read_reviews_from_file(up1, "t1")
            st.info(f"Đã đọc {len(reviews)} đánh giá.")
            if reviews and st.button("Bắt đầu phân tích toàn bộ", use_container_width=True, key="btn_batch1"):
                df_res, skipped = analyze_reviews(reviews)
                if df_res is not None:
                    show_skipped(skipped)
                    if df_res.empty:
                        st.error("Không có đánh giá nào đủ dài để phân tích.")
                    else:
                        st.session_state["result_df"], st.session_state["skipped"] = df_res, skipped
                        st.success("Phân tích hoàn tất! Xem biểu đồ ở tab **Dashboard**.")
                        st.dataframe(df_res[["comment", "sentiment_vi", "confidence"]], use_container_width=True)
                        st.download_button("Tải kết quả phân tích (.csv)", df_res.to_csv(index=False, encoding="utf-8-sig"),
                                           file_name="sentiment_result.csv", mime="text/csv", use_container_width=True)

with tab2:
    st.subheader("Tóm tắt nhiều đánh giá")
    st.caption("Hệ thống tách đánh giá thành từng vế, phân loại sắc thái từng vế, rồi chọn các vế đại diện cho mỗi nhóm.")
    n_sent = st.slider("Số câu đại diện mỗi nhóm:", 1, 6, 3, key="n_sent")
    mode2 = st.radio("Nguồn dữ liệu:", ["Nhập từ bàn phím", "Tải lên tệp (.csv / .txt)"], horizontal=True, key="mode2")
    reviews2 = None
    if mode2 == "Nhập từ bàn phím":
        raw = st.text_area("Nhập các đánh giá (mỗi dòng một đánh giá):", height=220, key="multi_text")
        reviews2 = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    else:
        up2 = st.file_uploader("Chọn tệp", type=["csv", "txt"], key="up2")
        if up2 is not None:
            reviews2 = read_reviews_from_file(up2, "t2")
    if reviews2:
        st.info(f"Số đánh giá sẵn sàng tóm tắt: {len(reviews2)}")
    if st.button("📝 Tóm tắt", use_container_width=True, key="btn_sum"):
        if not reviews2:
            st.warning("Vui lòng nhập hoặc tải lên ít nhất một đánh giá!")
        else:
            with st.spinner("Đang tóm tắt..."):
                summary, err = call_api("/summarize", {"reviews": reviews2, "num_sentences": n_sent})
            if err:
                st.error(err)
            else:
                overall = summary["overall"]
                st.markdown(f"**Tổng số đánh giá được phân tích:** {overall['total_reviews']}"
                            + (f" (bỏ qua {overall['skipped']} đánh giá quá ngắn)" if overall["skipped"] else ""))
                for col, lab in zip(st.columns(3), LABEL_ORDER):
                    col.metric(LABEL_VI[lab], f"{summary[lab]['count']} ({overall['distribution'][lab]}%)")
                titles = {"positive": "✅ Điểm được khen ngợi", "negative": "⚠️ Điểm cần cải thiện", "neutral": "➖ Ý kiến trung lập"}
                for lab in LABEL_ORDER:
                    if summary[lab]["summary"]:
                        st.markdown(f"#### {titles[lab]}")
                        for sentence in summary[lab]["summary"]:
                            st.markdown(f"- {sentence}")

with tab3:
    st.subheader("📊 Dashboard phân tích đánh giá")
    df_all = st.session_state.get("result_df")
    if df_all is None or df_all.empty:
        st.info("Chưa có dữ liệu. Hãy phân tích một tệp ở tab 1 trước.")
    else:
        f1, f2 = st.columns([2, 1])
        with f1:
            sel = st.multiselect("Sắc thái hiển thị:", [LABEL_VI[k] for k in LABEL_ORDER],
                                 default=[LABEL_VI[k] for k in LABEL_ORDER], key="dash_sel")
        with f2:
            min_conf = st.slider("Độ tin cậy tối thiểu:", 0.0, 1.0, 0.0, 0.05, key="dash_conf")
        df_vis = df_all[df_all["sentiment_vi"].isin(sel) & (df_all["confidence"] >= min_conf)]
        if df_vis.empty:
            st.warning("Không có đánh giá nào thỏa bộ lọc.")
        else:
            total = len(df_vis)
            counts = df_vis["sentiment"].value_counts().reindex(LABEL_ORDER, fill_value=0)
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Số đánh giá", f"{total}", help=f"Đang lọc {total} trên tổng {len(df_all)} đánh giá")
            k2.metric("Tích cực", f"{counts['positive'] / total:.1%}")
            k3.metric("Tiêu cực", f"{counts['negative'] / total:.1%}")
            k4.metric("Độ tin cậy TB", f"{df_vis['confidence'].mean():.1%}")
            k5.metric("Cần xem lại (<60%)", int((df_vis["confidence"] < 0.6).sum()))
            st.markdown("---")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Số lượng theo sắc thái**")
                fig, ax = plt.subplots(figsize=(4.5, 3.6))
                bars = ax.bar([LABEL_VI[k] for k in counts.index], counts.values, color=[LABEL_COLOR[k] for k in counts.index])
                ax.bar_label(bars)
                st.pyplot(fig)
                plt.close(fig)
            with c2:
                st.markdown("**Tỷ lệ sắc thái**")
                fig, ax = plt.subplots(figsize=(4.5, 3.6))
                nz = counts[counts > 0]
                ax.pie(nz.values, labels=[LABEL_VI[k] for k in nz.index], autopct="%1.1f%%",
                       colors=[LABEL_COLOR[k] for k in nz.index], wedgeprops=dict(width=0.45))
                st.pyplot(fig)
                plt.close(fig)
            with c3:
                st.markdown("**Phân bố độ tin cậy**")
                fig, ax = plt.subplots(figsize=(4.5, 3.6))
                for k in LABEL_ORDER:
                    sub = df_vis[df_vis["sentiment"] == k]["confidence"]
                    if len(sub):
                        ax.hist(sub, bins=20, range=(0, 1), alpha=0.6, color=LABEL_COLOR[k], label=LABEL_VI[k])
                ax.set_xlabel("Độ tin cậy")
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)
            st.markdown("### 🔑 Từ khóa đặc trưng theo sắc thái")
            st.caption("Từ xuất hiện nhiều hơn hẳn trong nhóm này so với các nhóm còn lại (log-odds, z > 1,96); số là số bình luận chứa từ.")
            for col, k in zip(st.columns(3), LABEL_ORDER):
                with col:
                    st.markdown(f"**{LABEL_VI[k]}**")
                    words = distinctive_words(df_vis, k)
                    if not words:
                        st.caption("Chưa đủ dữ liệu.")
                        continue
                    fig, ax = plt.subplots(figsize=(4.5, 3))
                    ax.barh([w for w, _ in words][::-1], [c for _, c in words][::-1], color=LABEL_COLOR[k])
                    st.pyplot(fig)
                    plt.close(fig)
            st.markdown("### 🧾 Chi tiết")
            t_a, t_b = st.tabs(["Cần xem lại", "Toàn bộ"])
            with t_a:
                st.caption("Độ tin cậy thấp, nên đọc lại thủ công. Mô hình nhận diện lớp trung lập kém hơn hai lớp còn lại.")
                low = df_vis[df_vis["confidence"] < 0.6].sort_values("confidence")
                if low.empty:
                    st.success("Không có đánh giá nào dưới 60% độ tin cậy.")
                else:
                    st.dataframe(low[["comment", "sentiment_vi", "confidence"]], use_container_width=True)
            with t_b:
                st.dataframe(df_vis[["comment", "sentiment_vi", "confidence"]], use_container_width=True)
                st.download_button("Tải dữ liệu đang lọc (.csv)", df_vis.to_csv(index=False, encoding="utf-8-sig"),
                                   file_name="dashboard_filtered.csv", mime="text/csv", use_container_width=True)

            st.markdown("### 📄 Xuất dashboard HTML")
            st.caption("Một tệp HTML tự chứa: mở offline, có lọc, tìm kiếm, khía cạnh, từ khóa, chi tiết từng vế câu. "
                       "Hệ thống phân loại lại từng vế câu nên mất thêm vài giây.")
            r1, r2 = st.columns([3, 1])
            rep_title = r1.text_input("Tiêu đề báo cáo", "Báo cáo đánh giá sản phẩm", key="rep_title")
            if r2.button("Tạo báo cáo", key="rep_btn", use_container_width=True):
                with st.spinner("Đang tạo báo cáo..."):
                    try:
                        resp = requests.post(f"{API_URL}/report", timeout=900, json={
                            "reviews": df_all["comment"].astype(str).tolist(), "title": rep_title,
                            "subtitle": f"{len(df_all)} bình luận"})
                    except requests.RequestException as exc:
                        resp = None
                        st.error(f"Không kết nối được API: {exc}")
                if resp is not None and resp.status_code == 200:
                    st.session_state["report_html"] = resp.text
                elif resp is not None:
                    st.error(f"API trả về lỗi {resp.status_code}: {resp.text[:300]}")
            if st.session_state.get("report_html"):
                st.download_button("⬇️ Tải dashboard (.html)", st.session_state["report_html"].encode("utf-8"),
                                   file_name="reviewsense_dashboard.html", mime="text/html", use_container_width=True)

st.markdown("---")
_model_name = {"baseline": "mô hình cơ sở TF-IDF + Logistic Regression (cân bằng lớp)"}.get(
    (status or {}).get("predictor"), "PhoBERT đã tinh chỉnh"
)
st.caption(f"ReviewSense phân tích sắc thái đánh giá sản phẩm TMĐT tiếng Việt · Mô hình đang chạy: {_model_name}.")
