from src.summarize_extractive import select_representative, split_units, summarize_reviews

POS = {"tốt", "đẹp", "mượt", "nhanh", "thích", "ngon", "chê"}
NEG = {"kém", "tệ", "lag", "nóng", "lỗi", "chậm", "yếu"}


def fake_predict_batch(texts):
    """Bộ dự đoán giả theo từ khoá, đủ để kiểm thử luồng tóm tắt mà không cần mô hình."""
    out = []
    for t in texts:
        words = t.lower().replace(",", " ").replace(".", " ").split()
        if len(words) < 2:
            out.append({"skipped": True, "label": None})
            continue
        neg, pos = sum(w in NEG for w in words), sum(w in POS for w in words)
        label = "negative" if neg > pos else "positive" if pos > neg else "neutral"
        out.append({"skipped": False, "label": label})
    return out


def test_split_units_splits_contrast_clauses():
    units = split_units("Máy đẹp chụp ảnh tốt nhưng pin rất kém. Giao hàng nhanh lắm")
    assert units == ["Máy đẹp chụp ảnh tốt", "nhưng pin rất kém", "Giao hàng nhanh lắm"]


def test_negative_clause_of_positive_review_goes_to_negative_group():
    reviews = ["Máy đẹp chụp ảnh tốt màn hình đẹp nhưng pin rất kém", "Máy chạy mượt chơi game ngon", "Pin tệ máy nóng"]
    result = summarize_reviews(reviews, fake_predict_batch, num_sentences=2)
    assert "nhưng pin rất kém" in result["negative"]["summary"]
    assert all("kém" not in s for s in result["positive"]["summary"])


def test_distribution_sums_to_100_and_counts_skipped():
    reviews = ["Máy chạy mượt chơi game ngon", "Pin tệ máy nóng", "ok", "Máy dùng bình thường thôi"]
    result = summarize_reviews(reviews, fake_predict_batch)
    assert result["overall"]["skipped"] == 1 and result["overall"]["total_reviews"] == 3
    assert abs(sum(result["overall"]["distribution"].values()) - 100) < 0.5


def test_mmr_returns_distinct_sentences():
    units = ["pin dùng rất lâu", "pin dùng rất lâu luôn", "camera chụp đẹp", "màn hình sáng đẹp", "pin dùng lâu"]
    picks = select_representative(units, n=3)
    assert len(picks) == len(set(picks)) == 3


def test_empty_reviews():
    assert "error" in summarize_reviews([], fake_predict_batch)
