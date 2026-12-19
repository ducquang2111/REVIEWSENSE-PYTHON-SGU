"""Tóm tắt trích rút nhiều đánh giá theo từng nhóm sắc thái.

Khác bản đầu: sắc thái được dự đoán cho TỪNG CÂU / VẾ CÂU chứ không lấy nhãn của cả bình luận,
nên vế chê trong một bình luận khen ("pin kém, còn lại miễn chê") không lọt vào mục điểm được khen.

Chọn câu đại diện bằng MMR (Maximal Marginal Relevance) trên vector TF-IDF:
    điểm(i) = lam * độ_trung_tâm(i) - (1 - lam) * max độ_tương_đồng(i, câu đã chọn)
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocess import preprocess_pipeline, split_clauses

SENTIMENTS = ["positive", "neutral", "negative"]


def split_units(text: str, min_words: int = 3) -> list[str]:
    """Tách một đánh giá thành các câu, rồi tách vế theo liên từ tương phản. Giữ nguyên chữ gốc."""
    import re
    import unicodedata

    text = unicodedata.normalize("NFC", str(text))
    units = []
    for piece in re.findall(r"[^.!?\n]+[.!?]*", re.sub(r"(?<=\d)[.,](?=\d)", "ʘ", text)):
        piece = piece.replace("ʘ", ".").strip()
        for clause in split_clauses(piece):
            if len(clause.split()) >= min_words:
                units.append(clause.strip(" ,;:-."))
    return units


def select_representative(units: list[str], n: int = 3, lam: float = 0.7) -> list[str]:
    """Chọn n câu vừa trung tâm vừa ít trùng nhau (MMR). So khớp trên văn bản đã chuẩn hoá."""
    units = list(dict.fromkeys(u for u in units if u))
    if n <= 0:
        return []
    if len(units) <= n:
        return units
    normalized = [preprocess_pipeline(u, segment=False, keep_marks=False) for u in units]
    try:
        matrix = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(normalized)
    except ValueError:
        return units[:n]
    sim = cosine_similarity(matrix)
    centrality = (sim.sum(axis=1) - 1) / (len(units) - 1)
    selected: list[int] = []
    while len(selected) < n:
        best, best_score = None, -np.inf
        for i in range(len(units)):
            if i in selected:
                continue
            redundancy = max(sim[i][selected]) if selected else 0.0
            score = lam * centrality[i] - (1 - lam) * redundancy
            if score > best_score:
                best, best_score = i, score
        selected.append(best)
    return [units[i] for i in selected]


def summarize_reviews(reviews: Iterable[str], predict_batch: Callable[[list[str]], list[dict]],
                      num_sentences: int = 3) -> dict:
    """Tóm tắt một tập đánh giá.

    ``predict_batch(texts)`` trả về list dict có khoá ``label`` (None nếu bị bỏ qua vì quá ngắn).
    Phân bố sắc thái tính theo BÌNH LUẬN; câu đại diện chọn theo sắc thái của TỪNG CÂU.
    """
    reviews = [str(r).strip() for r in reviews if isinstance(r, str) and str(r).strip()]
    if not reviews:
        return {"error": "Danh sách đánh giá trống"}

    review_preds = predict_batch(reviews)
    labelled = [(r, p["label"]) for r, p in zip(reviews, review_preds) if p.get("label")]
    skipped = len(reviews) - len(labelled)
    if not labelled:
        return {"error": "Không có đánh giá nào đủ dài để phân tích", "skipped": skipped}

    units = [u for r, _ in labelled for u in split_units(r)]
    unit_preds = predict_batch(units) if units else []
    grouped = {s: [] for s in SENTIMENTS}
    for unit, pred in zip(units, unit_preds):
        if pred.get("label"):
            grouped[pred["label"]].append(unit)

    total = len(labelled)
    result = {}
    for sentiment in SENTIMENTS:
        n_reviews = sum(1 for _, lab in labelled if lab == sentiment)
        result[sentiment] = {
            "count": n_reviews,
            "sentences": len(grouped[sentiment]),
            "summary": select_representative(grouped[sentiment], num_sentences),
        }
    result["overall"] = {
        "total_reviews": total,
        "skipped": skipped,
        "distribution": {s: round(result[s]["count"] / total * 100, 1) for s in SENTIMENTS},
    }
    return result


__all__ = ["split_units", "select_representative", "summarize_reviews"]
