"""Bộ dự đoán dùng mô hình cơ sở TF-IDF + Logistic Regression, cùng giao diện với SentimentPredictor.

Dùng khi chưa có trọng số PhoBERT (ví dụ chạy thử API và giao diện trên máy không có GPU):
    REVIEWSENSE_PREDICTOR=baseline uvicorn api.main:app
Mô hình được huấn luyện từ data/processed/train.csv nếu chưa có models/baseline_tfidf.pkl.
"""
from __future__ import annotations

import pickle

import pandas as pd

from src import config
from src.baseline_sentiment import build_pipeline
from src.preprocess import count_words, preprocess_pipeline


class BaselinePredictor:
    name = "TF-IDF + Logistic Regression (cân bằng lớp)"

    def __init__(self):
        if config.BASELINE_FILE.exists():
            with open(config.BASELINE_FILE, "rb") as f:
                self.model = pickle.load(f)
        else:
            train = pd.read_csv(config.TRAIN_FILE)
            if "clean_comment" not in train.columns:
                train["clean_comment"] = [preprocess_pipeline(c) for c in train["comment"]]
            self.model = build_pipeline("balanced").fit(train["clean_comment"].astype(str), train["label_id"])

    def predict_batch(self, texts: list[str], batch_size: int = 32) -> list[dict]:
        cleans = [preprocess_pipeline(t) for t in texts]
        n_words = [count_words(c) for c in cleans]
        keep = [i for i, n in enumerate(n_words) if n >= config.MIN_WORDS]
        proba = self.model.predict_proba([cleans[i] for i in keep]) if keep else []
        pos = {idx: j for j, idx in enumerate(keep)}
        out = []
        for i, clean in enumerate(cleans):
            if i not in pos:
                out.append({"skipped": True,
                            "reason": f"Văn bản quá ngắn ({n_words[i]} từ), cần ít nhất {config.MIN_WORDS} từ để phân tích sắc thái.",
                            "label": None, "confidence": None, "probabilities": None,
                            "processed_text": clean, "num_words": n_words[i]})
                continue
            p = proba[pos[i]]
            k = int(p.argmax())
            out.append({"skipped": False, "label": config.ID2LABEL[k], "confidence": round(float(p[k]), 4),
                        "probabilities": {config.ID2LABEL[j]: round(float(v), 4) for j, v in enumerate(p)},
                        "processed_text": clean, "num_words": n_words[i]})
        return out

    def predict(self, text: str) -> dict:
        return self.predict_batch([text])[0]
