"""Mô hình cơ sở: TF-IDF (unigram + bigram) + Logistic Regression.

    python -m src.baseline_sentiment                      # không trọng số lớp
    python -m src.baseline_sentiment --class-weight balanced
"""
from __future__ import annotations

import argparse
import pickle

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import config
from src.evaluate import print_report, save_report

TOKEN_PATTERN = r"(?u)\b\w\w+\b|[!?]"  # giữ '!' và '?' làm đặc trưng


def build_pipeline(class_weight=None) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000, token_pattern=TOKEN_PATTERN)),
        ("clf", LogisticRegression(max_iter=1000, class_weight=class_weight)),
    ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    args = parser.parse_args()
    class_weight = None if args.class_weight == "none" else "balanced"

    train, test = pd.read_csv(config.TRAIN_FILE), pd.read_csv(config.TEST_FILE)
    for name, df in (("train", train), ("test", test)):
        if "clean_comment" not in df.columns:
            raise SystemExit(f"{name}.csv chưa có cột clean_comment. Chạy: python -m src.preprocess")
    model = build_pipeline(class_weight).fit(train["clean_comment"].astype(str), train["label_id"])
    metrics = print_report(f"Baseline TF-IDF + LR (class_weight={args.class_weight})",
                           test["label_id"], model.predict(test["clean_comment"].astype(str)))
    config.BASELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(config.BASELINE_FILE, "wb") as f:
        pickle.dump(model, f)
    path = save_report(f"baseline_{args.class_weight}", {"class_weight": args.class_weight, "test": metrics})
    print(f"\nĐã lưu mô hình: {config.BASELINE_FILE}\nĐã lưu chỉ số: {path}")


if __name__ == "__main__":
    main()
