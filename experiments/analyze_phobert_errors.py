"""Phân tích 154 dự đoán sai của PhoBERT (lần huấn luyện v1) trên tập test.

Tệp phobert_v1_errors.txt ghi "index:<nhãn đúng><nhãn dự đoán>" lấy từ data/processed/error_cases.csv của lần
huấn luyện đó. Mọi mẫu test không có trong tệp là dự đoán đúng, nên dựng lại được toàn bộ dự đoán của PhoBERT
để so sánh từng cặp (kiểm định McNemar) với mô hình cơ sở trên cùng tập test.

    python -m experiments.analyze_phobert_errors
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix

from src import config
from src.baseline_sentiment import build_pipeline
from src.evaluate import compute_metrics
from src.load_dataset import label_from_stars

HERE = Path(__file__).resolve().parent
_ASPECT = re.compile(r"#(Positive|Negative|Neutral)\}")


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    only_a = int((correct_a & ~correct_b).sum())
    only_b = int((~correct_a & correct_b).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"only_first_correct": only_a, "only_second_correct": only_b, "p_value": float(p)}


def main() -> None:
    train, test = pd.read_csv(config.TRAIN_FILE), pd.read_csv(config.TEST_FILE)
    errors = {}
    for item in (HERE / "phobert_v1_errors.txt").read_text().split():
        idx, pair = item.split(":")
        errors[int(idx)] = (int(pair[0]), int(pair[1]))
    assert set(errors) <= set(test["index"]), "có chỉ số lỗi không thuộc tập test"
    y = test["label_id"].values
    assert all(y[test["index"].values == i][0] == t for i, (t, _) in errors.items()), "nhãn đúng không khớp"
    pho = np.array([errors[i][1] if i in errors else t for i, t in zip(test["index"], y)])

    lr = build_pipeline("balanced").fit(train["clean_comment"], train["label_id"]).predict(test["clean_comment"])
    lr_plain = build_pipeline(None).fit(train["clean_comment"], train["label_id"]).predict(test["clean_comment"])

    pols = test["aspect_label"].map(lambda s: _ASPECT.findall(str(s)))
    mixed = pols.map(lambda p: "Positive" in p and "Negative" in p).values
    star_label = test["n_star"].map(label_from_stars).map(config.LABEL2ID).values
    disagree = star_label != y
    wrong = pho != y
    n_words = test["comment"].str.split().map(len).values
    long = n_words > np.median(n_words)

    def rate(mask):
        return {"n": int(mask.sum()), "errors": int((wrong & mask).sum()),
                "error_rate": round(float((wrong & mask).sum() / mask.sum()), 4)}

    out = {
        "phobert_v1_test": compute_metrics(y, pho),
        "confusion_matrix_check": confusion_matrix(y, pho, labels=[0, 1, 2]).tolist(),
        "mcnemar_phobert_vs_lr_balanced_v2": mcnemar(pho == y, lr == y),
        "mcnemar_phobert_vs_lr_plain_v2": mcnemar(pho == y, lr_plain == y),
        "errors_total": int(wrong.sum()),
        "error_rate_mixed_polarity": rate(mixed),
        "error_rate_single_polarity": rate(~mixed),
        "error_rate_label_differs_from_stars": rate(disagree),
        "error_rate_label_matches_stars": rate(~disagree),
        "error_rate_longer_than_median": rate(long),
        "error_rate_shorter_or_equal_median": rate(~long),
        "median_words": float(np.median(n_words)),
        "errors_where_prediction_equals_star_label": int((wrong & (pho == star_label)).sum()),
        "neutral_errors": {"to_negative": int(((y == 1) & (pho == 0)).sum()), "to_positive": int(((y == 1) & (pho == 2)).sum()),
                           "neutral_total": int((y == 1).sum())},
    }
    path = config.REPORT_DIR / "phobert_v1_error_analysis.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "phobert_v1_test"}, ensure_ascii=False, indent=1))
    m = out["phobert_v1_test"]
    print("PhoBERT v1:", round(m["accuracy"], 4), round(m["macro_precision"], 4), round(m["macro_recall"], 4), round(m["macro_f1"], 4))
    print({k: round(v["f1"], 4) for k, v in m["per_class"].items()})


if __name__ == "__main__":
    main()
