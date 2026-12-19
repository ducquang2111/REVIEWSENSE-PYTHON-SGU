"""Hàm đánh giá dùng chung cho mọi mô hình: cùng bộ chỉ số, cùng định dạng báo cáo."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

from src import config


def compute_metrics(y_true, y_pred) -> dict:
    labels = [0, 1, 2]
    macro = precision_recall_fscore_support(y_true, y_pred, average="macro", labels=labels, zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, average="weighted", labels=labels, zero_division=0)
    per_p, per_r, per_f, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro[0]), "macro_recall": float(macro[1]), "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]), "weighted_recall": float(weighted[1]), "weighted_f1": float(weighted[2]),
        "per_class": {
            config.ID2LABEL[i]: {"precision": float(per_p[i]), "recall": float(per_r[i]),
                                 "f1": float(per_f[i]), "support": int(support[i])}
            for i in labels
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def print_report(name: str, y_true, y_pred) -> dict:
    m = compute_metrics(y_true, y_pred)
    print(f"\n=== {name} (n = {m['n']}) ===")
    print(f"Accuracy {m['accuracy']:.4f} | Macro-P {m['macro_precision']:.4f} | "
          f"Macro-R {m['macro_recall']:.4f} | Macro-F1 {m['macro_f1']:.4f}")
    print(classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=config.TARGET_NAMES,
                                digits=4, zero_division=0))
    print("Ma trận nhầm lẫn (hàng = thực tế, cột = dự đoán):")
    print(np.array(m["confusion_matrix"]))
    return m


def save_report(name: str, payload: dict) -> Path:
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = config.REPORT_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def tune_neutral_bias(scores: np.ndarray, y_true, grid=np.arange(-1.0, 3.01, 0.1)) -> float:
    """Tìm độ lệch cộng vào điểm (logit / log-xác suất) lớp trung lập, tối đa macro-F1 trên tập val."""
    from sklearn.metrics import f1_score

    best_b, best_f = 0.0, -1.0
    for b in grid:
        pred = (scores + np.array([0.0, b, 0.0])).argmax(1)
        f = f1_score(y_true, pred, average="macro")
        if f > best_f + 1e-9:
            best_b, best_f = float(round(b, 2)) + 0.0, f
    return best_b


def fit_temperature(logits: np.ndarray, y_true, grid=np.arange(0.5, 5.01, 0.05)) -> float:
    """Temperature scaling: chọn T tối thiểu hoá negative log-likelihood trên tập val."""
    y = np.asarray(y_true)
    best_t, best_nll = 1.0, np.inf
    for t in grid:
        z = logits / t
        z = z - z.max(1, keepdims=True)
        log_p = z - np.log(np.exp(z).sum(1, keepdims=True))
        nll = -log_p[np.arange(len(y)), y].mean()
        if nll < best_nll:
            best_t, best_nll = float(round(t, 2)), nll
    return best_t


def expected_calibration_error(proba: np.ndarray, y_true, bins: int = 10) -> float:
    conf, pred = proba.max(1), proba.argmax(1)
    correct = (pred == np.asarray(y_true)).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)
