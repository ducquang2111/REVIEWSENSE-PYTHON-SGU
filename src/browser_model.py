"""Đóng gói mô hình TF-IDF + LR và các từ điển tiền xử lý để chạy trong trình duyệt (app/rs_engine.js).

Trình duyệt không chạy được underthesea, nên bước tách từ được thay bằng khớp dài nhất trên danh sách
từ ghép mà underthesea đã tạo ra trên tập huấn luyện. Mức khớp với hệ thống Python được đo bằng
``python -m src.browser_model --check`` (chạy rs_engine.js qua Node trên tập kiểm thử).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import pandas as pd

from src import config
from src.normalizer import CONTEXT_RULES

ENGINE_JS = Path(__file__).resolve().parent.parent / "app" / "rs_engine.js"
CHECK_FILE = Path(__file__).resolve().parent.parent / "reports" / "browser_model_check.json"


def _round(xs, nd=5):
    return [round(float(x), nd) for x in xs]


def _compounds(segmented: pd.Series, min_ratio: float = 0.35) -> list[str]:
    """Từ ghép mà underthesea nối trong ít nhất ``min_ratio`` số lần các âm tiết đó đứng liền nhau.
    Lọc bỏ các lần nối lẻ tẻ ("máy_đẹp") để khớp dài nhất không nối sai."""
    joined: Counter = Counter()
    for s in segmented:
        joined.update(tok for tok in s.split() if "_" in tok)
    seqs = {tuple(c.split("_")) for c in joined}
    lengths = {len(q) for q in seqs}
    total: Counter = Counter()
    for s in segmented:
        syl = s.replace("_", " ").split()
        for n in lengths:
            for i in range(len(syl) - n + 1):
                q = tuple(syl[i:i + n])
                if q in seqs:
                    total[q] += 1
    return sorted(" ".join(q) for q in seqs if joined["_".join(q)] / total[q] >= min_ratio)


def _aspect_lexicon() -> dict:
    from src.report_html import _WEAK, ASPECTS

    return {"words": {code: words for code, (_, words) in ASPECTS.items()},
            "weak": {w: [code, sorted(blockers)] for w, (code, blockers) in _WEAK.items()}}


def export_bundle(model=None, min_bigram: int = 1) -> dict:
    """Gói JSON: từ điển emoji, teencode, mô hình dấu, từ ghép, TF-IDF và hệ số LR.
    Nếu đã chạy ``--check``, kèm theo mức khớp với bản Python để trang HTML hiển thị."""
    if model is None:
        from src.baseline_predictor import BaselinePredictor

        model = BaselinePredictor().model
    tfidf, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    vocab = sorted(tfidf.vocabulary_, key=tfidf.vocabulary_.get)
    if tfidf.sublinear_tf or tfidf.norm != "l2" or tfidf.ngram_range != (1, 2):
        raise ValueError("rs_engine.js chỉ hỗ trợ TF-IDF 1-2 gram, chuẩn L2, tf thô")

    emoji = json.loads(config.EMOJI_FILE.read_text(encoding="utf-8"))
    teen = json.loads(config.TEENCODE_FILE.read_text(encoding="utf-8"))
    table = {}
    for group, entries in teen.items():
        if group not in ("_meta", "phrases"):
            table.update(entries)
    dia = json.loads(config.DIACRITIC_FILE.read_text(encoding="utf-8"))
    bigram = {w: {v: c for v, c in nxt.items() if c >= min_bigram} for w, nxt in dia["bigram"].items()}
    bigram = {w: n for w, n in bigram.items() if n}

    compounds = _compounds(pd.read_csv(config.TRAIN_FILE)["clean_comment"].astype(str))

    return {
        "version": 1,
        "classes": [config.ID2LABEL[int(c)] for c in clf.classes_],
        "emoji": {"words": emoji["emoji"], "emoticons": emoji["emoticon"]},
        "teencode": {"table": table, "phrases": teen.get("phrases", {}), "rules": sorted(CONTEXT_RULES)},
        "diacritic": {
            "candidates": dia["candidates"], "bigram": bigram,
            # tổng unigram và số ngữ cảnh tính trên mô hình ĐẦY ĐỦ để xác suất giống bản Python
            "unigram_total": sum(sum(c.values()) for c in dia["candidates"].values()),
            "context_total": {w: sum(n.values()) for w, n in dia["bigram"].items() if w in bigram},
            "rare_plain": dia.get("rare_plain", []),
        },
        "compounds": sorted(compounds),
        "min_words": config.MIN_WORDS,
        "aspects": _aspect_lexicon(),
        "tfidf": {"vocab": vocab, "idf": _round(tfidf.idf_, 4)},
        "lr": {"coef": [_round(row, 4) for row in clf.coef_], "intercept": _round(clf.intercept_, 4)},
        "check": json.loads(CHECK_FILE.read_text(encoding="utf-8")) if CHECK_FILE.exists() else None,
    }


def check_agreement(bundle: dict, limit: int | None = None) -> dict:
    """Chạy rs_engine.js (Node) và mô hình Python trên tập kiểm thử, đo tỉ lệ cùng nhãn."""
    from src.baseline_predictor import BaselinePredictor

    test = pd.read_csv(config.TEST_FILE)
    texts = test["comment"].astype(str).tolist()[:limit]
    py = BaselinePredictor().predict_batch(texts)
    with tempfile.TemporaryDirectory() as tmp:
        b, t = Path(tmp) / "bundle.json", Path(tmp) / "texts.json"
        b.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
        t.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
        script = (f"const E=require({json.dumps(str(ENGINE_JS))});const fs=require('fs');"
                  f"const m=E.create(JSON.parse(fs.readFileSync({json.dumps(str(b))},'utf8')));"
                  f"const xs=JSON.parse(fs.readFileSync({json.dumps(str(t))},'utf8'));"
                  "process.stdout.write(JSON.stringify(xs.map(x=>{const r=m.predict(x);return [r.label,r.confidence,r.processed];})));")
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout
    js = json.loads(out)
    same_label = same_text = n = 0
    gold_ok = 0
    for p, (lab, _, proc), gold in zip(py, js, test["label"]):
        if p["skipped"] or lab is None:
            continue
        n += 1
        same_label += p["label"] == lab
        same_text += p["processed_text"] == proc
        gold_ok += lab == gold
    return {"n": n, "label_agreement": round(same_label / n, 4), "text_identical": round(same_text / n, 4),
            "js_accuracy": round(gold_ok / n, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="đo mức khớp giữa bản trình duyệt và bản Python")
    ap.add_argument("--min-bigram", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    bundle = export_bundle(min_bigram=args.min_bigram)
    size = len(json.dumps(bundle, ensure_ascii=False, separators=(",", ":")).encode()) / 1024
    print(f"Gói mô hình: {size:.0f} KB")
    if args.check:
        res = check_agreement(bundle, args.limit)
        print(res)
        if args.limit is None:
            CHECK_FILE.parent.mkdir(parents=True, exist_ok=True)
            CHECK_FILE.write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(f"Đã lưu {CHECK_FILE}")


if __name__ == "__main__":
    main()
