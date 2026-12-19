"""Sinh báo cáo dashboard dạng một tệp HTML tự chứa (mở offline, không cần máy chủ).

Quy trình:
    1. Phân loại sắc thái cả bình luận và TỪNG VẾ (dùng chung predict_batch với API).
    2. Nhận diện khía cạnh (pin, camera, giá...) trên từng vế bằng từ điển khóa;
       sắc thái của khía cạnh = sắc thái của vế nhắc đến nó.
    3. Tách thuật ngữ (từ đơn, cặp từ) để trang HTML tự tính từ khóa đặc trưng
       theo bộ lọc (log-odds có tiên nghiệm Dirichlet, Monroe và cs. 2008).
    4. Nhúng dữ liệu JSON vào app/report_template.html.

Dùng từ dòng lệnh:
    python -m src.report_html --input data/processed/test.csv --output reports/dashboard.html
    python -m src.report_html --input binh_luan.csv --predictor baseline --title "Shop ABC"
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

from src import config
from src.preprocess import preprocess_pipeline
from src.summarize_extractive import split_units

TEMPLATE = Path(__file__).resolve().parent.parent / "app" / "report_template.html"
FONT_DIR = TEMPLATE.parent / "fonts"
_RANGES = {
    "latin": "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD",
    "vietnamese": "U+0102-0103,U+0110-0111,U+0128-0129,U+0168-0169,U+01A0-01A1,U+01AF-01B0,U+0300-0301,U+0303-0304,U+0308-0309,U+0323,U+0329,U+1EA0-1EF9,U+20AB",
}
LABELS = ["negative", "neutral", "positive"]

# Khía cạnh theo UIT-ViSFD. Từ khóa so khớp trên văn bản đã chuẩn hóa (có dấu, không tách từ).
ASPECTS: dict[str, tuple[str, list[str]]] = {
    "BATTERY": ("Pin & sạc", ["pin", "sạc", "củ sạc", "cục sạc", "dung lượng pin", "trâu", "hao", "tụt"]),
    "CAMERA": ("Camera", ["camera", "chụp", "ảnh", "quay phim", "quay video", "selfie", "xóa phông", "góc rộng", "zoom"]),
    "PERFORMANCE": ("Hiệu năng", ["lag", "giật", "mượt", "chip", "ram", "game", "liên quân", "pubg", "đơ", "treo", "nóng",
                                  "cấu hình", "xử lý", "hiệu năng", "tốc độ", "chạy", "load", "đứng máy", "văng"]),
    "SCREEN": ("Màn hình", ["màn hình", "màn", "cảm ứng", "hiển thị", "độ sáng", "amoled", "lcd", "tần số quét"]),
    "DESIGN": ("Thiết kế", ["thiết kế", "kiểu dáng", "mỏng", "nhẹ", "cầm", "màu", "vỏ", "sang trọng", "ngoại hình",
                            "bóng bẩy", "đẹp"]),
    "PRICE": ("Giá", ["giá", "tiền", "rẻ", "đắt", "triệu", "nghìn", "khuyến mãi", "trả góp", "giảm giá"]),
    "FEATURES": ("Tính năng", ["vân tay", "khuôn mặt", "mở khóa", "loa", "wifi", "sóng", "bluetooth", "4g", "sim", "tính năng",
                               "nfc", "gps", "mic", "âm thanh", "nghe gọi", "cuộc gọi", "rung"]),
    "STORAGE": ("Bộ nhớ", ["bộ nhớ", "rom", "gb", "thẻ nhớ", "dung lượng lưu trữ"]),
    "SER&ACC": ("Dịch vụ & phụ kiện", ["nhân viên", "tư vấn", "giao hàng", "shop", "cửa hàng", "bảo hành", "phục vụ",
                                       "thế giới di động", "tgdd", "phụ kiện", "tai nghe", "ốp", "đổi trả", "hỗ trợ",
                                       "nhiệt tình", "giao"]),
}
GENERAL = "GENERAL"
ASPECT_NAMES = {code: name for code, (name, _) in ASPECTS.items()} | {GENERAL: "Đánh giá chung"}
# "đẹp" chỉ tính là thiết kế khi vế không nói tới camera hay màn hình ("chụp đẹp", "màn hình đẹp").
_WEAK = {"đẹp": ("DESIGN", {"CAMERA", "SCREEN"}), "chạy": ("PERFORMANCE", set())}


def _compile(words: list[str]) -> re.Pattern:
    alts = sorted((re.escape(w) for w in words), key=len, reverse=True)
    # "giá" không khớp trong "đánh giá"; ranh giới từ theo chữ cái tiếng Việt.
    return re.compile(r"(?<![\wÀ-ỹ])(?<!đánh )(?:" + "|".join(alts) + r")(?![\wÀ-ỹ])")


_PATTERNS = {code: _compile([w for w in words if w not in _WEAK]) for code, (_, words) in ASPECTS.items()}
_WEAK_PATTERNS = {w: _compile([w]) for w in _WEAK}

STOPWORDS = set("""
và là của có rất thì mà cho với này đã được các một những nhưng cũng khi vì để em mình tôi nó thấy như nên lại
ra vào còn hơi quá lắm cái thì nha nhé ạ à ơi vậy thế đó đây kia ấy rồi luôn nữa chứ hả hay hoặc nếu nào gì sao bị
anh chị bạn ai mọi người ta chúng họ này kia đang sẽ vẫn đều chỉ thêm mới vừa từ trong ngoài trên dưới về theo tại
nhiều ít hơn nhất lần mấy bao giờ lúc ngày tháng năm tuần máy điện_thoại mua dùng sử_dụng xài sản_phẩm hàng thì_là
cứ thứ điều the and
""".split())
NEGATORS = {"không", "chưa", "chẳng", "chả", "đừng"}


def detect_aspects(norm_text: str) -> list[str]:
    """Các khía cạnh được nhắc tới trong một vế đã chuẩn hóa (chữ thường, có dấu, không tách từ)."""
    text = " " + norm_text.replace("_", " ") + " "
    found = [code for code, pat in _PATTERNS.items() if pat.search(text)]
    for word, (code, blockers) in _WEAK.items():
        if code not in found and _WEAK_PATTERNS[word].search(text) and not blockers.intersection(found):
            found.append(code)
    return [c for c in ASPECTS if c in found]


def extract_terms(segmented: str) -> list[str]:
    """Từ đơn và cặp từ liền nhau dùng cho từ khóa đặc trưng. Giữ phủ định: 'không lag'."""
    out: list[str] = []
    for sentence in re.split(r"\s[.!?,;:]+\s|\s[.!?,;:]+$", segmented):
        toks = [t for t in sentence.split() if re.fullmatch(r"[\wÀ-ỹ]+", t) and not t.isdigit()]
        for t in toks:
            if t not in STOPWORDS and t not in NEGATORS and len(t) >= 2:
                out.append(t.replace("_", " "))
        for a, b in zip(toks, toks[1:]):
            if b in STOPWORDS or b in NEGATORS or len(b) < 2:
                continue
            if a in NEGATORS or a not in STOPWORDS:
                out.append(f"{a} {b}".replace("_", " "))
    return list(dict.fromkeys(out))


def _parse_month(value) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    s = str(value).strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d", "%d/%m/%Y %H:%M"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m")
        except ValueError:
            continue
    return None


def _centrality(texts: list[str]) -> list[float]:
    """Độ trung tâm TF-IDF (cosine trung bình với các vế khác cùng nhóm)."""
    if len(texts) < 2:
        return [1.0] * len(texts)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    try:
        m = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit_transform(texts)
    except ValueError:
        return [0.0] * len(texts)
    sim = cosine_similarity(m)
    return [float(x) for x in (sim.sum(axis=1) - 1) / (len(texts) - 1)]


def analyze(
    comments: Sequence[str],
    predict_batch: Callable[[list[str]], list[dict]],
    stars: Sequence | None = None,
    dates: Sequence | None = None,
    gold_aspects: Sequence[str] | None = None,
) -> dict:
    """Chạy mô hình trên bình luận và từng vế, trả về dữ liệu nhúng vào trang HTML."""
    comments = [str(c) for c in comments]
    preds = predict_batch(comments)

    reviews, clause_rows, skipped = [], [], 0
    for i, (text, pred) in enumerate(zip(comments, preds)):
        if pred.get("skipped"):
            skipped += 1
            continue
        units = split_units(text, min_words=2) or [text.strip()]
        reviews.append({"src": i, "text": text.strip(), "pred": pred, "units": units})
        for u in units:
            clause_rows.append((len(reviews) - 1, u))

    unit_preds = predict_batch([u for _, u in clause_rows]) if clause_rows else []
    unit_norm = [preprocess_pipeline(u, segment=False, keep_marks=False) for _, u in clause_rows]

    vocab: dict[str, int] = {}
    df_count: Counter = Counter()
    review_terms: list[list[str]] = []
    for r in reviews:
        terms = extract_terms(r["pred"]["processed_text"])
        review_terms.append(terms)
        df_count.update(terms)
    keep = sorted(t for t, n in df_count.items() if n >= 3)
    vocab = {t: k for k, t in enumerate(keep)}

    clauses = []
    per_review_aspects: list[dict[str, list[tuple[int, float]]]] = [defaultdict(list) for _ in reviews]
    for (ridx, unit), up, norm in zip(clause_rows, unit_preds, unit_norm):
        review_label = LABELS.index(reviews[ridx]["pred"]["label"])
        if up.get("skipped"):
            lab, conf = review_label, None
        else:
            lab, conf = LABELS.index(up["label"]), float(up["confidence"])
        aspects = detect_aspects(norm)
        for a in aspects or [GENERAL]:
            per_review_aspects[ridx][a].append((lab, conf or 0.0))
        clauses.append({"r": ridx, "t": unit, "l": lab, "c": round(conf, 3) if conf is not None else None,
                        "a": aspects, "k": [vocab[t] for t in extract_terms(up.get("processed_text") or norm) if t in vocab]})

    # Độ trung tâm tính riêng trong từng nhóm sắc thái.
    for lab in range(3):
        idx = [j for j, c in enumerate(clauses) if c["l"] == lab]
        for j, cen in zip(idx, _centrality([unit_norm[j] for j in idx])):
            clauses[j]["m"] = round(cen, 4)

    out_reviews = []
    for ridx, r in enumerate(reviews):
        p = r["pred"]
        aspect_label = {}
        for a, items in per_review_aspects[ridx].items():
            votes = Counter(lab for lab, _ in items)
            top = max(votes.values())
            tied = [lab for lab, n in votes.items() if n == top]
            aspect_label[a] = tied[0] if len(tied) == 1 else max(items, key=lambda x: x[1] if x[0] in tied else -1)[0]
        item = {
            "t": r["text"],
            "l": LABELS.index(p["label"]),
            "c": round(float(p["confidence"]), 4),
            "p": [round(float(p["probabilities"][k]), 4) for k in LABELS],
            "a": aspect_label,
            "k": [vocab[t] for t in review_terms[ridx] if t in vocab],
        }
        if stars is not None:
            try:
                s = int(stars[r["src"]])
                item["s"] = s if 1 <= s <= 5 else None
            except (TypeError, ValueError):
                item["s"] = None
        if dates is not None:
            item["d"] = _parse_month(dates[r["src"]])
        out_reviews.append(item)

    data = {
        "reviews": out_reviews,
        "clauses": clauses,
        "terms": keep,
        "aspects": [{"code": c, "name": ASPECT_NAMES[c]} for c in [*ASPECTS, GENERAL]],
        "skipped": skipped,
        "total_input": len(comments),
    }
    if gold_aspects is not None:
        data["aspect_check"] = check_aspects(out_reviews, [gold_aspects[r["src"]] for r in reviews])
    return data


_GOLD = re.compile(r"\{([A-Z&]+)#(Positive|Negative|Neutral)\}")
_GOLD_LAB = {"Negative": 0, "Neutral": 1, "Positive": 2}


def check_aspects(reviews: list[dict], gold: list[str]) -> dict:
    """So khía cạnh nhận diện được với nhãn khía cạnh gán tay (UIT-ViSFD), bỏ GENERAL."""
    tp = fp = fn = agree = 0
    for r, g in zip(reviews, gold):
        gold_map = {a: _GOLD_LAB[p] for a, p in _GOLD.findall(str(g)) if a in ASPECTS}
        pred_map = {a: lab for a, lab in r["a"].items() if a in ASPECTS}
        both = set(gold_map) & set(pred_map)
        tp += len(both)
        fp += len(set(pred_map) - set(gold_map))
        fn += len(set(gold_map) - set(pred_map))
        agree += sum(gold_map[a] == pred_map[a] for a in both)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3),
            "polarity_agreement": round(agree / tp, 3) if tp else 0.0, "pairs": tp}


ENGINE_JS = TEMPLATE.parent / "rs_engine.js"


def render(data: dict, title: str, model_name: str, subtitle: str = "", engine: dict | None = None) -> str:
    """``engine``: gói của src.browser_model.export_bundle; có thì trang có ô kiểm tra câu mới chạy offline."""
    meta = {"title": title, "subtitle": subtitle, "model": model_name,
            "generated": datetime.now().strftime("%d/%m/%Y %H:%M"), "review_threshold": 0.6}
    payload = json.dumps({"meta": meta, **data, "engine": engine}, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("/*__FONTS__*/", _font_faces()).replace("__TITLE__", _escape(title))
    html = html.replace("/*__ENGINE__*/", ENGINE_JS.read_text(encoding="utf-8").replace("</", "<\\/") if engine else "")
    return html.replace("/*__DATA__*/null", payload)


def _font_faces() -> str:
    """Nhúng phông Be Vietnam Pro (giấy phép OFL) để trang hiển thị giống nhau khi không có mạng."""
    import base64

    rules = []
    for subset, rng in _RANGES.items():
        for weight in (400, 500, 600):
            f = FONT_DIR / f"be-vietnam-pro-{subset}-{weight}-normal.woff2"
            if f.exists():
                b64 = base64.b64encode(f.read_bytes()).decode()
                rules.append(f"@font-face{{font-family:'Be Vietnam Pro';font-style:normal;font-weight:{weight};font-display:swap;"
                             f"src:url(data:font/woff2;base64,{b64}) format('woff2');unicode-range:{rng};}}")
    return "\n".join(rules)


def _escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _engine_bundle() -> dict | None:
    try:
        from src.browser_model import export_bundle

        return export_bundle()
    except Exception as exc:  # noqa: BLE001  (thiếu mô hình cơ sở hay tệp huấn luyện thì bỏ tính năng)
        print(f"Bỏ ô kiểm tra câu mới: {exc}")
        return None


def build_report(comments, predict_batch, title="Báo cáo đánh giá sản phẩm", model_name="", subtitle="",
                 stars=None, dates=None, gold_aspects=None, with_checker: bool = True) -> str:
    data = analyze(comments, predict_batch, stars=stars, dates=dates, gold_aspects=gold_aspects)
    engine = _engine_bundle() if with_checker else None
    return render(data, title=title, model_name=model_name, subtitle=subtitle, engine=engine)


def _load_predictor(kind: str):
    if kind == "baseline":
        from src.baseline_predictor import BaselinePredictor

        p = BaselinePredictor()
        return p, BaselinePredictor.name
    from src.phobert_sentiment import SentimentPredictor

    return SentimentPredictor(), "PhoBERT đã tinh chỉnh"


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser(description="Sinh dashboard HTML từ tệp bình luận.")
    ap.add_argument("--input", required=True, help="CSV có cột comment (tùy chọn n_star, date_time, aspect_label)")
    ap.add_argument("--output", default="reports/dashboard.html")
    ap.add_argument("--predictor", default=config.PREDICTOR, choices=["phobert", "baseline"])
    ap.add_argument("--title", default="Đánh giá điện thoại")
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--column", default=None, help="Tên cột bình luận (mặc định tự tìm)")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    col = args.column or next((c for c in df.columns if any(k in c.lower() for k in ("comment", "review", "text"))), None)
    if col is None:
        raise SystemExit("Không tìm thấy cột bình luận; dùng --column.")
    df = df[df[col].notna() & (df[col].astype(str).str.strip() != "")]
    predictor, name = _load_predictor(args.predictor)
    html = build_report(
        df[col].astype(str).tolist(), predictor.predict_batch, title=args.title, model_name=name,
        subtitle=args.subtitle or f"{len(df):,} bình luận từ {Path(args.input).name}".replace(",", "."),
        stars=df["n_star"].tolist() if "n_star" in df else None,
        dates=df["date_time"].tolist() if "date_time" in df else None,
        gold_aspects=df["aspect_label"].tolist() if "aspect_label" in df else None,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"Đã ghi {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
