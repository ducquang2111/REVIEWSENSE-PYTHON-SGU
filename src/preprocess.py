"""Tiền xử lý văn bản đánh giá tiếng Việt (phiên bản 2).

Thứ tự xử lý cho một bình luận:
    1. chuẩn hoá Unicode NFC, viết thường;
    2. xoá URL, email, số điện thoại;
    3. emoji / emoticon -> từ tiếng Việt cùng sắc thái;
    4. TÁCH CÂU trước khi bỏ dấu câu (giữ '!' và '?');
    5. trong từng câu: bỏ ký tự thừa, chuẩn hoá teencode, khôi phục dấu, tách từ (underthesea);
    6. nối các câu bằng dấu kết câu.

Dùng chung cho lúc huấn luyện và lúc suy luận (``preprocess_pipeline``).
Chạy cả tập:  python -m src.preprocess --input data/raw/raw_reviews.csv --output data/interim/clean_reviews.csv
"""
from __future__ import annotations

import argparse
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

from src import config
from src.normalizer import default_components

_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"\b[\w.%+-]+@[\w.-]+\.[a-z]{2,}\b")
_PHONE = re.compile(r"(?<!\d)(?:\+?84|0)\d{8,10}(?!\d)")
_DECIMAL = re.compile(r"(?<=\d)[.,](?=\d)")
_SENT = re.compile(r"[^.!?\n]+[.!?]*")
_JUNK = re.compile(r"[^\w\s]|_")
_SPACE = re.compile(r"\s+")
_DOT = "\u0298"  # chữ cái hiếm làm ký tự giữ chỗ cho dấu thập phân (không bị coi là dấu câu)
_PERCENT = re.compile(r"(\d)\s?%")
# Có cả dạng không dấu ("nhung", "tuy nhien") vì tách vế chạy trên chữ gốc, trước khi khôi phục dấu.
_CONTRAST = re.compile(r"\s+(?=(?:nhưng mà|nhưng|tuy nhiên|tuy vậy|có điều|mỗi tội|chỉ tội|bù lại"
                       r"|nhung ma|nhung|tuy nhien|tuy vay|co dieu|moi toi|chi toi|bu lai)\b)", re.IGNORECASE)


def basic_clean(text: str) -> str:
    """Bước 1-2: NFC, viết thường, bỏ URL / email / số điện thoại."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text).lower()
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = _PHONE.sub(" ", text)
    return text.replace("…", ".")


def split_sentences(text: str) -> list[tuple[str, str]]:
    """Tách câu theo '.', '!', '?', xuống dòng. Trả về [(nội dung, dấu kết câu)].

    Dấu chấm giữa hai chữ số (6.5 inch, 2.000.000) không tính là kết câu.
    """
    text = _DECIMAL.sub(_DOT, text)
    out = []
    for piece in _SENT.findall(text):
        body = piece.rstrip(".!?")
        tail = piece[len(body):]
        mark = "?" if "?" in tail else "!" if "!" in tail else "."
        body = body.replace(_DOT, ".").strip()
        if body:
            out.append((body, mark))
    return out


def split_clauses(sentence: str) -> list[str]:
    """Tách vế theo liên từ tương phản ('nhưng', 'tuy nhiên', ...), dùng cho tóm tắt."""
    return [c.strip() for c in _CONTRAST.split(sentence) if c.strip()]


def _strip_punct(sentence: str) -> str:
    sentence = _PERCENT.sub(r"\1 phần trăm", _DECIMAL.sub(_DOT, sentence))
    sentence = _JUNK.sub(" ", sentence).replace(_DOT, ".")
    return _SPACE.sub(" ", sentence).strip()


def tokenize_vi(text: str) -> str:
    """Tách từ bằng underthesea; từ ghép nối bằng '_' đúng định dạng đầu vào của PhoBERT."""
    if not text:
        return ""
    from underthesea import word_tokenize

    return word_tokenize(text, format="text")


def preprocess_pipeline(text: str, segment: bool = True, stats: Counter | None = None,
                        components: tuple | None = None, keep_marks: bool = True) -> str:
    """Toàn bộ luồng tiền xử lý cho một bình luận. Tách từ theo TỪNG câu để không dính hai câu.

    ``components`` = (emoji_mapper, teencode, restorer) tuỳ biến, dùng cho thực nghiệm ablation.
    """
    emoji_mapper, teencode, restorer = components or default_components()
    text = emoji_mapper.replace(basic_clean(text), stats)
    pieces = []
    sentences = split_sentences(text)
    for i, (body, mark) in enumerate(sentences):
        body = teencode.normalize(_strip_punct(body), stats)
        if restorer is not None:
            body = restorer.restore(body, stats)
        if not body:
            continue
        if segment:
            body = tokenize_vi(body)
        last = i == len(sentences) - 1
        pieces.append(body if (not keep_marks or (last and mark == ".")) else f"{body} {mark}")
    return " ".join(pieces)


def clean_text(text: str, stats: Counter | None = None) -> str:
    """Như ``preprocess_pipeline`` nhưng không tách từ (dùng cho TF-IDF hoặc hiển thị)."""
    return preprocess_pipeline(text, segment=False, stats=stats)


def count_words(clean: str) -> int:
    """Số từ của văn bản đã tiền xử lý, không tính dấu câu."""
    return sum(1 for tok in clean.split() if any(ch.isalnum() for ch in tok))


def process_file(src: Path, dst: Path, segment: bool = True) -> Counter:
    df = pd.read_csv(src)
    stats: Counter = Counter()
    df["clean_comment"] = [preprocess_pipeline(c, segment=segment, stats=stats) for c in df["comment"]]
    before = len(df)
    df = df[df["clean_comment"].map(count_words) >= 1]
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False, encoding="utf-8-sig")
    summary = {k: v for k, v in stats.items() if not k.startswith("tc:")}
    print(f"{src.name}: {before} bình luận, giữ {len(df)} -> {dst}. Chuẩn hoá: {summary}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiền xử lý dữ liệu đánh giá (thêm cột clean_comment)")
    parser.add_argument("--input", type=Path, help="tệp CSV có cột comment; bỏ trống = xử lý train/val/test")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-segment", action="store_true", help="bỏ bước tách từ")
    args = parser.parse_args()
    if args.input:
        process_file(args.input, args.output or config.CLEAN_FILE, not args.no_segment)
        return
    for path in (config.TRAIN_FILE, config.VAL_FILE, config.TEST_FILE):
        process_file(path, path, not args.no_segment)


if __name__ == "__main__":
    main()
