"""Huấn luyện mô hình khôi phục dấu (unigram + bigram) từ tập HUẤN LUYỆN.

Chỉ dùng train.csv để mô hình không nhìn thấy tập val/test. Chạy sau ``split_data``:
    python -m src.build_lexicon
Kết quả: data/lexicon/diacritic_model.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from src import config
from src.normalizer import EmojiMapper, TeencodeNormalizer, has_diacritics, strip_diacritics
from src.preprocess import _strip_punct, basic_clean, split_sentences

_WORD = re.compile(r"^[^\W\d_]+$")


def sentences_for_training(comments, min_accent_ratio: float = 0.5):
    """Sinh các câu (danh sách token) đủ tin cậy về dấu: tỉ lệ từ có dấu >= ngưỡng."""
    emoji_mapper, teencode = EmojiMapper(), TeencodeNormalizer(use_elongation=False)
    for comment in comments:
        text = emoji_mapper.replace(basic_clean(comment))
        for body, _ in split_sentences(text):
            tokens = teencode.normalize(_strip_punct(body)).split()
            words = [t for t in tokens if _WORD.match(t) and len(t) >= 2]
            if len(words) >= 3 and sum(map(has_diacritics, words)) / len(words) >= min_accent_ratio:
                yield tokens


def build(comments, min_count: int = 2, max_plain_share: float = 0.05):
    unigram: Counter = Counter()
    bigram: dict[str, Counter] = defaultdict(Counter)
    for tokens in sentences_for_training(comments):
        prev = None
        for tok in tokens:
            if _WORD.match(tok):
                unigram[tok] += 1
                if prev is not None:
                    bigram[prev][tok] += 1
                prev = tok
            else:
                prev = None

    candidates: dict[str, dict[str, int]] = defaultdict(dict)
    for word, count in unigram.items():
        if count >= min_count:
            candidates[strip_diacritics(word)][word] = count

    # Từ không dấu "hiếm": dạng không dấu chiếm <= 5% tần suất của cả họ (ví dụ 'khong' so với
    # 'không'). Chỉ những từ này mới được xét sửa khi nằm lẻ loi trong câu có dấu.
    rare_plain = []
    for base, forms in candidates.items():
        total = sum(forms.values())
        if len(base) >= 3 and total >= 20 and forms.get(base, 0) / total <= max_plain_share:
            rare_plain.append(base)
    vocab = {w for forms in candidates.values() for w in forms}
    bigram_out = {
        p: {w: c for w, c in nxt.items() if w in vocab and c >= 1}
        for p, nxt in bigram.items() if p in vocab
    }
    return {
        "_meta": {
            "source": "train.csv", "min_count": min_count,
            "n_tokens": int(sum(unigram.values())), "n_forms": len(vocab), "n_rare_plain": len(rare_plain),
        },
        "candidates": {k: dict(v) for k, v in candidates.items()},
        "bigram": {k: v for k, v in bigram_out.items() if v},
        "rare_plain": sorted(rare_plain),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=config.TRAIN_FILE)
    parser.add_argument("--output", type=Path, default=config.DIACRITIC_FILE)
    args = parser.parse_args()
    comments = pd.read_csv(args.train)["comment"].astype(str)
    model = build(comments)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, ensure_ascii=False), encoding="utf-8")
    print(f"Đã lưu {args.output}: {model['_meta']}")


if __name__ == "__main__":
    main()
