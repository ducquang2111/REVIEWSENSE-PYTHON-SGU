"""Chia dữ liệu 70 / 15 / 15 có phân tầng theo nhãn (random_state cố định).

Chia trên tệp THÔ rồi mới tiền xử lý, để (a) bình luận trùng nhau không rơi vào hai tập,
(b) mô hình khôi phục dấu chỉ học từ tập train.

    python -m src.split_data
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def dedup_key(text: str) -> str:
    return re.sub(r"\W+", " ", str(text).lower()).strip()


def split(df: pd.DataFrame, seed: int = config.SEED, drop_duplicates: bool = True):
    df = df.dropna(subset=["comment", "label_id"]).copy()
    df["label_id"] = df["label_id"].astype(int)
    before = len(df)
    if drop_duplicates:
        df = df[~df["comment"].map(dedup_key).duplicated()]
    removed = before - len(df)
    train, rest = train_test_split(df, test_size=0.3, stratify=df["label_id"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label_id"], random_state=seed)
    return train, val, test, removed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=config.RAW_FILE)
    parser.add_argument("--outdir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--keep-duplicates", action="store_true",
                        help="giữ bình luận trùng (tái lập đúng phép chia dùng trong báo cáo)")
    args = parser.parse_args()
    train, val, test, removed = split(pd.read_csv(args.input), drop_duplicates=not args.keep_duplicates)
    args.outdir.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(args.outdir / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"Loại {removed} bình luận trùng. Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")


if __name__ == "__main__":
    main()
