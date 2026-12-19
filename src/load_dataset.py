"""Tải bộ dữ liệu UIT-ViSFD và tạo data/raw/raw_reviews.csv với nhãn sắc thái mức bình luận.

UIT-ViSFD gán nhãn theo KHÍA CẠNH (ví dụ ``{BATTERY#Negative};{GENERAL#Positive};``).
Nhãn mức bình luận được suy ra theo quy tắc:
    1. đếm số khía cạnh Positive / Negative / Neutral của bình luận;
    2. lớp có số khía cạnh nhiều nhất (duy nhất) là nhãn của bình luận;
    3. nếu hoà hoặc không có khía cạnh mang sắc thái: dùng số sao (>= 4: tích cực, 3: trung lập, <= 2: tiêu cực).

Mặc định chỉ dùng tệp Train.csv gốc (7.786 bình luận) như trong báo cáo; thêm ``--splits train dev test``
để dùng đủ 11.122 bình luận.

    python -m src.load_dataset                      # tải từ GitHub của nhóm tác giả
    python -m src.load_dataset --zip UIT-ViSFD.zip  # dùng tệp zip đã tải sẵn
"""
from __future__ import annotations

import argparse
import io
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

from src import config

_ASPECT = re.compile(r"\{([^#}]+)#(Positive|Negative|Neutral)\}")
_FILES = {"train": "Train.csv", "dev": "Dev.csv", "test": "Test.csv"}


def label_from_stars(n_star: int) -> str:
    return "positive" if n_star >= 4 else "negative" if n_star <= 2 else "neutral"


def comment_label(aspect_label: str, n_star: int) -> str:
    """Suy ra nhãn mức bình luận từ nhãn khía cạnh; hoà thì dùng số sao."""
    counts = Counter(polarity.lower() for _, polarity in _ASPECT.findall(str(aspect_label)))
    if counts:
        top = max(counts.values())
        winners = [k for k, v in counts.items() if v == top]
        if len(winners) == 1:
            return winners[0]
    return label_from_stars(int(n_star))


def read_zip(source: bytes, splits: list[str]) -> pd.DataFrame:
    frames = []
    with zipfile.ZipFile(io.BytesIO(source)) as zf:
        for split in splits:
            df = pd.read_csv(zf.open(_FILES[split]))
            df["source_split"] = split
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def build(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={"label": "aspect_label"})
    df["label"] = [comment_label(a, n) for a, n in zip(df["aspect_label"], df["n_star"])]
    df["label_id"] = df["label"].map(config.LABEL2ID)
    df["source"] = "UIT-ViSFD"
    if df["source_split"].nunique() > 1:
        df["index"] = range(len(df))
    return df[["index", "comment", "n_star", "date_time", "label", "label_id", "aspect_label", "source", "source_split"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, help="tệp UIT-ViSFD.zip đã tải sẵn")
    parser.add_argument("--splits", nargs="+", default=["train"], choices=list(_FILES))
    parser.add_argument("--output", type=Path, default=config.RAW_FILE)
    args = parser.parse_args()

    if args.zip:
        payload = args.zip.read_bytes()
    else:
        print(f"Tải dữ liệu từ {config.DATASET_URL} ...")
        with urllib.request.urlopen(config.DATASET_URL, timeout=60) as resp:
            payload = resp.read()
    df = build(read_zip(payload, args.splits))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Đã lưu {len(df)} bình luận vào {args.output}")
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
