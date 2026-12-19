"""Quy trình tiền xử lý phiên bản 1 (bản gốc của đồ án), giữ nguyên để làm đối chứng.

Không dùng trong hệ thống; chỉ phục vụ thực nghiệm so sánh v1 và v2 (experiments/run_ablation.py).
"""
import re
import unicodedata

import emoji
from underthesea import word_tokenize

TEENCODE_MAP_V1 = {
    "ko": "không", "k": "không", "khg": "không",
    "dc": "được", "đc": "được",
    "vg": "vâng", "vk": "vậy", "vay": "vậy",
    "ok": "ổn", "oke": "ổn", "okie": "ổn",
    "sp": "sản phẩm", "dv": "dịch vụ", "nv": "nhân viên",
    "tl": "trả lời", "ht": "hỗ trợ", "sd": "sử dụng",
    "dg": "đang", "đg": "đang", "đag": "đang", "dag": "đang",
    "hq": "hôm qua", "hn": "hôm nay", "mai": "ngày mai", "hqua": "hôm qua", "hqa": "hôm qua",
    "tks": "cảm ơn", "thanks": "cảm ơn", "thank": "cảm ơn",
    "mn": "mọi người", "mnai": "mọi người ơi",
    "ad": "admin", "mod": "admin", "admin": "admin",
    "bt": "biết", "biếc": "biết", "bít": "biết", "bik": "biết",
    "thk": "cảm ơn", "thks": "cảm ơn", "thx": "cảm ơn",
    "tht": "thật", "thiệc": "thật",
    "sdt": "số điện thoại", "sđt": "số điện thoại",
    "sđthoai": "số điện thoại", "sdthoai": "số điện thoại",
    "r": "rồi", "roi": "rồi", "rùi": "rồi",
    "dp": "đẹp", "dẹp": "đẹp", "dep": "đẹp", "đp": "đẹp", "dẹpp": "đẹp", "dẹppp": "đẹp",
}


def normalize_teencode_v1(text):
    return " ".join(TEENCODE_MAP_V1.get(w.lower(), w) for w in text.split())


def clean_text_v1(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = emoji.demojize(text)
    text = text.lower().strip()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "", text)
    text = re.sub(r"\b\d{9,11}\b", "", text)
    text = re.sub(r"[!@#$%^&*()_+=\[\]{};:'\",.<>?/\\~`]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return normalize_teencode_v1(text).strip()


def preprocess_v1(text):
    cleaned = clean_text_v1(text)
    return word_tokenize(cleaned, format="text") if cleaned else ""
