"""Chuẩn hoá ngôn ngữ mạng (teencode) cho bình luận TMĐT tiếng Việt.

Gồm ba thành phần, mỗi thành phần có thể bật/tắt riêng để đo đóng góp (ablation):

1. ``EmojiMapper``        đổi emoji / emoticon sang từ tiếng Việt cùng sắc thái.
2. ``TeencodeNormalizer`` từ điển mở rộng + luật ngữ cảnh cho token đa nghĩa
                          + rút gọn ký tự kéo dài + chuẩn hoá đơn vị sau chữ số.
3. ``DiacriticRestorer``  mô hình thống kê (unigram + bigram, giải mã Viterbi) dự đoán
                          dạng có dấu cho câu/từ viết không dấu; huấn luyện từ tập train
                          bằng ``python -m src.build_lexicon``.

Mọi hàm nhận văn bản ĐÃ viết thường và đã chuẩn hoá Unicode NFC.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

import emoji

from src import config

_NUM = re.compile(r"^\d+([.,]\d+)?$")
_LETTERS = r"[^\W\d_]"
_VI_MARKS = set("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ")


def strip_diacritics(word: str) -> str:
    """Bỏ dấu thanh và dấu mũ: 'được' -> 'duoc'."""
    word = word.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", word)
    return unicodedata.normalize("NFC", "".join(c for c in decomposed if unicodedata.category(c) != "Mn"))


def has_diacritics(word: str) -> bool:
    return any(c in _VI_MARKS for c in word)


# --------------------------------------------------------------------------- emoji
class EmojiMapper:
    def __init__(self, path: Path | None = None):
        data = json.loads(Path(path or config.EMOJI_FILE).read_text(encoding="utf-8"))
        self.emoji_map: dict[str, str] = {}
        for word, chars in data["emoji"].items():
            for ch in chars.split():
                self.emoji_map[ch] = word
                self.emoji_map[ch.replace("️", "")] = word
        pairs = [(e, w) for w, items in data["emoticon"].items() for e in items]
        pairs.sort(key=lambda p: -len(p[0]))  # khớp chuỗi dài trước: ':))' trước ':)'
        self._emoticons = [
            (re.compile(r"(?<![\w/])" + re.escape(e) + r"+(?!\w)"), w) for e, w in pairs
        ]

    def replace(self, text: str, stats: Counter | None = None) -> str:
        def _emoji(chars, _data):
            word = self.emoji_map.get(chars) or self.emoji_map.get(chars.replace("️", ""))
            if stats is not None:
                stats["emoji_mapped" if word else "emoji_removed"] += 1
            return f" {word} " if word else " "

        text = emoji.replace_emoji(text, replace=_emoji)
        for pattern, word in self._emoticons:
            text, n = pattern.subn(f" {word} ", text)
            if n and stats is not None:
                stats["emoticon_mapped"] += n
        return text


# ------------------------------------------------------------------------ teencode
_LAUGH = re.compile(r"\b(k{2,}|(?:ha){2,}h?|(?:hi){2,}|(?:he){2,}|(?:hj){2,}|(?:ke){2,}|kaka|hí hí|he he|hi hi|ha ha)\b")
_CRY = re.compile(r"\b((?:hu){2,}|hic+|hix+|hjx+)\b")
_SIGH = re.compile(r"\b(haiz+|hazz+|haizz+a?)\b")
_UNITS = [
    (re.compile(r"(\d)k\b"), r"\1 nghìn"),
    (re.compile(r"(\d)\s?tr(\d)\b"), r"\1 triệu \2"),
    (re.compile(r"(\d)\s?tr\b"), r"\1 triệu"),
    (re.compile(r"(\d)\s?h\b"), r"\1 giờ"),
    (re.compile(r"(\d)\s?p\b"), r"\1 phút"),
    (re.compile(r"(\d)\s?đ\b"), r"\1 đồng"),
]
_ELONG = re.compile(rf"({_LETTERS})\1{{2,}}")
_DOUBLE_END = re.compile(rf"({_LETTERS})\1$")

_MODEL_WORDS = {"galaxy", "samsung", "ss", "oppo", "vivo", "realme", "iphone", "ip", "note", "redmi", "nokia", "dòng", "con", "type", "typ", "cổng", "loại", "vsmart"}
_KNOW_CUES = {"không", "chưa", "chả", "chẳng", "ai", "đâu", "có", "đã", "cho", "muốn", "cần"}
_ADVISE_CUES = {"viên", "bạn", "anh", "chị", "em", "được", "đã", "nhờ"}
_PASSWORD_CUES = {"quên", "đổi", "nhập", "đặt", "mở", "sai"}
_CUSTOMER_CUES = {"sóc", "vụ", "quý", "với", "cho", "của"}
_PRICE_CUES = {"giá", "hết", "mất", "tốn", "bán", "được"}
_SCREEN_CUES = {"đẹp", "nét", "to", "lớn", "nhỏ", "độ", "rộng", "sáng", "tối", "bị", "cảm", "hiển", "amoled", "tràn", "cong", "xấu", "hơi", "thì", "khá", "rất"}


def _is_num(tok: str | None) -> bool:
    return bool(tok) and bool(_NUM.match(tok))


def _rule_k(prev, nxt):
    # "500 k" = 500 nghìn; "pin 4000 k" thì "k" là "không" (số >= 1000 không đi với "nghìn")
    return "nghìn" if _is_num(prev) and len(prev) <= 3 else "không"


def _rule_kg(prev, nxt):
    return "kg" if _is_num(prev) else "không"


def _rule_bt(prev, nxt):
    return "biết" if prev in _KNOW_CUES else "bình thường"


def _rule_m(prev, nxt):
    return "m" if _is_num(prev) or _is_num(nxt) else "mình"


def _rule_h(prev, nxt):
    return "giờ"


def _rule_tr(prev, nxt):
    if _is_num(prev):
        return "triệu"
    return "trời" if nxt == "ơi" else "tr"


def _rule_p(prev, nxt):
    return "phút" if _is_num(prev) else "p"


def _rule_s(prev, nxt):
    return "s" if prev in _MODEL_WORDS or _is_num(prev) or _is_num(nxt) else "sao"


def _rule_a(prev, nxt):
    return "a" if prev in _MODEL_WORDS or _is_num(nxt) else "anh"


def _rule_c(prev, nxt):
    return "c" if prev in _MODEL_WORDS or _is_num(nxt) or _is_num(prev) else "chị"


def _rule_t(prev, nxt):
    return "t" if _is_num(prev) or _is_num(nxt) else "tôi"


def _rule_v(prev, nxt):
    return "v" if _is_num(nxt) or _is_num(prev) else "vậy"


def _rule_tv(prev, nxt):
    return "tư vấn" if prev in _ADVISE_CUES else "tivi"


def _rule_mk(prev, nxt):
    return "mật khẩu" if prev in _PASSWORD_CUES else "mình"


def _rule_kh(prev, nxt):
    return "khách hàng" if prev in _CUSTOMER_CUES else "không"


def _rule_ss(prev, nxt):
    return "so sánh" if nxt in {"với", "vs", "thì"} else "samsung"


def _rule_km(prev, nxt):
    return "km" if _is_num(prev) else "khuyến mãi"


def _rule_not(prev, nxt):
    return "note" if nxt and nxt[0].isdigit() else "không"


def _rule_bn(prev, nxt):
    return "bao nhiêu" if prev in _PRICE_CUES or nxt in {"tiền", "vậy"} else "bạn"


def _rule_mh(prev, nxt):
    return "màn hình" if nxt in _SCREEN_CUES or prev in {"cái", "thêm", "phần"} else "mình"


def _rule_ht(prev, nxt):
    return "hỗ trợ" if prev in {"thể", "nhờ", "viên", "được"} or nxt in {"đổi", "giúp", "khách"} else "hiện tại"


def _rule_free(prev, nxt):
    return "free" if nxt in {"fire", "frie"} else "miễn phí"


def _rule_cam(prev, nxt):
    if nxt == "ơn":
        return "cảm"
    return "cam" if nxt in {"kết", "đoan"} or prev == "màu" else "camera"


def _rule_bh(prev, nxt):
    return "bao giờ" if prev in {"không", "chưa", "chẳng", "chả"} else "bảo hành"


CONTEXT_RULES = {
    "k": _rule_k, "kg": _rule_kg, "bt": _rule_bt, "m": _rule_m, "h": _rule_h, "tr": _rule_tr,
    "p": _rule_p, "s": _rule_s, "a": _rule_a, "c": _rule_c, "t": _rule_t, "v": _rule_v,
    "tv": _rule_tv, "mk": _rule_mk, "kh": _rule_kh, "ss": _rule_ss, "km": _rule_km, "not": _rule_not,
    "bn": _rule_bn, "mh": _rule_mh, "ht": _rule_ht, "free": _rule_free, "cam": _rule_cam, "bh": _rule_bh,
}


class TeencodeNormalizer:
    """Chuẩn hoá teencode bằng từ điển + luật ngữ cảnh.

    ``use_context=False`` và ``use_elongation=False`` cho phép tái hiện cách tra từ điển thuần
    tuý (để so sánh trong thực nghiệm).
    """

    def __init__(self, path: Path | None = None, vocab: set[str] | None = None,
                 use_context: bool = True, use_elongation: bool = True):
        data = json.loads(Path(path or config.TEENCODE_FILE).read_text(encoding="utf-8"))
        self.phrases = dict(data.get("phrases", {}))
        self.table: dict[str, str] = {}
        for group, entries in data.items():
            if group in ("_meta", "phrases"):
                continue
            self.table.update(entries)
        self._phrase_re = None
        if self.phrases:
            keys = sorted(self.phrases, key=len, reverse=True)
            self._phrase_re = re.compile(r"(?<!\w)(" + "|".join(map(re.escape, keys)) + r")(?!\w)")
        self.vocab = vocab or set()
        self.use_context = use_context
        self.use_elongation = use_elongation

    @property
    def size(self) -> int:
        return len(self.table) + len(self.phrases) + len(CONTEXT_RULES)

    def _known(self, tok: str) -> bool:
        return tok in self.table or tok in CONTEXT_RULES or tok in self.vocab

    def _shorten(self, tok: str) -> str:
        """'đẹppppp' -> 'đẹp', 'goood' -> 'good', 'ngonn' -> 'ngon'."""
        if not _ELONG.search(tok) and not _DOUBLE_END.search(tok):
            return tok
        if self._known(tok):
            return tok
        two = _ELONG.sub(r"\1\1", tok)
        if two != tok and self._known(two):
            return two
        one = _ELONG.sub(r"\1", tok)
        if one != tok:
            trimmed = _DOUBLE_END.sub(r"\1", one)
            return trimmed if (trimmed != one and self._known(trimmed) and not self._known(one)) else one
        trimmed = _DOUBLE_END.sub(r"\1", tok)
        return trimmed if self.vocab and self._known(trimmed) else tok

    def normalize(self, text: str, stats: Counter | None = None) -> str:
        text = _LAUGH.sub(" cười ", text)
        text = _CRY.sub(" buồn ", text)
        text = _SIGH.sub(" chán ", text)
        if self.use_context:
            for pattern, repl in _UNITS:
                text = pattern.sub(repl, text)
        if self._phrase_re is not None:
            def _phrase(m):
                if stats is not None:
                    stats["teencode"] += 1
                    stats["tc:" + m.group(1)] += 1
                return self.phrases[m.group(1)]
            text = self._phrase_re.sub(_phrase, text)

        tokens = text.split()
        out: list[str] = []
        for i, tok in enumerate(tokens):
            new = tok
            if self.use_elongation:
                new = self._shorten(tok)
                if new != tok and stats is not None:
                    stats["elongation"] += 1
            prev = out[-1].split()[-1] if out else None
            nxt = tokens[i + 1] if i + 1 < len(tokens) else None
            if self.use_context and new in CONTEXT_RULES:
                repl = CONTEXT_RULES[new](prev, nxt)
            else:
                repl = self.table.get(new, new)
            if repl != new and stats is not None:
                stats["teencode"] += 1
                stats["tc:" + new] += 1
            out.append(repl)
        return " ".join(out)


# ---------------------------------------------------------------- khôi phục dấu
class DiacriticRestorer:
    """Dự đoán dạng có dấu của từ viết không dấu.

    Mô hình: với mỗi dạng không dấu ``s`` lưu các ứng viên có dấu và tần suất (unigram);
    cặp từ liền nhau lưu tần suất bigram. Giải mã Viterbi chọn chuỗi ứng viên có
    log P = sum log P(w_i | w_{i-1}), nội suy với unigram (lambda) và làm trơn cộng alpha.

    Hai chế độ áp dụng:
    * mức câu: câu có >= ``min_tokens`` từ và tỉ lệ từ mang dấu <= ``max_accent_ratio``
      được coi là viết không dấu, giải mã toàn câu;
    * mức từ: trong câu có dấu, chỉ xét những từ không dấu mà dạng không dấu hiếm gặp trong
      tập huấn luyện (danh sách ``rare_plain``, ví dụ 'khong', 'duoc'); từ đó vẫn được giải mã
      theo ngữ cảnh hai bên nên 'thông minh', 'gia đình' không bị sửa sai.
    """

    def __init__(self, path: Path | None = None, lam: float = 0.7, alpha: float = 0.1,
                 min_tokens: int = 4, max_accent_ratio: float = 0.1):
        data = json.loads(Path(path or config.DIACRITIC_FILE).read_text(encoding="utf-8"))
        self.candidates: dict[str, dict[str, int]] = data["candidates"]
        self.bigram: dict[str, dict[str, int]] = data["bigram"]
        self.unigram_total = sum(sum(c.values()) for c in self.candidates.values())
        self.context_total = {w: sum(n.values()) for w, n in self.bigram.items()}
        self.rare_plain: set[str] = set(data.get("rare_plain", []))
        self.lam, self.alpha = lam, alpha
        self.min_tokens, self.max_accent_ratio = min_tokens, max_accent_ratio

    @property
    def vocab(self) -> set[str]:
        return {w for forms in self.candidates.values() for w in forms}

    def _p_uni(self, word: str, base: str) -> float:
        count = self.candidates.get(base, {}).get(word, 0)
        return (count + self.alpha) / (self.unigram_total + self.alpha * len(self.candidates))

    def _score(self, prev: str | None, word: str, base: str) -> float:
        p_uni = self._p_uni(word, base)
        if prev is None or prev not in self.bigram:
            return math.log(p_uni)
        p_bi = self.bigram[prev].get(word, 0) / self.context_total[prev]
        return math.log(self.lam * p_bi + (1 - self.lam) * p_uni)

    def looks_unaccented(self, tokens: list[str]) -> bool:
        words = [t for t in tokens if t.isalpha() and len(t) >= 2]
        if len(words) < self.min_tokens:
            return False
        ratio = sum(has_diacritics(t) for t in words) / len(words)
        return ratio <= self.max_accent_ratio

    def decode(self, tokens: list[str], only: set[int] | None = None) -> list[str]:
        """Viterbi trên dãy token. ``only``: chỉ các vị trí này được phép đổi (None = mọi vị trí)."""
        lattice = []
        for i, tok in enumerate(tokens):
            forms = None
            if (only is None or i in only) and not has_diacritics(tok):
                forms = self.candidates.get(tok)
            lattice.append(list(forms) if forms else [tok])
        best = [{w: (self._score(None, w, tokens[0]), None) for w in lattice[0]}]
        for i in range(1, len(tokens)):
            layer = {}
            for w in lattice[i]:
                layer[w] = max(
                    ((best[i - 1][p][0] + self._score(p, w, tokens[i]), p) for p in lattice[i - 1]),
                    key=lambda x: x[0],
                )
            best.append(layer)
        word = max(best[-1], key=lambda w: best[-1][w][0])
        path = [word]
        for i in range(len(tokens) - 1, 0, -1):
            word = best[i][word][1]
            path.append(word)
        return path[::-1]

    def restore(self, text: str, stats: Counter | None = None) -> str:
        tokens = text.split()
        if not tokens:
            return text
        if self.looks_unaccented(tokens):
            new = self.decode(tokens)
            if stats is not None:
                stats["diacritic_sentences"] += 1
        else:
            only = {i for i, t in enumerate(tokens) if t in self.rare_plain}
            if not only:
                return text
            new = self.decode(tokens, only)
        if stats is not None:
            stats["diacritic_tokens"] += sum(a != b for a, b in zip(tokens, new))
        return " ".join(new)


@lru_cache(maxsize=1)
def default_components():
    """Tải (một lần) bộ ba thành phần với tệp từ điển mặc định. Thiếu mô hình dấu thì trả None."""
    restorer = DiacriticRestorer() if config.DIACRITIC_FILE.exists() else None
    vocab = restorer.vocab if restorer else set()
    return EmojiMapper(), TeencodeNormalizer(vocab=vocab), restorer
