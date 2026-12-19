from collections import Counter

import pytest

from src import config
from src.normalizer import DiacriticRestorer, EmojiMapper, TeencodeNormalizer, strip_diacritics


@pytest.fixture(scope="module")
def tc():
    return TeencodeNormalizer()


@pytest.mark.parametrize("raw, expected", [
    ("sp ko dc tốt", "sản phẩm không được tốt"),
    ("máy đẹp k chê", "máy đẹp không chê"),
    ("giá 500k", "giá 500 nghìn"),
    ("giá 3tr5", "giá 3 triệu 5"),
    ("pin 4000 k hao", "pin 4000 không hao"),
    ("9h sáng", "9 giờ sáng"),
    ("không bt sao", "không biết sao"),
    ("máy cũng bt", "máy cũng bình thường"),
    ("nv tv nhiệt tình", "nhân viên tư vấn nhiệt tình"),
    ("chơi free fire mượt", "chơi free fire mượt"),
    ("cam ơn shop", "cảm ơn shop"),
    ("cam đẹp", "camera đẹp"),
    ("cổng type c", "cổng type c"),
    ("redmi not 8", "redmi note 8"),
    ("mua ở tgdd", "mua ở thế giới di động"),
    ("các bn nên mua", "các bạn nên mua"),
    ("giá bn vậy", "giá bao nhiêu vậy"),
])
def test_teencode_rules(tc, raw, expected):
    assert tc.normalize(raw) == expected


def test_v1_wrong_mappings_are_gone(tc):
    # bản gốc: "vk" -> "vậy", "mai" -> "ngày mai"
    assert tc.normalize("vk mình thích") == "vợ mình thích"
    assert tc.normalize("ngày mai giao") == "ngày mai giao"


def test_laughter_is_not_negation(tc):
    assert tc.normalize("máy ngon kkk") == "máy ngon cười"


def test_elongation(tc):
    assert tc.normalize("đẹppppp") == "đẹp"
    assert tc.normalize("goood") == "tốt"


def test_stats_are_counted(tc):
    stats = Counter()
    tc.normalize("sp ko đẹp", stats)
    assert stats["teencode"] == 2 and stats["tc:ko"] == 1


def test_emoji_and_emoticon():
    mapper = EmojiMapper()
    assert "yêu thích" in mapper.replace("máy đẹp 😍")
    assert "tệ" in mapper.replace("pin 👎")
    assert "cười" in mapper.replace("ngon :))")
    assert mapper.replace("máy 🇻🇳").strip() == "máy"  # emoji không mang sắc thái bị xoá


def test_strip_diacritics():
    assert strip_diacritics("được đẹp") == "duoc dep"


@pytest.mark.skipif(not config.DIACRITIC_FILE.exists(), reason="chưa chạy python -m src.build_lexicon")
def test_diacritic_restoration():
    restorer = DiacriticRestorer()
    assert restorer.restore("may dung rat tot khong bi nong") == "máy dùng rất tốt không bị nóng"
    # từ vốn không dấu trong câu có dấu phải giữ nguyên
    assert restorer.restore("máy thông minh pin trâu") == "máy thông minh pin trâu"
    assert restorer.restore("máy dùng khong lỗi") == "máy dùng không lỗi"
