from src.preprocess import basic_clean, count_words, preprocess_pipeline, split_clauses, split_sentences


def test_basic_clean_removes_contacts():
    out = basic_clean("Liên hệ 0912345678 hoặc a@b.com, xem https://x.vn nhé")
    assert "0912345678" not in out and "a@b.com" not in out and "https" not in out


def test_sentences_are_split_before_punctuation_removal():
    # bản gốc dính "bực" với "mong" thành "bực_mong"
    out = preprocess_pipeline("Khá là bực. Mong Xiaomi sớm khắc phục")
    assert "bực_mong" not in out and " . " in out


def test_question_and_exclamation_marks_are_kept():
    assert preprocess_pipeline("Máy này có tốt không?", segment=False).endswith("?")
    assert "!" in preprocess_pipeline("Tuyệt vời!!! Rất thích", segment=False)


def test_decimal_and_percent():
    out = preprocess_pipeline("Màn 6.5 inch, pin còn 88%", segment=False)
    assert "6.5" in out and "88 phần trăm" in out


def test_split_sentences_keeps_decimals():
    assert split_sentences("màn 6.5 inch. pin tốt") == [("màn 6.5 inch", "."), ("pin tốt", ".")]


def test_split_clauses_on_contrast():
    assert split_clauses("máy đẹp nhưng pin yếu") == ["máy đẹp", "nhưng pin yếu"]


def test_emoji_becomes_vietnamese_not_english():
    out = preprocess_pipeline("sp rất tốt 😍", segment=False)
    assert "yêu thích" in out and "face" not in out


def test_count_words_ignores_punctuation():
    assert count_words("máy tốt !") == 2


def test_empty_input():
    assert preprocess_pipeline("") == "" and preprocess_pipeline(None) == ""
