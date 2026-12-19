"""Thực nghiệm trên CPU cho báo cáo: (A) độ phủ chuẩn hoá teencode, (B) độ chính xác khôi phục dấu,
(C) ảnh hưởng của tiền xử lý v2 và xử lý mất cân bằng lên mô hình cổ điển.

    python -m experiments.run_ablation        # ghi reports/ablation.json
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import emoji
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess_v1 import TEENCODE_MAP_V1, preprocess_v1  # noqa: E402

from src import config  # noqa: E402
from src.normalizer import (  # noqa: E402
    DiacriticRestorer,
    EmojiMapper,
    TeencodeNormalizer,
    has_diacritics,
    strip_diacritics,
)
from src.preprocess import _strip_punct, basic_clean, preprocess_pipeline, split_sentences  # noqa: E402

TOKEN_PATTERN = r"(?u)\b\w\w+\b|[!?]"


class NoEmoji:
    def replace(self, text, stats=None):
        return emoji.replace_emoji(text, " ")


class TeencodeV1:
    """Từ điển 60 mục của bản gốc, tra từng token, không luật ngữ cảnh."""

    def normalize(self, text, stats=None):
        out = []
        for tok in text.split():
            repl = TEENCODE_MAP_V1.get(tok, tok)
            if repl != tok and stats is not None:
                stats["teencode"] += 1
                stats["tc:" + tok] += 1
            out.append(repl)
        return " ".join(out)


def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    per_class = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(p), 4), "macro_recall": round(float(r), 4), "macro_f1": round(float(f), 4),
        "f1_negative": round(float(per_class[0]), 4), "f1_neutral": round(float(per_class[1]), 4),
        "f1_positive": round(float(per_class[2]), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def lr(class_weight=None):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000, token_pattern=TOKEN_PATTERN)),
        ("clf", LogisticRegression(max_iter=1000, class_weight=class_weight)),
    ])


def svm():
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=TOKEN_PATTERN)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    return Pipeline([("feats", feats), ("clf", LinearSVC(C=0.5, class_weight="balanced"))])


def tune_neutral_bias(log_proba_val, y_val):
    """Tìm độ lệch cộng vào log-xác suất lớp trung lập để tối đa macro-F1 trên tập val."""
    best_b, best_f = 0.0, -1.0
    for b in np.arange(-1.0, 3.01, 0.1):
        shifted = log_proba_val + np.array([0.0, b, 0.0])
        f = f1_score(y_val, shifted.argmax(1), average="macro")
        if f > best_f + 1e-9:
            best_b, best_f = float(round(b, 1)), f
    return best_b


def part_a(df, comps):
    """Độ phủ: số token được chuẩn hoá trên toàn bộ 7.786 bình luận, v1 so với v2."""
    emoji_mapper, tc2, restorer = comps
    out = {}
    for name, components in {
        "v1_dictionary": (NoEmoji(), TeencodeV1(), None),
        "v2_dictionary_only": (emoji_mapper, TeencodeNormalizer(vocab=tc2.vocab, use_context=False, use_elongation=False), None),
        "v2_full": comps,
    }.items():
        total, affected = Counter(), 0
        for c in df["comment"]:
            st = Counter()
            preprocess_pipeline(c, segment=False, stats=st, components=components)
            touched = st["teencode"] + st["elongation"] + st["diacritic_tokens"] + st["emoji_mapped"] + st["emoticon_mapped"]
            affected += touched > 0
            total.update(st)
        forms = {k[3:]: v for k, v in total.items() if k.startswith("tc:")}
        out[name] = {
            "teencode_tokens": total["teencode"], "distinct_forms": len(forms),
            "elongation_tokens": total["elongation"], "diacritic_tokens": total["diacritic_tokens"],
            "diacritic_sentences": total["diacritic_sentences"],
            "emoji_mapped": total["emoji_mapped"], "emoji_removed": total["emoji_removed"],
            "emoticon_mapped": total["emoticon_mapped"],
            "comments_affected": affected, "comments_affected_pct": round(100 * affected / len(df), 1),
            "top_forms": sorted(forms.items(), key=lambda kv: -kv[1])[:25],
        }
    n_tokens = sum(len(basic_clean(c).split()) for c in df["comment"])
    out["corpus"] = {"comments": len(df), "tokens": n_tokens,
                     "comments_with_emoji": int(sum(emoji.emoji_count(c) > 0 for c in df["comment"]))}
    out["lexicon_size"] = {"v1": len(TEENCODE_MAP_V1), "v2": tc2.size}
    return out


def part_b(val_test, comps):
    """Khôi phục dấu: bỏ dấu các câu có dấu của tập val+test rồi dự đoán lại."""
    emoji_mapper, tc, restorer = comps
    uni = DiacriticRestorer(lam=0.0)
    sents = []
    for c in val_test["comment"]:
        for body, _ in split_sentences(emoji_mapper.replace(basic_clean(c))):
            toks = tc.normalize(_strip_punct(body)).split()
            words = [t for t in toks if t.isalpha() and len(t) >= 2]
            if len(words) >= 4 and sum(map(has_diacritics, words)) / len(words) >= 0.5:
                sents.append(toks)
    res = {"sentences": len(sents)}
    tot = acc_none = acc_uni = acc_bi = 0
    tot_acc = hit_uni = hit_bi = 0
    changed_clean = tok_clean = 0
    for toks in sents:
        stripped = [strip_diacritics(t) for t in toks]
        p_uni, p_bi = uni.decode(stripped), restorer.decode(stripped)
        for gold, s, a, b in zip(toks, stripped, p_uni, p_bi):
            if not gold.isalpha():
                continue
            tot += 1
            acc_none += gold == s
            acc_uni += gold == a
            acc_bi += gold == b
            if has_diacritics(gold):
                tot_acc += 1
                hit_uni += gold == a
                hit_bi += gold == b
        kept = restorer.restore(" ".join(toks)).split()
        tok_clean += len(toks)
        changed_clean += sum(x != y for x, y in zip(toks, kept))
    res.update({
        "tokens": tot, "tokens_with_diacritics": tot_acc,
        "word_accuracy_no_restoration": round(acc_none / tot, 4),
        "word_accuracy_unigram": round(acc_uni / tot, 4),
        "word_accuracy_bigram_viterbi": round(acc_bi / tot, 4),
        "accuracy_on_accented_words_unigram": round(hit_uni / tot_acc, 4),
        "accuracy_on_accented_words_bigram": round(hit_bi / tot_acc, 4),
        "false_change_rate_on_accented_text": round(changed_clean / tok_clean, 5),
    })
    return res


def part_c(train, val, test, comps):
    emoji_mapper, tc2, restorer = comps
    variants = {
        "v1": None,
        "v2_full": comps,
        "v2_no_emoji_mapping": (NoEmoji(), tc2, restorer),
        "v2_teencode_v1": (emoji_mapper, TeencodeV1(), restorer),
        "v2_no_diacritic": (emoji_mapper, tc2, None),
    }
    texts = {}
    for name, components in variants.items():
        t0 = time.time()
        if components is None:
            f = preprocess_v1
        else:
            f = lambda c, comp=components: preprocess_pipeline(c, components=comp)  # noqa: E731
        texts[name] = {k: [f(c) for c in part["comment"]] for k, part in (("train", train), ("val", val), ("test", test))}
        print(f"  tiền xử lý {name}: {time.time() - t0:.1f}s", flush=True)
    texts["v2_no_marks"] = {k: [preprocess_pipeline(c, keep_marks=False) for c in part["comment"]]
                            for k, part in (("train", train), ("val", val), ("test", test))}
    ytr, yva, yte = train["label_id"].values, val["label_id"].values, test["label_id"].values

    results = {}
    for name, tx in texts.items():
        row = {}
        for clf_name, make in (("lr", lambda: lr(None)), ("lr_balanced", lambda: lr("balanced")), ("svm_word_char", svm)):
            if clf_name == "svm_word_char" and name not in ("v1", "v2_full"):
                continue
            model = make().fit(tx["train"], ytr)
            row[clf_name] = metrics(yte, model.predict(tx["test"]))
            if clf_name == "lr_balanced":
                bias = tune_neutral_bias(model.predict_log_proba(tx["val"]), yva)
                shifted = model.predict_log_proba(tx["test"]) + np.array([0.0, bias, 0.0])
                row["lr_balanced_bias"] = {"neutral_bias": bias, **metrics(yte, shifted.argmax(1))}
        results[name] = row

    # Kiểm định chéo 5 lần trên train+val (không đụng tới test) để ước lượng độ dao động
    cv, fold_scores = {}, {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    y_all = np.concatenate([ytr, yva])
    for name in ("v1", "v2_full"):
        x_all = np.array(texts[name]["train"] + texts[name]["val"], dtype=object)
        for clf_name, make in (("lr", lambda: lr(None)), ("lr_balanced", lambda: lr("balanced")), ("svm_word_char", svm)):
            scores, accs = [], []
            for tr_idx, te_idx in skf.split(x_all, y_all):
                m = make().fit(x_all[tr_idx], y_all[tr_idx])
                pred = m.predict(x_all[te_idx])
                scores.append(f1_score(y_all[te_idx], pred, average="macro"))
                accs.append(accuracy_score(y_all[te_idx], pred))
            fold_scores[f"{name}/{clf_name}"] = scores
            cv[f"{name}/{clf_name}"] = {
                "macro_f1_mean": round(float(np.mean(scores)), 4), "macro_f1_std": round(float(np.std(scores, ddof=1)), 4),
                "accuracy_mean": round(float(np.mean(accs)), 4), "folds": [round(float(s), 4) for s in scores],
            }
    from scipy import stats as sps

    paired = {}
    for clf_name in ("lr", "lr_balanced", "svm_word_char"):
        a, b = np.array(fold_scores[f"v1/{clf_name}"]), np.array(fold_scores[f"v2_full/{clf_name}"])
        t, p = sps.ttest_rel(b, a)
        paired[clf_name] = {"mean_diff_v2_minus_v1": round(float((b - a).mean()), 4),
                            "t": round(float(t), 3), "p_value": round(float(p), 4)}
    return {"test": results, "cv5": cv, "cv5_paired_t_test": paired}


def main():
    raw = pd.read_csv(config.RAW_FILE)
    train, val, test = (pd.read_csv(p) for p in (config.TRAIN_FILE, config.VAL_FILE, config.TEST_FILE))
    restorer = DiacriticRestorer()
    comps = (EmojiMapper(), TeencodeNormalizer(vocab=restorer.vocab), restorer)
    out = {"data": {"total": len(raw), "train": len(train), "val": len(val), "test": len(test)}}
    print("A. độ phủ teencode", flush=True)
    out["teencode_coverage"] = part_a(raw, comps)
    print("B. khôi phục dấu", flush=True)
    out["diacritic_restoration"] = part_b(pd.concat([val, test]), comps)
    print("C. phân loại", flush=True)
    out["classification"] = part_c(train, val, test, comps)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORT_DIR / "ablation.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Đã ghi", config.REPORT_DIR / "ablation.json")


if __name__ == "__main__":
    main()
