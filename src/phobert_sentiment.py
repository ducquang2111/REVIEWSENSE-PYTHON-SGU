"""Tinh chỉnh PhoBERT cho phân loại sắc thái ba lớp và suy luận.

Huấn luyện (nên chạy trên GPU, ví dụ Google Colab):
    python -m src.phobert_sentiment                       # CrossEntropy thường
    python -m src.phobert_sentiment --class-weights       # CrossEntropy có trọng số lớp
    python -m src.phobert_sentiment --seeds 42 43 44      # nhiều seed, báo cáo trung bình ± độ lệch chuẩn

Sau khi huấn luyện, script tự:
    * chọn checkpoint theo macro-F1 trên tập val (dừng sớm nếu 2 epoch không cải thiện);
    * dò độ lệch logit cho lớp trung lập và hệ số temperature trên tập val;
    * đánh giá trên tập test (trước và sau hiệu chỉnh) và ghi reports/phobert_metrics.json;
    * lưu inference_config.json cạnh mô hình để lúc suy luận dùng đúng các hệ số đó.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.evaluate import (
    compute_metrics,
    expected_calibration_error,
    fit_temperature,
    print_report,
    save_report,
    tune_neutral_bias,
)
from src.preprocess import count_words, preprocess_pipeline

PREPROCESS_VERSION = "2.0"


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------ huấn luyện
def load_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "clean_comment" not in df.columns:
        raise SystemExit(f"{path.name} chưa có cột clean_comment. Chạy: python -m src.preprocess")
    df = df.dropna(subset=["clean_comment"]).copy()
    df["clean_comment"] = df["clean_comment"].astype(str)
    df["label"] = df["label_id"].astype(int)
    return df[["clean_comment", "label"]]


def build_dataset(df: pd.DataFrame, tokenizer, max_len: int):
    from datasets import Dataset

    ds = Dataset.from_pandas(df, preserve_index=False)
    return ds.map(lambda x: tokenizer(x["clean_comment"], truncation=True, max_length=max_len), batched=True)


def trainer_metrics(eval_pred):
    logits, labels = eval_pred
    m = compute_metrics(labels, np.argmax(logits, axis=1))
    return {k: m[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")}


def train_one(train_df, val_df, output_dir: Path, seed: int, class_weights: bool, epochs: int,
              base_model: str = config.BASE_MODEL, max_len: int = config.MAX_SEQ_LENGTH,
              batch_size: int = config.BATCH_SIZE, learning_rate: float = config.LEARNING_RATE):
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=3, id2label=config.ID2LABEL, label2id=config.LABEL2ID
    )
    train_ds, val_ds = build_dataset(train_df, tokenizer, max_len), build_dataset(val_df, tokenizer, max_len)

    # warmup tính theo số bước để chạy được trên mọi phiên bản transformers (4.44 trở lên, kể cả 5.x)
    total_steps = math.ceil(len(train_df) / batch_size) * epochs
    args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=learning_rate,
        num_train_epochs=epochs,
        weight_decay=config.WEIGHT_DECAY,
        warmup_steps=int(config.WARMUP_RATIO * total_steps),
        lr_scheduler_type="linear",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        seed=seed,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    weight = None
    if class_weights:
        counts = np.bincount(train_df["label"].values, minlength=3)
        weight = torch.tensor(len(train_df) / (3.0 * counts), dtype=torch.float)
        print("Trọng số lớp:", dict(zip(config.TARGET_NAMES, np.round(weight.numpy(), 3))))

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            w = weight.to(outputs.logits.device) if weight is not None else None
            loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=w)
            return (loss, outputs) if return_outputs else loss

    trainer = WeightedTrainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=trainer_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()
    return trainer, tokenizer


def evaluate_run(trainer, tokenizer, val_df, test_df, max_len: int) -> dict:
    val_out = trainer.predict(build_dataset(val_df, tokenizer, max_len))
    test_out = trainer.predict(build_dataset(test_df, tokenizer, max_len))
    val_logits, y_val = val_out.predictions, val_out.label_ids
    test_logits, y_test = test_out.predictions, test_out.label_ids

    bias = tune_neutral_bias(val_logits, y_val)
    temperature = fit_temperature(val_logits, y_val)
    shift = np.array([0.0, bias, 0.0])
    history = [h for h in trainer.state.log_history if "eval_macro_f1" in h]
    return {
        "epochs_log": [{"epoch": h["epoch"], "eval_loss": h["eval_loss"], "eval_accuracy": h["eval_accuracy"],
                        "eval_macro_f1": h["eval_macro_f1"]} for h in history],
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "neutral_bias": bias,
        "temperature": temperature,
        "val": compute_metrics(y_val, val_logits.argmax(1)),
        "test": print_report("PhoBERT - tập test", y_test, test_logits.argmax(1)),
        "test_with_neutral_bias": print_report(f"PhoBERT + độ lệch lớp trung lập ({bias:+.1f}) - tập test",
                                               y_test, (test_logits + shift).argmax(1)),
        "test_ece_before": expected_calibration_error(softmax(test_logits), y_test),
        "test_ece_after_temperature": expected_calibration_error(softmax(test_logits / temperature), y_test),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tinh chỉnh PhoBERT phân loại sắc thái")
    parser.add_argument("--class-weights", action="store_true", help="CrossEntropy có trọng số nghịch tần suất lớp")
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[config.SEED])
    parser.add_argument("--base-model", default=config.BASE_MODEL)
    parser.add_argument("--max-len", type=int, default=config.MAX_SEQ_LENGTH)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--output", type=Path, default=config.MODEL_DIR)
    parser.add_argument("--report-name", default="phobert_metrics")
    args = parser.parse_args()

    train_df, val_df, test_df = (load_split(p) for p in (config.TRAIN_FILE, config.VAL_FILE, config.TEST_FILE))
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    runs, best = [], None
    for seed in args.seeds:
        print(f"\n########## seed = {seed} ##########")
        work_dir = args.output.parent / f"{args.output.name}_seed{seed}"
        trainer, tokenizer = train_one(train_df, val_df, work_dir, seed, args.class_weights, args.epochs,
                                       base_model=args.base_model, max_len=args.max_len, batch_size=args.batch_size)
        run = {"seed": seed, **evaluate_run(trainer, tokenizer, val_df, test_df, args.max_len)}
        runs.append(run)
        if best is None or run["val"]["macro_f1"] > best[0]["val"]["macro_f1"]:
            best = (run, trainer, tokenizer)

    run, trainer, tokenizer = best
    args.output.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(str(args.output))
    (args.output / "inference_config.json").write_text(json.dumps({
        "neutral_bias": run["neutral_bias"], "temperature": run["temperature"],
        "max_len": args.max_len, "preprocess_version": PREPROCESS_VERSION, "seed": run["seed"],
    }, indent=1), encoding="utf-8")

    def agg(key):
        values = [r["test"][key] for r in runs]
        return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}

    summary = {
        "config": {"base_model": args.base_model, "class_weights": args.class_weights, "epochs": args.epochs,
                   "batch_size": args.batch_size, "learning_rate": config.LEARNING_RATE,
                   "max_len": args.max_len, "preprocess_version": PREPROCESS_VERSION, "seeds": args.seeds},
        "test_summary": {k: agg(k) for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")},
        "runs": runs,
    }
    path = save_report(args.report_name, summary)
    print(f"\nMô hình tốt nhất (seed {run['seed']}) đã lưu tại {args.output}\nChỉ số đã lưu tại {path}")
    print("Tóm tắt trên tập test:", json.dumps(summary["test_summary"], indent=1))


# -------------------------------------------------------------------- suy luận
class SentimentPredictor:
    """Nạp mô hình đã tinh chỉnh và dự đoán. Tiền xử lý dùng đúng ``preprocess_pipeline`` lúc huấn luyện."""

    def __init__(self, model_path: Path | str = config.MODEL_DIR):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_path)).to(self.device)
        self.model.eval()
        cfg_file = Path(model_path) / "inference_config.json"
        cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
        self.neutral_bias = float(cfg.get("neutral_bias", 0.0))
        self.temperature = float(cfg.get("temperature", 1.0))
        self.max_len = int(cfg.get("max_len", config.MAX_SEQ_LENGTH))

    def _logits(self, cleans: list[str], batch_size: int) -> np.ndarray:
        chunks = []
        for i in range(0, len(cleans), batch_size):
            enc = self.tokenizer(cleans[i:i + batch_size], truncation=True, max_length=self.max_len,
                                 padding=True, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                chunks.append(self.model(**enc).logits.float().cpu().numpy())
        return np.concatenate(chunks) if chunks else np.zeros((0, 3))

    def predict_batch(self, texts: list[str], batch_size: int = 32) -> list[dict]:
        cleans = [preprocess_pipeline(t) for t in texts]
        n_words = [count_words(c) for c in cleans]
        keep = [i for i, n in enumerate(n_words) if n >= config.MIN_WORDS]
        logits = self._logits([cleans[i] for i in keep], batch_size)
        logits = logits + np.array([0.0, self.neutral_bias, 0.0])
        proba = softmax(logits / self.temperature) if len(keep) else logits
        results: list[dict] = []
        pos = {idx: j for j, idx in enumerate(keep)}
        for i, clean in enumerate(cleans):
            if i not in pos:
                results.append({
                    "skipped": True,
                    "reason": f"Văn bản quá ngắn ({n_words[i]} từ), cần ít nhất {config.MIN_WORDS} từ để phân tích sắc thái.",
                    "label": None, "confidence": None, "probabilities": None,
                    "processed_text": clean, "num_words": n_words[i],
                })
                continue
            p = proba[pos[i]]
            k = int(p.argmax())
            results.append({
                "skipped": False, "label": config.ID2LABEL[k], "confidence": round(float(p[k]), 4),
                "probabilities": {config.ID2LABEL[j]: round(float(v), 4) for j, v in enumerate(p)},
                "processed_text": clean, "num_words": n_words[i],
            })
        return results

    def predict(self, text: str) -> dict:
        return self.predict_batch([text])[0]


if __name__ == "__main__":
    main()
