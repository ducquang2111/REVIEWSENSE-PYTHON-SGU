"""Tóm tắt tóm lược bằng ViT5 (thành phần thử nghiệm, KHÔNG nằm trong luồng chính của hệ thống).

``VietAI/vit5-base`` chưa được tinh chỉnh cho tóm tắt đánh giá sản phẩm nên kết quả chỉ mang tính minh hoạ.
"""
from __future__ import annotations

import os

MODEL_NAME = os.getenv("VIT5_MODEL_NAME", "VietAI/vit5-base")


class ViT5Summarizer:
    def __init__(self, model_name: str = MODEL_NAME):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)

    def summarize(self, text: str, max_len: int = 100, min_len: int = 30) -> str:
        if not text or len(text) < 20:
            return text
        inputs = self.tokenizer("tóm tắt: " + text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        outputs = self.model.generate(**inputs, max_length=max_len, min_length=min_len, num_beams=4,
                                      length_penalty=2.0, no_repeat_ngram_size=2)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)


if __name__ == "__main__":
    sample = "Sản phẩm rất tốt, chất lượng đẹp, giao hàng nhanh nhưng hơi đắt và đóng gói chưa cẩn thận lắm."
    print("Tóm tắt:", ViT5Summarizer().summarize(sample))
