import pytest
from fastapi.testclient import TestClient

import api.main as api
from tests.test_summarize import fake_predict_batch


class FakePredictor:
    def predict_batch(self, texts, batch_size=32):
        out = []
        for t, r in zip(texts, fake_predict_batch(texts)):
            if r["skipped"]:
                out.append({"skipped": True, "reason": "quá ngắn", "label": None, "confidence": None,
                            "probabilities": None, "processed_text": t, "num_words": 1})
            else:
                out.append({"skipped": False, "label": r["label"], "confidence": 0.9,
                            "probabilities": {"negative": 0.05, "neutral": 0.05, "positive": 0.9},
                            "processed_text": t, "num_words": len(t.split())})
        return out

    def predict(self, text):
        return self.predict_batch([text])[0]


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(api, "_predictor", FakePredictor())
    return TestClient(api.app)


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_predict(client):
    body = client.post("/predict", json={"text": "Máy chạy mượt pin tốt"}).json()
    assert body["label"] == "positive" and body["original_text"]


def test_predict_empty_is_400(client):
    assert client.post("/predict", json={"text": "  "}).status_code == 400


def test_predict_batch_reports_skipped(client):
    body = client.post("/predict_batch", json={"reviews": ["Máy chạy mượt pin tốt", "ok"]}).json()
    assert body["skipped"] == 1 and len(body["results"]) == 2


def test_summarize(client):
    reviews = ["Máy đẹp chụp ảnh tốt nhưng pin rất kém", "Pin tệ máy nóng", "👍"]
    body = client.post("/summarize", json={"reviews": reviews, "num_sentences": 2}).json()
    assert body["overall"]["total_reviews"] == 2 and body["overall"]["skipped"] == 1
    assert abs(sum(body["overall"]["distribution"].values()) - 100) < 0.5


def test_summarize_empty_is_400(client):
    assert client.post("/summarize", json={"reviews": []}).status_code == 400


def test_summarize_only_short_is_422(client):
    assert client.post("/summarize", json={"reviews": ["ok", "👍"]}).status_code == 422


def test_model_missing_is_503(monkeypatch):
    monkeypatch.setattr(api, "_predictor", None)
    monkeypatch.setattr(api, "_load_error", "không tìm thấy mô hình")
    assert TestClient(api.app).post("/predict", json={"text": "máy tốt lắm"}).status_code == 503
