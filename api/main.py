"""ReviewSense API (FastAPI).

    uvicorn api.main:app --reload

Endpoint:
    GET  /               thông tin dịch vụ
    GET  /health         kiểm tra sống (dùng cho Docker healthcheck)
    POST /predict        sắc thái của một bình luận
    POST /predict_batch  sắc thái của nhiều bình luận (suy luận theo lô)
    POST /summarize      thống kê + tóm tắt trích rút theo nhóm sắc thái
    POST /report         dashboard HTML tự chứa (mở offline) cho một lô bình luận
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402
from src.summarize_extractive import summarize_reviews  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("reviewsense.api")

app = FastAPI(title="ReviewSense API", version="2.0.0")

_predictor = None
_load_error = ""


def get_predictor():
    """Nạp mô hình ở lần gọi đầu tiên; lỗi nạp được ghi lại thay vì làm sập dịch vụ."""
    global _predictor, _load_error
    if _predictor is None and not _load_error:
        try:
            if config.PREDICTOR == "baseline":
                from src.baseline_predictor import BaselinePredictor

                _predictor = BaselinePredictor()
                log.info("Đã nạp mô hình cơ sở: %s", BaselinePredictor.name)
            else:
                from src.phobert_sentiment import SentimentPredictor

                _predictor = SentimentPredictor()
                log.info("Đã nạp mô hình từ %s", config.MODEL_DIR)
        except Exception as exc:  # noqa: BLE001
            _load_error = str(exc)
            log.error("Không nạp được mô hình: %s", exc)
    return _predictor


def require_predictor():
    predictor = get_predictor()
    if predictor is None:
        raise HTTPException(status_code=503, detail=f"Mô hình chưa sẵn sàng: {_load_error}")
    return predictor


class ReportRequest(BaseModel):
    reviews: list[str]
    title: str = Field(default="Báo cáo đánh giá sản phẩm", max_length=200)
    subtitle: str = Field(default="", max_length=300)
    stars: list[int | None] | None = None
    dates: list[str | None] | None = None


class ReviewRequest(BaseModel):
    text: str


class BatchRequest(BaseModel):
    reviews: list[str]
    num_sentences: int = Field(default=3, ge=1, le=6)


def _clean_list(reviews: list[str]) -> list[str]:
    items = [r.strip() for r in reviews if isinstance(r, str) and r.strip()]
    if not items:
        raise HTTPException(status_code=400, detail="Danh sách đánh giá trống")
    if len(items) > config.MAX_REVIEWS:
        raise HTTPException(status_code=413, detail=f"Tối đa {config.MAX_REVIEWS} đánh giá mỗi lần")
    return items


@app.get("/")
def root():
    loaded = get_predictor() is not None
    return {"service": "ReviewSense API", "version": app.version, "model_loaded": loaded,
            "message": "Sẵn sàng phân tích" if loaded else f"Chưa nạp mô hình: {_load_error}"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": get_predictor() is not None, "predictor": config.PREDICTOR}


@app.post("/predict")
def predict(req: ReviewRequest):
    if not req.text or not req.text.strip():
        raise HTTPException(status_code=400, detail="Nội dung trống")
    result = require_predictor().predict(req.text)
    return {"original_text": req.text, **result}


@app.post("/predict_batch")
def predict_batch(req: BatchRequest):
    reviews = _clean_list(req.reviews)
    results = require_predictor().predict_batch(reviews)
    log.info("predict_batch: %d bình luận", len(reviews))
    return {"results": [{"original_text": t, **r} for t, r in zip(reviews, results)],
            "skipped": sum(r["skipped"] for r in results)}


@app.post("/summarize")
def summarize(req: BatchRequest):
    reviews = _clean_list(req.reviews)
    summary = summarize_reviews(reviews, require_predictor().predict_batch, req.num_sentences)
    if "error" in summary:
        raise HTTPException(status_code=422, detail=summary["error"])
    log.info("summarize: %d bình luận, bỏ qua %d", len(reviews), summary["overall"]["skipped"])
    return summary


@app.post("/report", response_class=HTMLResponse)
def report(req: ReportRequest):
    from src.report_html import build_report

    for name, extra in (("stars", req.stars), ("dates", req.dates)):
        if extra is not None and len(extra) != len(req.reviews):
            raise HTTPException(status_code=422, detail=f"'{name}' phải có cùng số phần tử với 'reviews'")
    keep = [i for i, r in enumerate(req.reviews) if isinstance(r, str) and r.strip()]
    _clean_list([req.reviews[i] for i in keep])
    predictor = require_predictor()
    model_name = getattr(predictor, "name", "PhoBERT đã tinh chỉnh")
    html = build_report(
        [req.reviews[i] for i in keep], predictor.predict_batch, title=req.title, subtitle=req.subtitle,
        model_name=model_name,
        stars=[req.stars[i] for i in keep] if req.stars is not None else None,
        dates=[req.dates[i] for i in keep] if req.dates is not None else None,
    )
    log.info("report: %d bình luận", len(keep))
    return HTMLResponse(html)
