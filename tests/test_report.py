import json
import re

from src.report_html import analyze, check_aspects, detect_aspects, extract_terms, render
from tests.test_api import FakePredictor, client  # noqa: F401  (fixture dùng lại)


def test_detect_aspects_basic():
    assert detect_aspects("pin trâu dùng cả ngày") == ["BATTERY"]
    assert detect_aspects("chụp ảnh rất nét") == ["CAMERA"]
    assert set(detect_aspects("giá rẻ mà chơi game mượt")) == {"PERFORMANCE", "PRICE"}


def test_detect_aspects_avoids_false_matches():
    assert "PRICE" not in detect_aspects("mình đánh giá máy ổn")      # "giá" trong "đánh giá"
    assert detect_aspects("màn hình đẹp") == ["SCREEN"]                # "đẹp" không thành thiết kế
    assert detect_aspects("máy đẹp sang") == ["DESIGN"]
    assert detect_aspects("ok") == []


def test_extract_terms_keeps_negation():
    terms = extract_terms("máy không lag pin_trâu")
    assert "không lag" in terms and "pin trâu" in terms and "không" not in terms


def test_check_aspects_scores():
    reviews = [{"a": {"BATTERY": 0, "CAMERA": 2}}, {"a": {"PRICE": 2}}]
    gold = ["{BATTERY#Negative};{CAMERA#Negative};", "{SCREEN#Positive};"]
    res = check_aspects(reviews, gold)
    assert res["pairs"] == 2 and res["precision"] == 0.667 and res["recall"] == 0.667
    assert res["polarity_agreement"] == 0.5


def _data():
    comments = ["Máy đẹp chụp ảnh tốt nhưng pin rất kém", "Pin tệ máy nóng", "ok", "Giao hàng nhanh nhân viên nhiệt tình"]
    return analyze(comments, FakePredictor().predict_batch, stars=[5, 1, 4, 5], dates=["26/07/2020", "2 tuần trước", None, "01/08/2020"])


def test_analyze_structure():
    data = _data()
    assert data["skipped"] == 1 and len(data["reviews"]) == 3
    first = data["reviews"][0]
    assert first["d"] == "2020-07" and first["s"] == 5 and len(first["p"]) == 3
    assert data["reviews"][1]["d"] is None
    # vế "nhưng pin rất kém" được tách riêng và mang khía cạnh pin
    assert any(c["r"] == 0 and "BATTERY" in c["a"] for c in data["clauses"])


def test_render_embeds_safe_json():
    data = _data()
    data["reviews"][0]["t"] = "</script><b>x</b>"
    html = render(data, title="Shop <A>", model_name="LR")
    assert "</script><b>" not in html and "Shop &lt;A&gt;" in html
    payload = re.search(r"const DATA = (\{.*?\});\n</script>", html, re.S).group(1)
    assert json.loads(payload.replace("<\\/", "</"))["meta"]["model"] == "LR"


def test_report_endpoint(client):  # noqa: F811
    body = {"reviews": ["Pin trâu máy mượt", "Camera mờ quá", "  "], "title": "Thử", "stars": [5, 2, None]}
    resp = client.post("/report", json=body)
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/html")
    assert "ReviewSense Insights" in resp.text


def test_report_endpoint_length_mismatch(client):  # noqa: F811
    resp = client.post("/report", json={"reviews": ["Pin trâu máy mượt"], "stars": [5, 4]})
    assert resp.status_code == 422
