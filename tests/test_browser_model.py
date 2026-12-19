"""Bản JavaScript (app/rs_engine.js) phải chuẩn hóa giống hệt bản Python. Cần Node; thiếu thì bỏ qua."""
import json
import shutil
import subprocess

import pytest

from src.browser_model import ENGINE_JS, export_bundle
from src.preprocess import preprocess_pipeline
from src.summarize_extractive import split_units

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="cần Node.js")

SAMPLES = [
    "Máy đẹppp, pin trâu 😍 nhưng loa hơi nhỏ. Giá 3tr5 ok",
    "ko bt sao máy bt thôi, k đáng 500k :))",
    "may dung rat tot pin trau choi game muot khong bi nong",
    "pin 4000 k hao, màn 6.5 inch, sạc 30% trong 15p",
    "cam ơn shop, mh đẹp nét, tv nhiệt tình!!! hihi",
    "Liên hệ 0901234567 hoặc a@b.com, xem https://x.vn",
    "",
]


@pytest.fixture(scope="module")
def bundle_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("rs") / "bundle.json"
    path.write_text(json.dumps(export_bundle(), ensure_ascii=False), encoding="utf-8")
    return path


def _node(bundle_path, expr: str, items):
    script = (f"const E=require({json.dumps(str(ENGINE_JS))});const m=E.create(require({json.dumps(str(bundle_path))}));"
              f"const xs={json.dumps(items, ensure_ascii=False)};process.stdout.write(JSON.stringify(xs.map(x=>{expr})));")
    return json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)


def test_normalization_matches_python(bundle_path):
    js = _node(bundle_path, "m.preprocess(x,{seg:false})", SAMPLES)
    assert js == [preprocess_pipeline(s, segment=False) for s in SAMPLES]


def test_split_units_matches_python(bundle_path):
    texts = SAMPLES + ["may dep nhung pin yeu", "Camera ổn. Tuy nhiên sạc lâu"]
    assert _node(bundle_path, "m.splitUnits(x)", texts) == [split_units(t, min_words=2) for t in texts]


def test_prediction_shape(bundle_path):
    out = _node(bundle_path, "m.analyze(x)", ["Máy đẹp chụp ảnh nét nhưng pin rất kém", "ok"])
    full, short = out
    assert full["label"] in {"negative", "neutral", "positive"}
    assert abs(sum(full["probabilities"].values()) - 1) < 1e-6
    assert len(full["clauses"]) == 2 and "BATTERY" in full["clauses"][1]["aspects"]
    assert short["skipped"] is True
