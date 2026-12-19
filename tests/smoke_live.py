"""Run a real API and exercise Streamlit after dependencies/model are available."""
import json, os, subprocess, sys, time
from pathlib import Path
import requests
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]

def run(predictor):
    os.chdir(ROOT)
    env = dict(os.environ, REVIEWSENSE_PREDICTOR=predictor, API_URL="http://127.0.0.1:8765")
    os.environ.update(API_URL=env["API_URL"])
    context = "colab_retest" if os.getenv("COLAB_RELEASE_TAG") or Path("/content").is_dir() else "mac"
    report_dir = Path("reports") / context
    log = report_dir / f"smoke_{predictor}_server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as f:
        p = subprocess.Popen([sys.executable,"-m","uvicorn","api.main:app","--host","127.0.0.1","--port","8765"],env=env,stdout=f,stderr=subprocess.STDOUT)
        try:
            url=env["API_URL"]
            for _ in range(90):
                try:
                    h=requests.get(url+"/health",timeout=5)
                    if h.ok: break
                except requests.RequestException: pass
                time.sleep(1)
            else: raise RuntimeError("API unavailable; see "+str(log))
            assert h.json()["model_loaded"] and h.json()["predictor"] == predictor, h.text
            xs=["Máy chạy mượt, pin tốt và rất hài lòng","Máy rất tệ, pin yếu và nóng","Máy đẹp nhưng pin yếu","ok"]
            results={}
            for route, payload in [("/predict",{"text":xs[0]}),("/predict_batch",{"reviews":xs}),("/summarize",{"reviews":xs}),("/report",{"reviews":xs})]:
                resp=requests.post(url+route,json=payload,timeout=180)
                assert resp.status_code==200, (route,resp.text[:500])
                results[route]=resp.status_code
                if route=="/report":
                    assert "<html" in resp.text.lower()
                    (report_dir / f"smoke_{predictor}_dashboard.html").write_text(resp.text,encoding="utf8")
                elif route=="/predict_batch":
                    assert len(resp.json()["results"])==4 and resp.json()["skipped"]==1
            assert requests.post(url+"/predict",json={"text":""}).status_code==400
            at=AppTest.from_file(str(ROOT / "app/streamlit_app.py"),default_timeout=180).run()
            assert not at.exception and not at.error, str(at.exception)
            at.text_area(key="single_text").set_value(xs[0])
            at.button(key="btn_single").click().run()
            assert not at.exception and not at.error and at.success, "Single prediction UI failed"
            at.text_area(key="multi_text").set_value("\n".join(xs))
            at.button(key="btn_sum").click().run()
            assert not at.exception and not at.error, "Summary UI failed"
            out={"predictor":predictor,"health":h.json(),"routes":results,"streamlit_single":"pass","streamlit_summary":"pass","dashboard_html":"generated"}
            (report_dir / f"smoke_{predictor}.json").write_text(json.dumps(out,ensure_ascii=False,indent=2))
            print(out)
        finally:
            p.terminate()
            try: p.wait(timeout=10)
            except subprocess.TimeoutExpired: p.kill(); p.wait()

if __name__=="__main__":
    run(sys.argv[1] if len(sys.argv)>1 else "baseline")
