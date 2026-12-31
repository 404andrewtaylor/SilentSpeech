import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from silentspeech.api.app import create_app
from silentspeech.data.recording import capture_duration_sec, list_recording_index, save_recording_sample

ROOT = Path(__file__).resolve().parents[1]
VISEMES = ROOT / "silentspeech" / "data" / "visemes.json"
APP_JS = ROOT / "silentspeech" / "static" / "app.js"


def test_recording_corpus_has_at_least_80_prompts():
    data = json.loads(VISEMES.read_text())
    prompts = data.get("recording_prompts") or []
    assert len(prompts) >= 80
    ids = [p["id"] for p in prompts]
    assert len(ids) == len(set(ids))
    texts = [p["text"].strip() for p in prompts]
    assert all(texts)
    categories = {p.get("category") for p in prompts}
    assert {"viseme", "harvard", "digit", "function"}.issubset(categories)


def test_capture_duration_scales_with_text():
    short = capture_duration_sec("pop")
    mid = capture_duration_sec("the a an of to and in")
    long = capture_duration_sec(
        "The birch canoe slid on the smooth planks extra extra extra extra"
    )
    assert short == 3.0
    assert mid > short
    assert long >= mid
    assert long <= 6.0
    assert 3.0 <= capture_duration_sec("hello there friend") <= 6.0


def test_visemes_api_attaches_scaled_durations():
    client = TestClient(create_app())
    r = client.get("/api/visemes")
    assert r.status_code == 200
    body = r.json()
    prompts = body["recording_prompts"]
    assert len(prompts) >= 80
    durs = [p["duration_sec"] for p in prompts]
    assert min(durs) >= 3.0
    assert max(durs) <= 6.0
    by_id = {p["id"]: p for p in prompts}
    assert by_id["d0"]["duration_sec"] < by_id["l08"]["duration_sec"]
    rec = client.get("/api/recordings")
    assert rec.status_code == 200
    assert rec.json()["audio"] is False


def test_frontend_video_only_and_scaled_capture():
    js = APP_JS.read_text()
    css = (ROOT / "silentspeech" / "static" / "styles.css").read_text()
    html = (ROOT / "silentspeech" / "static" / "index.html").read_text()
    assert "audio: false" in js
    assert "audio: true" not in js
    assert "getUserMedia" in js
    assert "duration_sec" in js
    assert "captureDurationSec" in js
    assert "setTimeout(r, 4000)" not in js
    assert "microphone" not in js.lower() or "no microphone" in js.lower()
    assert "scaleX(-1)" in css
    scale_idx = css.find("transform: scaleX(-1)")
    selector = css[css.rfind("}", 0, scale_idx) + 1 : css.rfind("{", 0, scale_idx)]
    assert "video" in selector
    assert "canvas.overlay" not in selector
    assert "mapNativeRectToDisplay" in js
    assert "devicePixelRatio" in js
    assert "record-face-status" in html
    assert "btn-enable-cam-rec" in html
    assert "btn-enable-cam-cal" in html
    assert "global-camera-state" in html
    assert 'if (name === "calibrate") startCalLoop()' not in js
    assert 'if (name === "record") startRecordPreview()' not in js
    assert "enableRecordCamera" in js
    assert "enableCalCamera" in js
    assert "overlay-rec" in html
    assert "Mouth locked" in js
    assert "Face detector not loaded" in js
    assert "Face not visible — look at the camera" not in js
    assert "audio: false" in js
    assert "/api/recording/chunk" in js
    assert "requestAnimationFrame" in js


def test_list_recording_index(tmp_path: Path):
    crops = [np.ones((96, 96), dtype=np.uint8) for _ in range(8)]
    save_recording_sample(tmp_path, "hello", crops, "v01")
    items = list_recording_index(tmp_path)
    assert len(items) == 1
    assert items[0]["prompt_id"] == "v01"
    assert items[0]["transcript"] == "hello"
