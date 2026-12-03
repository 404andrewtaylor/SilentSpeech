import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from silentspeech.api.app import create_app
from silentspeech.data.passage import passage_payload, sentence_display_duration_sec
from silentspeech.data.recording import (
    PassageSession,
    save_passage_segments,
    segment_stream_by_timestamps,
)

ROOT = Path(__file__).resolve().parents[1]
APP_JS = ROOT / "silentspeech" / "static" / "app.js"
INDEX = ROOT / "silentspeech" / "static" / "index.html"


def test_passage_duration_is_one_sitting():
    p = passage_payload()
    assert p["audio"] is False
    assert p["video_only"] is True
    assert p["sentence_count"] == len(p["sentences"])
    assert p["word_count"] >= 1200
    assert 8 * 60 <= p["duration_sec"] <= 15 * 60
    ids = [s["id"] for s in p["sentences"]]
    assert len(ids) == len(set(ids))
    assert all(s["text"].strip() for s in p["sentences"])
    short = sentence_display_duration_sec("one two")
    long = sentence_display_duration_sec("one two three four five six seven eight")
    assert long > short


def test_segment_stream_by_sentence_timestamps():
    # 25 fps-ish: 40ms steps. Two sentences with a pause gap.
    times = [i * 40 for i in range(20)]  # 0..760ms
    windows = [(0.0, 280.0), (360.0, 720.0)]
    groups = segment_stream_by_timestamps(times, windows)
    assert groups[0] == [i for i, t in enumerate(times) if 0 <= t < 280]
    assert groups[1] == [i for i, t in enumerate(times) if 360 <= t < 720]
    gap = [i for i, t in enumerate(times) if 280 <= t < 360]
    assert gap
    assert not set(gap) & set(groups[0])
    assert not set(gap) & set(groups[1])
    empty = segment_stream_by_timestamps([], [(0, 100)])
    assert empty == [[]]
    assert segment_stream_by_timestamps([1, 2], []) == []


def test_save_passage_segments_flags_face_drop(tmp_path: Path):
    session = PassageSession("ps-test", "passage-v1")
    crop = np.full((96, 96), 80, dtype=np.uint8)
    for i in range(10):
        session.add_frame(i * 40, crop if i != 3 else None, face_in_frame=i != 3, mouth_ok=i != 3)
    paths = save_passage_segments(
        tmp_path,
        session,
        [{"id": "p001", "text": "hello there", "t_start_ms": 0, "t_end_ms": 400}],
    )
    assert len(paths) == 1
    meta = json.loads((paths[0] / "metadata.json").read_text())
    assert meta["audio"] is False
    assert meta["transcript"] == "hello there"
    assert meta["prompt_id"] == "p001"
    assert meta["passage_session"] == "ps-test"
    assert meta["frames"] == 9
    assert meta["face_drop"] is False


def test_passage_api_chunks_then_one_finish(monkeypatch, tmp_path):
    from silentspeech.vision.landmarks import LandmarkFrame
    from silentspeech.vision.roi import MouthRoi

    class FakeRunner:
        def __init__(self, settings=None):
            self.settings = settings

        def process_bgr(self, frame_bgr):
            roi = MouthRoi(10, 10, 50, 50, 0.35)
            return LandmarkFrame(
                np.zeros((478, 2), np.float32),
                roi,
                1.0,
                True,
                1.0,
                True,
                None,
                True,
            )

        def mouth_crop(self, frame_bgr, roi):
            return np.full((96, 96), 80, dtype=np.uint8)

        def status(self):
            return {"ready": True, "error": None}

    monkeypatch.setenv("SILENTSPEECH_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("silentspeech.api.app.FaceLandmarkRunner", FakeRunner)

    import base64
    import cv2

    img = np.zeros((80, 80, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    jpeg = base64.b64encode(buf).decode("ascii")

    client = TestClient(create_app())
    vis = client.get("/api/visemes")
    assert vis.status_code == 200
    passage = vis.json()["recording_passage"]
    assert passage["audio"] is False
    assert 8 * 60 <= passage["duration_sec"] <= 15 * 60

    start = client.post("/api/recording/session", json={"passage_id": passage["id"]})
    assert start.status_code == 200
    assert start.json()["audio"] is False
    sid = start.json()["session_id"]

    chunk1 = client.post(
        "/api/recording/chunk",
        json={
            "session_id": sid,
            "frames": [{"t_ms": i * 40, "image_b64": jpeg} for i in range(8)],
        },
    )
    assert chunk1.status_code == 200
    assert chunk1.json()["audio"] is False
    assert chunk1.json()["mouth_crop_b64"]
    assert chunk1.json()["face_in_frame"] is True

    chunk2 = client.post(
        "/api/recording/chunk",
        json={
            "session_id": sid,
            "frames": [{"t_ms": 400 + i * 40, "image_b64": jpeg} for i in range(8)],
        },
    )
    assert chunk2.status_code == 200

    rec_before = client.get("/api/recordings").json()["count"]
    finish = client.post(
        "/api/recording/finish",
        json={
            "session_id": sid,
            "sentences": [
                {"id": "p001", "text": "first sentence here", "t_start_ms": 0, "t_end_ms": 320},
                {"id": "p002", "text": "second sentence here", "t_start_ms": 400, "t_end_ms": 720},
            ],
            "aborted": False,
        },
    )
    assert finish.status_code == 200, finish.text
    body = finish.json()
    assert body["audio"] is False
    assert body["saved"] == 2
    rec_after = client.get("/api/recordings").json()
    assert rec_after["audio"] is False
    assert rec_after["count"] == rec_before + 2
    # One session + chunks + one finish — no per-sentence recording POST.
    ids = {x["prompt_id"] for x in rec_after["items"]}
    assert {"p001", "p002"}.issubset(ids)


def test_frontend_passage_default_and_live_mouth():
    js = APP_JS.read_text()
    html = INDEX.read_text()
    assert "audio: false" in js
    assert "audio: true" not in js
    assert "requestAnimationFrame" in js
    assert "drawLocalMouth" in js
    assert "acceptRoiJpeg" in js
    assert "/api/recording/chunk" in js
    assert "/api/recording/finish" in js
    assert "toggle-classic-cards" in html
    assert "passage-reader" in html
    assert "record-mouth-crop" in html
    assert 'id="toggle-classic-cards"' in html
    assert "Classic cards" in html
    assert "Start reading (Space)" in html
    # Default is continuous passage; classic is opt-in.
    assert "recordMode = \"passage\"" in js or "recordMode = 'passage'" in js
    assert "paintMouthLoop" in js
    assert "overlay-rec" in html
    assert "applyRoiFromFrame" in js
    assert "crop_mode" in js
    assert "h * 0.52" not in js
    assert "drawMouthOverlay" in js
    assert "mapNativeRectToDisplay" in js
    # Live inset must keep drawing even while capture is busy.
    assert "if (recordBusy) return;" in js
    assert js.count("paintMouthLoop") >= 2
