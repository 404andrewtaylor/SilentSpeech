import base64
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from silentspeech.api.app import create_app


def _blank_jpeg_b64() -> str:
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[:, :] = (40, 40, 40)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return base64.b64encode(buf).decode("ascii")


def test_health_and_calibration():
    client = TestClient(create_app())
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["audio"] is False
    r2 = client.get("/api/calibration")
    assert r2.status_code == 200
    r3 = client.post(
        "/api/calibration",
        json={
            "lighting": 0.9,
            "stability": 0.8,
            "mouth_visible": 0.8,
            "viseme_prompts": ["p1", "p2", "p3"],
        },
    )
    assert r3.status_code == 200
    assert r3.json()["passed"] is True


def test_frame_route():
    client = TestClient(create_app())
    r = client.post(
        "/api/frame",
        json={"image_b64": _blank_jpeg_b64(), "session_id": "test"},
    )
    assert r.status_code == 200
    body = r.json()
    assert "text" in body


def test_no_audio_in_frontend():
    js = (Path(__file__).resolve().parents[1] / "silentspeech" / "static" / "app.js").read_text()
    assert "audio: false" in js
    assert "audio: true" not in js


def test_recording_rejects_blank_frames():
    client = TestClient(create_app())
    frames = [_blank_jpeg_b64() for _ in range(8)]
    r = client.post(
        "/api/recording",
        json={"transcript": "hello", "frames_b64": frames, "prompt_id": "t"},
    )
    assert r.status_code == 400