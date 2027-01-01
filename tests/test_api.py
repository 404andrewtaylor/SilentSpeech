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
    assert data["window_frames"] == 100
    assert data["stride_frames"] == 12
    assert data["crop"] == "avsr_aligned"
    assert data["audio"] is False
    assert data["live_engine"] in {"onnx_vsr", "onnx_vsr_adapter", "lip_ctc", "lip_ctc_untrained"}
    if Path("models/pretrained/lipread_ctc.int8.onnx").is_file():
        assert data["live_engine"].startswith("onnx_vsr")
    html = (Path(__file__).resolve().parents[1] / "silentspeech" / "static" / "index.html").read_text()
    assert 'id="toggle-mix-engine"' in html
    assert 'id="toggle-mix-engine" checked' not in html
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
    assert "detector_ready" in body
    assert "mouth_ok" in body
    assert "face_in_frame" in body
    assert body["face_in_frame"] is False
    assert body["mouth_ok"] is False
    assert body["roi"] is None
    assert body["crop_mode"] is None


def test_no_audio_in_frontend():
    js = (Path(__file__).resolve().parents[1] / "silentspeech" / "static" / "app.js").read_text()
    assert "audio: false" in js
    assert "audio: true" not in js
    assert "FRAME_MS" in js
    html = (Path(__file__).resolve().parents[1] / "silentspeech" / "static" / "index.html").read_text()
    assert "Live read" in html


def test_recording_rejects_blank_frames():
    client = TestClient(create_app())
    frames = [_blank_jpeg_b64() for _ in range(8)]
    r = client.post(
        "/api/recording",
        json={"transcript": "hello", "frames_b64": frames, "prompt_id": "t"},
    )
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert detail["code"] == "face_missing"
    assert detail["mouth_frames"] == 0


def test_recording_saves_majority_mouth_frames(monkeypatch, tmp_path):
    from silentspeech.vision.landmarks import LandmarkFrame
    from silentspeech.vision.roi import MouthRoi

    class FakeRunner:
        def __init__(self, settings=None):
            self.settings = settings
            self.n = 0

        def process_bgr(self, frame_bgr):
            self.n += 1
            # 2 misses out of 10 — must still save
            if self.n in (3, 8):
                return LandmarkFrame(None, None, 0.0, False, 0.6, True, None, False)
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
    client = TestClient(create_app())
    frames = [_blank_jpeg_b64() for _ in range(10)]
    r = client.post(
        "/api/recording",
        json={"transcript": "hello", "frames_b64": frames, "prompt_id": "t-maj"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["frames"] == 8
    assert body["audio"] is False
    saved = list(tmp_path.iterdir())
    assert saved


def test_recording_rejects_when_almost_no_mouths(monkeypatch, tmp_path):
    from silentspeech.vision.landmarks import LandmarkFrame
    from silentspeech.vision.roi import MouthRoi

    class FakeRunner:
        def __init__(self, settings=None):
            self.settings = settings
            self.n = 0

        def process_bgr(self, frame_bgr):
            self.n += 1
            if self.n == 1:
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
            return LandmarkFrame(None, None, 0.0, False, 0.6, True, None, False)

        def mouth_crop(self, frame_bgr, roi):
            return np.full((96, 96), 80, dtype=np.uint8)

        def status(self):
            return {"ready": True, "error": None}

    monkeypatch.setenv("SILENTSPEECH_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("silentspeech.api.app.FaceLandmarkRunner", FakeRunner)
    client = TestClient(create_app())
    frames = [_blank_jpeg_b64() for _ in range(10)]
    r = client.post(
        "/api/recording",
        json={"transcript": "hello", "frames_b64": frames, "prompt_id": "t-few"},
    )
    assert r.status_code == 400
    assert r.json()["detail"]["mouth_frames"] == 1
    assert list(tmp_path.iterdir()) == []


def test_recording_detector_failure_is_not_face_missing(monkeypatch, tmp_path):
    from silentspeech.vision.landmarks import LandmarkFrame

    class FakeRunner:
        def __init__(self, settings=None):
            self.settings = settings

        def process_bgr(self, frame_bgr):
            return LandmarkFrame(
                None,
                None,
                0.0,
                False,
                0.6,
                False,
                "MediaPipe model missing in test",
                False,
            )

        def mouth_crop(self, frame_bgr, roi):
            return np.zeros((96, 96), dtype=np.uint8)

        def status(self):
            return {"ready": False, "error": "MediaPipe model missing in test"}

    monkeypatch.setenv("SILENTSPEECH_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("silentspeech.api.app.FaceLandmarkRunner", FakeRunner)
    client = TestClient(create_app())
    frames = [_blank_jpeg_b64() for _ in range(8)]
    r = client.post(
        "/api/recording",
        json={"transcript": "hello", "frames_b64": frames, "prompt_id": "t-det"},
    )
    assert r.status_code == 503
    detail = r.json()["detail"]
    assert detail["code"] == "detector_unavailable"
    assert "MediaPipe" in detail["message"]


def test_frame_returns_roi_when_decode_explodes(monkeypatch):
    from silentspeech.vision.landmarks import LandmarkFrame
    from silentspeech.vision.roi import MouthRoi

    class FakeRunner:
        def __init__(self, settings=None):
            self.settings = settings

        def process_bgr(self, frame_bgr):
            roi = MouthRoi(20, 40, 80, 100, 0.35)
            return LandmarkFrame(
                np.zeros((478, 2), np.float32),
                roi,
                1.0,
                True,
                1.0,
                True,
                None,
                True,
                "lips",
            )

        def mouth_crop(self, frame_bgr, roi):
            return np.full((96, 96), 80, dtype=np.uint8)

        def status(self):
            return {"ready": True, "error": None}

    monkeypatch.setattr("silentspeech.api.app.FaceLandmarkRunner", FakeRunner)

    def boom(self):
        raise RuntimeError("tokens.json list exploded")

    monkeypatch.setattr("silentspeech.inference.streaming.StreamingDecoder.decode_step", boom)
    client = TestClient(create_app())
    r = client.post(
        "/api/frame",
        json={"image_b64": _blank_jpeg_b64(), "session_id": "live-test"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["face_in_frame"] is True
    assert body["mouth_ok"] is True
    assert body["crop_mode"] == "lips"
    assert body["roi"] == {"x0": 20, "y0": 40, "x1": 80, "y1": 100}
    assert body["mouth_crop_b64"]