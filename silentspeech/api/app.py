from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from silentspeech.calibration.scoring import mouth_visibility_from_roi, score_calibration
from silentspeech.calibration.store import CalibrationProfile, load_profile, save_profile
from silentspeech.config import get_settings
from silentspeech.data.recording import (
    capture_duration_sec,
    list_recording_index,
    majority_mouth_required,
    mouth_frames_sufficient,
    save_recording_sample,
)
from silentspeech.inference.streaming import StreamingDecoder
from silentspeech.vision.landmarks import FaceLandmarkRunner


class CalibrationUpdate(BaseModel):
    lighting: float = 0.0
    stability: float = 0.0
    mouth_visible: float = 0.0
    viseme_prompts: list[str] = Field(default_factory=list)
    camera_id: str = "default"


class FramePayload(BaseModel):
    image_b64: str
    session_id: str = "default"


class RecordingPayload(BaseModel):
    transcript: str
    frames_b64: list[str] = Field(default_factory=list)
    prompt_id: str | None = None


def create_app() -> FastAPI:
    settings = get_settings()
    static_dir = Path(__file__).resolve().parent.parent / "static"
    app = FastAPI(title="SilentSpeech", description="Visual-only lip reading")
    landmarks = FaceLandmarkRunner(settings)
    sessions: dict[str, StreamingDecoder] = {}

    @app.get("/health")
    def health() -> dict[str, Any]:
        vision = landmarks.status()
        return {
            "status": "ok",
            "audio": False,
            "onnx_model": settings.onnx_model.is_file(),
            "user_checkpoint": settings.user_checkpoint.is_file(),
            "face_landmarker": vision["ready"],
            "face_landmarker_error": vision["error"],
        }

    @app.get("/api/calibration")
    def get_calibration() -> dict[str, Any]:
        prof = load_profile()
        if prof is None:
            return {"profile": None}
        return {"profile": prof.model_dump()}

    @app.post("/api/calibration")
    def post_calibration(body: CalibrationUpdate) -> dict[str, Any]:
        profile, scores = score_calibration(
            body.lighting,
            body.stability,
            body.mouth_visible,
            body.viseme_prompts,
        )
        profile.camera_id = body.camera_id
        save_profile(profile)
        return {"scores": scores, "passed": profile.passed, "profile": profile.model_dump()}

    @app.get("/api/visemes")
    def visemes() -> dict[str, Any]:
        p = Path(__file__).resolve().parent.parent / "data" / "visemes.json"
        data = json.loads(p.read_text())
        prompts = data.get("recording_prompts") or [
            {"id": f"rec-{i}", "text": t, "category": "sentence"}
            for i, t in enumerate(data.get("recording_sentences") or [])
        ]
        for item in prompts:
            item["duration_sec"] = capture_duration_sec(str(item.get("text") or ""))
        data["recording_prompts"] = prompts
        data["recording_sentences"] = [str(x.get("text") or "") for x in prompts]
        return data

    @app.get("/api/recordings")
    def recordings() -> dict[str, Any]:
        items = list_recording_index(settings.data_dir)
        return {
            "items": items,
            "count": len(items),
            "audio": False,
            "video_only": True,
        }

    @app.get("/api/session/{session_id}")
    def get_session(session_id: str) -> dict[str, Any]:
        dec = sessions.get(session_id)
        if dec is None:
            return {"active": False, "text": "", "confidence": 0.0}
        return {
            "active": True,
            "text": dec.last_text,
            "confidence": dec.last_confidence,
        }

    @app.post("/api/session/{session_id}/reset")
    def reset_session(session_id: str) -> dict[str, str]:
        if session_id in sessions:
            sessions[session_id].reset()
        else:
            sessions[session_id] = StreamingDecoder(settings)
            sessions[session_id].reset()
        return {"status": "reset"}

    @app.post("/api/frame")
    def ingest_frame(body: FramePayload) -> dict[str, Any]:
        raw = base64.b64decode(body.image_b64.split(",")[-1])
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(400, "invalid image")
        lf = landmarks.process_bgr(frame)
        mouth_b64 = None
        mouth_vis = 0.0
        if lf.roi is not None:
            mouth_vis = mouth_visibility_from_roi(lf.roi.width, lf.roi.height)
            crop = landmarks.mouth_crop(frame, lf.roi)
            _, buf = cv2.imencode(".jpg", crop)
            mouth_b64 = base64.b64encode(buf).decode("ascii")
        dec = sessions.setdefault(body.session_id, StreamingDecoder(settings))
        if lf.roi is not None:
            crop = landmarks.mouth_crop(frame, lf.roi)
            dec.push_frame(crop)
            text, conf, _ = dec.decode_step()
        else:
            text, conf = "", 0.0
        return {
            "face_in_frame": lf.face_in_frame,
            "mouth_ok": lf.mouth_ok,
            "detector_ready": lf.detector_ready,
            "detector_error": lf.detector_error,
            "lighting_score": lf.lighting_score,
            "stability": lf.stability,
            "mouth_visible": mouth_vis,
            "mouth_crop_b64": mouth_b64,
            "text": text,
            "confidence": conf,
        }

    @app.post("/api/recording")
    def save_recording(body: RecordingPayload) -> dict[str, Any]:
        mouths: list[np.ndarray] = []
        n_decoded = 0
        detector_error: str | None = None
        detector_ready = True
        for b64 in body.frames_b64:
            raw = base64.b64decode(b64.split(",")[-1])
            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue
            n_decoded += 1
            lf = landmarks.process_bgr(frame)
            if not lf.detector_ready:
                detector_ready = False
                detector_error = lf.detector_error
            if lf.roi is None or not lf.mouth_ok:
                continue
            crop = landmarks.mouth_crop(frame, lf.roi)
            if crop.ndim != 2 or crop.shape != (settings.mouth_size, settings.mouth_size):
                continue
            mouths.append(crop)
        n_in = len(body.frames_b64)
        n_mouths = len(mouths)
        needed = majority_mouth_required(n_in)
        if not detector_ready and n_mouths == 0:
            raise HTTPException(
                503,
                {
                    "code": "detector_unavailable",
                    "message": detector_error
                    or "Face detector failed to load — not a camera problem",
                    "frames_in": n_in,
                    "decoded": n_decoded,
                    "mouth_frames": n_mouths,
                },
            )
        if n_decoded == 0:
            raise HTTPException(
                400,
                {
                    "code": "invalid_frames",
                    "message": "No camera frames decoded — camera may be off",
                    "frames_in": n_in,
                    "decoded": n_decoded,
                    "mouth_frames": n_mouths,
                },
            )
        if not mouth_frames_sufficient(n_in, n_mouths):
            raise HTTPException(
                400,
                {
                    "code": "face_missing",
                    "message": (
                        f"Almost no usable mouth crop ({n_mouths}/{n_in} frames, "
                        f"need {needed}). Look at the camera and retry this same prompt."
                    ),
                    "frames_in": n_in,
                    "decoded": n_decoded,
                    "mouth_frames": n_mouths,
                    "needed": needed,
                },
            )
        path = save_recording_sample(settings.data_dir, body.transcript, mouths, body.prompt_id)
        return {
            "saved": str(path),
            "frames": n_mouths,
            "frames_in": n_in,
            "video_only": True,
            "audio": False,
        }

    @app.websocket("/ws/live/{session_id}")
    async def live_ws(websocket: WebSocket, session_id: str) -> None:
        await websocket.accept()
        dec = sessions.setdefault(session_id, StreamingDecoder(settings))
        try:
            while True:
                msg = await websocket.receive_json()
                if msg.get("type") == "frame":
                    payload = FramePayload.model_validate(msg)
                    raw = base64.b64decode(payload.image_b64.split(",")[-1])
                    arr = np.frombuffer(raw, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None and landmarks.process_bgr(frame).roi is not None:
                        lf = landmarks.process_bgr(frame)
                        if lf.roi:
                            crop = landmarks.mouth_crop(frame, lf.roi)
                            dec.push_frame(crop)
                            text, conf, _ = dec.decode_step()
                            await websocket.send_json({"text": text, "confidence": conf})
                elif msg.get("type") == "reset":
                    dec.reset()
                    await websocket.send_json({"status": "reset"})
        except WebSocketDisconnect:
            pass

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    app.mount("/static", StaticFiles(directory=static_dir), name="static")
    return app