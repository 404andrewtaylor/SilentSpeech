from __future__ import annotations

import base64
import json
import logging
import uuid
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from silentspeech.calibration.scoring import mouth_visibility_from_roi, score_calibration
from silentspeech.calibration.store import CalibrationProfile, load_profile, save_profile
from silentspeech.config import get_settings
from silentspeech.data.passage import passage_payload
from silentspeech.data.recording import (
    PassageSession,
    capture_duration_sec,
    list_recording_index,
    majority_mouth_required,
    mouth_frames_sufficient,
    save_passage_segments,
    save_recording_sample,
)
from silentspeech.inference.streaming import StreamingDecoder
from silentspeech.inference.vsr_adapter import adapter_use_live
from silentspeech.vision.landmarks import FaceLandmarkRunner, LandmarkFrame
from silentspeech.vision.roi import MouthRoi


class CalibrationUpdate(BaseModel):
    lighting: float = 0.0
    stability: float = 0.0
    mouth_visible: float = 0.0
    viseme_prompts: list[str] = Field(default_factory=list)
    camera_id: str = "default"


class FramePayload(BaseModel):
    image_b64: str
    session_id: str = "default"
    lm: str = ""
    engine: str = ""


class RecordingPayload(BaseModel):
    transcript: str
    frames_b64: list[str] = Field(default_factory=list)
    prompt_id: str | None = None


class PassageStartIn(BaseModel):
    passage_id: str = "passage-v1"


class PassageFrameIn(BaseModel):
    t_ms: float
    image_b64: str


class PassageChunkIn(BaseModel):
    session_id: str
    frames: list[PassageFrameIn] = Field(default_factory=list)


class PassageSentenceWindow(BaseModel):
    id: str
    text: str
    t_start_ms: float
    t_end_ms: float


class PassageFinishIn(BaseModel):
    session_id: str
    sentences: list[PassageSentenceWindow] = Field(default_factory=list)
    aborted: bool = False


def create_app() -> FastAPI:
    settings = get_settings()
    static_dir = Path(__file__).resolve().parent.parent / "static"
    app = FastAPI(title="SilentSpeech", description="Visual-only lip reading")
    landmarks = FaceLandmarkRunner(settings)
    sessions: dict[str, StreamingDecoder] = {}
    passage_sessions: dict[str, PassageSession] = {}

    @app.get("/health")
    def health() -> dict[str, Any]:
        vision = landmarks.status()
        onnx = settings.onnx_model.is_file()
        adapter_live = bool(settings.vsr_adapter.is_file() and adapter_use_live(settings.vsr_adapter))
        mix_available = settings.mix_checkpoint.is_file()
        if onnx:
            live_engine = "onnx_vsr_adapter" if adapter_live else "onnx_vsr"
        elif settings.user_checkpoint.is_file():
            live_engine = "lip_ctc"
        else:
            live_engine = "lip_ctc_untrained"
        return {
            "status": "ok",
            "audio": False,
            "onnx_model": onnx,
            "user_checkpoint": settings.user_checkpoint.is_file(),
            "vsr_adapter": settings.vsr_adapter.is_file(),
            "vsr_adapter_live": adapter_live,
            "mix_checkpoint": mix_available,
            "live_engine": live_engine,
            "face_landmarker": vision["ready"],
            "face_landmarker_error": vision["error"],
            "window_frames": settings.window_frames,
            "stride_frames": settings.stride_frames,
            "crop": "avsr_aligned",
            "fps": settings.fps,
            "lm": settings.lm or "",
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
        data["recording_passage"] = passage_payload()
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

    def _decoder_for(session_id: str, engine_name: str = "") -> StreamingDecoder:
        want_mix = (engine_name or "").strip().lower() == "mix"
        dec = sessions.get(session_id)
        if dec is None or bool(getattr(dec, "use_mix", False)) != want_mix:
            dec = StreamingDecoder(settings, use_mix=want_mix)
            sessions[session_id] = dec
        return dec

    @app.post("/api/session/{session_id}/reset")
    def reset_session(session_id: str) -> dict[str, str]:
        if session_id in sessions:
            sessions[session_id].reset()
        else:
            sessions[session_id] = StreamingDecoder(settings)
            sessions[session_id].reset()
        return {"status": "reset"}

    def _roi_dict(roi: MouthRoi | None) -> dict[str, int] | None:
        if roi is None:
            return None
        return {"x0": roi.x0, "y0": roi.y0, "x1": roi.x1, "y1": roi.y1}

    def _frame_payload(lf: LandmarkFrame, frame: np.ndarray, mouth_b64: str | None, mouth_vis: float, text: str, conf: float) -> dict[str, Any]:
        h, w = frame.shape[:2]
        return {
            "face_in_frame": lf.face_in_frame,
            "mouth_ok": lf.mouth_ok,
            "detector_ready": lf.detector_ready,
            "detector_error": lf.detector_error,
            "crop_mode": lf.crop_mode,
            "roi": _roi_dict(lf.roi),
            "anchors": lf.anchors,
            "frame_width": int(w),
            "frame_height": int(h),
            "lighting_score": lf.lighting_score,
            "stability": lf.stability,
            "mouth_visible": mouth_vis,
            "mouth_crop_b64": mouth_b64,
            "text": text,
            "confidence": conf,
        }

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
        crop = None
        if lf.aligned_crop is not None:
            crop = lf.aligned_crop
        elif lf.roi is not None:
            crop = landmarks.mouth_crop(frame, lf.roi)
        if crop is not None:
            if lf.roi is not None:
                mouth_vis = mouth_visibility_from_roi(lf.roi.width, lf.roi.height)
            _, buf = cv2.imencode(".jpg", crop)
            mouth_b64 = base64.b64encode(buf).decode("ascii")
        text, conf = "", 0.0
        # Record preview / calibrate only need the crop. Live decode must not 500 the ROI.
        if body.session_id not in ("record-preview", "calibrate") and crop is not None:
            try:
                dec = _decoder_for(body.session_id, body.engine)
                dec.push_frame(crop)
                text, conf, _ = dec.decode_step(lm=body.lm)
            except Exception:
                log.exception("VSR decode failed; returning mouth crop anyway")
        return _frame_payload(lf, frame, mouth_b64, mouth_vis, text, conf)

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
            if not lf.mouth_ok:
                continue
            crop = lf.aligned_crop
            if crop is None and lf.roi is not None:
                crop = landmarks.mouth_crop(frame, lf.roi)
            if crop is None:
                continue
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

    def _decode_jpeg(image_b64: str) -> np.ndarray | None:
        raw = base64.b64decode(image_b64.split(",")[-1])
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame

    def _mouth_jpeg_b64(crop: np.ndarray | None) -> str | None:
        if crop is None:
            return None
        _, buf = cv2.imencode(".jpg", crop)
        return base64.b64encode(buf).decode("ascii")

    @app.post("/api/recording/session")
    def start_passage_session(body: PassageStartIn) -> dict[str, Any]:
        sid = "ps-" + uuid.uuid4().hex[:12]
        passage_sessions[sid] = PassageSession(sid, body.passage_id)
        return {
            "session_id": sid,
            "passage_id": body.passage_id,
            "audio": False,
            "video_only": True,
        }

    @app.post("/api/recording/chunk")
    def ingest_passage_chunk(body: PassageChunkIn) -> dict[str, Any]:
        session = passage_sessions.get(body.session_id)
        if session is None:
            raise HTTPException(404, {"code": "session_missing", "message": "Unknown passage session"})
        n_in = 0
        last_lf: LandmarkFrame | None = None
        last_frame: np.ndarray | None = None
        for item in body.frames:
            frame = _decode_jpeg(item.image_b64)
            if frame is None:
                continue
            n_in += 1
            lf = landmarks.process_bgr(frame)
            last_lf = lf
            last_frame = frame
            crop = None
            if lf.mouth_ok:
                crop = lf.aligned_crop
                if crop is None and lf.roi is not None:
                    crop = landmarks.mouth_crop(frame, lf.roi)
                if crop is None or crop.ndim != 2 or crop.shape != (settings.mouth_size, settings.mouth_size):
                    crop = None
            session.add_frame(item.t_ms, crop, lf.face_in_frame, lf.mouth_ok and crop is not None)
        fh, fw = (last_frame.shape[0], last_frame.shape[1]) if last_frame is not None else (0, 0)
        return {
            "received": n_in,
            "stream_frames": len(session),
            "mouth_crop_b64": _mouth_jpeg_b64(session.last_crop),
            "face_in_frame": session.last_face_ok,
            "mouth_ok": session.last_mouth_ok,
            "crop_mode": None if last_lf is None else last_lf.crop_mode,
            "roi": None if last_lf is None else _roi_dict(last_lf.roi),
            "anchors": None if last_lf is None else last_lf.anchors,
            "frame_width": int(fw),
            "frame_height": int(fh),
            "detector_ready": True if last_lf is None else last_lf.detector_ready,
            "audio": False,
            "video_only": True,
        }

    @app.post("/api/recording/finish")
    def finish_passage_session(body: PassageFinishIn) -> dict[str, Any]:
        session = passage_sessions.get(body.session_id)
        if session is None:
            raise HTTPException(404, {"code": "session_missing", "message": "Unknown passage session"})
        sentences = [s.model_dump() for s in body.sentences]
        paths = save_passage_segments(settings.data_dir, session, sentences)
        passage_sessions.pop(body.session_id, None)
        return {
            "saved": len(paths),
            "samples": [str(p) for p in paths],
            "stream_frames": len(session),
            "aborted": body.aborted,
            "audio": False,
            "video_only": True,
            "message": "Session complete — tell the chat you are done.",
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
                    dec = _decoder_for(session_id, payload.engine)
                    raw = base64.b64decode(payload.image_b64.split(",")[-1])
                    arr = np.frombuffer(raw, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        lf = landmarks.process_bgr(frame)
                        crop = lf.aligned_crop
                        if crop is None and lf.roi is not None:
                            crop = landmarks.mouth_crop(frame, lf.roi)
                        if crop is not None:
                            try:
                                dec.push_frame(crop)
                                text, conf, _ = dec.decode_step(lm=payload.lm)
                            except Exception:
                                log.exception("VSR decode failed on websocket")
                                text, conf = "", 0.0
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