from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from silentspeech.config import Settings, get_settings
from silentspeech.vision.align import LiveAligner
from silentspeech.vision.roi import (
    MouthRoi,
    crop_mouth_gray,
    face_anchors,
    face_lower_third_roi,
    mouth_bbox_from_landmarks,
    smooth_mouth_roi,
    stable_lower_face_roi,
)

log = logging.getLogger(__name__)

# Mouth crop usability (face_in_frame does not use this).
MIN_MOUTH_SIDE_PX = 8


@dataclass
class LandmarkFrame:
    landmarks_xy: np.ndarray | None
    roi: MouthRoi | None
    stability: float
    face_in_frame: bool
    lighting_score: float
    detector_ready: bool = True
    detector_error: str | None = None
    mouth_ok: bool = False
    crop_mode: str | None = None  # "avsr_aligned" | "lower_face" | "lips" | "face_lower_third"
    aligned_crop: np.ndarray | None = None
    anchors: dict[str, list[float]] | None = None


def mouth_ok_from_roi(roi: MouthRoi | None, min_side: int = MIN_MOUTH_SIDE_PX) -> bool:
    if roi is None:
        return False
    return roi.width >= min_side and roi.height >= min_side


def select_mouth_roi(
    landmarks_xy: np.ndarray,
    mouth_indices: tuple[int, ...],
    img_w: int,
    img_h: int,
) -> tuple[MouthRoi | None, str | None]:
    """Stable lower-face window from the full landmark set; lip hull last."""
    stable = stable_lower_face_roi(landmarks_xy, img_w, img_h, mouth_indices)
    if mouth_ok_from_roi(stable):
        return stable, "lower_face"
    face = face_lower_third_roi(landmarks_xy, img_w, img_h)
    if mouth_ok_from_roi(face):
        return face, "face_lower_third"
    lip = mouth_bbox_from_landmarks(landmarks_xy, mouth_indices, img_w, img_h, padding=0.8)
    if mouth_ok_from_roi(lip):
        return lip, "lips"
    if stable is not None:
        return stable, "lower_face"
    if face is not None:
        return face, "face_lower_third"
    if lip is not None:
        return lip, "lips"
    return None, None


class FaceLandmarkRunner:
    """MediaPipe Face Landmarker wrapper (lazy init for headless tests)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._landmarker: Any = None
        self._prev_mouth_center: tuple[float, float] | None = None
        self._smooth_box: tuple[float, float, float] | None = None
        self._init_error: str | None = None
        self._lock = threading.Lock()
        self._aligner = LiveAligner()
        self._last_aligned: np.ndarray | None = None

    def status(self) -> dict[str, Any]:
        try:
            self._ensure()
        except Exception as exc:
            return {"ready": False, "error": str(exc)}
        return {"ready": self._landmarker is not None, "error": self._init_error}

    def _ensure(self) -> None:
        if self._landmarker is not None:
            return
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        model_path = Path(self._model_cache_path())
        if not model_path.is_file() or model_path.stat().st_size < 100_000:
            self._fetch_model(model_path)
        if not model_path.is_file() or model_path.stat().st_size < 100_000:
            raise FileNotFoundError(f"Face Landmarker model missing or too small: {model_path}")
        base_options = python.BaseOptions(model_asset_path=str(model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.2,
            min_face_presence_confidence=0.2,
            min_tracking_confidence=0.2,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._init_error = None

    @staticmethod
    def _model_cache_path() -> Path:
        base = Path.home() / ".cache" / "silentspeech"
        base.mkdir(parents=True, exist_ok=True)
        return base / "face_landmarker.task"

    @staticmethod
    def _fetch_model(dest: Path) -> None:
        import httpx

        url = (
            "https://storage.googleapis.com/mediapipe-models/"
            "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        )
        with httpx.Client(timeout=60.0, follow_redirects=True) as client:
            r = client.get(url)
            r.raise_for_status()
            dest.write_bytes(r.content)

    def process_bgr(self, frame_bgr: np.ndarray) -> LandmarkFrame:
        h, w = frame_bgr.shape[:2]
        lighting = self._lighting(frame_bgr)
        with self._lock:
            try:
                self._ensure()
            except Exception as exc:
                self._init_error = str(exc)
                log.exception("Face Landmarker failed to load")
                return LandmarkFrame(
                    None,
                    None,
                    0.0,
                    False,
                    lighting,
                    detector_ready=False,
                    detector_error=self._init_error,
                    mouth_ok=False,
                    crop_mode=None,
                )

            import cv2
            import mediapipe as mp

            rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect(mp_image)
            if not result.face_landmarks:
                self._smooth_box = None
                self._prev_mouth_center = None
                self._aligner.reset()
                self._last_aligned = None
                return LandmarkFrame(
                    None,
                    None,
                    0.0,
                    False,
                    lighting,
                    detector_ready=True,
                    detector_error=None,
                    mouth_ok=False,
                    crop_mode=None,
                )

            lm = result.face_landmarks[0]
            arr = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
            anchors = face_anchors(arr, w, h)
            roi, crop_mode = select_mouth_roi(arr, self.settings.mouth_indices, w, h)
            if roi is not None:
                roi, self._smooth_box = smooth_mouth_roi(self._smooth_box, roi, w, h)
            else:
                self._smooth_box = None
            aligned = self._aligner.push(frame_bgr, arr)
            self._last_aligned = aligned
            if aligned is not None:
                crop_mode = "avsr_aligned"
            stability = self._stability(roi, w, h)
            mouth_ok = aligned is not None or mouth_ok_from_roi(roi)
            # Face present if MediaPipe returned landmarks — do not require a 20px mouth.
            return LandmarkFrame(
                arr,
                roi,
                stability,
                True,
                lighting,
                detector_ready=True,
                detector_error=None,
                mouth_ok=mouth_ok,
                crop_mode=crop_mode,
                anchors=anchors,
                aligned_crop=aligned,
            )

    def mouth_crop(self, frame_bgr: np.ndarray, roi: MouthRoi) -> np.ndarray:
        if self._last_aligned is not None and self._last_aligned.shape == (
            self.settings.mouth_size,
            self.settings.mouth_size,
        ):
            return self._last_aligned
        return crop_mouth_gray(frame_bgr, roi, self.settings.mouth_size)

    def _stability(self, roi: MouthRoi | None, w: int, h: int) -> float:
        if roi is None:
            self._prev_mouth_center = None
            return 0.0
        cx = (roi.x0 + roi.x1) / 2.0
        cy = (roi.y0 + roi.y1) / 2.0
        if self._prev_mouth_center is None:
            self._prev_mouth_center = (cx, cy)
            return 1.0
        px, py = self._prev_mouth_center
        dist = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
        self._prev_mouth_center = (cx, cy)
        # Normalize by image diagonal
        diag = (w**2 + h**2) ** 0.5
        jitter = min(1.0, dist / (0.02 * diag))
        return max(0.0, 1.0 - jitter)

    @staticmethod
    def _lighting(frame_bgr: np.ndarray) -> float:
        import cv2

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        mean = float(gray.mean())
        # Penalize too dark or blown highlights
        if mean < 40 or mean > 220:
            return 0.2
        if 80 <= mean <= 180:
            return 1.0
        return 0.6
