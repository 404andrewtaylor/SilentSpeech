from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from silentspeech.config import Settings, get_settings
from silentspeech.vision.roi import MouthRoi, crop_mouth_gray, mouth_bbox_from_landmarks


@dataclass
class LandmarkFrame:
    landmarks_xy: np.ndarray | None
    roi: MouthRoi | None
    stability: float
    face_in_frame: bool
    lighting_score: float


class FaceLandmarkRunner:
    """MediaPipe Face Landmarker wrapper (lazy init for headless tests)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._landmarker: Any = None
        self._prev_mouth_center: tuple[float, float] | None = None

    def _ensure(self) -> None:
        if self._landmarker is not None:
            return
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        model_path = Path(self._model_cache_path())
        if not model_path.is_file():
            self._fetch_model(model_path)
        base_options = python.BaseOptions(model_asset_path=str(model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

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
        try:
            self._ensure()
        except Exception:
            return LandmarkFrame(None, None, 0.0, False, 0.0)

        import cv2
        import mediapipe as mp

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if not result.face_landmarks:
            return LandmarkFrame(None, None, 0.0, False, self._lighting(frame_bgr))

        lm = result.face_landmarks[0]
        arr = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
        roi = mouth_bbox_from_landmarks(
            arr,
            self.settings.mouth_indices,
            w,
            h,
            padding=0.35,
        )
        stability = self._stability(roi, w, h)
        face_in = roi is not None and roi.width > 20 and roi.height > 20
        return LandmarkFrame(arr, roi, stability, face_in, self._lighting(frame_bgr))

    def mouth_crop(self, frame_bgr: np.ndarray, roi: MouthRoi) -> np.ndarray:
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