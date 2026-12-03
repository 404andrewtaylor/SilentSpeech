from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MouthRoi:
    """Axis-aligned mouth crop in image coordinates."""

    x0: int
    y0: int
    x1: int
    y1: int
    padding: float

    @property
    def width(self) -> int:
        return max(1, self.x1 - self.x0)

    @property
    def height(self) -> int:
        return max(1, self.y1 - self.y0)

    def clip(self, img_w: int, img_h: int) -> MouthRoi:
        return MouthRoi(
            x0=max(0, self.x0),
            y0=max(0, self.y0),
            x1=min(img_w, self.x1),
            y1=min(img_h, self.y1),
            padding=self.padding,
        )


def _to_pixel_xy(landmarks_xy: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    pts = np.asarray(landmarks_xy[:, :2], dtype=np.float32)
    if pts.size == 0:
        return pts
    if pts[:, 0].max() <= 1.5 and pts[:, 1].max() <= 1.5:
        pts = pts.copy()
        pts[:, 0] *= img_w
        pts[:, 1] *= img_h
    return pts


def _square_roi(cx: float, cy: float, side: float, img_w: int, img_h: int, padding: float) -> MouthRoi:
    side = max(2.0, float(side))
    half = side / 2.0
    x0 = int(math.floor(cx - half))
    y0 = int(math.floor(cy - half))
    x1 = int(math.ceil(cx + half))
    y1 = int(math.ceil(cy + half))
    if x1 <= x0:
        x1 = x0 + max(2, int(side))
    if y1 <= y0:
        y1 = y0 + max(2, int(side))
    return MouthRoi(x0=x0, y0=y0, x1=x1, y1=y1, padding=padding).clip(img_w, img_h)


def mouth_bbox_from_landmarks(
    landmarks_xy: np.ndarray,
    mouth_indices: tuple[int, ...],
    img_w: int,
    img_h: int,
    padding: float = 0.35,
) -> MouthRoi | None:
    """Compute mouth ROI from normalized or pixel landmark coordinates."""
    if landmarks_xy.shape[0] <= max(mouth_indices):
        return None
    pts = _to_pixel_xy(landmarks_xy[list(mouth_indices)], img_w, img_h)
    if pts.size == 0:
        return None
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0
    w = xmax - xmin
    h = ymax - ymin
    side = max(w, h) * (1.0 + padding)
    return _square_roi(cx, cy, side, img_w, img_h, padding)


# MediaPipe Face Mesh / Face Landmarker (468 mesh; 478 includes irises).
# "Left/right" are the subject's own sides (unmirrored camera: subject's right
# is on the image left).
RIGHT_EYE_IDX = (33, 133, 159, 145)
LEFT_EYE_IDX = (263, 362, 386, 374)
NOSE_TIP_IDX = 1
NOSE_BOTTOM_IDX = 2
CHIN_IDX = 152
FOREHEAD_IDX = 10
RIGHT_TRAGUS_IDX = 234
LEFT_TRAGUS_IDX = 454

ROI_EMA_ALPHA = 0.32


def _mean_xy(pts: np.ndarray, indices: tuple[int, ...]) -> np.ndarray | None:
    n = pts.shape[0]
    use = [i for i in indices if i < n]
    if not use:
        return None
    return pts[use].mean(axis=0)


def face_anchors(
    landmarks_xy: np.ndarray,
    img_w: int,
    img_h: int,
) -> dict[str, list[float]] | None:
    """Eye and nose points in native frame pixels, for the overlay dots."""
    if landmarks_xy.size == 0:
        return None
    pts = _to_pixel_xy(landmarks_xy, img_w, img_h)
    if pts.shape[0] < 264:
        return None
    right_eye = _mean_xy(pts, RIGHT_EYE_IDX)
    left_eye = _mean_xy(pts, LEFT_EYE_IDX)
    if right_eye is None or left_eye is None:
        return None
    nose = pts[NOSE_TIP_IDX] if pts.shape[0] > NOSE_TIP_IDX else (right_eye + left_eye) / 2.0
    return {
        "right_eye": [float(right_eye[0]), float(right_eye[1])],
        "left_eye": [float(left_eye[0]), float(left_eye[1])],
        "nose": [float(nose[0]), float(nose[1])],
    }


def face_lower_third_roi(
    landmarks_xy: np.ndarray,
    img_w: int,
    img_h: int,
    padding: float = 0.2,
) -> MouthRoi | None:
    """Mouth stand-in: square around the lower ~45% of the full face hull."""
    if landmarks_xy.size == 0:
        return None
    pts = _to_pixel_xy(landmarks_xy, img_w, img_h)
    if pts.size == 0:
        return None
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    fw = xmax - xmin
    fh = ymax - ymin
    if fw < 8 or fh < 8:
        return None
    y0 = ymin + fh * 0.55
    y1 = ymax
    cx = (xmin + xmax) / 2.0
    cy = (y0 + y1) / 2.0
    side = max(fw * 0.55, y1 - y0) * (1.0 + padding)
    return _square_roi(cx, cy, side, img_w, img_h, padding)


def stable_lower_face_roi(
    landmarks_xy: np.ndarray,
    img_w: int,
    img_h: int,
    mouth_indices: tuple[int, ...] = (),
) -> MouthRoi | None:
    """Lower-face crop from a rigid eye–nose–ear–chin frame.

    Lip min/max jitters while talking and can jump to an eye if indices
    are wrong. Eyes, nose, tragus, and chin define a stable face frame;
    the mouth window sits on the eye-mid → chin line, sized ~1.5–2× a
    tight lip box (lips + nasolabial + a bit of chin).
    """
    if landmarks_xy.size == 0:
        return None
    pts = _to_pixel_xy(landmarks_xy, img_w, img_h)
    if pts.shape[0] <= CHIN_IDX:
        return None
    right_eye = _mean_xy(pts, RIGHT_EYE_IDX)
    left_eye = _mean_xy(pts, LEFT_EYE_IDX)
    if right_eye is None or left_eye is None:
        return None

    chin = pts[CHIN_IDX]
    nose_tip = pts[NOSE_TIP_IDX] if pts.shape[0] > NOSE_TIP_IDX else (right_eye + left_eye) / 2.0
    eye_mid = (right_eye + left_eye) / 2.0
    interocular = float(np.linalg.norm(left_eye - right_eye))

    tragus_span = 0.0
    if pts.shape[0] > LEFT_TRAGUS_IDX:
        tragus_span = float(np.linalg.norm(pts[LEFT_TRAGUS_IDX] - pts[RIGHT_TRAGUS_IDX]))
    face_h = 0.0
    if pts.shape[0] > FOREHEAD_IDX:
        face_h = float(np.linalg.norm(chin - pts[FOREHEAD_IDX]))
    nose_to_chin = float(np.linalg.norm(chin - nose_tip))

    scale = max(interocular, tragus_span * 0.45, face_h * 0.28)
    if scale < 8:
        return None

    # Standard proportions: mouth is ~60% of the way from the eye line to the chin.
    geometric = eye_mid + 0.62 * (chin - eye_mid)
    cx = float(geometric[0])
    cy = float(geometric[1])
    side = max(
        interocular * 1.75,
        nose_to_chin * 1.2,
        tragus_span * 0.5,
        face_h * 0.42,
    )

    if mouth_indices:
        lip = mouth_bbox_from_landmarks(landmarks_xy, mouth_indices, img_w, img_h, padding=0.0)
        if lip is not None:
            lcx = (lip.x0 + lip.x1) / 2.0
            lcy = (lip.y0 + lip.y1) / 2.0
            lip_side = float(max(lip.width, lip.height))
            if math.hypot(lcx - cx, lcy - cy) < 0.55 * max(side, 1.0) and lip_side >= 4:
                # Widen to ~1.75× the lip hull when lips agree with the face frame.
                # Do not pull the center toward the lips — that reintroduces jitter.
                side = max(side, lip_side * 1.75)

    return _square_roi(cx, cy, side, img_w, img_h, 0.75)


def ema_box(
    prev: tuple[float, float, float] | None,
    cx: float,
    cy: float,
    side: float,
    alpha: float = ROI_EMA_ALPHA,
) -> tuple[float, float, float]:
    """Exponential average of (center x, center y, side). ~5–7 frame time constant."""
    if prev is None:
        return (cx, cy, side)
    a = min(1.0, max(0.0, float(alpha)))
    keep = 1.0 - a
    return (
        a * cx + keep * prev[0],
        a * cy + keep * prev[1],
        a * side + keep * prev[2],
    )


def smooth_mouth_roi(
    prev: tuple[float, float, float] | None,
    roi: MouthRoi,
    img_w: int,
    img_h: int,
    alpha: float = ROI_EMA_ALPHA,
) -> tuple[MouthRoi, tuple[float, float, float]]:
    cx = (roi.x0 + roi.x1) / 2.0
    cy = (roi.y0 + roi.y1) / 2.0
    side = float(max(roi.width, roi.height))
    box = ema_box(prev, cx, cy, side, alpha)
    return _square_roi(box[0], box[1], box[2], img_w, img_h, roi.padding), box


def crop_mouth_gray(frame_bgr: np.ndarray, roi: MouthRoi, out_size: int) -> np.ndarray:
    import cv2

    patch = frame_bgr[roi.y0 : roi.y1, roi.x0 : roi.x1]
    if patch.size == 0:
        return np.zeros((out_size, out_size), dtype=np.uint8)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (out_size, out_size), interpolation=cv2.INTER_AREA)


def center_crop_88(mouth_96: np.ndarray) -> np.ndarray:
    """Center-crop 96x96 mouth patch to 88x88 for Auto-AVSR ONNX."""
    if mouth_96.shape != (96, 96):
        raise ValueError(f"expected 96x96, got {mouth_96.shape}")
    off = (96 - 88) // 2
    return mouth_96[off : off + 88, off : off + 88]


def normalize_avsr(gray88: np.ndarray) -> np.ndarray:
    """Match Auto-AVSR: /255 then (x - 0.421) / 0.165."""
    x = gray88.astype(np.float32) / 255.0
    return (x - 0.421) / 0.165