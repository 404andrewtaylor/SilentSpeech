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