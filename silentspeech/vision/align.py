"""Auto-AVSR mouth alignment.

Matches mpc001/auto_avsr ``preparation/detectors/mediapipe/video_process.py``:
4 stable points (right eye, left eye, nose tip, mouth centre) → similarity
transform onto the 20-word mean face (256×256) → 96×96 mouth patch.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

from silentspeech.vision.roi import LEFT_EYE_IDX, RIGHT_EYE_IDX, _mean_xy, _to_pixel_xy

MEAN_FACE_PATH = Path(__file__).resolve().parent / "data" / "20words_mean_face.npy"

# Inner-lip centre (MediaPipe Face Mesh). BlazeFace keypoint 3 is the mouth centre.
MOUTH_CENTER_IDX = (13, 14, 0, 17)
NOSE_TIP_IDX = 1

TARGET_SIZE = (256, 256)
CROP_SIZE = 96
WINDOW_MARGIN = 12  # ±6 frames, Auto-AVSR default
STABLE_POINTS = (0, 1, 2, 3)


def load_mean_face(path: Path | None = None) -> np.ndarray:
    p = path or MEAN_FACE_PATH
    ref = np.load(p)
    if ref.shape != (68, 2):
        raise ValueError(f"mean face must be (68, 2), got {ref.shape}")
    return np.asarray(ref, dtype=np.float64)


def stable_reference(mean_face: np.ndarray | None = None) -> np.ndarray:
    """Right eye, left eye, nose, mouth centre in the 256×256 mean-face canvas."""
    ref = mean_face if mean_face is not None else load_mean_face()
    return np.vstack(
        [
            np.mean(ref[36:42], axis=0),
            np.mean(ref[42:48], axis=0),
            np.mean(ref[31:36], axis=0),
            np.mean(ref[48:68], axis=0),
        ]
    ).astype(np.float64)


def keypoints_from_mesh(
    landmarks_xy: np.ndarray,
    img_w: int,
    img_h: int,
) -> np.ndarray | None:
    """Map Face Landmarker mesh to Auto-AVSR's 4 BlazeFace-style points."""
    if landmarks_xy is None or landmarks_xy.size == 0:
        return None
    pts = _to_pixel_xy(landmarks_xy, img_w, img_h)
    needed = max(max(LEFT_EYE_IDX), max(RIGHT_EYE_IDX), max(MOUTH_CENTER_IDX), NOSE_TIP_IDX)
    if pts.shape[0] <= needed:
        return None
    right_eye = _mean_xy(pts, RIGHT_EYE_IDX)
    left_eye = _mean_xy(pts, LEFT_EYE_IDX)
    mouth = _mean_xy(pts, MOUTH_CENTER_IDX)
    if right_eye is None or left_eye is None or mouth is None:
        return None
    nose = pts[NOSE_TIP_IDX]
    return np.stack([right_eye, left_eye, nose, mouth], axis=0).astype(np.float64)


def linear_interpolate(landmarks: list[np.ndarray | None], start_idx: int, stop_idx: int) -> None:
    start = landmarks[start_idx]
    stop = landmarks[stop_idx]
    if start is None or stop is None:
        return
    delta = stop - start
    span = float(stop_idx - start_idx)
    for idx in range(1, stop_idx - start_idx):
        landmarks[start_idx + idx] = start + (idx / span) * delta


def interpolate_landmarks(landmarks: list[np.ndarray | None]) -> list[np.ndarray] | None:
    if not landmarks:
        return None
    filled: list[np.ndarray | None] = [None if lm is None else np.asarray(lm, dtype=np.float64) for lm in landmarks]
    valid = [i for i, lm in enumerate(filled) if lm is not None]
    if not valid:
        return None
    for a, b in zip(valid, valid[1:]):
        if b - a > 1:
            linear_interpolate(filled, a, b)
    first, last = valid[0], valid[-1]
    for i in range(0, first):
        filled[i] = filled[first]
    for i in range(last + 1, len(filled)):
        filled[i] = filled[last]
    if any(lm is None for lm in filled):
        return None
    return [np.asarray(lm, dtype=np.float64) for lm in filled]


def smooth_landmarks(landmarks: list[np.ndarray], frame_idx: int, window_margin: int = WINDOW_MARGIN) -> np.ndarray:
    margin = min(window_margin // 2, frame_idx, len(landmarks) - 1 - frame_idx)
    smoothed = np.mean(
        [landmarks[x] for x in range(frame_idx - margin, frame_idx + margin + 1)],
        axis=0,
    )
    smoothed = smoothed + landmarks[frame_idx].mean(axis=0) - smoothed.mean(axis=0)
    return smoothed


def estimate_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    import cv2

    matrix, _ = cv2.estimateAffinePartial2D(
        np.asarray(src, dtype=np.float64),
        np.asarray(dst, dtype=np.float64),
        method=cv2.LMEDS,
    )
    return matrix


def warp_frame(gray: np.ndarray, transform: np.ndarray, size: tuple[int, int] = TARGET_SIZE) -> np.ndarray:
    import cv2

    return cv2.warpAffine(
        gray,
        transform,
        dsize=(size[0], size[1]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    return pts @ transform[:, :2].T + transform[:, 2]


def cut_mouth_patch(
    aligned: np.ndarray,
    landmarks: np.ndarray,
    crop_size: int = CROP_SIZE,
    threshold: int = 5,
) -> np.ndarray | None:
    """Crop ``crop_size`` around the mouth centre (Auto-AVSR ``cut_patch``)."""
    import cv2

    half_h = crop_size // 2
    half_w = crop_size // 2
    mouth = landmarks[STABLE_POINTS[3] : STABLE_POINTS[3] + 1]
    center_x, center_y = np.mean(mouth, axis=0)
    if abs(center_y - aligned.shape[0] / 2) > half_h + threshold:
        return None
    if abs(center_x - aligned.shape[1] / 2) > half_w + threshold:
        return None
    y_min = int(round(np.clip(center_y - half_h, 0, aligned.shape[0])))
    y_max = int(round(np.clip(center_y + half_h, 0, aligned.shape[0])))
    x_min = int(round(np.clip(center_x - half_w, 0, aligned.shape[1])))
    x_max = int(round(np.clip(center_x + half_w, 0, aligned.shape[1])))
    patch = np.copy(aligned[y_min:y_max, x_min:x_max])
    if patch.size == 0:
        return None
    if patch.shape != (crop_size, crop_size):
        patch = cv2.resize(patch, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
    return patch.astype(np.uint8)


def align_mouth_96(
    frame_bgr: np.ndarray,
    keypoints: np.ndarray,
    reference: np.ndarray | None = None,
) -> np.ndarray | None:
    """Similarity-align one BGR frame and return a 96×96 grayscale mouth patch."""
    import cv2

    if frame_bgr is None or frame_bgr.size == 0 or keypoints is None:
        return None
    if frame_bgr.ndim == 3:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame_bgr
    dst = reference if reference is not None else stable_reference()
    transform = estimate_similarity(keypoints, dst)
    if transform is None:
        return None
    warped = warp_frame(gray, transform)
    warped_pts = transform_points(keypoints, transform)
    return cut_mouth_patch(warped, warped_pts)


def align_clip_96(
    frames_bgr: list[np.ndarray],
    landmarks_per_frame: list[np.ndarray | None],
    img_w: int | None = None,
    img_h: int | None = None,
) -> list[np.ndarray]:
    """Offline Auto-AVSR crop of a clip. Failed frames become zeros."""
    keys: list[np.ndarray | None] = []
    for frame, lm in zip(frames_bgr, landmarks_per_frame):
        h, w = frame.shape[:2]
        keys.append(keypoints_from_mesh(lm, img_w or w, img_h or h) if lm is not None else None)
    filled = interpolate_landmarks(keys)
    out: list[np.ndarray] = []
    if filled is None:
        return [np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.uint8) for _ in frames_bgr]
    ref = stable_reference()
    for i, frame in enumerate(frames_bgr):
        smoothed = smooth_landmarks(filled, i)
        patch = align_mouth_96(frame, smoothed, reference=ref)
        if patch is None:
            patch = np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.uint8)
        out.append(patch)
    return out


class LiveAligner:
    """Causal Auto-AVSR aligner for webcam frames.

    Offline Auto-AVSR smooths ±6 frames. Live uses a trailing 12-frame window
    so captions do not wait for future frames.
    """

    def __init__(self, history: int = WINDOW_MARGIN) -> None:
        self.history = max(1, int(history))
        self._keys: deque[np.ndarray] = deque(maxlen=self.history)
        self._last: np.ndarray | None = None
        self._reference = stable_reference()

    def reset(self) -> None:
        self._keys.clear()
        self._last = None

    def push(
        self,
        frame_bgr: np.ndarray,
        landmarks_xy: np.ndarray | None,
    ) -> np.ndarray | None:
        h, w = frame_bgr.shape[:2]
        key = keypoints_from_mesh(landmarks_xy, w, h) if landmarks_xy is not None else None
        if key is None:
            key = self._last
        if key is None:
            return None
        self._last = key
        self._keys.append(key)
        smoothed = np.mean(np.stack(list(self._keys), axis=0), axis=0)
        smoothed = smoothed + key.mean(axis=0) - smoothed.mean(axis=0)
        return align_mouth_96(frame_bgr, smoothed, reference=self._reference)
