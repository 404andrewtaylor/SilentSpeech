import numpy as np

from silentspeech.config import Settings
from silentspeech.vision.landmarks import select_mouth_roi
from silentspeech.vision.roi import (
    ROI_EMA_ALPHA,
    center_crop_88,
    ema_box,
    face_anchors,
    face_lower_third_roi,
    mouth_bbox_from_landmarks,
    normalize_avsr,
    smooth_mouth_roi,
    stable_lower_face_roi,
)


def _synthetic_face(w: int = 640, h: int = 480) -> np.ndarray:
    """478-point mesh with a plausible eye–nose–mouth–chin layout."""
    pts = np.zeros((478, 2), dtype=np.float32)
    pts[:, 0] = w * 0.5
    pts[:, 1] = h * 0.45
    pts[10] = [w * 0.5, h * 0.18]
    pts[152] = [w * 0.5, h * 0.78]
    pts[234] = [w * 0.28, h * 0.44]
    pts[454] = [w * 0.72, h * 0.44]
    pts[33] = [w * 0.38, h * 0.36]
    pts[133] = [w * 0.44, h * 0.36]
    pts[159] = [w * 0.41, h * 0.34]
    pts[145] = [w * 0.41, h * 0.38]
    pts[263] = [w * 0.62, h * 0.36]
    pts[362] = [w * 0.56, h * 0.36]
    pts[386] = [w * 0.59, h * 0.34]
    pts[374] = [w * 0.59, h * 0.38]
    pts[1] = [w * 0.5, h * 0.50]
    pts[2] = [w * 0.5, h * 0.54]
    pts[61] = [w * 0.42, h * 0.60]
    pts[291] = [w * 0.58, h * 0.60]
    pts[0] = [w * 0.5, h * 0.58]
    pts[17] = [w * 0.5, h * 0.66]
    pts[13] = [w * 0.5, h * 0.59]
    pts[14] = [w * 0.5, h * 0.64]
    ring = [
        (0.42, 0.60),
        (0.45, 0.58),
        (0.50, 0.57),
        (0.55, 0.58),
        (0.58, 0.60),
        (0.55, 0.64),
        (0.50, 0.66),
        (0.45, 0.64),
        (0.44, 0.61),
        (0.56, 0.61),
    ]
    for i, idx in enumerate(Settings().mouth_indices):
        mx, my = ring[i % len(ring)]
        pts[idx] = [w * mx, h * my]
    return pts


def test_mouth_bbox_padding():
    pts = np.zeros((478, 2), dtype=np.float32)
    for i in range(478):
        pts[i] = [0.5, 0.5]
    indices = tuple(range(61, 81))
    roi = mouth_bbox_from_landmarks(pts, indices, 640, 480, padding=0.35)
    assert roi is not None
    assert roi.width >= 1
    assert 0 <= roi.x0 < roi.x1 <= 640


def test_mouth_bbox_pixel_coords_not_rescaled():
    pts = np.zeros((478, 2), dtype=np.float32)
    pts[:, :] = [320, 240]
    for i, (x, y) in enumerate(((280, 300), (360, 300), (320, 280), (320, 330))):
        pts[[61, 291, 0, 17][i]] = [x, y]
    roi = mouth_bbox_from_landmarks(pts, (61, 291, 0, 17), 640, 480, padding=0.0)
    assert roi is not None
    cx = (roi.x0 + roi.x1) / 2
    cy = (roi.y0 + roi.y1) / 2
    assert abs(cx - 320) < 8
    assert abs(cy - 305) < 8


def test_face_lower_third_is_below_midface():
    pts = np.zeros((478, 2), dtype=np.float32)
    pts[:, 0] = np.linspace(100, 300, 478)
    pts[:, 1] = np.linspace(80, 400, 478)
    roi = face_lower_third_roi(pts, 640, 480)
    assert roi is not None
    cy = (roi.y0 + roi.y1) / 2
    assert cy > (80 + 400) / 2
    assert roi.y1 <= 480
    assert roi.x0 >= 0


def test_select_mouth_roi_uses_stable_lower_face():
    indices = Settings().mouth_indices
    pts = _synthetic_face()
    roi, mode = select_mouth_roi(pts, indices, 640, 480)
    assert mode == "lower_face"
    assert roi is not None
    cy = (roi.y0 + roi.y1) / 2
    eye_y = (pts[33][1] + pts[263][1]) / 2
    assert cy > eye_y + 20
    assert roi.y1 <= 480
    lip = mouth_bbox_from_landmarks(pts, indices, 640, 480, padding=0.0)
    assert lip is not None
    assert max(roi.width, roi.height) >= max(lip.width, lip.height) * 1.4


def test_stable_roi_ignores_lip_landmarks_on_an_eye():
    indices = Settings().mouth_indices
    pts = _synthetic_face()
    for i in indices:
        pts[i] = pts[33]
    roi, mode = select_mouth_roi(pts, indices, 640, 480)
    assert mode == "lower_face"
    assert roi is not None
    cy = (roi.y0 + roi.y1) / 2
    assert cy > float(pts[33][1]) + 30
    lip = mouth_bbox_from_landmarks(pts, indices, 640, 480, padding=0.0)
    assert lip is not None
    lip_cy = (lip.y0 + lip.y1) / 2
    assert abs(lip_cy - float(pts[33][1])) < 12


def test_face_anchors_eyes_and_nose():
    pts = _synthetic_face()
    anchors = face_anchors(pts, 640, 480)
    assert anchors is not None
    assert anchors["right_eye"][0] < anchors["left_eye"][0]
    assert anchors["nose"][1] > anchors["right_eye"][1]


def test_ema_box_does_not_snap_to_a_jump():
    prev = ema_box(None, 200.0, 300.0, 80.0)
    jumped = ema_box(prev, 400.0, 80.0, 80.0, alpha=ROI_EMA_ALPHA)
    assert abs(jumped[0] - 200.0) < abs(400.0 - 200.0) * 0.5
    assert abs(jumped[1] - 300.0) < abs(80.0 - 300.0) * 0.5
    from silentspeech.vision.roi import MouthRoi

    raw = MouthRoi(360, 40, 440, 120, 0.75)
    first, box0 = smooth_mouth_roi(None, MouthRoi(160, 260, 240, 340, 0.75), 640, 480)
    second, _ = smooth_mouth_roi(box0, raw, 640, 480)
    c0 = ((first.x0 + first.x1) / 2, (first.y0 + first.y1) / 2)
    c1 = ((second.x0 + second.x1) / 2, (second.y0 + second.y1) / 2)
    raw_c = (400.0, 80.0)
    assert abs(c1[0] - c0[0]) < abs(raw_c[0] - c0[0]) * 0.5
    assert abs(c1[1] - c0[1]) < abs(raw_c[1] - c0[1]) * 0.5


def test_stable_lower_face_roi_clamps_to_frame():
    pts = _synthetic_face()
    roi = stable_lower_face_roi(pts, 640, 480, Settings().mouth_indices)
    assert roi is not None
    assert 0 <= roi.x0 < roi.x1 <= 640
    assert 0 <= roi.y0 < roi.y1 <= 480


def test_center_crop_and_normalize():
    g = np.arange(96 * 96, dtype=np.uint8).reshape(96, 96)
    c = center_crop_88(g)
    assert c.shape == (88, 88)
    n = normalize_avsr(c)
    assert n.shape == (88, 88)
    assert n.dtype == np.float32