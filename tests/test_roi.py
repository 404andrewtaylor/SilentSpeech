import numpy as np

from silentspeech.config import Settings
from silentspeech.vision.landmarks import select_mouth_roi
from silentspeech.vision.roi import (
    center_crop_88,
    face_lower_third_roi,
    mouth_bbox_from_landmarks,
    normalize_avsr,
)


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


def test_select_mouth_roi_prefers_lips_then_lower_face():
    indices = Settings().mouth_indices
    pts = np.zeros((478, 2), dtype=np.float32)
    pts[:, 0] = 200
    pts[:, 1] = 160
    # Broad face hull
    pts[10] = [80, 40]
    pts[11] = [360, 40]
    pts[12] = [80, 400]
    pts[13] = [360, 400]
    # Tight lip cluster too small to pass mouth_ok — fallback
    for i in indices:
        pts[i] = [220, 310]
    roi, mode = select_mouth_roi(pts, indices, 640, 480)
    assert mode == "face_lower_third"
    assert roi is not None
    assert (roi.y0 + roi.y1) / 2 > 200

    # Spread lips around the mouth — lip mode wins
    lip_xy = [
        (180, 290),
        (260, 290),
        (170, 320),
        (270, 320),
        (200, 280),
        (240, 280),
        (200, 340),
        (240, 340),
    ]
    for i, (x, y) in zip(indices, lip_xy * 6):
        pts[i] = [x, y]
    roi, mode = select_mouth_roi(pts, indices, 640, 480)
    assert mode == "lips"
    assert roi is not None
    cy = (roi.y0 + roi.y1) / 2
    assert 260 < cy < 360


def test_center_crop_and_normalize():
    g = np.arange(96 * 96, dtype=np.uint8).reshape(96, 96)
    c = center_crop_88(g)
    assert c.shape == (88, 88)
    n = normalize_avsr(c)
    assert n.shape == (88, 88)
    assert n.dtype == np.float32