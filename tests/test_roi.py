import numpy as np

from silentspeech.vision.roi import center_crop_88, mouth_bbox_from_landmarks, normalize_avsr


def test_mouth_bbox_padding():
    pts = np.zeros((478, 2), dtype=np.float32)
    for i in range(478):
        pts[i] = [0.5, 0.5]
    indices = tuple(range(61, 81))
    roi = mouth_bbox_from_landmarks(pts, indices, 640, 480, padding=0.35)
    assert roi is not None
    assert roi.width >= 1
    assert 0 <= roi.x0 < roi.x1 <= 640


def test_center_crop_and_normalize():
    g = np.arange(96 * 96, dtype=np.uint8).reshape(96, 96)
    c = center_crop_88(g)
    assert c.shape == (88, 88)
    n = normalize_avsr(c)
    assert n.shape == (88, 88)
    assert n.dtype == np.float32