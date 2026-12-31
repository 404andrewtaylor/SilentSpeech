import numpy as np

from silentspeech.config import Settings
from silentspeech.vision.align import (
    align_mouth_96,
    keypoints_from_mesh,
    load_mean_face,
    smooth_landmarks,
    stable_reference,
)


def _synthetic_face(w: int = 640, h: int = 480) -> np.ndarray:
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
    for i, idx in enumerate(Settings().mouth_indices):
        pts[idx] = [w * (0.42 + 0.16 * ((i % 5) / 4.0)), h * (0.58 + 0.08 * ((i % 3) / 2.0))]
    return pts


def test_mean_face_and_stable_reference():
    ref = load_mean_face()
    assert ref.shape == (68, 2)
    stable = stable_reference(ref)
    assert stable.shape == (4, 2)
    # Mouth sits below the eyes on the canonical canvas.
    assert stable[3, 1] > stable[0, 1]
    assert stable[1, 0] > stable[0, 0]


def test_keypoints_from_synthetic_mesh():
    pts = _synthetic_face()
    keys = keypoints_from_mesh(pts, 640, 480)
    assert keys is not None
    assert keys.shape == (4, 2)
    assert keys[1, 0] > keys[0, 0]
    assert keys[3, 1] > keys[2, 1]


def test_align_mouth_96_on_synthetic_frame():
    pts = _synthetic_face()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[200:340, 220:420] = 180
    keys = keypoints_from_mesh(pts, 640, 480)
    patch = align_mouth_96(frame, keys)
    assert patch is not None
    assert patch.shape == (96, 96)
    assert patch.dtype == np.uint8


def test_smooth_landmarks_recenters_on_current():
    a = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    b = a + 10.0
    seq = [a, b, a]
    sm = smooth_landmarks(seq, 1, window_margin=2)
    assert sm.shape == (4, 2)
    # Recentre so the smoothed cloud stays on the current frame mean.
    assert abs(float(sm.mean(axis=0)[0] - b.mean(axis=0)[0])) < 1e-6
