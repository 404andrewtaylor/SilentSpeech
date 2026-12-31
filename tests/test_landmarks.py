from unittest.mock import MagicMock

import numpy as np

from silentspeech.data.recording import majority_mouth_required, mouth_frames_sufficient
from silentspeech.vision.landmarks import (
    MIN_MOUTH_SIDE_PX,
    FaceLandmarkRunner,
    LandmarkFrame,
    mouth_ok_from_roi,
)
from silentspeech.vision.roi import MouthRoi


def test_majority_mouth_required():
    assert majority_mouth_required(0) == 5
    assert majority_mouth_required(8) == 5
    assert majority_mouth_required(10) == 5
    assert majority_mouth_required(11) == 6
    assert majority_mouth_required(20) == 10
    assert majority_mouth_required(21) == 11


def test_mouth_frames_sufficient_majority_not_one_miss():
    # 1–2 misses on a normal take must still save
    assert mouth_frames_sufficient(80, 78) is True
    assert mouth_frames_sufficient(80, 40) is True
    assert mouth_frames_sufficient(80, 39) is False
    assert mouth_frames_sufficient(10, 5) is True
    assert mouth_frames_sufficient(10, 4) is False
    assert mouth_frames_sufficient(8, 0) is False


def test_mouth_ok_from_roi_tiny_still_ok_above_min():
    tiny = MouthRoi(x0=40, y0=36, x1=50, y1=47, padding=0.35)
    assert tiny.width == 10
    assert tiny.height == 11
    assert mouth_ok_from_roi(tiny) is True
    assert mouth_ok_from_roi(MouthRoi(1, 1, 4, 4, 0.35)) is False
    assert mouth_ok_from_roi(None) is False
    assert MIN_MOUTH_SIDE_PX < 20


def test_process_bgr_load_failure_is_not_no_face():
    runner = FaceLandmarkRunner()

    def boom() -> None:
        raise RuntimeError("model missing in test")

    runner._ensure = boom  # type: ignore[method-assign]
    frame = np.full((48, 64, 3), 80, dtype=np.uint8)
    lf = runner.process_bgr(frame)
    assert lf.detector_ready is False
    assert lf.face_in_frame is False
    assert lf.mouth_ok is False
    assert lf.detector_error
    assert "model missing" in lf.detector_error


def test_process_bgr_landmarks_count_as_face_even_if_mouth_tiny():
    runner = FaceLandmarkRunner()
    runner._ensure = lambda: None  # type: ignore[method-assign]
    lm = MagicMock()
    # 478 normalized landmarks; mouth cluster near center, very small span
    pts = []
    for i in range(478):
        p = MagicMock()
        p.x = 0.50
        p.y = 0.50
        pts.append(p)
    for i in (61, 291, 17, 0):
        pts[i].x = 0.51
        pts[i].y = 0.51
    result = MagicMock()
    result.face_landmarks = [pts]
    runner._landmarker = MagicMock()
    runner._landmarker.detect.return_value = result
    frame = np.full((80, 60, 3), 100, dtype=np.uint8)
    lf = runner.process_bgr(frame)
    assert lf.detector_ready is True
    assert lf.face_in_frame is True
    assert lf.landmarks_xy is not None
    assert isinstance(lf, LandmarkFrame)
    assert lf.crop_mode in (None, "lips", "face_lower_third", "lower_face", "avsr_aligned")
