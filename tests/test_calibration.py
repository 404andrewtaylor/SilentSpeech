from silentspeech.calibration.scoring import mouth_visibility_from_roi, score_calibration
from silentspeech.calibration.store import CalibrationProfile, load_profile, save_profile
from pathlib import Path
import tempfile


def test_score_calibration_pass():
    prof, scores = score_calibration(0.8, 0.9, 0.7, ["p1", "p2", "p3"])
    assert prof.passed
    assert scores["lighting"] == 0.8


def test_mouth_visibility():
    assert mouth_visibility_from_roi(80, 80) >= 0.9
    assert mouth_visibility_from_roi(10, 10) == 0.0


def test_profile_roundtrip(tmp_path: Path):
    p = tmp_path / "profile.json"
    prof = CalibrationProfile(passed=True, camera_id="test")
    save_profile(prof, p)
    loaded = load_profile(p)
    assert loaded is not None
    assert loaded.passed
    assert loaded.camera_id == "test"