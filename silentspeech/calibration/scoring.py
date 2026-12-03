from __future__ import annotations

from silentspeech.calibration.store import CalibrationProfile


def score_calibration(
    lighting: float,
    stability: float,
    mouth_visible: float,
    viseme_done: list[str],
    required_visemes: int = 3,
) -> tuple[CalibrationProfile, dict[str, float]]:
    scores = {
        "lighting": lighting,
        "stability": stability,
        "mouth_visible": mouth_visible,
        "viseme_prompts": min(1.0, len(viseme_done) / max(1, required_visemes)),
    }
    passed = (
        lighting >= 0.5
        and stability >= 0.6
        and mouth_visible >= 0.5
        and len(viseme_done) >= required_visemes
    )
    profile = CalibrationProfile(
        completed_viseme_prompts=viseme_done,
        scores=scores,
        passed=passed,
        landmark_stability_min=0.6,
        lighting_min=0.5,
        mouth_visible_min=0.5,
    )
    return profile, scores


def mouth_visibility_from_roi(roi_width: int, roi_height: int, min_side: int = 24) -> float:
    side = min(roi_width, roi_height)
    if side < min_side:
        return 0.0
    return min(1.0, side / 80.0)