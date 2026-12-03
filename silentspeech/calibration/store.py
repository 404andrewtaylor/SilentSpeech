from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from silentspeech.config import get_settings


class CalibrationProfile(BaseModel):
    camera_id: str = "default"
    crop_padding: float = 0.35
    landmark_stability_min: float = 0.6
    lighting_min: float = 0.5
    mouth_visible_min: float = 0.5
    completed_viseme_prompts: list[str] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    passed: bool = False


def load_profile(path: Path | None = None) -> CalibrationProfile | None:
    p = path or get_settings().calibration_path
    if not p.is_file():
        return None
    return CalibrationProfile.model_validate_json(p.read_text())


def save_profile(profile: CalibrationProfile, path: Path | None = None) -> Path:
    p = path or get_settings().calibration_path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(profile.model_dump_json(indent=2))
    return p