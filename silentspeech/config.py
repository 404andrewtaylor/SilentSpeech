from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SILENTSPEECH_", env_file=".env", extra="ignore")

    host: str = "127.0.0.1"
    port: int = 8765
    onnx_model: Path = Path("models/pretrained/lipread_ctc.int8.onnx")
    tokens_json: Path = Path("models/pretrained/tokens.json")
    user_checkpoint: Path = Path("models/user/checkpoint.pt")
    vsr_adapter: Path = Path("models/user/vsr_adapter.pt")
    mix_checkpoint: Path = Path("models/user/vsr_public_mix_heldout.best.pt")
    data_dir: Path = Path("data/user")
    calibration_path: Path = Path("data/calibration/profile.json")

    mouth_size: int = 96
    crop_size: int = 88
    fps: float = 25.0
    # Auto-AVSR visual CTC is variable-T (max 500). Live uses a trailing native
    # window (~4s at 25 fps). 150-frame CPU decode is ~375 ms on this Mac.
    window_frames: int = 100
    stride_frames: int = 12
    max_vsr_frames: int = 500
    beam_size: int = 0  # 0 = greedy live; eval may override
    lm: str = ""  # "" = open vocab live; "grid" = GRID grammar CTC
    crop_mode: str = "avsr_aligned"

    # MediaPipe Face Mesh outer + inner lip rings. Used to size the lower-face
    # window when they agree with the eye–nose–chin frame; crop position is
    # not the raw lip min/max.
    mouth_indices: tuple[int, ...] = (
        # outer
        61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
        # inner
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
    )


def get_settings() -> Settings:
    return Settings()