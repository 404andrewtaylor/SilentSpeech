from __future__ import annotations

from pathlib import Path

import numpy as np

from silentspeech.config import Settings, get_settings
from silentspeech.inference.decoder import decode_avsr_tokens, greedy_ctc
from silentspeech.vision.roi import center_crop_88, normalize_avsr


class OnnxVsrEngine:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._session = None
        self._available = False
        self._try_load()

    @property
    def available(self) -> bool:
        return self._available

    def _try_load(self) -> None:
        path = self.settings.onnx_model
        if not path.is_file():
            return
        try:
            import onnxruntime as ort

            providers = ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(str(path), providers=providers)
            self._available = True
        except Exception:
            self._session = None
            self._available = False

    def encode_window(self, mouth_frames_96: list[np.ndarray]) -> np.ndarray:
        """Build [1,1,T,88,88] float tensor."""
        crops = []
        for fr in mouth_frames_96:
            if fr.shape != (96, 96):
                raise ValueError("mouth frames must be 96x96 grayscale")
            c88 = center_crop_88(fr)
            crops.append(normalize_avsr(c88))
        stack = np.stack(crops, axis=0)  # T,H,W
        return stack[np.newaxis, np.newaxis, :, :, :]

    def infer(self, video_tensor: np.ndarray) -> tuple[str, float]:
        if not self._available or self._session is None:
            return "", 0.0
        inp_name = self._session.get_inputs()[0].name
        outputs = self._session.run(None, {inp_name: video_tensor.astype(np.float32)})
        log_probs = outputs[0]
        if log_probs.ndim == 3:
            log_probs = log_probs[0]
        ids = greedy_ctc(log_probs)
        conf = float(np.exp(log_probs.max(axis=-1).mean())) if log_probs.size else 0.0
        text = ""
        if self.settings.tokens_json.is_file():
            text = decode_avsr_tokens(ids, self.settings.tokens_json)
        return text, min(1.0, conf)