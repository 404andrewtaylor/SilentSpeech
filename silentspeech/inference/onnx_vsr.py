from __future__ import annotations

import numpy as np

from silentspeech.config import Settings, get_settings
from silentspeech.inference.decoder import decode_avsr_tokens, greedy_ctc
from silentspeech.inference.vsr_adapter import CtcLoraAdapter, apply_adapter_numpy
from silentspeech.vision.roi import center_crop_88, normalize_avsr


class OnnxVsrEngine:
    """Auto-AVSR visual CTC (LRS3 encoder+CTC, int8 ONNX)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._session = None
        self._available = False
        self._input_name: str | None = None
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
            inp = self._session.get_inputs()[0]
            self._input_name = inp.name
            self._available = True
        except Exception:
            self._session = None
            self._available = False

    def encode_window(self, mouth_frames_96: list[np.ndarray]) -> np.ndarray:
        """Build [1,1,T,88,88] float tensor (Auto-AVSR visual)."""
        if not mouth_frames_96:
            raise ValueError("encode_window needs at least one frame")
        max_t = max(1, int(self.settings.max_vsr_frames))
        frames = mouth_frames_96[-max_t:]
        crops = []
        for fr in frames:
            if fr.shape != (96, 96):
                raise ValueError("mouth frames must be 96x96 grayscale")
            c88 = center_crop_88(fr)
            crops.append(normalize_avsr(c88))
        stack = np.stack(crops, axis=0)  # T,H,W
        return stack[np.newaxis, np.newaxis, :, :, :]

    def log_probs(self, video_tensor: np.ndarray) -> np.ndarray | None:
        if not self._available or self._session is None or self._input_name is None:
            return None
        outputs = self._session.run(None, {self._input_name: video_tensor.astype(np.float32)})
        lp = outputs[0]
        if lp.ndim == 3:
            lp = lp[0]
        return np.asarray(lp, dtype=np.float32)

    def infer(
        self,
        video_tensor: np.ndarray,
        adapter: CtcLoraAdapter | None = None,
    ) -> tuple[str, float]:
        log_probs = self.log_probs(video_tensor)
        if log_probs is None:
            return "", 0.0
        arr = apply_adapter_numpy(log_probs, adapter) if adapter is not None else log_probs
        beam = int(getattr(self.settings, "beam_size", 0) or 0)
        if beam and beam > 1:
            from silentspeech.inference.decoder import beam_ctc

            ids = beam_ctc(arr, beam_size=beam)
        else:
            ids = greedy_ctc(arr)
        conf = float(np.exp(arr.max(axis=-1).mean())) if arr.size else 0.0
        text = ""
        tokens = self.settings.tokens_json
        if tokens.is_file():
            text = decode_avsr_tokens(ids, tokens)
        return text, min(1.0, conf)
