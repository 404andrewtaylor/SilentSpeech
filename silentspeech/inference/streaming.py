from __future__ import annotations

from collections import deque

import numpy as np
import torch

from silentspeech.config import Settings, get_settings
from silentspeech.inference.decoder import greedy_ctc
from silentspeech.inference.onnx_vsr import OnnxVsrEngine
from silentspeech.models.lip_ctc import VOCAB, LipCTC
from silentspeech.vision.roi import center_crop_88, normalize_avsr


class StreamingDecoder:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.buffer: deque[np.ndarray] = deque(maxlen=500)
        self.onnx = OnnxVsrEngine(self.settings)
        self._torch_model: LipCTC | None = None
        self._user_loaded = False
        self._device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self._load_user_model()
        self.last_text = ""
        self.last_confidence = 0.0

    def _load_user_model(self) -> None:
        p = self.settings.user_checkpoint
        if p.is_file():
            try:
                self._torch_model = LipCTC.load_checkpoint(p, self._device)
                self._user_loaded = True
                return
            except Exception:
                pass
        self._torch_model = LipCTC().to(self._device)
        self._torch_model.eval()
        self._user_loaded = False

    def push_frame(self, mouth_96: np.ndarray) -> None:
        if mouth_96.shape != (96, 96):
            return
        self.buffer.append(mouth_96.copy())

    def decode_step(self) -> tuple[str, float, bool]:
        """Returns (text, confidence, is_final)."""
        if len(self.buffer) < self.settings.window_frames:
            return "", 0.0, False
        frames = list(self.buffer)[-self.settings.window_frames :]
        # Personal fine-tune beats the generic ONNX weights when a checkpoint loaded.
        if self.onnx.available and not self._user_loaded:
            vid = self.onnx.encode_window(frames)
            text, conf = self.onnx.infer(vid)
            self.last_text = text
            self.last_confidence = conf
            return text, conf, False
        # PyTorch CTC — honest low-confidence until fine-tuned
        tensor = self._frames_to_torch(frames)
        with torch.no_grad():
            logits = self._torch_model(tensor)
            log_probs = torch.log_softmax(logits, dim=-1)[0].cpu().numpy()
        ids = greedy_ctc(log_probs)
        text = self._ids_to_text(ids)
        conf = float(np.exp(log_probs.max(axis=-1).mean()) * 0.25)
        if not self._user_loaded:
            conf = min(conf, 0.15)
            if text and conf < 0.12:
                text = ""  # suppress guessy output without training
        self.last_text = text
        self.last_confidence = conf
        return text, conf, False

    def _frames_to_torch(self, frames: list[np.ndarray]) -> torch.Tensor:
        crops = [normalize_avsr(center_crop_88(f)) for f in frames]
        arr = np.stack(crops, axis=0)  # T, H, W
        vol = torch.from_numpy(arr).float().unsqueeze(0).unsqueeze(0)
        return vol.to(self._device)

    @staticmethod
    def _ids_to_text(ids: list[int]) -> str:
        chars = []
        for i in ids:
            if 0 < i <= len(VOCAB):
                chars.append(VOCAB[i - 1])
        return "".join(chars).strip()

    def reset(self) -> None:
        self.buffer.clear()
        self.last_text = ""
        self.last_confidence = 0.0