from __future__ import annotations

from collections import deque

import numpy as np
import torch

from silentspeech.config import Settings, get_settings
from silentspeech.inference.decoder import greedy_ctc
from silentspeech.inference.onnx_vsr import OnnxVsrEngine
from silentspeech.inference.vsr_adapter import adapter_use_live, load_adapter
from silentspeech.models.lip_ctc import LipCTC, ids_to_text
from silentspeech.vision.roi import center_crop_88, normalize_avsr


def min_decode_frames(window_frames: int) -> int:
    """Need this many buffered frames before a native-T decode."""
    if window_frames <= 8:
        return window_frames
    return max(8, min(25, window_frames // 3))


def resample_to_length(frames: list[np.ndarray], target: int) -> list[np.ndarray]:
    """Return exactly `target` frames. Shorter clips are linearly interpolated in time.

    Live VSR does not use this (native T). Kept for eval comparisons.
    """
    n = len(frames)
    if n == 0:
        raise ValueError("resample_to_length needs at least one frame")
    if target <= 0:
        raise ValueError("target must be positive")
    if n == target:
        return list(frames)
    if n > target:
        return list(frames)[-target:]
    idx = np.linspace(0.0, n - 1, target)
    out: list[np.ndarray] = []
    for t in idx:
        i0 = int(np.floor(t))
        i1 = min(i0 + 1, n - 1)
        a = float(t - i0)
        if a <= 0.0 or i0 == i1:
            out.append(np.asarray(frames[i0]))
            continue
        f0 = frames[i0].astype(np.float32)
        f1 = frames[i1].astype(np.float32)
        mix = (1.0 - a) * f0 + a * f1
        src_dtype = frames[i0].dtype
        if np.issubdtype(src_dtype, np.integer):
            out.append(np.clip(np.rint(mix), 0, 255).astype(src_dtype))
        else:
            out.append(mix.astype(src_dtype, copy=False))
    return out


def sliding_window_starts(n_frames: int, window: int, stride: int) -> list[int]:
    if n_frames <= 0 or window <= 0:
        return []
    if n_frames <= window:
        return [0]
    stride = max(1, stride)
    starts = list(range(0, n_frames - window + 1, stride))
    last = n_frames - window
    if starts[-1] != last:
        starts.append(last)
    return starts


def frames_to_tensor(frames: list[np.ndarray], device: torch.device) -> torch.Tensor:
    crops = [normalize_avsr(center_crop_88(f)) for f in frames]
    arr = np.stack(crops, axis=0)
    return torch.from_numpy(arr).float().unsqueeze(0).unsqueeze(0).to(device)


class StreamingDecoder:
    def __init__(self, settings: Settings | None = None, *, use_mix: bool = False) -> None:
        self.settings = settings or get_settings()
        cap = max(int(self.settings.window_frames), int(self.settings.max_vsr_frames), 8)
        self.buffer: deque[np.ndarray] = deque(maxlen=cap)
        self.onnx = OnnxVsrEngine(self.settings)
        self.use_mix = bool(use_mix)
        self.mix = None
        self._torch_model: LipCTC | None = None
        self._user_loaded = False
        self._adapter = None
        self._adapter_live = False
        self.live_engine = "none"
        self._device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self._select_engine()
        self.last_text = ""
        self.last_confidence = 0.0
        self._did_decode = False
        self._frames_since_decode = 0

    def _select_engine(self) -> None:
        if self.use_mix:
            from silentspeech.inference.torch_vsr import TorchVsrEngine

            mix = TorchVsrEngine(self.settings, ckpt_path=self.settings.mix_checkpoint)
            if mix.available:
                self.mix = mix
                self.live_engine = "torch_vsr_mix"
                return
        if self.onnx.available:
            self.live_engine = "onnx_vsr"
            self._maybe_load_adapter()
            if self._adapter_live:
                self.live_engine = "onnx_vsr_adapter"
            return
        self._load_user_model()
        self.live_engine = "lip_ctc" if self._user_loaded else "lip_ctc_untrained"

    def _maybe_load_adapter(self) -> None:
        path = self.settings.vsr_adapter
        if not path.is_file() or not adapter_use_live(path):
            self._adapter = None
            self._adapter_live = False
            return
        try:
            self._adapter = load_adapter(path, torch.device("cpu"))
            self._adapter_live = True
        except Exception:
            self._adapter = None
            self._adapter_live = False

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
        self._frames_since_decode += 1

    def _window_frames(self) -> list[np.ndarray] | None:
        window = self.settings.window_frames
        min_n = min_decode_frames(window)
        n = len(self.buffer)
        if n < min_n:
            return None
        raw = list(self.buffer)
        if n > window:
            return raw[-window:]
        return raw

    def decode_step(self, lm: str = "") -> tuple[str, float, bool]:
        """Returns (text, confidence, is_final)."""
        frames = self._window_frames()
        if frames is None:
            return "", 0.0, False
        stride = max(1, self.settings.stride_frames)
        if self._did_decode and self._frames_since_decode < stride:
            return self.last_text, self.last_confidence, False
        vsr = self.mix if self.mix is not None and self.mix.available else None
        if vsr is None and self.onnx.available:
            vsr = self.onnx
        if vsr is not None:
            vid = vsr.encode_window(frames)
            adapter = self._adapter if self._adapter_live and vsr is self.onnx else None
            use_lm = (lm or getattr(self.settings, "lm", "") or "").strip().lower()
            if use_lm == "grid" and adapter is None:
                log_probs = vsr.log_probs(vid)
                if log_probs is None:
                    text, conf = "", 0.0
                else:
                    from silentspeech.inference.grid_lm import decode_grid_ctc

                    text = decode_grid_ctc(log_probs, self.settings.tokens_json)
                    conf = float(np.exp(log_probs.max(axis=-1).mean())) if log_probs.size else 0.0
                    conf = min(1.0, conf)
            else:
                text, conf = vsr.infer(vid, adapter=adapter)
            self.last_text = text
            self.last_confidence = conf
            self._did_decode = True
            self._frames_since_decode = 0
            return text, conf, False
        if self._torch_model is None:
            self._load_user_model()
        tensor = frames_to_tensor(frames, self._device)
        with torch.no_grad():
            logits = self._torch_model(tensor)
            log_probs = torch.log_softmax(logits, dim=-1)[0].cpu().numpy()
        ids = greedy_ctc(log_probs)
        text = ids_to_text(ids)
        conf = float(np.exp(log_probs.max(axis=-1).mean()) * 0.25)
        if not self._user_loaded:
            conf = min(conf, 0.15)
            if text and conf < 0.12:
                text = ""
        self.last_text = text
        self.last_confidence = conf
        self._did_decode = True
        self._frames_since_decode = 0
        return text, conf, False

    def _frames_to_torch(self, frames: list[np.ndarray]) -> torch.Tensor:
        return frames_to_tensor(frames, self._device)

    @staticmethod
    def _ids_to_text(ids: list[int]) -> str:
        return ids_to_text(ids)

    def reset(self) -> None:
        self.buffer.clear()
        self.last_text = ""
        self.last_confidence = 0.0
        self._did_decode = False
        self._frames_since_decode = 0
