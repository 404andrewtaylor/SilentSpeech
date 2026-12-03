"""Download optional Auto-AVSR int8 ONNX weights from Hugging Face."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import httpx

from silentspeech.config import get_settings

HF_REPO = "eschmechel/auto-avsr-lrs3-vsr-int8-onnx"
FILES = {
    "lipread_ctc.int8.onnx": "da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b",
    "tokens.json": "97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c",
}
BASE_URL = f"https://huggingface.co/{HF_REPO}/resolve/main"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(dest_dir: Path | None = None) -> dict[str, Path]:
    settings = get_settings()
    dest = dest_dir or settings.onnx_model.parent
    dest.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    with httpx.Client(timeout=httpx.Timeout(1800.0, connect=30.0), follow_redirects=True) as client:
        for name, expected in FILES.items():
            target = dest / name
            if target.is_file():
                if _sha256(target) == expected:
                    print(f"OK {target} (cached)")
                    out[name] = target
                    continue
                print(f"Re-downloading {name} (checksum mismatch)")
            url = f"{BASE_URL}/{name}"
            print(f"Downloading {url} -> {target}")
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with target.open("wb") as f:
                    for chunk in resp.iter_bytes(1 << 20):
                        f.write(chunk)
            actual = _sha256(target)
            if actual != expected:
                target.unlink(missing_ok=True)
                raise RuntimeError(f"Checksum mismatch for {name}: {actual}")
            out[name] = target
    manifest = dest / "download_manifest.json"
    manifest.write_text(json.dumps({k: str(v) for k, v in out.items()}, indent=2))
    return out


def main() -> int:
    try:
        paths = download()
        print("Downloaded:", paths)
        return 0
    except Exception as exc:
        print(f"download_model failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())