from __future__ import annotations

import argparse
import sys

import uvicorn

from silentspeech.config import get_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="silentspeech",
        description="SilentSpeech local lip-reading server (no audio)",
    )
    parser.add_argument("--host", default=None, help="Bind host (default from env or 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default 8765)")
    parser.add_argument("--reload", action="store_true", help="Dev auto-reload")
    args = parser.parse_args(argv)
    settings = get_settings()
    host = args.host or settings.host
    port = args.port or settings.port
    uvicorn.run(
        "silentspeech.api.app:create_app",
        factory=True,
        host=host,
        port=port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())