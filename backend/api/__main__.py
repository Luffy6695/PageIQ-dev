"""Run the API server:  docsort-api   (or  python -m backend.api)."""
from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docsort-api", description="Run the DocSort API server.")
    # Localhost-only by default: the pilot API has no auth (V1.1 H-4), so it must
    # never bind a shared/public interface. Override --host deliberately.
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="Auto-reload (dev only).")
    args = parser.parse_args(argv)

    import uvicorn

    uvicorn.run("backend.api.app:app", host=args.host, port=args.port, reload=args.reload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
