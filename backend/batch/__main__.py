"""``python -m backend.batch.runner`` entry point (mirrors backend.api.__main__)."""
from __future__ import annotations

from backend.batch.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
