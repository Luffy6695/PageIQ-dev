"""FastAPI backend for PageIQ.

Exposes the pipeline and the C7 review queue over HTTP, and serves the React
review workbench (frontend/). This is the API layer the spec calls out:
- C7 review workbench backend (02 §2.3, 05 C7),
- the optional "API push" output integration (02 §2.4, 04 §4.3, 05 C8).

The web layer is a thin adapter over the pipeline modules; it holds no
classification or routing logic of its own.
"""
from backend.api.app import create_app

__all__ = ["create_app"]
