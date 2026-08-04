"""Liveness and readiness checks behind ``GET /health`` (S-1 Task 1).

The two probes answer genuinely different questions, and conflating them is the
classic mistake that makes a health endpoint useless:

* **Liveness** — *is this process alive and not wedged?* If it fails, the right
  response is to restart the container. It must therefore touch nothing external:
  a liveness probe that fails because the database is down would send an
  orchestrator into a restart loop that cannot possibly fix anything.
* **Readiness** — *can this instance do work right now?* If it fails, the right
  response is to stop routing traffic here until it recovers. It must touch the
  real dependencies, because that is the whole point.

So readiness actually loads ``settings.yaml`` and ``taxonomy.yaml`` from disk and
opens a database connection. It deliberately does **not** read the cached copies
on ``app.state``: a config file that was deleted or corrupted after boot has to
show up as not-ready, and a cached object would happily report healthy forever.

HTTP status codes are standard so that any load balancer works without custom
parsing: **200** when live and ready, **503** when either fails.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from backend import __version__

#: A readiness probe must be fast and must never hang a load balancer. Checks are
#: wrapped so a slow dependency surfaces as a failed check with its elapsed time,
#: which is far more useful to an operator than a probe that times out silently.
_SLOW_CHECK_SECONDS = 2.0


@dataclass
class CheckResult:
    """The outcome of one readiness check."""

    name: str
    ok: bool
    detail: str = ""
    duration_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": "pass" if self.ok else "fail",
            "detail": self.detail,
            "duration_seconds": round(self.duration_seconds, 4),
        }


@dataclass
class HealthReport:
    """The full ``/health`` payload: liveness, readiness, and per-check detail."""

    live: bool
    ready: bool
    version: str = __version__
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def http_status(self) -> int:
        """200 when live and ready; 503 otherwise (Task 1: standard codes)."""
        return 200 if (self.live and self.ready) else 503

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "ok" if (self.live and self.ready) else "unavailable",
            "version": self.version,
            "liveness": "pass" if self.live else "fail",
            "readiness": "pass" if self.ready else "fail",
            "checks": [c.to_dict() for c in self.checks],
        }


def check_result(name: str, fn) -> CheckResult:
    """Run one readiness check, converting any exception into a failed result.

    A check that raises is a check that failed — and the *reason* belongs in the
    payload, not in a 500. The exception type and message are included because
    they are operational text (``FileNotFoundError: config/settings.yaml``);
    document content never reaches this path, since these checks read config and
    ping a database rather than touching pages.
    """
    started = time.perf_counter()
    try:
        detail = fn() or ""
        elapsed = time.perf_counter() - started
        if elapsed > _SLOW_CHECK_SECONDS:
            return CheckResult(
                name, False, f"slow: took {elapsed:.2f}s (limit {_SLOW_CHECK_SECONDS}s)", elapsed
            )
        return CheckResult(name, True, str(detail), elapsed)
    except Exception as exc:  # noqa: BLE001 - every failure mode is a failed check
        return CheckResult(
            name,
            False,
            f"{type(exc).__name__}: {exc}",
            time.perf_counter() - started,
        )


def _check_config() -> str:
    """Settings and taxonomy load and validate from disk, right now.

    Re-reads the files rather than trusting ``app.state`` — see the module
    docstring. This is the check TC-S1-02 exercises by making the config
    unavailable.
    """
    from backend.config import load_settings, load_taxonomy

    settings = load_settings()
    taxonomy = load_taxonomy()
    type_count = sum(len(fam.types) for fam in taxonomy.families)
    return (
        f"settings + taxonomy valid ({len(taxonomy.families)} families, "
        f"{type_count} types, output formats: {','.join(settings.output.formats)})"
    )


def _check_database() -> str:
    """The configured database answers a trivial query.

    Run state, identity, and the access-audit log all live here, so an
    unreachable database means this instance cannot serve a signed-in user even
    though the process is perfectly alive — the textbook readiness failure.
    """
    from sqlalchemy import text

    from backend.db import engine

    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    return f"reachable ({engine.url.get_backend_name()})"


def liveness() -> bool:
    """Is the process itself up and able to execute?

    Intentionally trivial: reaching this line means the interpreter is running,
    the ASGI app is serving, and the event loop is not blocked. Adding dependency
    checks here would turn a transient outage into a restart loop.
    """
    return True


def readiness() -> list[CheckResult]:
    """Run every readiness check and return the individual results."""
    return [
        check_result("config", _check_config),
        check_result("database", _check_database),
    ]


def health_report() -> HealthReport:
    """The complete health picture for ``GET /health``."""
    checks = readiness()
    return HealthReport(
        live=liveness(),
        ready=all(c.ok for c in checks),
        checks=checks,
    )
