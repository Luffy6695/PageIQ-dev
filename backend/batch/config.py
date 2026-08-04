"""Batch parallelism configuration (K-1).

Follows the project's env-var convention — like ``DATABASE_URL`` (backend.db) and
``CLASSIFIER_IMPL`` (backend.classify.factory), the batch knobs are read from the
environment at the point of use rather than a central registry. Nothing is
hardcoded in the coordinator/worker code; every tunable resolves here.

+-------------------------------+---------+----------------------------------------+
| Env var                       | Default | Meaning                                |
+-------------------------------+---------+----------------------------------------+
| ``BATCH_WORKER_COUNT``        | 4       | Number of parallel workers (>= 1).     |
| ``BATCH_CHECKPOINT_INTERVAL`` | 1       | Write checkpoint every N pages.        |
| ``BATCH_WORKER_TIMEOUT_SECONDS`` | 300  | Stale-``processing`` reclaim threshold.|
| ``BATCH_RUN_DIR``             | ./runs/ | Where per-run output artifacts live.   |
+-------------------------------+---------+----------------------------------------+
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Environment variable names (single source of truth; also used in error text).
ENV_WORKER_COUNT = "BATCH_WORKER_COUNT"
ENV_CHECKPOINT_INTERVAL = "BATCH_CHECKPOINT_INTERVAL"
ENV_WORKER_TIMEOUT_SECONDS = "BATCH_WORKER_TIMEOUT_SECONDS"
ENV_RUN_DIR = "BATCH_RUN_DIR"

DEFAULT_WORKER_COUNT = 4
DEFAULT_CHECKPOINT_INTERVAL = 1
DEFAULT_WORKER_TIMEOUT_SECONDS = 300
DEFAULT_RUN_DIR = "./runs"


class BatchConfigError(ValueError):
    """A batch configuration value is invalid (e.g. a non-numeric worker count)."""


@dataclass(frozen=True)
class BatchConfig:
    """Resolved, validated batch parallelism settings.

    Construct via :func:`load_batch_config` (reads the environment) or directly
    for tests. ``__post_init__`` validates every field so an invalid worker count
    is rejected loudly at construction rather than surfacing mid-run.
    """

    worker_count: int = DEFAULT_WORKER_COUNT
    checkpoint_interval: int = DEFAULT_CHECKPOINT_INTERVAL
    worker_timeout_seconds: int = DEFAULT_WORKER_TIMEOUT_SECONDS
    run_dir: Path = Path(DEFAULT_RUN_DIR)

    def __post_init__(self) -> None:
        if self.worker_count < 1:
            raise BatchConfigError(
                f"{ENV_WORKER_COUNT} must be >= 1, got {self.worker_count}"
            )
        if self.checkpoint_interval < 1:
            raise BatchConfigError(
                f"{ENV_CHECKPOINT_INTERVAL} must be >= 1, got {self.checkpoint_interval}"
            )
        if self.worker_timeout_seconds < 1:
            raise BatchConfigError(
                f"{ENV_WORKER_TIMEOUT_SECONDS} must be >= 1, "
                f"got {self.worker_timeout_seconds}"
            )
        # run_dir may be any path; normalise str -> Path for callers that pass a str.
        if not isinstance(self.run_dir, Path):
            object.__setattr__(self, "run_dir", Path(self.run_dir))

    def run_output_dir(self, run_id: str) -> Path:
        """The output directory for a given run (``<run_dir>/<run_id>``)."""
        return self.run_dir / run_id


def _read_int(env_name: str, default: int) -> int:
    """Read a positive-integer env var, rejecting non-numeric / empty values.

    An unset var falls back to ``default``. A set-but-invalid var (``0``,
    ``-1``, ``"abc"``, ``""``) raises :class:`BatchConfigError` — configuration
    is validated at load time (AC: invalid worker count is rejected), never
    silently coerced.
    """
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    raw = raw.strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise BatchConfigError(
            f"{env_name} must be an integer, got {raw!r}"
        ) from exc
    return value


def load_batch_config() -> BatchConfig:
    """Build a :class:`BatchConfig` from the environment, validating every value.

    Raises :class:`BatchConfigError` on any invalid value so a misconfigured
    deployment fails fast at startup rather than mid-batch.
    """
    run_dir_raw = os.environ.get(ENV_RUN_DIR) or DEFAULT_RUN_DIR
    return BatchConfig(
        worker_count=_read_int(ENV_WORKER_COUNT, DEFAULT_WORKER_COUNT),
        checkpoint_interval=_read_int(
            ENV_CHECKPOINT_INTERVAL, DEFAULT_CHECKPOINT_INTERVAL
        ),
        worker_timeout_seconds=_read_int(
            ENV_WORKER_TIMEOUT_SECONDS, DEFAULT_WORKER_TIMEOUT_SECONDS
        ),
        run_dir=Path(run_dir_raw),
    )
