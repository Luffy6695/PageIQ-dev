"""K-1 unit tests — batch configuration validation.

Covers the story's Configuration Tests: invalid worker counts are rejected;
valid counts 1,2,4,8,16 are accepted; env vars drive every knob with sane
defaults.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from backend.batch.config import (
    BatchConfig,
    BatchConfigError,
    DEFAULT_CHECKPOINT_INTERVAL,
    DEFAULT_RUN_DIR,
    DEFAULT_WORKER_COUNT,
    DEFAULT_WORKER_TIMEOUT_SECONDS,
    ENV_CHECKPOINT_INTERVAL,
    ENV_RUN_DIR,
    ENV_WORKER_COUNT,
    ENV_WORKER_TIMEOUT_SECONDS,
    load_batch_config,
)


def test_defaults_when_env_unset(monkeypatch):
    for var in (ENV_WORKER_COUNT, ENV_CHECKPOINT_INTERVAL, ENV_WORKER_TIMEOUT_SECONDS, ENV_RUN_DIR):
        monkeypatch.delenv(var, raising=False)
    cfg = load_batch_config()
    assert cfg.worker_count == DEFAULT_WORKER_COUNT
    assert cfg.checkpoint_interval == DEFAULT_CHECKPOINT_INTERVAL
    assert cfg.worker_timeout_seconds == DEFAULT_WORKER_TIMEOUT_SECONDS
    assert cfg.run_dir == Path(DEFAULT_RUN_DIR)


@pytest.mark.parametrize("count", [1, 2, 4, 8, 16])
def test_valid_worker_counts_accepted(monkeypatch, count):
    monkeypatch.setenv(ENV_WORKER_COUNT, str(count))
    assert load_batch_config().worker_count == count


@pytest.mark.parametrize("bad", ["0", "-1", "abc", "", "3.5"])
def test_invalid_worker_count_rejected(monkeypatch, bad):
    monkeypatch.setenv(ENV_WORKER_COUNT, bad)
    with pytest.raises(BatchConfigError):
        load_batch_config()


def test_invalid_direct_construction_rejected():
    with pytest.raises(BatchConfigError):
        BatchConfig(worker_count=0)
    with pytest.raises(BatchConfigError):
        BatchConfig(checkpoint_interval=0)
    with pytest.raises(BatchConfigError):
        BatchConfig(worker_timeout_seconds=0)


def test_run_output_dir_composed_under_run_dir():
    cfg = BatchConfig(run_dir=Path("/runs"))
    assert cfg.run_output_dir("abc123") == Path("/runs/abc123")


def test_env_overrides_all_knobs(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_WORKER_COUNT, "8")
    monkeypatch.setenv(ENV_CHECKPOINT_INTERVAL, "5")
    monkeypatch.setenv(ENV_WORKER_TIMEOUT_SECONDS, "120")
    monkeypatch.setenv(ENV_RUN_DIR, str(tmp_path / "myruns"))
    cfg = load_batch_config()
    assert cfg.worker_count == 8
    assert cfg.checkpoint_interval == 5
    assert cfg.worker_timeout_seconds == 120
    assert cfg.run_dir == tmp_path / "myruns"
