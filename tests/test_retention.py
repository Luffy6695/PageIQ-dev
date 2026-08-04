"""S-5 — Artifact retention policy tests (TC-RET-01 .. TC-RET-09).

Covers the acceptance criteria in the Artifact Retention Policies story:
per-class windows, fail-closed defaults, dry-run, deletion logging, the
hard-coded manifest/audit exclusion, idempotency, and config validation.
"""
from __future__ import annotations

import os
import textwrap
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from backend.audit import AuditWriter
from backend.cli import main
from backend.config import RetentionClassConfig, RetentionConfig, load_settings
from backend.errors import SettingsConfigError
from backend.models import AuditAction
from backend.retention import (
    PACKAGES,
    RUN_ARTIFACTS,
    THUMBNAILS,
    RetentionJob,
    classify_artifact,
    is_protected,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _touch(path: Path, content: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _age(path: Path, days: float, *, ref: datetime) -> None:
    """Set ``path``'s mtime to ``days`` before ``ref`` (the job's ``now``)."""
    ts = (ref - timedelta(days=days)).timestamp()
    os.utime(path, (ts, ts))


def _cfg(**classes) -> RetentionConfig:
    """Build a RetentionConfig. Each kwarg is (enabled, days); omitted => default
    (disabled)."""
    def cc(spec):
        return (
            RetentionClassConfig(enabled=spec[0], retention_days=spec[1])
            if spec
            else RetentionClassConfig()
        )

    return RetentionConfig(
        run_artifacts=cc(classes.get("run_artifacts")),
        thumbnails=cc(classes.get("thumbnails")),
        packages=cc(classes.get("packages")),
    )


@pytest.fixture
def writer(tmp_path):
    # Sink lives OUTSIDE the scanned artifact dir so the writer's own db is never
    # a scan target (except where a test deliberately places an audit.db to scan).
    w = AuditWriter(tmp_path / "sink" / "audit_sink.db")
    yield w
    w.close()


@pytest.fixture
def art(tmp_path):
    d = tmp_path / "art"
    d.mkdir()
    return d


# --------------------------------------------------------------------------- #
# TC-RET-01 — per-class window respected
# --------------------------------------------------------------------------- #
def test_tc_ret_01_per_class_window_respected(art, writer):
    now = datetime.now(timezone.utc)
    thumb = _touch(art / "thumb-1.png")
    run = _touch(art / "page_records.csv")
    _age(thumb, 45, ref=now)
    _age(run, 45, ref=now)

    report = RetentionJob(
        _cfg(thumbnails=(True, 30), run_artifacts=(True, 90)),
        [art],
        audit_writer=writer,
        now=now,
    ).run()

    assert not thumb.exists(), "thumbnail (45d, window 30) should be deleted"
    assert run.exists(), "run artifact (45d, window 90) should be kept"
    assert {r.artifact_class for r in report.deleted} == {THUMBNAILS}


# --------------------------------------------------------------------------- #
# TC-RET-02 — enabled:false skips the class
# --------------------------------------------------------------------------- #
def test_tc_ret_02_disabled_class_skipped(art, writer):
    now = datetime.now(timezone.utc)
    pkg = _touch(art / "package.zip")
    _age(pkg, 999, ref=now)

    report = RetentionJob(
        _cfg(packages=(False, 1)), [art], audit_writer=writer, now=now
    ).run()

    assert pkg.exists(), "disabled class must never delete"
    assert report.count == 0
    assert PACKAGES in report.skipped_classes


# --------------------------------------------------------------------------- #
# TC-RET-03 — missing class fails closed
# --------------------------------------------------------------------------- #
def test_tc_ret_03_missing_class_fails_closed(art, writer):
    now = datetime.now(timezone.utc)
    thumb = _touch(art / "thumb-2.png")
    _age(thumb, 999, ref=now)

    # thumbnails omitted entirely -> default (disabled) -> kept.
    report = RetentionJob(_cfg(), [art], audit_writer=writer, now=now).run()

    assert thumb.exists()
    assert report.count == 0
    assert set(report.skipped_classes) == {RUN_ARTIFACTS, THUMBNAILS, PACKAGES}


# --------------------------------------------------------------------------- #
# TC-RET-04 — dry-run never deletes, only reports
# --------------------------------------------------------------------------- #
def test_tc_ret_04_dry_run_never_deletes(art, writer):
    now = datetime.now(timezone.utc)
    thumb = _touch(art / "thumb-1.png")
    _age(thumb, 60, ref=now)

    report = RetentionJob(
        _cfg(thumbnails=(True, 30)), [art], audit_writer=writer, now=now
    ).run(dry_run=True)

    assert thumb.exists(), "dry-run must not delete"
    assert report.dry_run is True
    assert [r.path for r in report.deleted] == [thumb]
    # Nothing logged in dry-run.
    assert writer.query(action=AuditAction.RETENTION_DELETED) == []


# --------------------------------------------------------------------------- #
# TC-RET-05 — every deletion is logged exactly once, to the retention job
# --------------------------------------------------------------------------- #
def test_tc_ret_05_every_deletion_logged(art, writer):
    now = datetime.now(timezone.utc)
    thumbs = [_touch(art / f"thumb-{i}.png") for i in range(1, 4)]
    for t in thumbs:
        _age(t, 40, ref=now)

    report = RetentionJob(
        _cfg(thumbnails=(True, 30)), [art], audit_writer=writer, now=now
    ).run()

    assert report.count == 3
    events = writer.query(action=AuditAction.RETENTION_DELETED)
    assert len(events) == 3, "exactly one audit entry per deleted artifact"
    for ev in events:
        assert ev.actor_id == "retention-job"
        assert ev.before_value == THUMBNAILS  # artifact class
        assert ev.after_value  # the deleted path
        assert ev.outcome == "retention_days=30"
    assert writer.verify_chain(), "audit hash-chain still verifies after deletions"


# --------------------------------------------------------------------------- #
# TC-RET-06 — manifests never deleted, under any config
# --------------------------------------------------------------------------- #
def test_tc_ret_06_manifests_never_deleted(art, writer):
    now = datetime.now(timezone.utc)
    pkg_dir = art / "package"
    manifest = _touch(pkg_dir / "manifest.csv")
    recon = _touch(pkg_dir / "reconciliation.json")
    doc = _touch(pkg_dir / "doc1.pdf")
    for f in (manifest, recon, doc):
        _age(f, 9999, ref=now)

    # Every class enabled with the most aggressive window possible.
    report = RetentionJob(
        _cfg(run_artifacts=(True, 1), thumbnails=(True, 1), packages=(True, 1)),
        [art],
        audit_writer=writer,
        now=now,
    ).run()

    assert manifest.exists(), "manifest.csv must never be deleted"
    assert recon.exists(), "reconciliation.json must never be deleted"
    assert not doc.exists(), "a real package deliverable still gets deleted"
    deleted_paths = {r.path for r in report.deleted}
    assert manifest not in deleted_paths and recon not in deleted_paths


# --------------------------------------------------------------------------- #
# TC-RET-07 — audit log never deleted / bogus class rejected at startup
# --------------------------------------------------------------------------- #
def test_tc_ret_07a_audit_files_protected_in_code(art, writer):
    now = datetime.now(timezone.utc)
    audit_db = _touch(art / "audit.db")
    audit_csv = _touch(art / "audit.csv")
    _age(audit_db, 9999, ref=now)
    _age(audit_csv, 9999, ref=now)

    RetentionJob(
        _cfg(run_artifacts=(True, 1), thumbnails=(True, 1), packages=(True, 1)),
        [art],
        audit_writer=writer,
        now=now,
    ).run()

    assert audit_db.exists() and audit_csv.exists()
    assert is_protected(audit_db) and is_protected(audit_csv)


def test_tc_ret_07b_bogus_retention_class_rejected_at_startup(tmp_path):
    cfg = tmp_path / "settings.yaml"
    cfg.write_text(
        textwrap.dedent(
            """\
            retention:
              audit_log:
                enabled: true
                retention_days: 1
            """
        ),
        encoding="utf-8",
    )
    with pytest.raises(SettingsConfigError):
        load_settings(cfg)


# --------------------------------------------------------------------------- #
# TC-RET-08 — idempotent re-run
# --------------------------------------------------------------------------- #
def test_tc_ret_08_idempotent_rerun(art, writer):
    now = datetime.now(timezone.utc)
    thumb = _touch(art / "thumb-1.png")
    _age(thumb, 60, ref=now)
    cfg = _cfg(thumbnails=(True, 30))

    first = RetentionJob(cfg, [art], audit_writer=writer, now=now).run()
    assert first.count == 1
    assert not thumb.exists()

    second = RetentionJob(cfg, [art], audit_writer=writer, now=now).run()
    assert second.count == 0, "second run is a no-op"
    # No duplicate audit entries.
    assert len(writer.query(action=AuditAction.RETENTION_DELETED)) == 1


# --------------------------------------------------------------------------- #
# TC-RET-09 — invalid config rejected at startup
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("value", ["-5", "0", "not-a-number"])
def test_tc_ret_09_invalid_retention_days_rejected(tmp_path, value):
    cfg = tmp_path / "settings.yaml"
    cfg.write_text(
        f"retention:\n  thumbnails:\n    enabled: true\n    retention_days: {value}\n",
        encoding="utf-8",
    )
    with pytest.raises(SettingsConfigError):
        load_settings(cfg)


# --------------------------------------------------------------------------- #
# Unit checks on the classification + guard primitives
# --------------------------------------------------------------------------- #
def test_classify_known_artifacts():
    assert classify_artifact(Path("out/page_records.jsonl")) == RUN_ARTIFACTS
    assert classify_artifact(Path("u/thumb-3.png")) == THUMBNAILS
    assert classify_artifact(Path("u/page-2.png")) == THUMBNAILS
    assert classify_artifact(Path("out/package.zip")) == PACKAGES
    assert classify_artifact(Path("out/package/doc1.pdf")) == PACKAGES


def test_classify_unknown_and_protected_return_none():
    assert classify_artifact(Path("u/original.pdf")) is None  # source input, not an output
    assert classify_artifact(Path("u/meta.json")) is None
    assert classify_artifact(Path("out/audit.db")) is None  # protected
    assert classify_artifact(Path("out/package/manifest.csv")) is None  # protected


def test_unknown_files_never_deleted(art, writer):
    now = datetime.now(timezone.utc)
    unknown = _touch(art / "some-random-file.txt")
    _age(unknown, 9999, ref=now)
    RetentionJob(
        _cfg(run_artifacts=(True, 1), thumbnails=(True, 1), packages=(True, 1)),
        [art],
        audit_writer=writer,
        now=now,
    ).run()
    assert unknown.exists(), "files matching no known class are never touched"


# --------------------------------------------------------------------------- #
# CLI integration — pageiq retention run [--dry-run]
# --------------------------------------------------------------------------- #
def _cli_config(tmp_path: Path, *, days: int = 30) -> Path:
    cfg = tmp_path / "settings.yaml"
    cfg.write_text(
        textwrap.dedent(
            f"""\
            paths:
              audit_db: {(tmp_path / 'audit.db').as_posix()}
            retention:
              thumbnails:
                enabled: true
                retention_days: {days}
            """
        ),
        encoding="utf-8",
    )
    return cfg


def test_cli_retention_dry_run(tmp_path, art, monkeypatch, capsys):
    thumb = _touch(art / "thumb-1.png")
    _age(thumb, 60, ref=datetime.now(timezone.utc))
    monkeypatch.setenv("SETTINGS_CONFIG_PATH", str(_cli_config(tmp_path)))

    code = main(["retention", "run", "--dry-run", "--root", str(art)])

    assert code == 0
    assert thumb.exists(), "dry-run must not delete"
    assert "[dry-run]" in capsys.readouterr().out


def test_cli_retention_run_deletes(tmp_path, art, monkeypatch, capsys):
    thumb = _touch(art / "thumb-1.png")
    _age(thumb, 60, ref=datetime.now(timezone.utc))
    monkeypatch.setenv("SETTINGS_CONFIG_PATH", str(_cli_config(tmp_path)))

    code = main(["retention", "run", "--root", str(art)])

    assert code == 0
    assert not thumb.exists()
    assert "Deleted 1 artifact" in capsys.readouterr().out
