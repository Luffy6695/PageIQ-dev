"""Epic M / T6 — session-derived actor identity on corrections.

The API surfaces are covered in tests/test_api.py (a client-sent ``reviewer_id`` is
ignored; the session user is recorded). This file covers the CLI ``docsort review``
path (§3.1): the reviewer is a ``--actor`` / ``DOCSORT_ACTOR`` identity validated
against a real local account, and the ``corrections.csv`` reviewer_id column is
never trusted.
"""
from __future__ import annotations

from pathlib import Path

from backend.auth.store import UserStore
from backend.cli import main
from backend.orchestrator import PAGE_RECORDS_JSONL, Pipeline, load_records
from backend.review import page_id_of
from tests.test_extract_documents import _valid_text_pdf


def _make_run(tmp_path: Path) -> tuple[Path, str]:
    """Run the pipeline over one PDF; return (output_dir, page_id of page 1)."""
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    _valid_text_pdf(input_dir / "poa.pdf", "Power of Attorney - attorney-in-fact")
    out_dir = tmp_path / "out"
    record = Pipeline().run(input_dir, out_dir).records[0]
    return out_dir, f"{record.source_file_id}#p{record.source_page_number}"


def _applied(out_dir: Path, page_id: str):
    return next(
        r for r in load_records(out_dir / PAGE_RECORDS_JSONL) if page_id_of(r) == page_id
    )


def test_cli_review_records_validated_actor_not_csv_value(tmp_path, monkeypatch):
    out_dir, pid = _make_run(tmp_path)
    # A hostile reviewer_id in the file — it must be ignored.
    corrections = tmp_path / "corr.csv"
    corrections.write_text(
        "page_id,action,corrected_type,reviewer_id\n"
        f"{pid},correct,Court Order,attacker\n",
        encoding="utf-8",
    )
    user_db = tmp_path / "users.db"
    monkeypatch.setenv("DOCSORT_USER_DB", str(user_db))
    store = UserStore(user_db)
    store.create_user("alice", "seed-pass-123", "reviewer")
    store.close()

    rc = main(
        ["review", "--output", str(out_dir), "--corrections", str(corrections), "--actor", "alice"]
    )
    assert rc == 0
    rec = _applied(out_dir, pid)
    assert rec.document_type == "Court Order"
    assert rec.reviewer_id == "alice"  # the validated actor, never "attacker"


def test_cli_review_reviewer_id_column_optional_and_actor_from_env(tmp_path, monkeypatch):
    out_dir, pid = _make_run(tmp_path)
    # No reviewer_id column at all — identity comes entirely from DOCSORT_ACTOR.
    corrections = tmp_path / "corr.csv"
    corrections.write_text(f"page_id,action,corrected_type\n{pid},confirm,\n", encoding="utf-8")
    user_db = tmp_path / "users.db"
    monkeypatch.setenv("DOCSORT_USER_DB", str(user_db))
    monkeypatch.setenv("DOCSORT_ACTOR", "bob")
    store = UserStore(user_db)
    store.create_user("bob", "seed-pass-123", "operator")
    store.close()

    rc = main(["review", "--output", str(out_dir), "--corrections", str(corrections)])
    assert rc == 0
    assert _applied(out_dir, pid).reviewer_id == "bob"


def test_cli_review_requires_an_actor(tmp_path, monkeypatch):
    out_dir, pid = _make_run(tmp_path)
    corrections = tmp_path / "corr.csv"
    corrections.write_text(f"page_id,action,corrected_type\n{pid},confirm,\n", encoding="utf-8")
    monkeypatch.delenv("DOCSORT_ACTOR", raising=False)
    monkeypatch.setenv("DOCSORT_USER_DB", str(tmp_path / "users.db"))
    # Neither --actor nor DOCSORT_ACTOR -> refused, nothing applied.
    assert main(["review", "--output", str(out_dir), "--corrections", str(corrections)]) == 1


def test_cli_review_rejects_unknown_or_inactive_actor(tmp_path, monkeypatch):
    out_dir, pid = _make_run(tmp_path)
    corrections = tmp_path / "corr.csv"
    corrections.write_text(f"page_id,action,corrected_type\n{pid},confirm,\n", encoding="utf-8")
    user_db = tmp_path / "users.db"
    monkeypatch.setenv("DOCSORT_USER_DB", str(user_db))
    UserStore(user_db).close()  # empty store — no such account

    assert main(
        ["review", "--output", str(out_dir), "--corrections", str(corrections), "--actor", "ghost"]
    ) == 1
