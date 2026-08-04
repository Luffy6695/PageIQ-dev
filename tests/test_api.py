"""API layer: health, batch pipeline run, review queue, and the upload demo flow.

The pipeline endpoints are thin adapters over backend.orchestrator (G-1); these
tests prove the HTTP surface — the pipeline's own behavior is covered in
tests/test_orchestrator.py.
"""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend import __version__
from backend.api.app import create_app
from backend.models import ReviewStatus
from tests.conftest import run_pipeline
from tests.test_extract_documents import _valid_text_pdf

# Every business endpoint is gated behind a session + role (Epic M / T2). These
# tests exercise the endpoints' own behavior, so the shared client signs in as the
# bootstrapped admin (Admin is permitted everywhere per the §4 matrix); role
# enforcement itself is covered in tests/test_auth_roles.py. Auth env + the
# bootstrapped admin are provided by tests/conftest.py.
client = TestClient(create_app())
client.post("/api/auth/login", json={"username": "admin", "password": "admin-pass-123"})


def test_health_ok():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["version"] == __version__


# --------------------------------------------------------------------------- #
# Batch run (G-1 over HTTP) + review queue (C7 read)
# --------------------------------------------------------------------------- #
def test_pipeline_run_over_directory(tmp_path: Path):
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    _valid_text_pdf(input_dir / "poa.pdf", "Power of Attorney - attorney-in-fact")

    resp = client.post(
        "/api/pipeline/run",
        json={"input_dir": str(input_dir), "output_dir": str(tmp_path / "out")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert body["pages_processed"] == 1
    assert body["audit_chain_verified"] is True
    assert (tmp_path / "out" / "page_records.csv").is_file()


def test_pipeline_run_missing_input_dir_is_400(tmp_path: Path):
    resp = client.post(
        "/api/pipeline/run",
        json={"input_dir": str(tmp_path / "nope"), "output_dir": str(tmp_path / "out")},
    )
    assert resp.status_code == 400


def test_review_queue_returns_list():
    resp = client.get("/api/review/queue")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


def _point_settings_at(tmp_path: Path, monkeypatch, out_dir: Path) -> None:
    """Point the API's load_settings at a hermetic run dir (G-4 override)."""
    import yaml

    settings_file = tmp_path / "settings.yaml"
    settings_file.write_text(
        yaml.safe_dump({"paths": {
            "output_dir": str(out_dir),
            "review_queue": str(out_dir / "review_queue.jsonl"),
            "audit_db": str(out_dir / "audit.db"),
            "audit_log": str(out_dir / "pageiq.audit.log"),
            "corrections_db": str(out_dir / "corrections.db"),
        }}),
        encoding="utf-8",
    )
    monkeypatch.setenv("SETTINGS_CONFIG_PATH", str(settings_file))


def test_review_queue_next_returns_first_pending_page(tmp_path: Path, monkeypatch):
    # H-1 AC7: /review/queue/next returns the FIRST needs_review page in queue
    # order, so the workbench can pull one page at a time. Exercises the endpoint's
    # own contract — read the configured queue file, return its first pending row —
    # independent of classifier routing, by writing the queue via export_queue (the
    # same writer the pipeline uses).
    from backend.orchestrator import Pipeline
    from backend.review import export_queue

    out_dir = tmp_path / "batch_out"
    out_dir.mkdir()
    _point_settings_at(tmp_path, monkeypatch, out_dir)

    # Two pending pages of a real run's records; export_queue writes them FIFO.
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    _valid_text_pdf(
        input_dir / "ben.pdf",
        "Designation of Beneficiary for life insurance - form FPF 142",
    )
    records = Pipeline().run(input_dir, out_dir).records
    for r in records:
        r.review_status = ReviewStatus.NEEDS_REVIEW
    export_queue(records, out_dir / "review_queue.jsonl")

    resp = client.get("/api/review/queue/next")
    assert resp.status_code == 200
    body = resp.json()
    assert body is not None
    assert body["review_status"] == "needs_review"
    # FIFO: the first record in queue order is returned.
    assert body["source_page_number"] == records[0].source_page_number
    # PII fields never appear on the wire (D-2) — same PageRecordOut contract.
    assert "member_identifier" not in body and "member_name" not in body


def test_review_queue_next_is_null_when_empty(tmp_path: Path, monkeypatch):
    # H-1 AC8: an empty queue returns a null body — the "No more pages" signal.
    out_dir = tmp_path / "empty_out"
    out_dir.mkdir()
    _point_settings_at(tmp_path, monkeypatch, out_dir)  # no review_queue.jsonl written

    resp = client.get("/api/review/queue/next")
    assert resp.status_code == 200
    assert resp.json() is None


# --------------------------------------------------------------------------- #
# Upload demo flow: upload -> run pipeline -> tagged pages + artifacts
# --------------------------------------------------------------------------- #
def test_upload_then_pipeline_then_artifacts(tmp_path: Path):
    pdf = _valid_text_pdf(
        tmp_path / "beneficiary.pdf",
        "Designation of Beneficiary for life insurance - form FPF 142",
    )

    up = client.post(
        "/api/ingest/upload",
        files={"file": ("beneficiary.pdf", pdf.read_bytes(), "application/pdf")},
    )
    assert up.status_code == 200
    upload_id = up.json()["upload_id"]

    body = run_pipeline(client, upload_id)
    assert body["pages_processed"] == 1
    assert body["audit_chain_verified"] is True

    # The page is tagged and routed: sensitive family -> always review (D-3).
    page = body["pages"][0]
    assert page["document_family"] == "Beneficiary & Death Benefit"
    assert page["review_status"] == "needs_review"
    assert page["routing_reason"] == "always_review_category"
    # PII fields never appear on the wire (D-2).
    assert "member_identifier" not in page and "member_name" not in page

    # Every advertised artifact downloads.
    for name, url in body["artifacts"].items():
        dl = client.get(url)
        assert dl.status_code == 200, f"artifact {name} failed"

    # Unknown artifact name -> 404 (whitelist).
    assert client.get(f"/api/ingest/output/{upload_id}/etc_passwd").status_code == 404


def test_pipeline_on_unknown_upload_is_404():
    resp = client.post("/api/ingest/pipeline/" + "0" * 32)
    assert resp.status_code == 404


def test_pipeline_is_async_and_reports_pagewise_progress(tmp_path: Path):
    # The async contract: POST starts the run (202) carrying the total page count;
    # a completed run reports pages_done == pages_total via the status endpoint.
    pdf = _valid_text_pdf(tmp_path / "poa.pdf", "Power of Attorney - attorney-in-fact")
    up = client.post(
        "/api/ingest/upload",
        files={"file": ("poa.pdf", pdf.read_bytes(), "application/pdf")},
    )
    upload_id = up.json()["upload_id"]

    start = client.post(f"/api/ingest/pipeline/{upload_id}")
    assert start.status_code == 202
    started = start.json()
    assert started["pages_total"] == 1  # known up front from the upload metadata

    status = client.get(f"/api/ingest/pipeline/{upload_id}/status").json()
    assert status["status"] == "succeeded"  # sync mode under tests -> already done
    assert status["pages_done"] == status["pages_total"] == 1

    # Results are fetched separately (rebuilt from disk), not from the status poll.
    result = client.get(f"/api/ingest/pipeline/{upload_id}/result")
    assert result.status_code == 200
    assert result.json()["pages_processed"] == 1


def test_download_document_streams_byte_preserved_pdf(tmp_path: Path):
    # The Document view's "Download this document" button: one instance -> a
    # standalone PDF, streamed straight from the delivery splitter.
    pdf = _valid_text_pdf(tmp_path / "poa.pdf", "Power of Attorney - attorney-in-fact")
    up = client.post(
        "/api/ingest/upload",
        files={"file": ("poa.pdf", pdf.read_bytes(), "application/pdf")},
    )
    upload_id = up.json()["upload_id"]
    body = run_pipeline(client, upload_id)
    instance_id = body["pages"][0]["document_instance_id"]

    dl = client.get(f"/api/ingest/document/{upload_id}/{instance_id}")
    assert dl.status_code == 200
    assert dl.headers["content-type"] == "application/pdf"
    assert "attachment" in dl.headers["content-disposition"]
    # A real, non-empty PDF (byte-preserved copy of the instance's pages).
    assert dl.content[:5] == b"%PDF-"

    # Unknown instance on a real run -> 404.
    missing = client.get(f"/api/ingest/document/{upload_id}/{'0' * 32}")
    assert missing.status_code == 404


def test_download_document_before_run_is_404(tmp_path: Path):
    pdf = _valid_text_pdf(tmp_path / "eft.pdf", "Electronic Funds Transfer authorization")
    up = client.post(
        "/api/ingest/upload",
        files={"file": ("eft.pdf", pdf.read_bytes(), "application/pdf")},
    )
    upload_id = up.json()["upload_id"]
    # No pipeline run yet -> no records -> 404.
    resp = client.get(f"/api/ingest/document/{upload_id}/{'0' * 32}")
    assert resp.status_code == 404


def test_confirm_upload_runs_real_pipeline(tmp_path: Path):
    # The confirm endpoint is no longer a stub: it runs C1..C8 + C9 over the
    # upload, so a PageRecord is assembled (C5) and audited (C9), and real output
    # artifacts are written.
    pdf = _valid_text_pdf(tmp_path / "poa.pdf", "Power of Attorney - attorney-in-fact")
    up = client.post(
        "/api/ingest/upload",
        files={"file": ("poa.pdf", pdf.read_bytes(), "application/pdf")},
    )
    upload_id = up.json()["upload_id"]

    resp = client.post(f"/api/ingest/confirm/{upload_id}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["saved"] is True
    assert "classified and audited" in body["message"]
    assert body["page_count"] == 1

    # Real artifacts exist (proving it ran the pipeline, not a marker file).
    from backend.api.app import UPLOAD_ROOT

    out_dir = UPLOAD_ROOT / upload_id / "output"
    assert (out_dir / "page_records.jsonl").is_file()
    assert (out_dir / "audit.db").is_file()


# --------------------------------------------------------------------------- #
# E-1 over HTTP: taxonomy types + confirm/correct on an upload's run
# --------------------------------------------------------------------------- #
def test_taxonomy_types_endpoint():
    resp = client.get("/api/taxonomy/types")
    assert resp.status_code == 200
    types = resp.json()
    assert len(types) >= 5
    assert {"name", "family"} <= set(types[0])


def test_upload_review_loop_confirm_and_correct(tmp_path: Path):
    pdf = _valid_text_pdf(tmp_path / "poa.pdf", "Power of Attorney - attorney-in-fact")
    up = client.post(
        "/api/ingest/upload",
        files={"file": ("poa.pdf", pdf.read_bytes(), "application/pdf")},
    )
    upload_id = up.json()["upload_id"]
    run = run_pipeline(client, upload_id)
    page = run["pages"][0]
    assert page["review_status"] == "needs_review"
    assert "rollup_csv" in run["artifacts"]  # F-2 wired into the demo flow
    page_id = f"{page['source_file_id']}#p{page['source_page_number']}"

    # Correct it to another taxonomy type -> reviewed, corrected type applied.
    # The client-sent reviewer_id is IGNORED (M/T6): identity comes from the session
    # (this client is signed in as "admin"), never from the request body.
    reviewed = client.post(
        f"/api/ingest/review/{upload_id}",
        json={
            "page_id": page_id,
            "action": "correct",
            "reviewer_id": "rev.carol",  # ignored — proves client identity is not accepted
            "corrected_type": "Court Order",
        },
    )
    assert reviewed.status_code == 200
    body = reviewed.json()
    updated = body["pages"][0]
    assert updated["review_status"] == "reviewed"
    assert updated["document_type"] == "Court Order"
    assert updated["reviewer_id"] == "admin"  # session actor, not "rev.carol"
    assert body["needs_review"] == 0
    assert body["audit_chain_verified"] is True
    assert "corrections" in body["artifacts"]  # the persisted corrections.csv

    # Invalid corrected type -> 400, atomic (record unchanged).
    bad = client.post(
        f"/api/ingest/review/{upload_id}",
        json={
            "page_id": page_id,
            "action": "correct",
            "reviewer_id": "rev.carol",
            "corrected_type": "Not A Real Type",
        },
    )
    assert bad.status_code == 400


def test_upload_review_reset_undoes_a_correction(tmp_path: Path):
    # E-1 reset over HTTP: a reviewer undoes a correction and the page returns to
    # the queue with its ORIGINAL type, reviewer cleared, needs_review back up.
    pdf = _valid_text_pdf(tmp_path / "poa.pdf", "Power of Attorney - attorney-in-fact")
    up = client.post(
        "/api/ingest/upload",
        files={"file": ("poa.pdf", pdf.read_bytes(), "application/pdf")},
    )
    upload_id = up.json()["upload_id"]
    run = run_pipeline(client, upload_id)
    page = run["pages"][0]
    page_id = f"{page['source_file_id']}#p{page['source_page_number']}"
    orig_type = page["document_type"]
    assert page["review_status"] == "needs_review"

    reviewed = client.post(
        f"/api/ingest/review/{upload_id}",
        json={
            "page_id": page_id,
            "action": "correct",
            "reviewer_id": "rev.carol",
            "corrected_type": "Court Order",
        },
    ).json()
    assert reviewed["pages"][0]["review_status"] == "reviewed"
    assert reviewed["needs_review"] == 0

    reset = client.post(
        f"/api/ingest/review/{upload_id}/reset",
        json={"page_id": page_id, "reviewer_id": "rev.carol"},
    )
    assert reset.status_code == 200
    body = reset.json()
    row = body["pages"][0]
    assert row["review_status"] == "needs_review"
    assert row["document_type"] == orig_type
    assert row["reviewer_id"] is None
    assert body["needs_review"] == 1
    assert body["audit_chain_verified"] is True

    # Nothing left to undo now -> 400 with a clear message.
    again = client.post(
        f"/api/ingest/review/{upload_id}/reset",
        json={"page_id": page_id, "reviewer_id": "rev.carol"},
    )
    assert again.status_code == 400


def test_upload_review_skip_persists_and_resets(tmp_path: Path):
    # H-1 skip over HTTP: a skip is a persisted decision. The page's status becomes
    # 'skipped' (prediction untouched), it drops out of needs_review, and it can be
    # reset back into the queue.
    pdf = _valid_text_pdf(tmp_path / "poa.pdf", "Power of Attorney - attorney-in-fact")
    up = client.post(
        "/api/ingest/upload",
        files={"file": ("poa.pdf", pdf.read_bytes(), "application/pdf")},
    )
    upload_id = up.json()["upload_id"]
    run = run_pipeline(client, upload_id)
    page = run["pages"][0]
    page_id = f"{page['source_file_id']}#p{page['source_page_number']}"
    orig_type = page["document_type"]
    assert page["review_status"] == "needs_review"

    # Skip -> status 'skipped', prediction unchanged, leaves the review queue.
    skipped = client.post(
        f"/api/ingest/review/{upload_id}",
        json={"page_id": page_id, "action": "skip", "reviewer_id": "rev.carol"},
    )
    assert skipped.status_code == 200
    body = skipped.json()
    row = body["pages"][0]
    assert row["review_status"] == "skipped"
    assert row["document_type"] == orig_type  # untouched
    assert row["reviewer_id"] == "admin"  # session actor (M/T6)
    assert body["needs_review"] == 0

    # The skip is audited on the run's hash-chained log.
    from backend.api.app import UPLOAD_ROOT
    from backend.audit import AuditWriter

    out_dir = UPLOAD_ROOT / upload_id / "output"
    writer = AuditWriter(out_dir / "audit.db")
    try:
        actions = {e.action for e in writer.query(page_id=page_id)}
    finally:
        writer.close()
    assert "skipped" in actions

    # Reset returns the skipped page to the queue with its original type.
    reset = client.post(
        f"/api/ingest/review/{upload_id}/reset",
        json={"page_id": page_id, "reviewer_id": "rev.carol"},
    ).json()
    assert reset["pages"][0]["review_status"] == "needs_review"
    assert reset["pages"][0]["document_type"] == orig_type
    assert reset["needs_review"] == 1


def test_full_resolution_page_image(tmp_path: Path):
    """The review workbench's page view renders on demand at full quality."""
    pdf = _valid_text_pdf(tmp_path / "doc.pdf", "Service Retirement Application")
    up = client.post(
        "/api/ingest/upload",
        files={"file": ("doc.pdf", pdf.read_bytes(), "application/pdf")},
    )
    upload_id = up.json()["upload_id"]

    resp = client.get(f"/api/ingest/page/{upload_id}/1")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    # Full-resolution: substantially larger than a thumbnail-capped render.
    thumb = client.get(f"/api/ingest/preview/{upload_id}/1")
    assert len(resp.content) > 0
    if thumb.headers["content-type"] == "image/png":
        assert len(resp.content) >= len(thumb.content)

    # Out-of-range page -> 404 with a clear message.
    assert client.get(f"/api/ingest/page/{upload_id}/99").status_code == 404


# --------------------------------------------------------------------------- #
# Batch review endpoint: POST /api/review/{record_id} against the CONFIGURED
# output dir (hermetic via the G-4 SETTINGS_CONFIG_PATH override).
# --------------------------------------------------------------------------- #
def test_batch_review_endpoint_corrects_configured_run(tmp_path: Path, monkeypatch):
    from urllib.parse import quote

    import yaml

    from backend.orchestrator import Pipeline

    out_dir = tmp_path / "batch_out"
    settings_file = tmp_path / "settings.yaml"
    settings_file.write_text(
        yaml.safe_dump({"paths": {
            "output_dir": str(out_dir),
            "review_queue": str(out_dir / "review_queue.jsonl"),
            "audit_db": str(out_dir / "audit.db"),
            "audit_log": str(out_dir / "pageiq.audit.log"),
            "corrections_db": str(out_dir / "corrections.db"),
        }}),
        encoding="utf-8",
    )
    monkeypatch.setenv("SETTINGS_CONFIG_PATH", str(settings_file))

    input_dir = tmp_path / "in"
    input_dir.mkdir()
    _valid_text_pdf(input_dir / "poa.pdf", "Power of Attorney - attorney-in-fact")
    record = Pipeline().run(input_dir, out_dir).records[0]
    page_id = f"{record.source_file_id}#p{record.source_page_number}"

    # E-3: reject is now a supported action -> 200, status becomes 'rejected',
    # the prediction is left untouched, and a 'rejected' audit event is recorded.
    resp = client.post(
        f"/api/review/{quote(page_id, safe='')}",
        json={"reject": True},
    )
    assert resp.status_code == 200
    rejected = resp.json()
    assert rejected["review_status"] == "rejected"
    assert rejected["reviewer_id"] == "admin"  # session actor (M/T6)

    from backend.audit import AuditWriter

    writer = AuditWriter(out_dir / "audit.db")
    try:
        actions = {e.action for e in writer.query(page_id=page_id)}
    finally:
        writer.close()
    assert "rejected" in actions

    # Correct via the batch endpoint: applied + persisted to the configured run.
    resp = client.post(
        f"/api/review/{quote(page_id, safe='')}",
        json={"corrected_document_type": "Court Order"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["review_status"] == "reviewed"
    assert body["document_type"] == "Court Order"
    assert body["reviewer_id"] == "admin"  # session actor (M/T6)

    refreshed = (out_dir / "page_records.jsonl").read_text(encoding="utf-8")
    assert '"Court Order"' in refreshed

    # corrections.csv accumulates one row per reviewed page (last write wins):
    # this page was rejected then corrected, so exactly one row survives — the
    # correction — never a duplicate and never truncated to a single action.
    import csv as _csv

    with (out_dir / "corrections.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(_csv.DictReader(fh))
    assert [r["page_id"] for r in rows] == [page_id]
    assert rows[0]["action"] == "correct"
    assert rows[0]["corrected_type"] == "Court Order"
    assert rows[0]["reviewer_id"] == "admin"  # session actor (M/T6)


def test_corrections_csv_accumulates_corrected_and_rejected_rows(tmp_path: Path):
    """Both approved and rejected pages land in corrections.csv, one row each.

    Downstream systems distinguish them by ``action``/``corrected_type``: a
    ``correct`` row keeps the reviewed type; a ``reject`` row leaves it empty.
    """
    import csv as _csv

    from backend.api.app import _accumulate_correction
    from backend.api.schemas import ReviewActionIn

    path = tmp_path / "corrections.csv"
    # The reviewer identity is the server-supplied actor (M/T6), passed explicitly —
    # ReviewActionIn no longer carries a client reviewer_id.
    _accumulate_correction(
        path,
        ReviewActionIn(
            page_id="f703a486",
            action="correct",
            corrected_type="WTC Notice of Participation",
        ),
        "demo.reviewer",
    )
    _accumulate_correction(
        path,
        ReviewActionIn(page_id="f703a487", action="reject", corrected_type=None),
        "demo.reviewer",
    )
    _accumulate_correction(
        path,
        ReviewActionIn(
            page_id="f703a488",
            action="correct",
            corrected_type="Death Benefit Claim",
        ),
        "demo.reviewer",
    )
    # Re-reviewing an existing page replaces its row (no duplicate).
    _accumulate_correction(
        path,
        ReviewActionIn(page_id="f703a487", action="correct", corrected_type="Court Order"),
        "demo.reviewer",
    )

    with path.open(encoding="utf-8", newline="") as fh:
        reader = _csv.DictReader(fh)
        assert list(reader.fieldnames) == ["page_id", "action", "corrected_type", "reviewer_id"]
        rows = list(reader)

    by_id = {r["page_id"]: r for r in rows}
    assert len(rows) == 3  # one row per page, insertion order preserved
    assert by_id["f703a486"]["action"] == "correct"
    assert by_id["f703a486"]["corrected_type"] == "WTC Notice of Participation"
    assert by_id["f703a488"]["corrected_type"] == "Death Benefit Claim"
    # Upserted: the reject row became a correction; still one row for the page.
    assert by_id["f703a487"]["action"] == "correct"
    assert by_id["f703a487"]["corrected_type"] == "Court Order"


def test_corrections_csv_excludes_confirmations(tmp_path: Path):
    """Plain confirmations (Apply with the detected type unchanged) are not rows.

    Only corrected and rejected pages belong in corrections.csv; confirming a page
    records nothing, and confirming a previously-corrected page removes its row.
    """
    import csv as _csv

    from backend.api.app import _accumulate_correction
    from backend.api.schemas import ReviewActionIn

    path = tmp_path / "corrections.csv"

    # A confirm alone writes a headers-only file (no data rows).
    _accumulate_correction(
        path,
        ReviewActionIn(page_id="p1", action="confirm", corrected_type=None),
        "rev",
    )
    with path.open(encoding="utf-8", newline="") as fh:
        assert list(_csv.DictReader(fh)) == []

    # A correction is recorded...
    _accumulate_correction(
        path,
        ReviewActionIn(page_id="p2", action="correct", corrected_type="Court Order"),
        "rev",
    )
    # ...but then confirming that same page (reverting to the detected type)
    # removes its row — the page is no longer a correction.
    _accumulate_correction(
        path,
        ReviewActionIn(page_id="p2", action="confirm", corrected_type=None),
        "rev",
    )
    with path.open(encoding="utf-8", newline="") as fh:
        assert list(_csv.DictReader(fh)) == []
