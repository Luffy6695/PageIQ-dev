"""S-1 — health endpoint, metrics endpoint, and structured logging.

Covers TC-S1-01 .. TC-S1-08 from the story, plus the static call-site scan that
Task 4 asks for ("a lint/test step that scans logging call sites for patterns
likely to leak content").

The centrepiece is :func:`test_no_pii_in_logs_across_full_pipeline_run`
(TC-S1-07): it runs the REAL pipeline over a synthetic PDF stuffed with
realistic member PII, captures everything written to the log stream, and asserts
that not one of those strings appears. That test — not the redaction unit tests
above it — is what actually holds the guarantee, because it exercises the whole
call graph rather than the paths someone remembered to check.
"""
from __future__ import annotations

import ast
import io
import json
import logging
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.observability import metrics as metrics_mod
from backend.observability.context import correlation_scope, current_correlation_id
from backend.observability.logging import (
    JsonFormatter,
    configure_logging,
    log_event,
)
from backend.observability.redact import (
    MAX_VALUE_CHARS,
    REDACTED,
    SAFE_FIELDS,
    redact,
    safe_fields,
)
from backend.orchestrator import Pipeline
from tests.test_extract_documents import _valid_text_pdf

REPO_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture()
def captured_logs():
    """Install the JSON logging stack against an in-memory stream.

    Returns the buffer. Restores the previous root handlers afterwards so a test
    that reconfigures logging cannot leak into the rest of the suite.
    """
    root = logging.getLogger()
    saved_handlers, saved_level = list(root.handlers), root.level
    buffer = io.StringIO()
    configure_logging(level=logging.DEBUG, log_format="json", stream=buffer)
    try:
        yield buffer
    finally:
        for handler in list(root.handlers):
            root.removeHandler(handler)
        for handler in saved_handlers:
            root.addHandler(handler)
        root.setLevel(saved_level)


def _lines(buffer: io.StringIO) -> list[dict]:
    """Parse the captured stream into JSON objects, one per line."""
    return [
        json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()
    ]


@pytest.fixture()
def clean_metrics():
    """Give the test a zeroed metrics registry (module-level collectors persist)."""
    metrics_mod.reset_metrics()
    yield
    metrics_mod.reset_metrics()


@pytest.fixture()
def client():
    """An unauthenticated client — /health and /metrics require no session."""
    with TestClient(create_app()) as c:
        yield c


# --------------------------------------------------------------------------- #
# TC-S1-01 / TC-S1-02 — /health liveness + readiness
# --------------------------------------------------------------------------- #
def test_health_returns_200_when_live_and_ready(client):
    """TC-S1-01 — a healthy instance answers 200 with liveness = pass."""
    resp = client.get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["liveness"] == "pass"
    assert body["readiness"] == "pass"
    assert body["status"] == "ok"
    # Per-check detail is what an operator reads when it goes red.
    assert {c["name"] for c in body["checks"]} == {"config", "database"}
    assert all(c["status"] == "pass" for c in body["checks"])


def test_health_reports_503_when_config_unavailable(client, monkeypatch):
    """TC-S1-02 — readiness reflects REAL dependency state, not a cached boot value.

    Points the settings loader at a path that does not exist, exactly as if the
    config file had been deleted or a mount had dropped out from under a running
    instance. The process is still perfectly alive, so this must be a *readiness*
    failure (503, stop routing traffic here) and never a liveness one.
    """
    monkeypatch.setenv("SETTINGS_CONFIG_PATH", str(REPO_ROOT / "config" / "gone.yaml"))

    resp = client.get("/health")

    assert resp.status_code == 503
    body = resp.json()
    assert body["liveness"] == "pass", "a missing config file must not fail liveness"
    assert body["readiness"] == "fail"
    config_check = next(c for c in body["checks"] if c["name"] == "config")
    assert config_check["status"] == "fail"
    assert "FileNotFoundError" in config_check["detail"] or "not found" in config_check["detail"]


def test_api_health_matches_root_health(client):
    """The legacy /api/health path answers with the same payload and status."""
    root, api = client.get("/health"), client.get("/api/health")

    assert root.status_code == api.status_code == 200
    assert root.json()["liveness"] == api.json()["liveness"] == "pass"
    assert api.json()["version"] == root.json()["version"]


def test_health_needs_no_authentication(client):
    """A load balancer cannot hold a session, so the probe must be open."""
    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 200
    # Contrast: a business endpoint is still gated.
    assert client.get("/api/review/queue").status_code == 401


# --------------------------------------------------------------------------- #
# TC-S1-03 / TC-S1-04 — /metrics
# --------------------------------------------------------------------------- #
def test_metrics_endpoint_is_valid_prometheus_format(client, clean_metrics):
    """TC-S1-03 — the body parses with a standard Prometheus client parser."""
    from prometheus_client.parser import text_string_to_metric_families

    resp = client.get("/metrics")

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain")
    families = list(text_string_to_metric_families(resp.text))
    assert families, "exposition body parsed to zero metric families"
    # Parsing is the real assertion; this just proves it is OUR exposition.
    assert any(f.name.startswith("pageiq_") for f in families)


def test_metrics_include_all_four_required_categories(client, clean_metrics):
    """TC-S1-04 — throughput, queue depth, error rate, and worker status are present.

    Deliberately scraped on a *fresh* registry with no traffic: the four series
    must exist at zero rather than being absent. An absent series renders as "no
    data" on a dashboard, which reads identically to a broken scrape — the
    opposite of what an SRE needs at 3am.
    """
    body = client.get("/metrics").text

    assert "pageiq_pages_processed_total" in body  # throughput (counter)
    assert "pageiq_queue_depth" in body  # queue depth (gauge)
    assert "pageiq_errors_total" in body  # error rate (counter)
    assert "pageiq_workers" in body  # worker status (gauge)
    # Pre-initialised label combinations, not just the HELP/TYPE headers.
    assert 'pageiq_workers{state="active"} 0.0' in body
    assert 'pageiq_queue_depth{queue="batch"} 0.0' in body
    assert 'pageiq_errors_total{kind="classify"} 0.0' in body


def test_metrics_have_sane_values_after_processing_pages(client, clean_metrics, tmp_path):
    """TC-S1-04 — the counters actually move when the pipeline processes pages."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _valid_text_pdf(input_dir / "poa.pdf", "Power of Attorney - attorney-in-fact")
    _valid_text_pdf(input_dir / "w4p.pdf", "W-4P withholding certificate")

    Pipeline().run(input_dir, tmp_path / "out")
    body = client.get("/metrics").text

    processed = re.search(
        r'pageiq_pages_processed_total\{outcome="success",stage="pipeline"\} ([\d.]+)', body
    )
    assert processed is not None, f"throughput series missing from:\n{body}"
    assert float(processed.group(1)) == 2.0
    # Duration histogram observed the same pages.
    count = re.search(r'pageiq_page_duration_seconds_count\{stage="pipeline"\} ([\d.]+)', body)
    assert count is not None and float(count.group(1)) == 2.0
    # A clean run leaves the queue empty and no errors.
    assert 'pageiq_queue_depth{queue="pipeline"} 0.0' in body
    assert 'pageiq_errors_total{kind="page"} 0.0' in body


def test_error_metric_increments_on_a_failed_page(clean_metrics):
    """TC-S1-08 — a page-level failure moves the error counter."""
    before = client_error_count()
    metrics_mod.record_error("page")
    metrics_mod.record_error("extract")
    assert client_error_count() == before + 1

    body = metrics_mod.render_metrics().decode()
    assert 'pageiq_errors_total{kind="extract"} 1.0' in body


def client_error_count() -> float:
    """Current value of ``pageiq_errors_total{kind="page"}``."""
    body = metrics_mod.render_metrics().decode()
    match = re.search(r'pageiq_errors_total\{kind="page"\} ([\d.]+)', body)
    return float(match.group(1)) if match else 0.0


def test_unknown_error_kind_folds_into_unexpected(clean_metrics):
    """Label cardinality stays bounded — an arbitrary kind cannot mint a new series."""
    metrics_mod.record_error("something-we-never-declared")

    body = metrics_mod.render_metrics().decode()
    assert 'pageiq_errors_total{kind="unexpected"} 1.0' in body
    assert "something-we-never-declared" not in body


# --------------------------------------------------------------------------- #
# TC-S1-05 / TC-S1-06 — structured JSON logs + correlation ids
# --------------------------------------------------------------------------- #
def test_log_lines_are_valid_json_with_standard_fields(captured_logs):
    """TC-S1-05 — every line parses as JSON and carries the standard field set."""
    logger = logging.getLogger("backend.test_s1")
    with correlation_scope("run-fixed-id"):
        log_event(logger, logging.INFO, "pipeline.start", pages=3)
        logger.warning("a plain unstructured call still gets structured")

    lines = _lines(captured_logs)
    assert len(lines) == 2
    for line in lines:
        assert set(line) >= {"timestamp", "level", "correlation_id", "component", "message"}
        assert line["correlation_id"] == "run-fixed-id"
        assert line["component"] == "test_s1"
    assert lines[0]["event"] == "pipeline.start"
    assert lines[0]["pages"] == 3
    assert lines[1]["level"] == "WARNING"


def test_correlation_id_is_consistent_across_one_run(captured_logs, tmp_path):
    """TC-S1-06 — every line of one pipeline run shares an id; the next run differs.

    This is the property that makes the log stream usable: an operator can pull a
    whole run with one query. It also proves the id is minted at the orchestration
    layer and inherited, not regenerated per stage.
    """
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _valid_text_pdf(input_dir / "poa.pdf", "Power of Attorney - attorney-in-fact")

    Pipeline().run(input_dir, tmp_path / "out1")
    first = {line["correlation_id"] for line in _lines(captured_logs) if line["correlation_id"]}
    assert len(first) == 1, f"one run produced several correlation ids: {first}"

    Pipeline().run(input_dir, tmp_path / "out2")
    all_ids = {line["correlation_id"] for line in _lines(captured_logs) if line["correlation_id"]}
    assert len(all_ids) == 2, "a second run must get a fresh correlation id"

    # Stage names ride along, so a query can narrow to one stage of one run.
    stages = {line.get("stage") for line in _lines(captured_logs)}
    assert {"extract", "segment", "tag", "route", "export"} <= stages


def test_worker_threads_inherit_the_run_correlation_id(captured_logs):
    """Threads do not inherit contextvars — the explicit hand-off must work.

    Regression guard for the subtlest failure mode in S-1: everything looks fine
    single-threaded, then a K-1 batch run emits worker lines with a null id and
    the run becomes unsearchable exactly when parallelism made it matter.
    """
    import threading

    from backend.observability import context as log_context

    logger = logging.getLogger("backend.test_s1_thread")

    def worker(parent):
        log_context.restore(parent)
        log_event(logger, logging.INFO, "batch.page.done", worker_id="w0")

    with correlation_scope("batch-thread-test"):
        captured = log_context.capture()
        thread = threading.Thread(target=worker, args=(captured,))
        thread.start()
        thread.join()

    worker_lines = [line for line in _lines(captured_logs) if line.get("event") == "batch.page.done"]
    assert len(worker_lines) == 1
    assert worker_lines[0]["correlation_id"] == "batch-thread-test"


def test_correlation_id_flows_from_http_request_header(client, captured_logs):
    """An upstream proxy's id is adopted end to end and echoed back."""
    resp = client.get("/api/taxonomy/types", headers={"X-Correlation-ID": "req-from-proxy"})

    assert resp.headers["x-correlation-id"] == "req-from-proxy"
    # 401 (unauthenticated) is fine — the id must ride regardless of the outcome.
    assert resp.status_code in (200, 401)


def test_hostile_inbound_correlation_id_is_rejected(client):
    """A newline-bearing header must not become a log-injection vector."""
    resp = client.get("/health", headers={"X-Correlation-ID": "abc\ndef injected"})

    echoed = resp.headers["x-correlation-id"]
    assert "\n" not in echoed
    assert echoed.startswith("req-"), "a malformed inbound id must be replaced, not adopted"


# --------------------------------------------------------------------------- #
# TC-S1-07 — no PII or document content in logs
# --------------------------------------------------------------------------- #
#: Realistic member PII planted in the synthetic document. Every one of these must
#: be absent from the log stream after a full run.
_PII_STRINGS = [
    "Margaret Ellsworth",
    "123-45-6789",
    "Member ID: FPF-99881",
    "margaret.ellsworth@example.com",
    "(212) 555-0147",
    "beneficiary is my daughter Clara Ellsworth",
]


def test_redact_scrubs_pii_patterns():
    """Unit: the scrubber removes each PII class it claims to handle."""
    assert "123-45-6789" not in redact("SSN 123-45-6789 on file")
    assert REDACTED in redact("SSN 123-45-6789 on file")
    assert "Margaret Ellsworth" not in redact("Member Name: Margaret Ellsworth")
    assert "a@b.example.com" not in redact("contact a@b.example.com")
    assert "FPF-99881" not in redact("Member ID: FPF-99881")


def test_redact_caps_length_so_page_text_can_never_fit():
    """The length cap is the backstop no regex can provide.

    Page text is unstructured, so pattern matching alone cannot guarantee
    anything about it. A hard character ceiling can: whatever leaks, it cannot be
    a document.
    """
    page_text = "The quick brown fox jumps over the lazy dog. " * 50

    scrubbed = redact(page_text)

    assert len(scrubbed) <= MAX_VALUE_CHARS + len("…[truncated]")
    assert scrubbed.endswith("…[truncated]")


def test_unapproved_field_names_are_dropped_with_their_names_recorded():
    """The allowlist drops the value but keeps the omission visible."""
    approved, dropped = safe_fields(
        {"pages": 4, "member_name": "Margaret Ellsworth", "page_text": "…"}
    )

    assert approved == {"pages": 4}
    assert sorted(dropped) == ["member_name", "page_text"]
    assert "member_name" not in SAFE_FIELDS and "page_text" not in SAFE_FIELDS


def test_approved_key_carrying_an_object_is_reduced_to_its_type():
    """The one way an allowlist alone could be defeated: a whole record on a safe key."""

    class FakeRecord:
        def __str__(self):  # pragma: no cover - must never be called
            return "Margaret Ellsworth 123-45-6789"

    approved, _ = safe_fields({"count": FakeRecord()})

    assert approved == {"count": "<FakeRecord>"}


def test_exception_messages_are_scrubbed(captured_logs):
    """A raised message can embed a page snippet — the formatter must catch it."""
    logger = logging.getLogger("backend.test_s1_exc")
    try:
        raise ValueError("could not parse page for Member Name: Margaret Ellsworth 123-45-6789")
    except ValueError:
        logger.exception("extract failed")

    output = captured_logs.getvalue()
    assert "Margaret Ellsworth" not in output
    assert "123-45-6789" not in output
    assert "exception" in _lines(captured_logs)[0]


def test_no_pii_in_logs_across_full_pipeline_run(captured_logs, tmp_path):
    """TC-S1-07 — the acceptance test: run the real pipeline, grep the logs, expect nothing.

    A synthetic blob is filled with realistic member PII, pushed through the whole
    pipeline at DEBUG (the noisiest setting, so nothing is hidden by log level),
    and every planted string is searched for in the captured output.

    This is the test that makes the constraint real. The unit tests above check
    the mechanisms; only this one exercises the actual call graph — including the
    log lines nobody thought about.
    """
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    body = (
        "BENEFICIARY DESIGNATION FORM FPF-14\n"
        "Member Name: Margaret Ellsworth\n"
        "SSN: 123-45-6789\n"
        "Member ID: FPF-99881\n"
        "Email: margaret.ellsworth@example.com\n"
        "Phone: (212) 555-0147\n"
        "I direct that my beneficiary is my daughter Clara Ellsworth.\n"
    )
    _valid_text_pdf(input_dir / "beneficiary.pdf", body)

    result = Pipeline().run(input_dir, tmp_path / "out")
    assert result.pages_processed == 1, "the run itself must succeed for this to prove anything"

    output = captured_logs.getvalue()
    assert output.strip(), "no logs captured — the test would pass vacuously"
    for secret in _PII_STRINGS:
        assert secret not in output, f"PII leaked into logs: {secret!r}"
    # And the document's body text at large, not just the flagged strings.
    assert "BENEFICIARY DESIGNATION FORM" not in output
    assert "I direct that my beneficiary" not in output


def test_pipeline_still_logs_useful_operational_detail(captured_logs, tmp_path):
    """The guard must not have been achieved by logging nothing at all.

    A scrubber that empties the log stream would pass every PII assertion above
    and leave the SRE team with the same black box S-1 set out to fix.
    """
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _valid_text_pdf(input_dir / "poa.pdf", "Power of Attorney - attorney-in-fact")

    Pipeline().run(input_dir, tmp_path / "out")

    events = {line.get("event") for line in _lines(captured_logs)}
    assert {"pipeline.start", "pipeline.classified", "pipeline.routed", "pipeline.done"} <= events
    done = next(line for line in _lines(captured_logs) if line.get("event") == "pipeline.done")
    assert done["pages"] == 1
    assert done["duration_seconds"] >= 0
    assert "pages_per_hour" in done


# --------------------------------------------------------------------------- #
# Task 4 — static scan of logging call sites
# --------------------------------------------------------------------------- #
#: Identifiers that must never be passed to a logging call. These are the names
#: under which document content and PII travel through this codebase.
_FORBIDDEN_LOG_ARGS = frozenset(
    {
        "page_text",
        "text",
        "extracted_fields",
        "member_name",
        "member_identifier",
        "page_texts",
        "text_snippet",
        "snippets",
        "body",
        "content",
    }
)

_LOG_METHODS = frozenset(
    {"debug", "info", "warning", "warn", "error", "exception", "critical", "log"}
)


def _logging_call_offences(tree: ast.AST, path: Path) -> list[str]:
    """Find logging calls whose arguments reference a content-bearing name."""
    offences: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in _LOG_METHODS:
            continue
        target = node.func.value
        # logger.info(...) / self.logger.info(...) / log_event(logger, ...)
        if not (isinstance(target, ast.Name) and "log" in target.id.lower()) and not (
            isinstance(target, ast.Attribute) and "log" in target.attr.lower()
        ):
            continue
        for arg in [*node.args, *(kw.value for kw in node.keywords)]:
            for inner in ast.walk(arg):
                name = None
                if isinstance(inner, ast.Name):
                    name = inner.id
                elif isinstance(inner, ast.Attribute):
                    name = inner.attr
                if name in _FORBIDDEN_LOG_ARGS:
                    offences.append(f"{path}:{node.lineno} logs {name!r}")
    return offences


def test_no_logging_call_site_references_document_content():
    """Task 4 — catch a likely leak at review time, not after it reaches production.

    A static scan over ``backend/`` for logging calls that mention the identifiers
    document text and PII travel under. It cannot prove absence (the runtime
    scrubber is what does that), but it fails fast and points at the line, which
    is what a reviewer needs.
    """
    offences: list[str] = []
    for path in sorted((REPO_ROOT / "backend").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        offences.extend(_logging_call_offences(tree, path.relative_to(REPO_ROOT)))

    assert not offences, "logging call sites reference document content:\n" + "\n".join(offences)


def test_safe_fields_allowlist_has_no_content_bearing_names():
    """The allowlist itself is the security boundary — guard it against drift.

    Adding ``member_name`` to SAFE_FIELDS would silently undo the whole story, and
    it is a one-line diff someone could make in good faith while chasing a bug.
    """
    assert not (SAFE_FIELDS & _FORBIDDEN_LOG_ARGS), (
        f"content-bearing names in the allowlist: {sorted(SAFE_FIELDS & _FORBIDDEN_LOG_ARGS)}"
    )


def test_json_formatter_drops_unapproved_extra_fields():
    """A caller's ``extra={...}`` bypasses log_event — the formatter must still filter."""
    record = logging.LogRecord(
        name="backend.test", level=logging.INFO, pathname=__file__, lineno=1,
        msg="something happened", args=(), exc_info=None,
    )
    record.member_name = "Margaret Ellsworth"
    record.pages = 7

    rendered = json.loads(JsonFormatter().format(record))

    assert rendered["pages"] == 7
    assert "member_name" not in rendered
    assert rendered["dropped_fields"] == ["member_name"]
    assert "Margaret Ellsworth" not in json.dumps(rendered)


def test_text_format_still_scrubs():
    """``log_format: text`` is a display choice, never a downgrade of the guarantee."""
    root = logging.getLogger()
    saved, saved_level = list(root.handlers), root.level
    buffer = io.StringIO()
    try:
        configure_logging(level=logging.INFO, log_format="text", stream=buffer)
        logging.getLogger("backend.test_s1_text").info(
            "row failed for Member Name: Margaret Ellsworth (123-45-6789)"
        )
    finally:
        for handler in list(root.handlers):
            root.removeHandler(handler)
        for handler in saved:
            root.addHandler(handler)
        root.setLevel(saved_level)

    output = buffer.getvalue()
    assert "Margaret Ellsworth" not in output
    assert "123-45-6789" not in output
    assert REDACTED in output


def test_foreign_log_handlers_are_scrubbed_not_deleted():
    """A host's own handler keeps working — and cannot receive unscrubbed text.

    Deleting foreign handlers would guarantee the PII property but silently break
    an operator's log capture (and pytest's ``caplog``). Instead they are kept and
    filtered, so both properties hold at once.
    """
    root = logging.getLogger()
    saved, saved_level = list(root.handlers), root.level
    foreign_buffer = io.StringIO()
    foreign = logging.StreamHandler(foreign_buffer)
    foreign.setFormatter(logging.Formatter("%(message)s"))
    our_buffer = io.StringIO()
    try:
        root.handlers = [foreign]
        configure_logging(level=logging.INFO, log_format="json", stream=our_buffer)
        assert foreign in root.handlers, "a host's handler must survive configuration"

        logging.getLogger("backend.test_s1_foreign").info(
            "row failed for Member Name: Margaret Ellsworth (123-45-6789)"
        )
    finally:
        root.handlers = saved
        root.setLevel(saved_level)

    foreign_output = foreign_buffer.getvalue()
    assert foreign_output.strip(), "the foreign handler stopped receiving records"
    assert "Margaret Ellsworth" not in foreign_output
    assert "123-45-6789" not in foreign_output
    # And our own handler still produced a well-formed, scrubbed JSON line.
    ours = json.loads(our_buffer.getvalue().splitlines()[0])
    assert "Margaret Ellsworth" not in json.dumps(ours)


def test_repeated_configuration_does_not_duplicate_log_lines():
    """create_app() and a CLI command can both configure logging in one process."""
    root = logging.getLogger()
    saved, saved_level = list(root.handlers), root.level
    buffer = io.StringIO()
    try:
        root.handlers = []
        configure_logging(level=logging.INFO, log_format="json", stream=buffer)
        configure_logging(level=logging.INFO, log_format="json", stream=buffer)
        logging.getLogger("backend.test_s1_dup").info("once")
    finally:
        root.handlers = saved
        root.setLevel(saved_level)

    assert len(buffer.getvalue().strip().splitlines()) == 1


def test_pdf_libraries_cannot_log_at_debug():
    """pdfminer's DEBUG output is raw page text — pin it regardless of our level.

    Discovered by TC-S1-07: with root at DEBUG, ``pdfminer.psparser`` streamed the
    document's prose into the log. No pattern can redact free-form text, so the
    only sound fix is that these loggers never emit it.
    """
    root = logging.getLogger()
    saved, saved_level = list(root.handlers), root.level
    buffer = io.StringIO()
    try:
        root.handlers = []
        logging.getLogger("pdfminer").setLevel(logging.DEBUG)
        configure_logging(level=logging.DEBUG, log_format="json", stream=buffer)

        assert logging.getLogger("pdfminer").level == logging.WARNING
        logging.getLogger("pdfminer.psparser").debug(
            "add_results: I direct that my beneficiary is my daughter Clara Ellsworth"
        )
    finally:
        root.handlers = saved
        root.setLevel(saved_level)

    assert "Clara Ellsworth" not in buffer.getvalue()


def test_correlation_scope_restores_the_previous_id():
    """Nesting is safe — an inner scope must not clobber the outer run's id."""
    with correlation_scope("outer"):
        assert current_correlation_id() == "outer"
        with correlation_scope("inner"):
            assert current_correlation_id() == "inner"
        assert current_correlation_id() == "outer"
    assert current_correlation_id() is None
