"""O-6 — cross-wave duplicate detection: fingerprints, matching, routing, delivery.

Mapped to the story's acceptance criteria (docs/V11_STORIES_R1_O4_O5_O6.md):

* AC-O6-1   every page writes a fingerprint row exactly once; re-processing upserts
* AC-O6-2   an exact match is flagged ``duplicate``, linked, and NEVER auto-approved
* AC-O6-3   a near match is flagged the same way, with the similarity recorded;
            matching is deterministic, pure-Python, offline
* AC-O6-4   cross-wave detection, and ``scope: wave`` restricting it
* AC-O6-5   the prior instance is resolvable — ids, wave, instance, package path
* AC-O6-6   the delivery split withholds duplicates and reconciliation still closes
* AC-O6-7   exception precedence is identical in the sequential and parallel paths
* AC-O6-8   a reviewer can clear a false positive, and flag a missed duplicate
* AC-O6-9   lookup is an index hit — per-page work is flat as the corpus grows
* AC-O6-10  fully off-switchable; the migration round-trips

The fingerprint algorithm is exercised directly (pure functions, no store) and the
store is exercised against a real SQLite file, so the tests cover the same two layers
the production code separates: :mod:`backend.duplicates` (algorithm) and
:mod:`backend.batch.fingerprints` (store + lookup).
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from backend.batch.fingerprints import (
    KIND_EXACT,
    KIND_NEAR,
    SCOPE_GLOBAL,
    SCOPE_WAVE,
    DuplicateDecision,
    FingerprintStore,
    detect_and_record,
)
from backend.duplicates import (
    BUCKET_BITS,
    MIN_TOKENS_FOR_NEAR,
    SIMHASH_BITS,
    bucket_of,
    bucket_probes,
    content_hash,
    fingerprint_text,
    from_signed64,
    hamming_distance,
    normalize_text,
    similarity,
    simhash,
    to_signed64,
)
from backend.models import ExceptionReason, PageRecord, ReviewStatus, RoutingReason


# --------------------------------------------------------------------------- #
# Fixtures & helpers
# --------------------------------------------------------------------------- #
#: The engine under test. ``FingerprintStore(path)`` always resolves a bare path to
#: SQLite (see backend.db.resolve_store_url), so on the CI PostgreSQL job these tests
#: would otherwise pass without ever touching PostgreSQL — and the one thing only
#: PostgreSQL can prove is the signed-BIGINT path (a SimHash is unsigned; ~half of all
#: fingerprints exceed 2**63-1 and psycopg rejects them, while SQLite accepts them
#: silently). When DATABASE_URL names a non-SQLite engine, the store fixture targets
#: it directly so that path is exercised for real.
_TARGET_URL = os.environ.get("DATABASE_URL", "")
_ON_POSTGRES = "postgres" in _TARGET_URL


@pytest.fixture()
def store(tmp_path):
    """An isolated fingerprint corpus on whichever engine is under test.

    On SQLite (the default) each test gets its own file. On PostgreSQL the store
    shares the configured database, so the table is truncated per test to keep the
    isolation the assertions rely on — several of them count rows or assert "no prior
    instance", which leaked state would silently break.
    """
    if _ON_POSTGRES:
        s = FingerprintStore(_TARGET_URL)
        from sqlalchemy import text

        with s._engine.begin() as conn:
            conn.execute(text("TRUNCATE TABLE document_fingerprints"))
    else:
        s = FingerprintStore(str(tmp_path / "fingerprints.db"))
    yield s
    s.close()


# A realistic page — ~134 tokens, the length backend/duplicates.py calibrated the
# 0.88 default against. Page length matters to near matching: a fixed number of OCR
# errors perturbs proportionally more shingles on a short page, so a 40-token fixture
# would sit below threshold and would be testing the fixture, not the feature.
PAGE_A = (
    "Pension Scheme Member Record. Member Number 884213. Surname Whitfield. "
    "Forename Margaret Alice. Date of Birth 14 March 1951. Scheme Reference "
    "PS/2019/04412. Contribution history attached for the period 1974 to 2016. "
    "Signed by the scheme administrator on 3 June 2019. Employment commenced "
    "2 September 1974 at the Brantwood Engineering Works, payroll number 41822, "
    "grade Technical Officer Band 4. Normal retirement date 14 March 2016. "
    "Accrued pensionable service 41 years 6 months. Final pensionable salary "
    "28450 pounds per annum. Spouse nominated for survivor benefits, relationship "
    "spouse, date of birth 22 July 1953. Transfer in from the Brantwood Staff "
    "Scheme credited 1 April 1981. Additional voluntary contributions held with "
    "the scheme AVC provider under reference AVC/884213/B. This record supersedes "
    "the entry dated 9 January 2018 and is certified correct by the pensions office."
)
# The SAME page re-scanned: one word mangled the way OCR mangles a surname.
# Measures ~0.891 — just above the 0.88 default, which is the realistic case the
# threshold is tuned to catch.
PAGE_A_RESCAN = PAGE_A.replace("Whitfield", "Whitfleld")

# A genuinely different document (~0.50 against PAGE_A).
PAGE_B = (
    "Death Certificate. Registration District Camden. Entry Number 217. "
    "Name of deceased Harold Peter Grimes. Occupation retired shipwright. "
    "Cause of death certified by Dr A. Nayar on 11 November 2004. "
    "Registrar signature and seal applied at the register office. Place of death "
    "Saint Pancras Hospital, London. Informant Marjorie Grimes, daughter, of "
    "14 Ferndale Road. Date of registration 15 November 2004. Age at death 81 "
    "years. Maiden surname of mother Ellis. Certified to be a true copy of an "
    "entry in a register in my custody."
)

# A third unrelated document, for tests that need two independent non-matching
# probes against the same corpus.
PAGE_C = (
    "Deed of Assignment of Leasehold Property. This deed is made the fourth day "
    "of October between Alderman Holdings Limited of Queens Chambers, Leeds, and "
    "Rowan Fielding of 8 Carlow Terrace, Wakefield. Whereas the assignor is "
    "registered proprietor of the leasehold land comprised in title number "
    "WYK884120 for a term of ninety nine years from 25 December 1968 at a yearly "
    "ground rent of forty pounds. Now this deed witnesseth that in consideration "
    "of the sum of ninety two thousand five hundred pounds paid by the assignee "
    "the assignor hereby assigns unto the assignee all that leasehold land to "
    "hold the same for the residue of the term granted. Executed as a deed and "
    "delivered in the presence of the attesting witnesses named below."
)


def _record(
    page: int = 1,
    *,
    source_file_id: str = "blobA",
    document_type: str = "Pension Record",
    confidence: float = 0.99,
    exception_reason: ExceptionReason | None = None,
    duplicate_of_page_id: str | None = None,
    duplicate_of_wave_id: str | None = None,
    duplicate_similarity: float | None = None,
) -> PageRecord:
    return PageRecord(
        source_file_id=source_file_id,
        source_file_name=f"{source_file_id}.pdf",
        source_page_number=page,
        document_instance_id=f"{source_file_id}__doc_01",
        page_of_document="1/1",
        document_family="Pensions",
        document_type=document_type,
        classification_confidence=confidence,
        review_status=ReviewStatus.AUTO_APPROVED,
        classified_at=datetime(2026, 7, 30, 9, 0),
        classifier_version="baseline-0.1",
        exception_reason=exception_reason,
        duplicate_of_page_id=duplicate_of_page_id,
        duplicate_of_wave_id=duplicate_of_wave_id,
        duplicate_similarity=duplicate_similarity,
    )


def _detect(store, page_id, text, **kw) -> DuplicateDecision:
    """detect_and_record with the boilerplate provenance filled in."""
    kw.setdefault("source_file_id", page_id.split("#")[0])
    kw.setdefault("source_page_number", 1)
    return detect_and_record(store, page_id, text, **kw)


# --------------------------------------------------------------------------- #
# AC-O6-3 — the algorithm: deterministic, pure-Python, offline
# --------------------------------------------------------------------------- #
class TestFingerprintAlgorithm:
    def test_normalization_folds_case_punctuation_and_whitespace(self):
        assert normalize_text("Hello,   WORLD!") == normalize_text("hello world")

    def test_normalization_keeps_digits(self):
        """Digits carry document identity — two members' forms must NOT collide."""
        a = normalize_text("Member Number 884213")
        b = normalize_text("Member Number 992004")
        assert a != b
        assert "884213" in a

    def test_normalization_strips_accents(self):
        """OCR reports accents inconsistently on the same glyph."""
        assert normalize_text("café") == normalize_text("cafe")

    def test_content_hash_is_stable_across_formatting(self):
        assert content_hash("Hello,  World!") == content_hash("hello world")

    def test_content_hash_differs_for_different_text(self):
        assert content_hash(PAGE_A) != content_hash(PAGE_B)

    def test_content_hash_is_deterministic_across_processes(self):
        """Not Python's hash() — a fresh interpreter must agree, or cross-run
        comparison (the whole point of a fingerprint) is broken."""
        code = (
            "from backend.duplicates import content_hash, simhash;"
            f"print(content_hash({PAGE_A!r}));print(simhash({PAGE_A!r}))"
        )
        out = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, cwd=Path(__file__).resolve().parent.parent,
        )
        assert out.returncode == 0, out.stderr
        digest, near = out.stdout.strip().splitlines()
        assert digest == content_hash(PAGE_A)
        assert int(near) == simhash(PAGE_A)

    def test_simhash_is_64_bit_and_similar_for_a_rescan(self):
        a, b = simhash(PAGE_A), simhash(PAGE_A_RESCAN)
        assert 0 <= a < (1 << SIMHASH_BITS)
        # A re-scan diverging by one word stays comfortably above the 0.88 default.
        assert similarity(a, b) >= 0.88

    def test_simhash_separates_unrelated_documents(self):
        assert similarity(simhash(PAGE_A), simhash(PAGE_B)) < 0.88

    def test_short_pages_get_no_near_hash(self):
        """Below MIN_TOKENS_FOR_NEAR a fingerprint collides with everything, so the
        module refuses rather than guessing (blank pages are exactly that set)."""
        assert simhash("one two three") is None
        fp = fingerprint_text("one two three")
        assert fp.near_hash is None and fp.near_bucket is None
        assert not fp.has_near
        # ...but it still gets an exact fingerprint.
        assert fp.content_hash

    def test_min_tokens_boundary(self):
        assert simhash(" ".join(f"w{i}" for i in range(MIN_TOKENS_FOR_NEAR - 1))) is None
        assert simhash(" ".join(f"w{i}" for i in range(MIN_TOKENS_FOR_NEAR))) is not None

    def test_empty_text_is_handled(self):
        fp = fingerprint_text("")
        assert fp.near_hash is None and fp.content_hash

    def test_hamming_and_similarity_are_consistent(self):
        a, b = simhash(PAGE_A), simhash(PAGE_B)
        assert similarity(a, b) == 1.0 - hamming_distance(a, b) / SIMHASH_BITS
        assert similarity(a, a) == 1.0

    def test_signed64_roundtrip_covers_the_top_bit(self):
        """~Half of all fingerprints have the top bit set; BIGINT is signed."""
        for value in (0, 1, (1 << 63) - 1, 1 << 63, (1 << 64) - 1):
            signed = to_signed64(value)
            assert -(1 << 63) <= signed < (1 << 63)
            assert from_signed64(signed) == value

    def test_bucket_probes_are_bounded_and_include_own_bucket(self):
        """The bound is what keeps the lookup O(log N) rather than O(N)."""
        fp = simhash(PAGE_A)
        probes = bucket_probes(fp)
        assert probes[0] == bucket_of(fp)
        assert len(probes) == BUCKET_BITS + 1
        assert len(set(probes)) == BUCKET_BITS + 1


# --------------------------------------------------------------------------- #
# AC-O6-1 — one fingerprint row per page, idempotent across re-processing
# --------------------------------------------------------------------------- #
class TestFingerprintRecording:
    def test_every_page_records_a_row(self, store):
        _detect(store, "blobA#p1", PAGE_A)
        _detect(store, "blobB#p1", PAGE_B)
        assert store.count() == 2

    def test_reprocessing_upserts_rather_than_duplicating(self, store):
        """A resume or quarantine retry must not add a second instance."""
        _detect(store, "blobA#p1", PAGE_A)
        _detect(store, "blobA#p1", PAGE_A)
        _detect(store, "blobA#p1", PAGE_A)
        assert store.count() == 1

    def test_reprocessing_never_flags_a_page_as_its_own_duplicate(self, store):
        first = _detect(store, "blobA#p1", PAGE_A)
        again = _detect(store, "blobA#p1", PAGE_A)
        assert not first.is_duplicate
        assert not again.is_duplicate, "a resumed page matched itself"

    def test_reprocessing_the_original_stays_the_original(self, store):
        """With copies recorded AFTER it, re-processing the first must still say
        'not a duplicate' — the answer must not depend on how many times a page has
        been processed since."""
        _detect(store, "blobA#p1", PAGE_A)
        _detect(store, "blobB#p1", PAGE_A)
        _detect(store, "blobC#p1", PAGE_A)
        assert not _detect(store, "blobA#p1", PAGE_A).is_duplicate

    def test_same_timestamp_pair_does_not_point_at_each_other(self, store):
        """Identical stamps are not a total order; page_id breaks the tie."""
        now = datetime(2026, 7, 30, 12, 0)
        _detect(store, "blobA#p1", PAGE_A, now=now)
        second = _detect(store, "blobB#p1", PAGE_A, now=now)
        assert second.is_duplicate
        assert not _detect(store, "blobA#p1", PAGE_A, now=now).is_duplicate

    def test_first_seen_at_is_preserved_on_update(self, store):
        _detect(store, "blobA#p1", PAGE_A, now=datetime(2026, 7, 1, 8, 0))
        first_seen = store.get("blobA#p1").first_seen_at
        _detect(store, "blobA#p1", PAGE_A, now=datetime(2026, 7, 30, 8, 0))
        assert store.get("blobA#p1").first_seen_at == first_seen

    def test_provenance_is_recorded(self, store):
        _detect(
            store, "blobA#p1", PAGE_A,
            source_file_name="a.pdf", document_instance_id="blobA__doc_01",
            wave_id="wave-1", run_id="run-1",
        )
        row = store.get("blobA#p1")
        assert row.source_file_name == "a.pdf"
        assert row.document_instance_id == "blobA__doc_01"
        assert row.wave_id == "wave-1"
        assert row.run_id == "run-1"


# --------------------------------------------------------------------------- #
# AC-O6-2 / AC-O6-3 — exact and near matching
# --------------------------------------------------------------------------- #
class TestMatching:
    def test_exact_duplicate_is_detected(self, store):
        _detect(store, "blobA#p1", PAGE_A)
        decision = _detect(store, "blobB#p1", PAGE_A)
        assert decision.is_duplicate
        assert decision.match.kind == KIND_EXACT
        assert decision.match.page_id == "blobA#p1"
        assert decision.match.similarity == 1.0
        assert decision.match.distance == 0

    def test_exact_match_survives_reformatting(self, store):
        """The same document re-exported into another PDF — different bytes."""
        _detect(store, "blobA#p1", PAGE_A)
        reflowed = PAGE_A.upper().replace(". ", ".\n\n  ")
        decision = _detect(store, "blobB#p1", reflowed)
        assert decision.is_duplicate and decision.match.kind == KIND_EXACT

    def test_near_duplicate_rescan_is_detected(self, store):
        _detect(store, "blobA#p1", PAGE_A)
        decision = _detect(store, "blobB#p1", PAGE_A_RESCAN)
        assert decision.is_duplicate
        assert decision.match.kind == KIND_NEAR
        assert decision.match.page_id == "blobA#p1"
        assert 0.88 <= decision.match.similarity < 1.0
        assert decision.match.distance > 0

    def test_unrelated_documents_do_not_match(self, store):
        _detect(store, "blobA#p1", PAGE_A)
        assert not _detect(store, "blobB#p1", PAGE_B).is_duplicate

    def test_near_matching_can_be_disabled(self, store):
        """near_enabled: false leaves exact matching working."""
        _detect(store, "blobA#p1", PAGE_A)
        assert not _detect(
            store, "blobB#p1", PAGE_A_RESCAN, near_enabled=False
        ).is_duplicate
        assert _detect(store, "blobC#p1", PAGE_A, near_enabled=False).is_duplicate

    def test_threshold_is_honoured(self, store):
        _detect(store, "blobA#p1", PAGE_A)
        assert not _detect(
            store, "blobB#p1", PAGE_A_RESCAN, near_threshold=1.0
        ).is_duplicate
        assert _detect(
            store, "blobC#p1", PAGE_A_RESCAN, near_threshold=0.5
        ).is_duplicate

    def test_exact_wins_over_near(self, store):
        """An exact match is stronger, cheaper and unambiguous — it must win."""
        _detect(store, "blobA#p1", PAGE_A_RESCAN)
        _detect(store, "blobB#p1", PAGE_A)
        assert _detect(store, "blobC#p1", PAGE_A).match.kind == KIND_EXACT

    def test_third_copy_links_to_the_first(self, store):
        """Later copies point at the ORIGINAL, not at each other."""
        _detect(store, "blobA#p1", PAGE_A, now=datetime(2026, 7, 1, 8, 0))
        _detect(store, "blobB#p1", PAGE_A, now=datetime(2026, 7, 2, 8, 0))
        third = _detect(store, "blobC#p1", PAGE_A, now=datetime(2026, 7, 3, 8, 0))
        assert third.match.page_id == "blobA#p1"

    def test_blank_pages_do_not_all_match_each_other(self, store):
        """Near-blank pages get exact matching only — they must not collide."""
        _detect(store, "blobA#p1", "page 1")
        assert not _detect(store, "blobB#p1", "page 2").is_duplicate


# --------------------------------------------------------------------------- #
# AC-O6-4 — cross-wave, cross-run, and the scope switch
# --------------------------------------------------------------------------- #
class TestCrossWave:
    def test_wave_b_detects_a_document_first_seen_in_wave_a(self, store):
        _detect(store, "blobA#p1", PAGE_A, wave_id="wave-A", run_id="run-1")
        decision = _detect(store, "blobB#p1", PAGE_A, wave_id="wave-B", run_id="run-9")
        assert decision.is_duplicate
        assert decision.match.wave_id == "wave-A"
        assert decision.match.run_id == "run-1"

    def test_detection_works_across_runs_within_a_wave(self, store):
        _detect(store, "blobA#p1", PAGE_A, wave_id="wave-A", run_id="run-1")
        decision = _detect(store, "blobB#p1", PAGE_A, wave_id="wave-A", run_id="run-2")
        assert decision.is_duplicate and decision.match.run_id == "run-1"

    def test_scope_wave_does_not_match_across_waves(self, store):
        _detect(store, "blobA#p1", PAGE_A, wave_id="wave-A")
        assert not _detect(
            store, "blobB#p1", PAGE_A, wave_id="wave-B", scope=SCOPE_WAVE
        ).is_duplicate

    def test_scope_wave_still_matches_within_the_wave(self, store):
        _detect(store, "blobA#p1", PAGE_A, wave_id="wave-A")
        assert _detect(
            store, "blobB#p1", PAGE_A, wave_id="wave-A", scope=SCOPE_WAVE
        ).is_duplicate

    def test_scope_global_is_the_default(self, store):
        _detect(store, "blobA#p1", PAGE_A, wave_id="wave-A")
        assert _detect(store, "blobB#p1", PAGE_A, wave_id="wave-B").is_duplicate

    def test_near_matching_is_also_wave_scoped(self, store):
        _detect(store, "blobA#p1", PAGE_A, wave_id="wave-A")
        assert not _detect(
            store, "blobB#p1", PAGE_A_RESCAN, wave_id="wave-B", scope=SCOPE_WAVE
        ).is_duplicate

    def test_a_wave_less_run_still_detects_duplicates(self, store):
        """`docsort run` has neither a wave nor a run id."""
        _detect(store, "blobA#p1", PAGE_A)
        decision = _detect(store, "blobB#p1", PAGE_A)
        assert decision.is_duplicate and decision.match.wave_id is None


# --------------------------------------------------------------------------- #
# AC-O6-5 — the prior instance is RESOLVABLE
# --------------------------------------------------------------------------- #
class TestResolvableLink:
    def test_match_carries_everything_needed_to_reach_the_original(self, store):
        _detect(
            store, "blobA#p1", PAGE_A,
            source_file_name="a.pdf", document_instance_id="blobA__doc_01",
            wave_id="wave-A", run_id="run-1",
        )
        match = _detect(store, "blobB#p1", PAGE_A, wave_id="wave-B").match
        payload = match.to_dict()
        for key in (
            "page_id", "wave_id", "run_id", "document_instance_id",
            "source_file_id", "source_file_name", "source_page_number",
            "first_seen_at", "packaged", "package_path", "similarity", "kind",
        ):
            assert key in payload, f"{key} missing from the duplicate payload"
        assert payload["page_id"] == "blobA#p1"
        assert payload["document_instance_id"] == "blobA__doc_01"

    def test_package_path_is_reported_once_the_wave_is_packaged(self, store):
        _detect(store, "blobA#p1", PAGE_A, wave_id="wave-A")
        store.mark_packaged(["blobA#p1"], package_path="package/Pensions/rec.pdf")
        match = _detect(store, "blobB#p1", PAGE_A, wave_id="wave-B").match
        assert match.packaged is True
        assert match.package_path == "package/Pensions/rec.pdf"

    def test_mark_packaged_ignores_unknown_pages(self, store):
        assert store.mark_packaged(["nope#p1"]) == 0

    def test_mark_packaged_is_a_no_op_for_an_empty_list(self, store):
        assert store.mark_packaged([]) == 0

    def test_explanation_is_actionable_and_leaks_no_content(self, store):
        _detect(store, "blobA#p1", PAGE_A, wave_id="wave-A")
        match = _detect(store, "blobB#p1", PAGE_A, wave_id="wave-B").match
        text = match.explain()
        assert "blobA#p1" in text and "wave-A" in text
        # S-1: ids and locations only — never the document's text.
        assert "Whitfield" not in text and "884213" not in text


# --------------------------------------------------------------------------- #
# AC-O6-2 — routing: a duplicate is NEVER auto-approved
# --------------------------------------------------------------------------- #
class TestRouting:
    def _settings(self):
        from backend.config import load_settings

        return load_settings()

    def test_duplicate_is_never_auto_approved_even_at_max_confidence(self):
        from backend.route import route

        record = _record(
            confidence=0.99,
            exception_reason=ExceptionReason.DUPLICATE,
            duplicate_of_page_id="blobA#p1",
        )
        assert route(record, self._settings()) is ReviewStatus.NEEDS_REVIEW
        assert record.review_status is ReviewStatus.NEEDS_REVIEW

    def test_duplicate_link_alone_forces_review(self):
        """A blank-and-duplicate page keeps exception_reason=blank but must still be
        held — the link is the fact routing reads."""
        from backend.route import route

        record = _record(
            confidence=0.99,
            exception_reason=ExceptionReason.BLANK,
            duplicate_of_page_id="blobA#p1",
        )
        assert route(record, self._settings()) is ReviewStatus.NEEDS_REVIEW

    def test_routing_reason_stays_within_the_published_enum(self):
        from backend.route import route

        record = _record(
            exception_reason=ExceptionReason.DUPLICATE,
            duplicate_of_page_id="blobA#p1",
        )
        route(record, self._settings())
        assert record.routing_reason is RoutingReason.ALWAYS_REVIEW_CATEGORY

    def test_a_clean_page_is_unaffected(self):
        from backend.route import route

        assert route(_record(confidence=0.99), self._settings()) is (
            ReviewStatus.AUTO_APPROVED
        )

    # -- settings.duplicates.on_duplicate: who disposes of a detected duplicate --
    def _duplicate_record(self):
        return _record(
            confidence=0.99,
            exception_reason=ExceptionReason.DUPLICATE,
            duplicate_of_page_id="blobA#p1",
        )

    def test_on_duplicate_review_sends_the_page_to_a_human(self):
        from backend.route import route

        settings = self._settings()
        settings.duplicates.on_duplicate = "review"
        assert route(self._duplicate_record(), settings) is ReviewStatus.NEEDS_REVIEW

    def test_on_duplicate_exclude_skips_review(self):
        """'exclude' disposes of the page without occupying a reviewer."""
        from backend.route import route

        settings = self._settings()
        settings.duplicates.on_duplicate = "exclude"
        assert route(self._duplicate_record(), settings) is ReviewStatus.SKIPPED

    def test_exclude_never_means_auto_approved(self):
        """The one thing neither setting may do is clear a duplicate to ship."""
        from backend.route import route

        settings = self._settings()
        for mode in ("review", "exclude"):
            settings.duplicates.on_duplicate = mode
            status = route(self._duplicate_record(), settings)
            assert status is not ReviewStatus.AUTO_APPROVED, mode

    def test_exclude_keeps_the_flag_and_the_link_intact(self):
        """Withholding is driven by these fields, so 'exclude' must not clear them."""
        from backend.route import route

        settings = self._settings()
        settings.duplicates.on_duplicate = "exclude"
        record = self._duplicate_record()
        route(record, settings)
        assert record.exception_reason is ExceptionReason.DUPLICATE
        assert record.duplicate_of_page_id == "blobA#p1"


# --------------------------------------------------------------------------- #
# AC-O6-7 — exception precedence, identical in both pipeline paths
# --------------------------------------------------------------------------- #
class TestExceptionPrecedence:
    """blank/separator > unreadable > duplicate > boundary_ambiguous.

    Pinned here because the sequential and parallel paths must not be able to
    disagree — both call resolve_exception, so this test covers both.
    """

    def test_blank_outranks_duplicate(self):
        """"every separator sheet duplicates every other separator sheet" is true and
        useless; blank wins so real duplicates are not buried under it."""
        from backend.tag import resolve_exception

        assert resolve_exception(
            classifier_reason=None,
            boundary_reason="blank_separator",
            is_duplicate=True,
        ) is ExceptionReason.BLANK

    def test_separator_outranks_duplicate(self):
        from backend.tag import resolve_exception

        assert resolve_exception(
            classifier_reason=None,
            boundary_reason="separator_page",
            is_duplicate=True,
        ) is ExceptionReason.SEPARATOR

    def test_unreadable_outranks_duplicate(self):
        """low_quality becomes unreadable only when the page ALSO failed to classify
        (F-5) — that is the state that outranks a duplicate."""
        from backend.tag import resolve_exception

        assert resolve_exception(
            classifier_reason=ExceptionReason.UNKNOWN,
            low_quality=True,
            is_duplicate=True,
        ) is ExceptionReason.UNREADABLE

    def test_a_low_quality_page_that_still_classified_stays_a_duplicate(self):
        """The F-5 refinement: a readable-enough page keeps the actionable reason."""
        from backend.tag import resolve_exception

        assert resolve_exception(
            classifier_reason=None, low_quality=True, is_duplicate=True
        ) is ExceptionReason.DUPLICATE

    def test_duplicate_outranks_boundary_ambiguous(self):
        from backend.tag import resolve_exception

        assert resolve_exception(
            classifier_reason=None, boundary_ambiguous=True, is_duplicate=True
        ) is ExceptionReason.DUPLICATE

    def test_duplicate_alone(self):
        from backend.tag import resolve_exception

        assert resolve_exception(
            classifier_reason=None, is_duplicate=True
        ) is ExceptionReason.DUPLICATE

    def test_no_exception_when_nothing_applies(self):
        from backend.tag import resolve_exception

        assert resolve_exception(classifier_reason=None) is None

    def test_link_is_recorded_even_when_a_higher_reason_wins(self, store):
        """A blank page that is ALSO a duplicate records blank, but keeps the link so
        a reviewer can still see it was a duplicate."""
        from backend.tag import apply_duplicate_link

        _detect(store, "blobA#p1", PAGE_A, wave_id="wave-A")
        match = _detect(store, "blobB#p1", PAGE_A, wave_id="wave-B").match
        record = _record(exception_reason=ExceptionReason.BLANK)
        apply_duplicate_link(record, match)
        assert record.exception_reason is ExceptionReason.BLANK
        assert record.duplicate_of_page_id == "blobA#p1"
        assert record.duplicate_of_wave_id == "wave-A"

    def test_apply_duplicate_link_is_a_no_op_for_a_clean_page(self):
        from backend.tag import apply_duplicate_link

        record = _record()
        apply_duplicate_link(record, None)
        assert record.duplicate_of_page_id is None
        assert record.duplicate_similarity is None


# --------------------------------------------------------------------------- #
# AC-O6-6 — delivery withholds duplicates, reconciliation still closes
# --------------------------------------------------------------------------- #
class TestReconciliation:
    def test_duplicate_is_its_own_accounted_bucket(self):
        from backend.delivery.reconcile import reconcile_pages

        report = reconcile_pages(
            input_ids=["blobA#p1", "blobA#p2", "blobA#p3"],
            out_ids=["blobA#p1"],
            held_ids=["blobA#p2"],
            duplicate_ids=["blobA#p3"],
        )
        assert report.duplicate == 1
        assert report.duplicate_ids == ["blobA#p3"]
        assert report.remainder == 0, "a withheld duplicate must not read as lost"
        assert report.ok

    def test_without_the_bucket_a_withheld_page_would_read_as_lost(self):
        """The bucket is load-bearing, not cosmetic."""
        from backend.delivery.reconcile import reconcile_pages

        report = reconcile_pages(
            input_ids=["blobA#p1", "blobA#p2"], out_ids=["blobA#p1"],
        )
        assert not report.ok and "blobA#p2" in report.missing

    def test_duplicate_is_distinct_from_duplicated(self):
        """`duplicate` = withheld on purpose; `duplicated` = filed twice (an ERROR)."""
        from backend.delivery.reconcile import reconcile_pages

        report = reconcile_pages(
            input_ids=["blobA#p1"], out_ids=["blobA#p1"], duplicate_ids=["blobA#p1"],
        )
        assert report.duplicated == ["blobA#p1"]
        assert not report.ok

    def test_report_payload_and_text_carry_the_bucket(self):
        from backend.delivery.reconcile import reconcile_pages

        report = reconcile_pages(
            input_ids=["a", "b"], out_ids=["a"], duplicate_ids=["b"],
        )
        assert report.to_dict()["duplicate"] == 1
        assert report.to_dict()["duplicate_ids"] == ["b"]
        assert "duplicate" in report.to_text()

    def test_pre_o6_construction_still_reads_as_zero(self):
        """Backward compatibility: every pre-O-6 call site keeps working."""
        from backend.delivery.reconcile import reconcile_pages

        report = reconcile_pages(input_ids=["a"], out_ids=["a"])
        assert report.duplicate == 0 and report.duplicate_ids == [] and report.ok


# --------------------------------------------------------------------------- #
# AC-O6-6 — end to end: the destination never receives the same document twice
# --------------------------------------------------------------------------- #
class TestDeliveryWithholding:
    """The guarantee, exercised through the real split/package path on real PDFs."""

    def _scenario(self, tmp_path, *, duplicate_page: int | None = None):
        """A 3-page run: pages 1-2 = one document, page 3 = another.

        ``duplicate_page`` (0-based) is flagged as an already-delivered duplicate.
        """
        from backend.ingest import iter_pages
        from backend.segment import DocumentInstance
        from tests.test_delivery_contract import _make_pdf, _pkg_record

        blob = _make_pdf(tmp_path, ["alpha", "bravo", "charlie"])
        locators = list(iter_pages(blob))
        instances = [
            DocumentInstance("ia", "Pension Record", "Pensions", [0, 1], "first_page"),
            DocumentInstance("ib", "Death Certificate", "Vital", [2], "type_change"),
        ]
        records = []
        for index, locator in enumerate(locators):
            flagged = index == duplicate_page
            record = _pkg_record(
                locator,
                instance_id="ia" if index < 2 else "ib",
                document_type="Pension Record" if index < 2 else "Death Certificate",
                document_family="Pensions" if index < 2 else "Vital",
                exception_reason=ExceptionReason.DUPLICATE if flagged else None,
            )
            if flagged:
                record.duplicate_of_page_id = "priorblob#p7"
                record.duplicate_of_wave_id = "wave-A"
                record.duplicate_similarity = 1.0
            records.append(record)
        return locators, instances, records

    def test_a_flagged_page_is_withheld_from_the_output_tree(self, tmp_path):
        from backend.delivery.split import split_blob

        locators, instances, records = self._scenario(tmp_path, duplicate_page=1)
        result = split_blob(instances, locators, records)

        assert result.pages_duplicate == 1
        withheld = result.duplicate_pages[0]
        assert withheld.source_page_number == 2
        assert withheld.duplicate_of_page_id == "priorblob#p7"
        assert withheld.duplicate_of_wave_id == "wave-A"
        # The withheld page is genuinely absent from the shipped bytes.
        assert result.pages_written == 2

    def test_a_clean_run_withholds_nothing(self, tmp_path):
        from backend.delivery.split import split_blob

        locators, instances, records = self._scenario(tmp_path)
        result = split_blob(instances, locators, records)
        assert result.pages_duplicate == 0 and result.pages_written == 3

    def test_a_fully_duplicate_instance_produces_no_document(self, tmp_path):
        from backend.delivery.split import split_blob

        locators, instances, records = self._scenario(tmp_path, duplicate_page=2)
        result = split_blob(instances, locators, records)
        # Instance "ib" was a single page and it was withheld: no document ships.
        assert {d.instance_id for d in result.documents} == {"ia"}
        assert result.pages_duplicate == 1

    def test_package_reconciles_to_zero_remainder_with_a_withheld_page(self, tmp_path):
        """The whole point of the `duplicate` bucket: a wave containing a
        re-delivery must still close its accounting."""
        from backend.delivery.package import build_package

        locators, instances, records = self._scenario(tmp_path, duplicate_page=1)
        result = build_package(
            records, instances, locators, tmp_path / "out",
        )
        report = result.reconciliation
        assert report.duplicate == 1
        assert report.remainder == 0
        assert report.ok, report.to_text()

    def test_manifest_records_the_withheld_page_and_names_the_original(self, tmp_path):
        from backend.delivery.package import build_package

        locators, instances, records = self._scenario(tmp_path, duplicate_page=1)
        result = build_package(records, instances, locators, tmp_path / "out")

        rows = [r for r in result.manifest if r["kind"] == "duplicate_page"]
        assert len(rows) == 1
        # The row names the withheld page...
        assert rows[0]["page_ids"] == [
            f"{locators[1].source_file_id}#p{locators[1].source_page_number}"
        ]
        # ...and the prior instance it duplicates, so the exclusion justifies itself.
        assert "priorblob#p7" in rows[0]["reason"]
        assert "wave-A" in rows[0]["reason"]

    def test_exclude_mode_still_withholds_and_still_reconciles(self, tmp_path):
        """AC-O6-6 holds under BOTH on_duplicate values.

        Under ``exclude`` the page is SKIPPED rather than needs_review, so if the
        split keyed on review status instead of the duplicate link it would ship the
        page and break the story's guarantee. It keys on the link — pinned here.
        """
        from backend.delivery.package import build_package

        locators, instances, records = self._scenario(tmp_path, duplicate_page=1)
        # What route() produces under on_duplicate: exclude.
        records[1].review_status = ReviewStatus.SKIPPED

        result = build_package(records, instances, locators, tmp_path / "out")
        assert result.split.pages_duplicate == 1
        assert result.split.pages_written == 2
        assert result.reconciliation.duplicate == 1
        assert result.reconciliation.remainder == 0
        assert result.reconciliation.ok, result.reconciliation.to_text()

    def test_manifest_csv_and_jsonl_stay_in_step(self, tmp_path):
        """The CSV gains no column the fieldnames do not declare."""
        from backend.delivery.package import MANIFEST_FIELDNAMES, build_package

        locators, instances, records = self._scenario(tmp_path, duplicate_page=1)
        result = build_package(records, instances, locators, tmp_path / "out")
        with open(result.manifest_csv, encoding="utf-8", newline="") as fh:
            csv_rows = list(csv.DictReader(fh))
        assert len(csv_rows) == len(result.manifest)
        assert set(csv_rows[0]) == set(MANIFEST_FIELDNAMES)
        assert any(r["kind"] == "duplicate_page" for r in csv_rows)


# --------------------------------------------------------------------------- #
# AC-O6-8 — the reviewer override, in both directions
# --------------------------------------------------------------------------- #
class TestReviewerOverride:
    def _corrections(self, path: Path, rows: list[dict]) -> Path:
        header = ["page_id", "action", "corrected_type", "reviewer_id"]
        with open(path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=header)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in header})
        return path

    def test_not_a_duplicate_clears_the_flag(self, tmp_path):
        from backend.review import import_corrections

        record = _record(
            exception_reason=ExceptionReason.DUPLICATE,
            duplicate_of_page_id="blobA#p1",
            duplicate_of_wave_id="wave-A",
            duplicate_similarity=0.97,
        )
        record.review_status = ReviewStatus.NEEDS_REVIEW
        path = self._corrections(
            tmp_path / "c.csv",
            [{"page_id": "blobA#p1", "action": "not_a_duplicate",
              "reviewer_id": "rev-1"}],
        )
        [updated] = import_corrections([record], path)
        assert updated.duplicate_of_page_id is None
        assert updated.duplicate_of_wave_id is None
        assert updated.duplicate_similarity is None
        assert updated.exception_reason is not ExceptionReason.DUPLICATE

    def test_a_cleared_page_returns_to_the_normal_flow(self, tmp_path):
        """Both signals must clear, or Route/split would still hold it."""
        from backend.review import import_corrections
        from backend.route import route
        from backend.config import load_settings

        record = _record(
            confidence=0.99,
            exception_reason=ExceptionReason.DUPLICATE,
            duplicate_of_page_id="blobA#p1",
        )
        path = self._corrections(
            tmp_path / "c.csv",
            [{"page_id": "blobA#p1", "action": "not_a_duplicate",
              "reviewer_id": "rev-1"}],
        )
        [updated] = import_corrections([record], path)
        updated.review_status = ReviewStatus.AUTO_APPROVED
        assert route(updated, load_settings()) is ReviewStatus.AUTO_APPROVED

    def test_mark_duplicate_flags_a_missed_duplicate(self, tmp_path):
        from backend.review import import_corrections

        record = _record(confidence=0.99)
        path = self._corrections(
            tmp_path / "c.csv",
            [{"page_id": "blobA#p1", "action": "mark_duplicate",
              "reviewer_id": "rev-1"}],
        )
        [updated] = import_corrections([record], path)
        assert updated.exception_reason is ExceptionReason.DUPLICATE
        # REVIEWED, not NEEDS_REVIEW: a human has already made the call, so sending
        # it back to the queue would ask the same reviewer the same question again.
        assert updated.review_status is ReviewStatus.REVIEWED

    def test_not_a_duplicate_on_an_unflagged_page_is_rejected(self, tmp_path):
        """Strict mode must not silently accept a meaningless correction."""
        from backend.review import import_corrections

        path = self._corrections(
            tmp_path / "c.csv",
            [{"page_id": "blobA#p1", "action": "not_a_duplicate",
              "reviewer_id": "rev-1"}],
        )
        with pytest.raises(Exception):
            import_corrections([_record()], path, strict=True)


# --------------------------------------------------------------------------- #
# AC-O6-5 — the read API: a reviewer can reach the original
# --------------------------------------------------------------------------- #
class TestDuplicatesApi:
    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        """An app whose duplicate endpoint reads this test's own corpus."""
        from fastapi.testclient import TestClient

        from backend.api.app import create_app

        db = str(tmp_path / "api-fingerprints.db")
        seed = FingerprintStore(db)
        try:
            _detect(
                seed, "blobA#p1", PAGE_A, source_file_name="a.pdf",
                document_instance_id="blobA__doc_01", wave_id="wave-A", run_id="run-1",
            )
            seed.mark_packaged(["blobA#p1"], package_path="package/Pensions/rec.pdf")
            _detect(
                seed, "blobB#p1", PAGE_A, source_file_name="b.pdf",
                wave_id="wave-B", run_id="run-2",
            )
        finally:
            seed.close()

        monkeypatch.setattr("backend.api.duplicates._store", lambda: FingerprintStore(db))
        return TestClient(create_app())

    def _login(self, client, role: str = "admin"):
        from tests.conftest import login

        login(client, "admin", "admin-pass-123")
        return client

    def test_a_flagged_page_resolves_to_its_prior_instance(self, client):
        self._login(client)
        resp = client.get("/api/duplicates/blobB%23p1")
        assert resp.status_code == 200, resp.text
        payload = resp.json()
        assert payload["fingerprint"]["page_id"] == "blobB#p1"
        prior = payload["duplicate_of"]
        assert prior is not None
        assert prior["page_id"] == "blobA#p1"
        assert prior["wave_id"] == "wave-A"
        assert prior["document_instance_id"] == "blobA__doc_01"
        # The wave was packaged, so the reviewer is told where the original landed.
        assert prior["packaged"] is True
        assert prior["package_path"] == "package/Pensions/rec.pdf"
        assert "explanation" in payload

    def test_the_original_reports_no_prior_instance(self, client):
        self._login(client)
        payload = client.get("/api/duplicates/blobA%23p1").json()
        assert payload["duplicate_of"] is None

    def test_internal_matching_machinery_is_not_exposed(self, client):
        """A raw fingerprint is meaningless to a reviewer and invites reimplementing
        matching outside the store."""
        self._login(client)
        fingerprint = client.get("/api/duplicates/blobA%23p1").json()["fingerprint"]
        assert "near_hash" not in fingerprint
        assert "near_bucket" not in fingerprint
        assert fingerprint["content_hash"]

    def test_an_unknown_page_is_404(self, client):
        self._login(client)
        assert client.get("/api/duplicates/ghost%23p1").status_code == 404

    def test_the_endpoint_requires_authentication(self, client):
        assert client.get("/api/duplicates/blobA%23p1").status_code == 401

    @pytest.mark.parametrize("role", ["operator", "reviewer", "auditor"])
    def test_read_roles_are_admitted(self, client, role):
        """Reviewer is precisely the role that needs this endpoint."""
        from tests.conftest import login

        client.get("/api/auth/me")
        store = client.app.state.user_store
        if store.get_user_by_username(f"{role}-user") is None:
            store.create_user(f"{role}-user", "role-pass-123", role)
        login(client, f"{role}-user", "role-pass-123")
        assert client.get("/api/duplicates/blobB%23p1").status_code == 200

    def test_the_endpoint_is_read_only(self, client):
        """Clearing a flag is an audited correction, never an HTTP verb."""
        self._login(client)
        for verb in (client.post, client.put, client.delete, client.patch):
            assert verb("/api/duplicates/blobB%23p1").status_code in (404, 405)


# --------------------------------------------------------------------------- #
# AC-O6-9 — scale: the lookup is an index hit, not a scan
# --------------------------------------------------------------------------- #
class TestScale:
    @staticmethod
    def _seed(store, prefix: str, count: int) -> None:
        for i in range(count):
            _detect(
                store, f"{prefix}{i}#p1",
                f"{PAGE_B} unique archival marker number {i} recorded here.",
            )

    @staticmethod
    def _statements_for_one_lookup(
        store, page_id: str, text: str = PAGE_A
    ) -> list[str]:
        """SQL statements issued by a single detect_and_record call."""
        from sqlalchemy import event

        captured: list[str] = []

        def _record(conn, cursor, statement, *args):
            captured.append(statement)

        event.listen(store._engine, "before_cursor_execute", _record)
        try:
            _detect(store, page_id, text)
        finally:
            event.remove(store._engine, "before_cursor_execute", _record)
        return captured

    def test_per_page_query_count_is_flat_as_the_corpus_grows(self, store):
        """The proof that matters: per-page work does not grow with the corpus.

        Counting QUERIES rather than wall-clock — a timing assertion on a shared CI
        box is flaky, whereas "the number of statements is constant" is exactly the
        O(1)-per-page property AC-O6-9 asks for, and is deterministic.

        Each probe uses DISTINCT text with no prior match, so both take the identical
        full path (own-row lookup, exact miss, near query, record) and the only
        variable left between them is the corpus size. Probing with the same text
        twice would make the second one exact-match the first and skip the near query
        — a real optimisation, but it would mask the property under test.
        """
        self._seed(store, "seed", 200)
        at_200 = self._statements_for_one_lookup(store, "probe-a#p1", PAGE_A)

        self._seed(store, "more", 200)  # corpus doubled
        # A different document, so this probe also misses exactly and still runs the
        # near query — the same four-statement path probe-a took.
        at_400 = self._statements_for_one_lookup(store, "probe-b#p1", PAGE_C)

        assert len(at_200) == len(at_400), (
            f"per-page queries grew with the corpus: {len(at_200)} -> {len(at_400)}"
        )

    def test_near_lookup_is_one_bounded_in_query_not_a_scan(self, store):
        """The near query fetches by indexed bucket with a corpus-independent fan-out.

        A scan would show as a bucket-less SELECT over the table; a per-bucket loop
        would show as 17 queries. Exactly one query carrying exactly
        ``BUCKET_BITS + 1`` bucket values is the shape AC-O6-9 requires.
        """
        self._seed(store, "seed", 50)
        statements = self._statements_for_one_lookup(store, "probe#p1")
        near = [s for s in statements if "near_bucket IN" in s]
        assert len(near) == 1, f"expected exactly one near query, got {len(near)}"
        in_clause = near[0].split("near_bucket IN (", 1)[1].split(")", 1)[0]
        assert in_clause.count("?") == BUCKET_BITS + 1

    def test_exact_lookup_filters_on_the_indexed_content_hash(self, store):
        """Exact matching must be an equality hit, not a scan-and-compare."""
        self._seed(store, "seed", 50)
        statements = self._statements_for_one_lookup(store, "probe#p1")
        assert any("content_hash = ?" in s for s in statements)

    def test_near_lookup_uses_a_bounded_probe_list(self):
        """17 bucket values regardless of corpus size — the O(1) fan-out."""
        assert len(bucket_probes(simhash(PAGE_A))) == BUCKET_BITS + 1

    def test_bucket_is_stored_so_it_can_be_indexed(self, store):
        """A computed prefix cannot be indexed for equality; it must be a column."""
        _detect(store, "blobA#p1", PAGE_A)
        row = store.get("blobA#p1")
        assert row.near_bucket is not None
        assert row.near_bucket == bucket_of(from_signed64(int(row.near_hash)))


# --------------------------------------------------------------------------- #
# AC-O6-10 — off-switchable, and failure-tolerant
# --------------------------------------------------------------------------- #
class TestConfigurationAndFailure:
    def test_defaults_match_the_documented_settings(self):
        from backend.config import DuplicatesConfig

        config = DuplicatesConfig()
        assert config.enabled is True
        assert config.near_enabled is True
        assert config.near_threshold == 0.88
        assert config.scope == SCOPE_GLOBAL
        assert config.on_duplicate == "review"

    def test_settings_yaml_parses_the_duplicates_block(self):
        from backend.config import load_settings

        config = load_settings().duplicates
        assert config.scope in (SCOPE_GLOBAL, SCOPE_WAVE)
        assert 0.0 <= config.near_threshold <= 1.0

    def test_disabled_means_nothing_is_fingerprinted_at_all(self):
        """AC-O6-10: with the switch off the pipeline builds no detector, so nothing
        is computed, recorded or looked up and behaviour matches pre-O-6 exactly."""
        from backend.config import load_settings
        from backend.orchestrator import Pipeline

        settings = load_settings()
        settings.duplicates.enabled = False
        assert Pipeline(settings=settings)._build_duplicate_detector() is None

    def test_enabled_builds_the_fingerprint_store(self):
        from backend.config import load_settings
        from backend.orchestrator import Pipeline

        settings = load_settings()
        settings.duplicates.enabled = True
        detector = Pipeline(settings=settings)._build_duplicate_detector()
        assert isinstance(detector, FingerprintStore)
        detector.close()

    def test_a_lookup_failure_degrades_to_unchecked_not_to_a_lost_page(self, store):
        """Detection is a safety net: a torn net must not drop the page."""
        class _Boom(FingerprintStore):
            def match(self, *a, **kw):
                raise RuntimeError("db down")

        broken = _Boom.__new__(_Boom)
        broken.__dict__.update(store.__dict__)
        decision = detect_and_record(
            broken, "blobA#p1", PAGE_A, source_file_id="blobA", source_page_number=1,
        )
        assert not decision.is_duplicate
        assert decision.checked is False

    def test_a_record_failure_does_not_raise(self, store):
        class _Boom(FingerprintStore):
            def record(self, *a, **kw):
                raise RuntimeError("disk full")

        broken = _Boom.__new__(_Boom)
        broken.__dict__.update(store.__dict__)
        decision = detect_and_record(
            broken, "blobA#p1", PAGE_A, source_file_id="blobA", source_page_number=1,
        )
        assert decision.checked is True

    def test_checked_distinguishes_clean_from_unchecked(self, store):
        assert _detect(store, "blobA#p1", PAGE_A).checked is True


# --------------------------------------------------------------------------- #
# AC-O6-10 — migration round-trip
# --------------------------------------------------------------------------- #
class TestMigration:
    def test_revision_chain_is_linear_and_0009_is_the_head(self):
        """A second head makes `alembic upgrade head` refuse to run."""
        versions = Path(__file__).resolve().parent.parent / (
            "backend/migrations/versions"
        )
        revisions, downs = {}, {}
        for path in versions.glob("[0-9]*.py"):
            text = path.read_text(encoding="utf-8")
            rev = down = None
            for line in text.splitlines():
                if line.startswith("revision: str"):
                    rev = line.split("=", 1)[1].strip().strip("'\"")
                elif line.startswith("down_revision:"):
                    down = line.split("=", 1)[1].strip().strip("'\"")
            if rev:
                revisions[rev] = path.name
                downs[rev] = None if down in (None, "None") else down
        assert "0009" in revisions, "the O-6 migration is missing"
        assert downs["0009"] in revisions, "0009 is chained to a missing revision"
        # Exactly one head: no revision may be pointed at by two others.
        parents = [d for d in downs.values() if d]
        assert len(parents) == len(set(parents)), f"branched chain: {downs}"
        heads = set(revisions) - set(parents)
        assert heads == {"0009"}, f"expected 0009 to be the only head, got {heads}"

    def test_a_top_bit_set_fingerprint_round_trips_through_the_database(self, store):
        """The one path SQLite structurally cannot prove (AC-O6-10).

        A SimHash is an UNSIGNED 64-bit value; SQL ``BIGINT`` is signed. Roughly half
        of all fingerprints therefore exceed ``2**63 - 1``, which psycopg rejects with
        OverflowError while SQLite's dynamic typing accepts silently. So a broken
        ``to_signed64`` would ship green on SQLite and fail on the first page whose
        top bit is set — which is why this test is in the CI PostgreSQL job.

        Written to be engine-agnostic: it asserts the value survives storage and still
        matches, which is true on both engines and only *provable* on PostgreSQL.
        """
        from backend.duplicates import fingerprint_text

        # Find a page whose fingerprint has the top bit set — the failing case.
        text = None
        for i in range(200):
            candidate = f"{PAGE_A} Distinguishing archival marker sequence {i}."
            near = fingerprint_text(candidate).near_hash
            if near is not None and near >= (1 << 63):
                text = candidate
                break
        assert text is not None, "no top-bit-set fingerprint found in 200 candidates"

        _detect(store, "topbit#p1", text)
        row = store.get("topbit#p1")
        assert row.near_hash < 0, "expected the signed representation in storage"
        assert from_signed64(int(row.near_hash)) == fingerprint_text(text).near_hash
        # ...and it still matches through the real query path.
        assert _detect(store, "topbit-copy#p1", text).is_duplicate

    def test_sqlite_autocreates_the_table(self, tmp_path):
        """SQLite auto-creates; Postgres gets it from Alembic."""
        if _ON_POSTGRES:
            pytest.skip("SQLite-specific: PostgreSQL gets the table from Alembic")
        store = FingerprintStore(str(tmp_path / "fresh.db"))
        try:
            assert store.count() == 0
            _detect(store, "blobA#p1", PAGE_A)
            assert store.count() == 1
        finally:
            store.close()

    def test_fingerprints_survive_reopening_the_store(self, tmp_path):
        """Cross-wave means cross-process: the corpus must outlive the run."""
        path = str(tmp_path / "persist.db")
        first = FingerprintStore(path)
        try:
            _detect(first, "blobA#p1", PAGE_A, wave_id="wave-A")
        finally:
            first.close()

        second = FingerprintStore(path)
        try:
            decision = _detect(second, "blobB#p1", PAGE_A, wave_id="wave-B")
            assert decision.is_duplicate
            assert decision.match.page_id == "blobA#p1"
        finally:
            second.close()
