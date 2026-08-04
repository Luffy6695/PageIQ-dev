"""G-3 — Scoring harness tests: accuracy, confusion matrix, review & auto rates.

Covers the G-3 acceptance criteria:
  * overall / per-type accuracy, confusion matrix, review_rate, auto_accuracy;
  * standalone (no live pipeline) — joins predictions JSONL + ground-truth CSV
    on page_id;
  * human-readable text report + machine-readable JSON summary;
  * deterministic for identical inputs;
  * edge cases: empty, missing labels, mismatched/invalid inputs;
  * CLI execution via `pageiq score --predictions --ground-truth --output`.
"""
from __future__ import annotations

import json

import pytest

from backend.cli import main
from backend.errors import ScoringError
from backend.models import ReviewStatus
from backend.scoring import (
    GROUND_TRUTH_COLUMNS,
    Prediction,
    load_ground_truth,
    load_predictions,
    run_scoring,
    score,
    write_reports,
)

_AA = ReviewStatus.AUTO_APPROVED.value
_NR = ReviewStatus.NEEDS_REVIEW.value


def _pred(page: int, doc_type: str, status: str = _AA, file_id: str = "b") -> Prediction:
    return Prediction(page_id=f"{file_id}#p{page}", document_type=doc_type, review_status=status)


def _write_preds(path, rows: list[dict]):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _write_gt(path, rows: list[dict], header: list[str] | None = None):
    import csv

    header = header or list(GROUND_TRUTH_COLUMNS)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- #
# Accuracy
# --------------------------------------------------------------------------- #
def test_perfect_predictions_accuracy_is_one():
    preds = [_pred(1, "A"), _pred(2, "B")]
    truth = {"b#p1": "A", "b#p2": "B"}
    r = score(preds, truth)
    assert r.overall_accuracy == 1.0
    assert r.auto_accuracy == 1.0
    assert r.per_type_accuracy == {"A": 1.0, "B": 1.0}


def test_perfect_prediction_dataset_full_report():
    # A perfect dataset (all auto-filed, all correct) exercises every metric at once:
    #   overall = 1.0, per-type = 1.0 each, auto_accuracy = 1.0,
    #   confusion is diagonal-only, review_rate = 0.0 (nothing needs review).
    preds = [_pred(1, "A"), _pred(2, "A"), _pred(3, "B"), _pred(4, "C")]
    truth = {"b#p1": "A", "b#p2": "A", "b#p3": "B", "b#p4": "C"}
    r = score(preds, truth)

    assert r.overall_accuracy == 1.0
    assert r.per_type_accuracy == {"A": 1.0, "B": 1.0, "C": 1.0}
    assert r.auto_accuracy == 1.0
    assert r.review_rate == 0.0  # all auto-filed
    # Confusion matrix is purely diagonal (true == predicted) with the right counts.
    assert r.confusion == {("A", "A"): 2, ("B", "B"): 1, ("C", "C"): 1}
    assert all(t == p for (t, p) in r.confusion)  # no off-diagonal entries
    assert r.total_pages == 4
    assert r.labelled_pages == 4
    assert r.auto_filed_pages == 4

    # JSON view is consistent: nested confusion is diagonal, all accuracies 1.0.
    j = r.to_json_dict()
    assert j["overall_accuracy"] == 1.0
    assert j["review_rate"] == 0.0
    assert j["auto_accuracy"] == 1.0
    assert j["confusion_matrix"] == {"A": {"A": 2}, "B": {"B": 1}, "C": {"C": 1}}


def test_perfect_prediction_with_some_review_pages():
    # Perfect accuracy is independent of the review split: even with pages routed
    # to review, if every prediction matches the label, all accuracies are 1.0 and
    # review_rate reflects only the routing decision.
    preds = [_pred(1, "A", _AA), _pred(2, "B", _NR), _pred(3, "A", _NR), _pred(4, "B", _AA)]
    truth = {"b#p1": "A", "b#p2": "B", "b#p3": "A", "b#p4": "B"}
    r = score(preds, truth)
    assert r.overall_accuracy == 1.0
    assert r.per_type_accuracy == {"A": 1.0, "B": 1.0}
    assert r.auto_accuracy == 1.0  # both auto-filed pages are correct
    assert r.review_rate == 0.5  # 2 of 4 routed to review


def test_all_incorrect_accuracy_is_zero():
    preds = [_pred(1, "A"), _pred(2, "A")]
    truth = {"b#p1": "B", "b#p2": "C"}
    r = score(preds, truth)
    assert r.overall_accuracy == 0.0


def test_partial_accuracy():
    preds = [_pred(1, "A"), _pred(2, "A"), _pred(3, "A"), _pred(4, "A")]
    truth = {"b#p1": "A", "b#p2": "A", "b#p3": "B", "b#p4": "C"}  # 2/4 right
    r = score(preds, truth)
    assert r.overall_accuracy == 0.5


# --------------------------------------------------------------------------- #
# Confusion matrix
# --------------------------------------------------------------------------- #
def test_confusion_matrix_values():
    preds = [_pred(1, "A"), _pred(2, "B"), _pred(3, "A")]
    truth = {"b#p1": "A", "b#p2": "A", "b#p3": "A"}
    r = score(preds, truth)
    assert r.confusion == {("A", "A"): 2, ("A", "B"): 1}


def test_confusion_matrix_in_json_is_nested():
    preds = [_pred(1, "A"), _pred(2, "B")]
    truth = {"b#p1": "A", "b#p2": "A"}
    j = score(preds, truth).to_json_dict()
    assert j["confusion_matrix"] == {"A": {"A": 1, "B": 1}}


# --------------------------------------------------------------------------- #
# Per-type accuracy
# --------------------------------------------------------------------------- #
def test_per_type_accuracy_is_keyed_by_true_type():
    # TypeA: 2 pages, 1 correct -> 0.5; TypeB: 1 page, 1 correct -> 1.0
    preds = [_pred(1, "A"), _pred(2, "X"), _pred(3, "B")]
    truth = {"b#p1": "A", "b#p2": "A", "b#p3": "B"}
    r = score(preds, truth)
    assert r.per_type_accuracy == {"A": 0.5, "B": 1.0}


# --------------------------------------------------------------------------- #
# Review rate & auto accuracy
# --------------------------------------------------------------------------- #
def test_review_rate():
    preds = [_pred(1, "A", _AA), _pred(2, "A", _NR), _pred(3, "A", _NR), _pred(4, "A", _AA)]
    truth = {f"b#p{i}": "A" for i in range(1, 5)}
    r = score(preds, truth)
    assert r.review_rate == 0.5  # 2 of 4 need review


def test_auto_accuracy_is_over_auto_filed_only():
    # auto pages: p1 correct, p2 wrong -> auto_accuracy 0.5. review pages ignored here.
    preds = [_pred(1, "A", _AA), _pred(2, "B", _AA), _pred(3, "wrong", _NR)]
    truth = {"b#p1": "A", "b#p2": "A", "b#p3": "A"}
    r = score(preds, truth)
    assert r.auto_accuracy == 0.5
    assert r.auto_filed_pages == 2
    # overall counts all 3: only p1 right -> 1/3
    assert round(r.overall_accuracy, 4) == round(1 / 3, 4)


def test_no_auto_filed_pages_gives_zero_auto_accuracy():
    preds = [_pred(1, "A", _NR)]
    r = score(preds, {"b#p1": "A"})
    assert r.auto_filed_pages == 0
    assert r.auto_accuracy == 0.0


# --------------------------------------------------------------------------- #
# Unknown / review predictions
# --------------------------------------------------------------------------- #
def test_unknown_prediction_counts_as_miss():
    preds = [_pred(1, "unknown", _NR)]
    truth = {"b#p1": "Death Certificate"}
    r = score(preds, truth)
    assert r.overall_accuracy == 0.0
    assert r.confusion == {("Death Certificate", "unknown"): 1}


# --------------------------------------------------------------------------- #
# Empty / missing / mismatched
# --------------------------------------------------------------------------- #
def test_empty_predictions_and_truth():
    r = score([], {})
    assert r.overall_accuracy == 0.0
    assert r.total_pages == 0
    assert r.review_rate == 0.0


def test_prediction_without_label_is_not_scored():
    # p2 has no ground-truth label -> not counted in accuracy, but counted in total.
    preds = [_pred(1, "A"), _pred(2, "A")]
    truth = {"b#p1": "A"}
    r = score(preds, truth)
    assert r.total_pages == 2
    assert r.labelled_pages == 1
    assert r.overall_accuracy == 1.0  # the one labelled page is correct


def test_no_overlap_raises():
    preds = [_pred(1, "A")]
    truth = {"zzz#p9": "A"}  # disjoint page_ids
    with pytest.raises(ScoringError, match="no overlapping page_id"):
        score(preds, truth)


# --------------------------------------------------------------------------- #
# Loaders — invalid input files
# --------------------------------------------------------------------------- #
def test_load_predictions_missing_file(tmp_path):
    with pytest.raises(ScoringError, match="not found"):
        load_predictions(tmp_path / "nope.jsonl")


def test_load_predictions_malformed_json(tmp_path):
    p = tmp_path / "preds.jsonl"
    p.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(ScoringError, match="invalid JSON on line 1"):
        load_predictions(p)


def test_load_predictions_missing_field(tmp_path):
    p = tmp_path / "preds.jsonl"
    _write_preds(p, [{"source_file_id": "b", "source_page_number": 1}])  # no type/status
    with pytest.raises(ScoringError, match="missing field"):
        load_predictions(p)


def test_load_ground_truth_missing_column(tmp_path):
    p = tmp_path / "gt.csv"
    _write_gt(p, [{"page_id": "b#p1"}], header=["page_id"])
    with pytest.raises(ScoringError, match="missing required column"):
        load_ground_truth(p)


def test_load_ground_truth_answer_key_header_points_at_converter(tmp_path):
    # V11-M-1 (FR-2): the raw fixture answer_key.csv header (no page_id, but the
    # signature blob + true_doctype columns) must surface the conversion command,
    # not a bare "missing column" error.
    p = tmp_path / "answer_key.csv"
    _write_gt(
        p,
        [{"blob": "blob_01.pdf", "page_number": "1", "true_doctype": "retirement_application"}],
        header=["blob", "page_number", "true_doctype",
                "document_sequence_in_blob", "page_of_document", "is_first_page_of_document"],
    )
    with pytest.raises(ScoringError, match="make_ground_truth.py"):
        load_ground_truth(p)


def test_load_ground_truth_other_bad_header_keeps_generic_error(tmp_path):
    # V11-M-1 (FR-2 guard): a header that is NOT the fixture answer key still gets
    # the generic missing-column error — the hint must not over-broaden.
    p = tmp_path / "gt.csv"
    _write_gt(p, [{"foo": "x", "bar": "y"}], header=["foo", "bar"])
    with pytest.raises(ScoringError, match="missing required column") as exc:
        load_ground_truth(p)
    assert "make_ground_truth.py" not in str(exc.value)


def test_load_ground_truth_blank_cell(tmp_path):
    p = tmp_path / "gt.csv"
    _write_gt(p, [{"page_id": "b#p1", "true_type": "", "true_family": "F"}])
    with pytest.raises(ScoringError, match="blank page_id or true_type"):
        load_ground_truth(p)


def test_load_ground_truth_duplicate_page_id(tmp_path):
    p = tmp_path / "gt.csv"
    _write_gt(p, [
        {"page_id": "b#p1", "true_type": "A", "true_family": "F"},
        {"page_id": "b#p1", "true_type": "B", "true_family": "F"},
    ])
    with pytest.raises(ScoringError, match="duplicate page_id"):
        load_ground_truth(p)


def test_load_ground_truth_missing_file(tmp_path):
    with pytest.raises(ScoringError, match="not found"):
        load_ground_truth(tmp_path / "nope.csv")


# --------------------------------------------------------------------------- #
# Reports (text + JSON)
# --------------------------------------------------------------------------- #
def test_write_reports_creates_both_files(tmp_path):
    r = score([_pred(1, "A")], {"b#p1": "A"})
    paths = write_reports(r, tmp_path)
    assert (tmp_path / "score_report.txt").exists()
    assert (tmp_path / "score_report.json").exists()
    assert set(paths) == {"score_report_txt", "score_report_json"}


def test_json_report_is_valid_and_complete(tmp_path):
    r = score([_pred(1, "A"), _pred(2, "B", _NR)], {"b#p1": "A", "b#p2": "A"})
    write_reports(r, tmp_path)
    j = json.loads((tmp_path / "score_report.json").read_text(encoding="utf-8"))
    for key in ("overall_accuracy", "per_type_accuracy", "confusion_matrix",
                "review_rate", "auto_accuracy", "total_pages"):
        assert key in j


def test_text_report_is_human_readable(tmp_path):
    r = score([_pred(1, "A")], {"b#p1": "A"})
    text = r.to_text()
    assert "overall accuracy" in text
    assert "confusion matrix" in text
    assert "per-type accuracy" in text


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #
def test_reports_are_deterministic(tmp_path):
    preds = [_pred(1, "A"), _pred(2, "B"), _pred(3, "A", _NR)]
    truth = {"b#p1": "A", "b#p2": "A", "b#p3": "B"}
    d1 = tmp_path / "r1"
    d2 = tmp_path / "r2"
    write_reports(score(preds, truth), d1)
    write_reports(score(preds, truth), d2)
    assert (d1 / "score_report.json").read_bytes() == (d2 / "score_report.json").read_bytes()
    assert (d1 / "score_report.txt").read_bytes() == (d2 / "score_report.txt").read_bytes()


# --------------------------------------------------------------------------- #
# End-to-end run_scoring
# --------------------------------------------------------------------------- #
def test_run_scoring_end_to_end(tmp_path):
    preds = tmp_path / "page_records.jsonl"
    _write_preds(preds, [
        {"source_file_id": "b", "source_page_number": 1, "document_type": "A", "review_status": _AA},
        {"source_file_id": "b", "source_page_number": 2, "document_type": "X", "review_status": _AA},
    ])
    gt = tmp_path / "gt.csv"
    _write_gt(gt, [
        {"page_id": "b#p1", "true_type": "A", "true_family": "F"},
        {"page_id": "b#p2", "true_type": "A", "true_family": "F"},
    ])
    report, paths = run_scoring(preds, gt, tmp_path / "out")
    assert report.overall_accuracy == 0.5
    assert (tmp_path / "out" / "score_report.json").exists()


# --------------------------------------------------------------------------- #
# CLI execution
# --------------------------------------------------------------------------- #
def test_cli_score_success(tmp_path, capsys):
    preds = tmp_path / "page_records.jsonl"
    _write_preds(preds, [
        {"source_file_id": "b", "source_page_number": 1, "document_type": "A", "review_status": _AA},
    ])
    gt = tmp_path / "gt.csv"
    _write_gt(gt, [{"page_id": "b#p1", "true_type": "A", "true_family": "F"}])
    out = tmp_path / "out"
    code = main(["score", "--predictions", str(preds), "--ground-truth", str(gt),
                 "--output", str(out)])
    assert code == 0
    assert (out / "score_report.json").exists()
    captured = capsys.readouterr()
    assert "overall accuracy" in captured.out


def test_cli_score_bad_input_returns_1(tmp_path, capsys):
    code = main(["score", "--predictions", str(tmp_path / "nope.jsonl"),
                 "--ground-truth", str(tmp_path / "nope.csv"), "--output", str(tmp_path)])
    assert code == 1
    assert "error:" in capsys.readouterr().err


def test_cli_score_perfect_dataset_reports_accuracy_one(tmp_path):
    # CLI integration on a PERFECT dataset: exit 0 and a JSON report whose every
    # accuracy metric is 1.0 with a diagonal confusion matrix.
    preds = tmp_path / "page_records.jsonl"
    _write_preds(preds, [
        {"source_file_id": "b", "source_page_number": 1, "document_type": "A", "review_status": _AA},
        {"source_file_id": "b", "source_page_number": 2, "document_type": "B", "review_status": _AA},
    ])
    gt = tmp_path / "gt.csv"
    _write_gt(gt, [
        {"page_id": "b#p1", "true_type": "A", "true_family": "F"},
        {"page_id": "b#p2", "true_type": "B", "true_family": "F"},
    ])
    out = tmp_path / "out"
    code = main(["score", "--predictions", str(preds), "--ground-truth", str(gt),
                 "--output", str(out)])
    assert code == 0
    j = json.loads((out / "score_report.json").read_text(encoding="utf-8"))
    assert j["overall_accuracy"] == 1.0
    assert j["auto_accuracy"] == 1.0
    assert j["review_rate"] == 0.0
    assert j["per_type_accuracy"] == {"A": 1.0, "B": 1.0}
    assert j["confusion_matrix"] == {"A": {"A": 1}, "B": {"B": 1}}


# --------------------------------------------------------------------------- #
# Targets (plan #40): per-type override + partial ground-truth joins
# --------------------------------------------------------------------------- #
def test_per_type_target_override_wins_over_global():
    from backend.config import ScoringConfig

    # Type A: 5/6 correct (0.8333) — passes the 0.8 global target but must be
    # flagged under its stricter 0.9 per-type override. Type B: 1/1, no override.
    predictions = [
        Prediction(page_id=f"f#p{i}", document_type="A" if i <= 5 else "X",
                   review_status="auto_approved")
        for i in range(1, 7)
    ] + [Prediction(page_id="f#p7", document_type="B", review_status="auto_approved")]
    truth = {f"f#p{i}": "A" for i in range(1, 7)} | {"f#p7": "B"}

    cfg = ScoringConfig(accuracy_target=0.8, per_type_targets={"A": 0.9})
    report = score(predictions, truth, scoring_config=cfg)

    assert report.targets["A"] == 0.9  # override applied (case-insensitive lookup)
    assert report.targets["B"] == 0.8  # unlisted type -> global default
    assert report.below_target == ["A"]
    assert "BELOW TARGET" in report.to_text()


def test_ground_truth_with_unknown_page_ids_partially_joins():
    from backend.config import ScoringConfig

    # A label for a page the pipeline never produced is ignored (not an error, and
    # not a miss) as long as SOME overlap exists; only the join is scored.
    predictions = [Prediction(page_id="f#p1", document_type="W-4P",
                              review_status="auto_approved")]
    truth = {"f#p1": "W-4P", "ghost#p9": "QDRO"}

    report = score(predictions, truth, scoring_config=ScoringConfig())
    assert report.labelled_pages == 1
    assert report.overall_accuracy == 1.0
    assert report.below_target == []
