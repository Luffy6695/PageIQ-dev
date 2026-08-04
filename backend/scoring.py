"""G-3 — Scoring harness (accuracy measurement).

A **standalone** command (no live pipeline needed): it joins the pipeline's
prediction output (``page_records.jsonl``) with a client-provided ground-truth
CSV on ``page_id`` and reports how the classifier performed on real labelled
samples (06_PILOT_PLAN.md §6.3):

    pageiq score --predictions <jsonl> --ground-truth <csv> --output <dir>

Metrics (computed manually — no sklearn dependency, per the on-prem posture; the
story allows a manual implementation):

  * ``overall_accuracy``      — correct / labelled pages
  * ``per_type_accuracy``     — per TRUE type: correct / count of that type
  * ``confusion``             — {(true_type, predicted_type): count}
  * ``review_rate``           — needs_review / total pages (the tail sent to humans)
  * ``auto_accuracy``         — accuracy over ONLY the auto-filed pages
                                ("auto-processed accuracy at the current review rate")

Outputs a human-readable ``score_report.txt`` and a machine-readable
``score_report.json`` to the output folder. Deterministic for identical inputs
(sorted keys throughout).

Ground-truth CSV schema (G-3 Task 1): ``page_id, true_type, true_family``
(``true_family`` is optional/informational; scoring is on ``document_type``).
``page_id`` uses the same ``<source_file_id>#p<page>`` scheme as the review
queue and audit log, so labels line up with predictions.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from backend.audit import _page_id
from backend.errors import ScoringError
from backend.models import PageRecord, ReviewStatus

if TYPE_CHECKING:  # import for annotations only (runtime uses a local import)
    from backend.config import ScoringConfig

# Ground-truth CSV columns (G-3 Task 1).
GROUND_TRUTH_COLUMNS = ("page_id", "true_type", "true_family")

# Signature columns of the synthetic fixture's raw ``answer_key.csv`` — it uses a
# ``(blob, page_number, true_doctype)`` schema the scorer cannot read directly.
# When BOTH appear in a header lacking ``page_id`` we assume the user pointed the
# scorer at the raw answer key and steer them to the conversion script, instead of
# the generic "missing column" error (removes the fixture-friction gap, V11-M-1).
_ANSWER_KEY_SIGNATURE_COLUMNS = ("blob", "true_doctype")

# Fixed report filenames (written alongside a run's other outputs).
SCORE_REPORT_TXT = "score_report.txt"
SCORE_REPORT_JSON = "score_report.json"

# Review statuses that count as "auto-filed" (not sent to a human). A page is
# auto-filed iff it was auto-approved; needs_review/reviewed/rejected all went
# through (or await) human handling.
_AUTO_FILED = {ReviewStatus.AUTO_APPROVED.value}
_NEEDS_REVIEW = ReviewStatus.NEEDS_REVIEW.value


@dataclass
class Prediction:
    """One page's prediction, projected from a page_records.jsonl row."""

    page_id: str
    document_type: str
    review_status: str


@dataclass
class ScoreReport:
    """Accuracy metrics for a scored run (G-3 Task 2).

    ``below_target`` flags the document types whose per-type accuracy fell below
    their configured target (plan #40: "Flag types below target for client
    review"); ``targets`` records the target each type was judged against so the
    report is self-describing. Targets default to ``settings.scoring`` and are
    TBC with the client in Phase 1 (06 §6.3).
    """

    overall_accuracy: float
    per_type_accuracy: dict[str, float] = field(default_factory=dict)
    confusion: dict[tuple[str, str], int] = field(default_factory=dict)  # (true, pred) -> count
    review_rate: float = 0.0
    auto_accuracy: float = 0.0  # accuracy over auto-filed pages only
    total_pages: int = 0
    labelled_pages: int = 0
    auto_filed_pages: int = 0
    targets: dict[str, float] = field(default_factory=dict)  # true type -> target applied
    below_target: list[str] = field(default_factory=list)  # types flagged for client review

    # ------------------------------------------------------------- rendering
    def to_json_dict(self) -> dict:
        """Machine-readable summary. Confusion tuple keys -> nested {true:{pred:n}}."""
        confusion: dict[str, dict[str, int]] = {}
        for (true_type, pred_type), count in sorted(self.confusion.items()):
            confusion.setdefault(true_type, {})[pred_type] = count
        return {
            "overall_accuracy": round(self.overall_accuracy, 4),
            "per_type_accuracy": {
                k: round(v, 4) for k, v in sorted(self.per_type_accuracy.items())
            },
            "confusion_matrix": confusion,
            "review_rate": round(self.review_rate, 4),
            "auto_accuracy": round(self.auto_accuracy, 4),
            "total_pages": self.total_pages,
            "labelled_pages": self.labelled_pages,
            "auto_filed_pages": self.auto_filed_pages,
            "targets": {k: round(v, 4) for k, v in sorted(self.targets.items())},
            "below_target": sorted(self.below_target),
        }

    def to_text(self) -> str:
        """Human-readable report (deterministic ordering)."""
        lines = [
            "DocSort scoring report",
            "======================",
            f"total pages:      {self.total_pages}",
            f"labelled pages:   {self.labelled_pages}",
            f"overall accuracy: {self.overall_accuracy:.4f}",
            f"review rate:      {self.review_rate:.4f}",
            f"auto-filed pages: {self.auto_filed_pages}",
            f"auto accuracy:    {self.auto_accuracy:.4f}  "
            f"(accuracy on auto-filed pages)",
            "",
            "per-type accuracy (by true type):",
        ]
        if self.per_type_accuracy:
            for true_type, acc in sorted(self.per_type_accuracy.items()):
                target = self.targets.get(true_type)
                marker = ""
                if target is not None:
                    marker = (
                        f"  (target {target:.2f})"
                        if acc >= target
                        else f"  <-- BELOW TARGET {target:.2f} — flag for client review"
                    )
                lines.append(f"  {true_type:<40} {acc:.4f}{marker}")
        else:
            lines.append("  (none)")
        if self.below_target:
            lines += ["", "types below target (client review required — 06 §6.3):"]
            lines += [f"  ! {t}" for t in sorted(self.below_target)]
        lines += ["", "confusion matrix (true -> predicted: count):"]
        if self.confusion:
            for (true_type, pred_type), count in sorted(self.confusion.items()):
                marker = "" if true_type == pred_type else "  <-- misclassified"
                lines.append(f"  {true_type:<30} -> {pred_type:<30} {count}{marker}")
        else:
            lines.append("  (none)")
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def load_predictions(path: Path | str) -> list[Prediction]:
    """Read pipeline output ``page_records.jsonl`` into predictions (G-3).

    Derives ``page_id`` from each row's ``source_file_id`` + ``source_page_number``
    (the review/audit scheme). Raises :class:`ScoringError` on a missing file or a
    malformed line/row.
    """
    path = Path(path)
    if not path.exists():
        raise ScoringError(f"predictions file not found: {path}")
    predictions: list[Prediction] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ScoringError(
                    f"invalid JSON on line {lineno} of {path}: {exc}"
                ) from exc
            missing = [
                k for k in ("source_file_id", "source_page_number",
                            "document_type", "review_status")
                if k not in row
            ]
            if missing:
                raise ScoringError(
                    f"prediction on line {lineno} of {path} missing field(s) {missing}"
                )
            predictions.append(
                Prediction(
                    page_id=_page_id(row["source_file_id"], row["source_page_number"]),
                    document_type=row["document_type"],
                    review_status=row["review_status"],
                )
            )
    return predictions


def load_ground_truth(path: Path | str) -> dict[str, str]:
    """Read the ground-truth CSV into ``{page_id: true_type}`` (G-3 Task 1).

    Requires the ``page_id`` and ``true_type`` columns (``true_family`` optional).
    Raises :class:`ScoringError` on a missing file, missing columns, a blank
    required cell, or a duplicate page_id.
    """
    path = Path(path)
    if not path.exists():
        raise ScoringError(f"ground-truth file not found: {path}")
    truth: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames
        if header is None:
            return {}  # empty file -> no labels
        # Friction guard (V11-M-1): the raw fixture answer_key.csv cannot feed the
        # scorer. Detect it specifically (its signature columns, no page_id) and
        # point at the one conversion command rather than a bare "missing column".
        if "page_id" not in header and all(
            c in header for c in _ANSWER_KEY_SIGNATURE_COLUMNS
        ):
            raise ScoringError(
                f"ground-truth CSV {path} looks like the fixture answer_key.csv "
                f"(columns {list(_ANSWER_KEY_SIGNATURE_COLUMNS)}), not the scorer's "
                f"{list(GROUND_TRUTH_COLUMNS)} schema. Convert it first:\n"
                f"  python scripts/make_ground_truth.py --blobs <blobs-dir> "
                f"--answer-key {path} --out ground_truth.csv"
            )
        for required in ("page_id", "true_type"):
            if required not in header:
                raise ScoringError(
                    f"ground-truth CSV missing required column {required!r} in {path}; "
                    f"expected header includes: {list(GROUND_TRUTH_COLUMNS)}"
                )
        for lineno, row in enumerate(reader, start=2):
            page_id = (row.get("page_id") or "").strip()
            true_type = (row.get("true_type") or "").strip()
            if not page_id or not true_type:
                raise ScoringError(
                    f"ground-truth row {lineno} in {path} has a blank page_id or true_type"
                )
            if page_id in truth:
                raise ScoringError(
                    f"duplicate page_id {page_id!r} in ground-truth {path} (row {lineno})"
                )
            truth[page_id] = true_type
    return truth


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def score(
    predictions: list[Prediction],
    ground_truth: dict[str, str],
    *,
    scoring_config: "ScoringConfig | None" = None,
) -> ScoreReport:
    """Compute the G-3 metrics by joining predictions to ground truth on page_id.

    Only pages present in BOTH predictions and ground truth are scored for
    accuracy (a label with no prediction, or vice versa, is not counted as a
    hit/miss). ``review_rate`` is over ALL predicted pages (the operational tail).
    ``scoring_config`` supplies the per-type accuracy targets used to flag types
    for client review (defaults from ``settings.scoring`` — plan #40).
    Raises :class:`ScoringError` if the two sets do not overlap at all.
    """
    total_pages = len(predictions)
    review_count = sum(1 for p in predictions if p.review_status == _NEEDS_REVIEW)
    review_rate = review_count / total_pages if total_pages else 0.0

    scored = [(p, ground_truth[p.page_id]) for p in predictions if p.page_id in ground_truth]
    if ground_truth and predictions and not scored:
        raise ScoringError(
            "no overlapping page_id between predictions and ground truth — "
            "check that both use the '<source_file_id>#p<page>' page_id scheme"
        )

    labelled = len(scored)
    correct = sum(1 for p, true_type in scored if p.document_type == true_type)
    overall = correct / labelled if labelled else 0.0

    # per-type accuracy (keyed by TRUE type) + confusion matrix
    per_type_total: dict[str, int] = {}
    per_type_correct: dict[str, int] = {}
    confusion: dict[tuple[str, str], int] = {}
    for p, true_type in scored:
        per_type_total[true_type] = per_type_total.get(true_type, 0) + 1
        if p.document_type == true_type:
            per_type_correct[true_type] = per_type_correct.get(true_type, 0) + 1
        key = (true_type, p.document_type)
        confusion[key] = confusion.get(key, 0) + 1
    per_type_accuracy = {
        t: per_type_correct.get(t, 0) / per_type_total[t] for t in per_type_total
    }

    # auto accuracy — accuracy over only the auto-filed (auto_approved) pages
    auto_scored = [(p, tt) for p, tt in scored if p.review_status in _AUTO_FILED]
    auto_correct = sum(1 for p, tt in auto_scored if p.document_type == tt)
    auto_accuracy = auto_correct / len(auto_scored) if auto_scored else 0.0

    # Below-target flagging (plan #40): judge each TRUE type against its
    # configured target (per-type override, else the global accuracy_target).
    cfg = scoring_config or _default_scoring_config()
    targets = {t: cfg.target_for(t) for t in per_type_accuracy}
    below_target = [t for t, acc in per_type_accuracy.items() if acc < targets[t]]

    return ScoreReport(
        overall_accuracy=overall,
        per_type_accuracy=per_type_accuracy,
        confusion=confusion,
        review_rate=review_rate,
        auto_accuracy=auto_accuracy,
        total_pages=total_pages,
        labelled_pages=labelled,
        auto_filed_pages=len(auto_scored),
        targets=targets,
        below_target=below_target,
    )


def _default_scoring_config():
    """The configured targets (settings.yaml `scoring:`); local import avoids cycles."""
    from backend.config import load_settings

    return load_settings().scoring


def score_from_page_records(
    records: list[PageRecord], ground_truth: dict[str, str]
) -> ScoreReport:
    """Score in-memory PageRecords (convenience for tests / a live run)."""
    predictions = [
        Prediction(
            page_id=_page_id(r.source_file_id, r.source_page_number),
            document_type=r.document_type,
            review_status=r.review_status.value,
        )
        for r in records
    ]
    return score(predictions, ground_truth)


# --------------------------------------------------------------------------- #
# Report generation
# --------------------------------------------------------------------------- #
def write_reports(report: ScoreReport, output_dir: Path | str) -> dict[str, Path]:
    """Write ``score_report.txt`` + ``score_report.json`` to ``output_dir`` (G-3)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / SCORE_REPORT_TXT
    json_path = out_dir / SCORE_REPORT_JSON
    txt_path.write_text(report.to_text(), encoding="utf-8")
    json_path.write_text(
        json.dumps(report.to_json_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {"score_report_txt": txt_path, "score_report_json": json_path}


def run_scoring(
    predictions_path: Path | str,
    ground_truth_path: Path | str,
    output_dir: Path | str,
    *,
    scoring_config: "ScoringConfig | None" = None,
) -> tuple[ScoreReport, dict[str, Path]]:
    """End-to-end G-3 scoring: load -> score -> write reports. Returns (report, paths)."""
    predictions = load_predictions(predictions_path)
    ground_truth = load_ground_truth(ground_truth_path)
    report = score(predictions, ground_truth, scoring_config=scoring_config)
    paths = write_reports(report, output_dir)
    return report, paths
