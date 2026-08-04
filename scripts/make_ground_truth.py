"""Convert the synthetic test-data answer key into a G-3 ground-truth CSV (#40).

The synthetic fixture set (test data folder: blob_01..04.pdf + answer_key.csv)
labels pages with SIMPLE type slugs (its own taxonomy.json), keyed by
(blob filename, page number). The scoring harness needs the pipeline's vocabulary:
``page_id`` = ``<sha256-of-file-bytes>#p<page>`` and the shipped taxonomy's type
names (config/taxonomy.yaml). This script does that projection:

    python scripts/make_ground_truth.py --blobs <dir-with-blob_XX.pdf> \
        --answer-key <answer_key.csv> --out ground_truth.csv

Label mapping notes (validated against docs/context/03_TAXONOMY.md):
  * ``blank_separator`` rows are SKIPPED — blanks are an exception class
    (03 §3.4), not a classification target; scoring them as a "type" would
    distort per-type accuracy.
  * ``beneficiary_designation`` maps to "Life Insurance Beneficiary Form" (the
    generic beneficiary form in the shipped taxonomy) and ``court_order_qdro``
    to "QDRO" — both are judgment calls to CONFIRM with the client in Phase 1.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

# Simple answer-key slug -> shipped taxonomy document type (config/taxonomy.yaml).
LABEL_MAP: dict[str, str] = {
    "retirement_application": "Service Retirement Application",
    "beneficiary_designation": "Life Insurance Beneficiary Form",
    "direct_deposit_eft": "EFT / Direct Deposit Authorization",
    "tax_withholding_w4p": "W-4P",
    "change_of_address": "Change of Address",
    "death_benefit_claim": "Death Benefit Claim",
    "disability_application": "Disability Application",
    "physician_statement_medical": "Physician Statement",
    "member_correspondence": "Letter to Retiree",
    "court_order_qdro": "QDRO",
    "identity_proof": "ID Proof",
    # blank_separator: intentionally unmapped (exception class, skipped below)
}
SKIP_LABELS = {"blank_separator"}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blobs", required=True, help="Directory holding blob_XX.pdf files.")
    parser.add_argument("--answer-key", required=True, help="answer_key.csv from the fixture set.")
    parser.add_argument("--out", required=True, help="Ground-truth CSV to write.")
    args = parser.parse_args()

    blobs_dir = Path(args.blobs)
    file_ids: dict[str, str] = {}  # blob filename -> sha256 source_file_id

    rows_out: list[dict] = []
    skipped = 0
    unmapped: set[str] = set()
    with Path(args.answer_key).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            blob, label = row["blob"].strip(), row["true_doctype"].strip()
            if label in SKIP_LABELS:
                skipped += 1
                continue
            if label not in LABEL_MAP:
                unmapped.add(label)
                continue
            if blob not in file_ids:
                blob_path = blobs_dir / blob
                if not blob_path.is_file():
                    raise SystemExit(f"blob not found: {blob_path}")
                file_ids[blob] = sha256_of(blob_path)
            rows_out.append(
                {
                    "page_id": f"{file_ids[blob]}#p{int(row['page_number'])}",
                    "true_type": LABEL_MAP[label],
                    "true_family": "",
                }
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["page_id", "true_type", "true_family"])
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"wrote {len(rows_out)} label(s) -> {out_path}")
    print(f"skipped {skipped} blank/separator row(s) (exception class, not scored)")
    if unmapped:
        print(f"WARNING: unmapped labels ignored: {sorted(unmapped)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
