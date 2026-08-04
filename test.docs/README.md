# test.docs — synthetic build-and-smoke-test fixture

**What this is:** the single canonical fixture — a small set of synthetic PDF
"blobs" plus a labeled answer key and a ready-to-score ground-truth file, for
building and smoke-testing the pipeline before the client's real samples arrive.
Use it to confirm the pipeline runs end to end and to exercise classification,
segmentation, tagging, and the scoring harness (C10). This is the folder the
default `input_dir` (`config/settings.yaml`) points at.

**What this is NOT:** a real accuracy benchmark. These PDFs are generated, not
scanned — they have a clean embedded text layer, so they do **not** exercise the
OCR path or messy-scan handling. Real accuracy is measured only against the
client's actual redacted samples. Replace
this fixture with those samples as soon as they are available.

> All data here is fabricated. No real member data or NYCFPF branding is used.

## Contents (flat layout)

| File | What it is |
|------|------------|
| `blob_01.pdf` … `blob_04.pdf` | Mixed multi-document PDFs (the pipeline INPUT). Each stacks several unlabeled document types, like a real scanned batch. |
| `answer_key.csv` | The source labels, one row per page: `blob, page_number, true_doctype, document_sequence_in_blob, page_of_document, is_first_page_of_document`. Human-authored; **not** in the scorer's schema (see below). |
| `ground_truth.csv` | The answer key projected into the **scorer's** schema (`page_id, true_type, true_family`), ready to feed `pageiq score` directly. Generated from `answer_key.csv` by `scripts/make_ground_truth.py` — do not hand-edit. |
| `taxonomy.json` | The simpler demo label set the synthetic blobs were built with. The authoritative project taxonomy is `config/taxonomy.yaml`. |

## Blob composition (high level)

- `blob_01` — new-retiree file (retirement application, beneficiary, ID, direct deposit, W-4P, correspondence)
- `blob_02` — disability case (disability application, physician statement, ID, separator, beneficiary, correspondence)
- `blob_03` — survivor / death-benefit case (death benefit claim, ID, court order/QDRO, beneficiary, correspondence)
- `blob_04` — mixed maintenance batch (change of address, W-4P, direct deposit, separator, retirement application, court order, physician statement)

## How to use it — run then score, two commands

```bash
# 1. Run the four blobs through the pipeline.
pageiq run --input test.docs --output output

# 2. Score the output against the shipped ground truth (no conversion step).
pageiq score \
    --predictions output/page_records.jsonl \
    --ground-truth test.docs/ground_truth.csv \
    --output output
```

Expect high accuracy here because the documents are clean — that confirms the
pipeline works, not that real-world accuracy will match. Treat the client's
redacted samples as the real test.

## Regenerating `ground_truth.csv`

`ground_truth.csv` is the committed output of the conversion script and stays in
lockstep with `answer_key.csv`. If the answer key changes, regenerate it:

```bash
python scripts/make_ground_truth.py \
    --blobs test.docs \
    --answer-key test.docs/answer_key.csv \
    --out test.docs/ground_truth.csv
```

The script maps the demo slugs (e.g. `retirement_application`,
`beneficiary_designation`) to the shipped taxonomy's type names and skips
`blank_separator` pages (an exception class, not a classification target), so
`ground_truth.csv` has fewer rows than `answer_key.csv`.

## Note on taxonomy mismatch

`taxonomy.json` uses the simpler labels these synthetic blobs were built with.
The authoritative project taxonomy is the richer family/type set in
`config/taxonomy.yaml`. When you wire up the real
client samples, align everything to that; this fixture's labels are only for
smoke-testing the plumbing.
