"""Epic N — End-State Delivery.

Turn the pipeline's internal records into the product's actual outcome: every blob
is retired and replaced by one PDF per document, named by convention, filed into
the right folder, with metadata written to a manifest and a reconciliation report
proving nothing was lost or invented (N-COMBINED).

Scope framing (N-COMBINED §0.2 — read this before assuming DocSort "stores"
documents). The context docs state DocSort *tags and hands off — it does not store
documents* (01_OVERVIEW §1.4, 02_ARCHITECTURE §2.4). This package **produces and
writes physical PDFs**, which looks like a contradiction. The reconciliation is
deliberate: **the delivery package is a transient, on-prem hand-off artifact — the
finished output DocSort produces for the client's records team to copy into their
repository — not a document store DocSort operates or retains.** It does not
replace the client's repository.

Module layout (N-COMBINED §0.1 — flat ``backend/<module>``, no ``backend/app/``):

* :mod:`backend.delivery.split`     — ``split_blob(...)`` — one byte-preserved PDF
  per document instance, separator drop, needs_review hold-back (T1/T2/T3).
* :mod:`backend.delivery.naming`    — ``resolve_output_path(...)`` — convention
  template + sanitize + null placeholder + collisions (T4).
* :mod:`backend.delivery.package`   — ``build_package(...)`` — folder tree / zip +
  manifest.csv/.jsonl + per-file SHA-256, idempotent (T5).
* :mod:`backend.delivery.reconcile` — ``reconcile(...)`` — pages-in == pages-out +
  dropped + held, or raise ``ReconciliationError`` loudly (T6).
"""
from __future__ import annotations
