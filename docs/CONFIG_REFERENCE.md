# Configuration reference

> **Auto-generated** by `scripts/gen_config_reference.py` from the Pydantic schemas in `backend/settings_schema.py` and `backend/taxonomy_schema.py`. Do not edit by hand — change the schema and regenerate.

DocSort behavior is driven entirely by configuration (G-4). Two files, both validated at startup — every invalid field is reported at once, not just the first:

- **`config/settings.yaml`** — thresholds, review rules, PII policy, output formats, OCR, segmentation, classifier tuning, paths.
- **`config/taxonomy.yaml`** — the document families / types / keywords / form-code patterns (`TAXONOMY_CONFIG_PATH` overrides the location).

## `settings.yaml`

### `classify`

C3 classifier settings.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `min_confidence` | number (≥0.0, ≤1.0) | `0.15` | Minimum confidence floor (03 §3.4): below it a page is labelled 'unknown'. A LOW bar, distinct from routing.confidence_threshold. |
| `max_alternatives` | integer (≥0) | `3` | How many runner-up types to surface for review (04 §4.1: at least the top 2). |
| `fuzzy_keywords` | boolean | `False` | Match keywords by fuzzy similarity instead of exact substring (helps noisy OCR of handwritten/scanned pages, e.g. 'Disdoly Retirement' ≈ 'Disability Retirement'). OFF by default so exact-match behaviour is unchanged; turn on for handwriting-heavy batches. |
| `impl` | string (optional) | `None` | R-1: which C3 engine runs — 'baseline' (rules), 'ml' (ML/LLM), or 'vision' (page-image). This is the CONFIG source in the selection precedence: an explicit argument and the CLASSIFIER_IMPL environment variable both outrank it. null (default) = unset, so 'baseline' applies. |
| `fuzzy_threshold` | number (≥0.0, ≤1.0) | `0.72` | Minimum per-keyword fuzzy similarity (0..1, difflib ratio) to count as a hit when fuzzy_keywords is on. High enough that only confidently-recovered phrases match; mangled OCR stays 'unknown' -> review. |

#### `classify.weights`

Baseline classifier signal weights (keyword/form_code/layout).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `keyword` | number (≥0.0) | `0.6` | Weight of the keyword-hit-fraction signal. |
| `form_code` | number (≥0.0) | `0.3` | Weight of the (binary) form-code-present signal. |
| `layout` | number (≥0.0) | `0.1` | Weight of the header/layout corroboration signal. |

### `vision`

C3 vision-classifier settings (CLASSIFIER_IMPL=vision).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `backend` | string | `'auto'` | Embedding backend: 'auto' (transformer if torch + local weights present, else mock), 'transformer' (force real; degrades to mock on failure), or 'mock' (deterministic offline stand-in). |
| `model_name` | string | `'microsoft/dit-base'` | Vision-transformer architecture id (e.g. microsoft/dit-base, google/vit-base-patch16-224). Used only to load a LOCAL snapshot — never to download at runtime. |
| `weights_path` | string (optional) | `None` | Local directory holding the pre-provisioned model snapshot (config + weights + preprocessor). None -> transformer backend unavailable, falls back to mock. |
| `device` | string | `'auto'` | Inference device: 'auto' (CUDA if available else CPU), 'cuda', or 'cpu'. |
| `embedding_dim` | integer (≥8, ≤4096) | `384` | Vector length for the mock backend and centroid space (the transformer backend reports its own native dimension). |
| `batch_size` | integer (≥1, ≤256) | `8` | Max page images embedded per forward pass. |
| `render_scale` | number (>0.0) | `2.0` | pypdfium2 render scale for the page image (2.0 ≈ 144 dpi). |
| `boundary_threshold` | number (≥0.0, ≤1.0) | `0.6` | Cosine similarity below which consecutive pages are a document boundary (embedding-similarity boundary detector). |
| `min_confidence` | number (≥0.0, ≤1.0) | `0.15` | Nearest-centroid confidence floor; below it a page is 'unknown' (mirrors classify.min_confidence's role for the vision path). |

### `ml`

C3 ML/LLM-classifier settings (CLASSIFIER_IMPL=ml).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `backend` | string | `'mock'` | Inference backend: 'mock' (deterministic offline stand-in — the default, keeps CI and the --network=none check torch-free), 'local' (local model snapshot at weights_path), or 'endpoint' (customer-approved private inference endpoint). |
| `model_name` | string | `'local-doc-classifier'` | Model identifier recorded in classifier_version provenance and used to resolve a LOCAL snapshot. Never triggers a download. |
| `weights_path` | string (optional) | `None` | Local directory holding the pre-provisioned model snapshot (config + weights + tokenizer) for backend='local'. None -> the local backend is unavailable and the engine falls back to the baseline. |
| `device` | string | `'auto'` | Inference device for backend='local': 'auto' (CUDA if available else CPU), 'cuda', or 'cpu'. |
| `endpoint_url` | string (optional) | `None` | Full URL of the private inference endpoint for backend='endpoint'. MUST also appear in allowed_endpoints or the engine refuses to start — this is the guarantee that no document content leaves the customer-approved environment (R-1). |
| `allowed_endpoints` | list of string | `[]` | Allowlist of permitted inference origins ('scheme://host:port' or a full URL). Empty means NO endpoint is permitted — the endpoint backend fails closed. A non-private (public) host must be listed here explicitly and is logged as a warning on every startup. |
| `api_key_env` | string (optional) | `None` | Name of the ENVIRONMENT VARIABLE holding the endpoint's bearer token. The token itself is never stored in config, logs, metrics, or the audit trail (S-4). None -> the endpoint is called without authentication. |
| `timeout_seconds` | number (>0.0, ≤600.0) | `30.0` | Per-page inference timeout. A timeout is a fallback event (the baseline classifies that page), never a hang and never a failed run. |
| `max_alternatives` | integer (≥0, ≤20) | `3` | Maximum runner-up predictions returned per page (mirrors classify.max_alternatives for the ML path). |
| `min_confidence` | number (≥0.0, ≤1.0) | `0.15` | Confidence floor; below it a page is 'unknown' (mirrors classify.min_confidence's role for the ML path). |
| `allow_unbenchmarked` | boolean | `False` | Escape hatch for the R-1 enablement gate. False (default) means the engine REFUSES to start unless a stored benchmark artifact shows it beating the rules baseline on a held-out labelled set. True starts it anyway, logging a loud warning and writing an audit entry. |
| `benchmark_artifact_path` | string | `'benchmarks/benchmark_report.json'` | Path to the stored side-by-side benchmark artifact produced by 'docsort bench'. Read by the enablement gate; must match the active (model, taxonomy) fingerprint. |

### `segment`

C4 segmentation settings.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `blank_text_threshold` | integer (≥0) | `20` | Pages with fewer non-whitespace chars are blank/separator pages and always break an instance (C-1). |
| `split_confidence_threshold` | number (≥0.0, ≤1.0) | `0.5` | Continuity confidence below which a same-type page starts a NEW instance and is flagged boundary_ambiguous (C-2 conservative bias). |
| `separator_markers` | list of string | `['separator', 'divider', 'do not scan', 'intentionally left blank']` | Phrases (case-insensitive) that mark an explicit divider sheet. |
| `separator_max_words` | integer (≥1) | `6` | Max word count for a short page to count as a separator sheet (longer pages that merely mention a marker are not separators). |

#### `segment.continuity_weights`

Grouping-confidence contributions compared to split_confidence_threshold.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `page_number` | number (≥0.0, ≤1.0) | `1.0` | Confidence when 'X of Y' follows 'X-1 of Y'. |
| `repeated_header` | number (≥0.0, ≤1.0) | `0.4` | Confidence when the header band repeats. |
| `shared_form_code` | number (≥0.0, ≤1.0) | `0.3` | Confidence when a form-code candidate is shared. |

### `routing`

C6 routing rules.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `confidence_threshold` | number (≥0.0, ≤1.0) | `0.4` | Pages at or above this auto-approve; below go to review (D-3). Provisional pilot default calibrated to the baseline classifier's real score range; the real per-type thresholds are set with the client in Phase 1. See config/settings.yaml for the full rationale. |
| `per_type_thresholds` | mapping | `{}` | Per-document-type auto-approve overrides, each in [0.0, 1.0] (D-4); checked before the global threshold. |
| `always_review_families` | list of string | `[]` | Families always sent to review regardless of confidence. |
| `always_review_types` | list of string | `[]` | Document types always sent to review regardless of confidence (D-3 ALWAYS_REVIEW_TYPES). |
| `always_review_exceptions` | list of string | `[]` | Exception classes always sent to review (e.g. unknown, mixed). |
| `ambiguous_type_pairs` | list of list | `[['Physician Statement', 'Medical Evidence']]` | Pairs of near-duplicate types the baseline cannot reliably separate. A page predicted as either member routes to review (reason ambiguous_type) when the A-vs-B call can't be trusted — the existing safety net, pending the client's merge/split decision. Each entry must name exactly two document types. |
| `ambiguous_margin` | number (≥0.0, ≤1.0) | `0.1` | Confidence gap (in [0,1]) within which the other member of an ambiguous pair counts as a near-tie competitor to the top prediction. |

### `pii`

PII extraction policy.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | boolean | `False` | Master switch (ENABLE_PII_EXTRACTION). While false the extractor is a no-op and PII is stripped from exports. |
| `extract_member_identifier` | boolean | `False` | Extract member_identifier (only when enabled is also true). |
| `extract_member_name` | boolean | `False` | Extract member_name (only when enabled is also true). |
| `access_role` | string | `'pii_reader'` | Role the export layer requires before PII is included. |
| `patterns` | mapping | `{}` | Regex groups 'identifier' and 'name' (capturing group 1 is the value kept). Defaults applied per-group when omitted. |

### `extraction`

L-3 optional key-field extraction, keyed by document_type (case-insensitive). For a configured, enabled type the listed fields are extracted after classification and surfaced — each with its own confidence — into the migration feed's extracted_fields block. Empty = off everywhere. PII-adjacent fields obey the pii policy above (reused, not a second gate).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `extraction` | mapping | `{}` | L-3 optional key-field extraction, keyed by document_type (case-insensitive). For a configured, enabled type the listed fields are extracted after classification and surfaced — each with its own confidence — into the migration feed's extracted_fields block. Empty = off everywhere. PII-adjacent fields obey the pii policy above (reused, not a second gate). |

### `output`

Output formats.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `formats` | list of string | `['csv', 'jsonl']` | Record export formats to write (04 §4.3): any of csv, jsonl. |

### `paths`

Input/output paths.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `input_dir` | string | `'test.docs'` | Default input folder of PDF blobs. |
| `output_dir` | string | `'output'` | Default output folder. |
| `audit_log` | string | `'output/pageiq.audit.log'` | JSONL PII-export audit log (D-2). |
| `audit_db` | string | `'output/audit.db'` | SQLite append-only, hash-chained audit log (E-3). |
| `corrections_db` | string | `'output/corrections.db'` | SQLite store of reviewer corrections (E-2). |
| `review_queue` | string | `'output/review_queue.jsonl'` | Review-queue export path (C7). |

### `extract`

C2 extract + OCR settings.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `ocr_min_quality` | number (≥0.0, ≤1.0) | `0.55` | OCR pages scoring below this are flagged 'unreadable' -> review. |
| `native_min_chars` | integer (≥1) | `10` | Embedded-text chars at/above which a page is read natively (fewer -> OCR fallback). |
| `tesseract_cmd` | string (optional) | `None` | Explicit path to the Tesseract binary when not on PATH (also honored via TESSERACT_CMD). |
| `ocr_render_scale` | number (>0.0) | `2.0` | Page render scale for OCR rasterization (2.0 ≈ 144 dpi); higher improves OCR accuracy on small text but is slower. |
| `ocr_min_quality_handwritten` | number (≥0.0, ≤1.0) | `0.25` | F-5: lower OCR-quality floor for DETECTED handwritten/mixed pages. Handwriting OCRs at inherently lower confidence than printed text, so it is judged against this floor (not ocr_min_quality) to avoid flagging legible handwriting as unreadable. Printed pages are unaffected. |
| `handwriting_fraction` | number (≥0.0, ≤1.0) | `0.5` | F-5: a page whose share of low-confidence OCR words is at or above this is classed HANDWRITTEN. Measured printed≈0.0, handwritten≈0.75+. |
| `mixed_fraction` | number (≥0.0, ≤1.0) | `0.25` | F-5: low-confidence-word share at/above which a page is MIXED (printed+handwritten) but below handwriting_fraction. Below this -> PRINTED. |
| `ocr_boost_handwriting` | boolean | `True` | F-6: for DETECTED handwritten/mixed pages, retry OCR across several render scales + Tesseract PSM modes with light preprocessing and keep the best-classifying candidate. Off -> single-pass OCR. Printed pages are never boosted (their first pass already reads well). |
| `ocr_boost_scales` | list of number | `[2.0, 2.5]` | F-6: candidate render scales tried when boosting handwritten OCR (different scales suit different handwriting sizes). |
| `ocr_boost_psm_modes` | list of integer | `[3, 11, 12]` | F-6: Tesseract page-segmentation modes tried when boosting (3=auto, 11/12=sparse text — sparse suits irregular handwritten forms). |
| `ocr_boost_preprocess` | boolean | `True` | F-6: also try a grayscale + autocontrast preprocessed variant of each rendered page when boosting handwritten OCR. |
| `ink_red_threshold` | integer (≥0, ≤255) | `0` | F-7: red-channel cut for the blue/black-ink binarization variant. 0 = adaptive (Otsu per image, recommended); 1..255 forces a fixed threshold for a deployment with unusual scans. |
| `contrast_red_factor` | number (≥1.0, ≤10.0) | `3.0` | F-9: contrast multiplier for the red-channel faint-ink rescue variant. FAINT blue-ink scans are lost by grayscale/autocontrast and the Otsu threshold; boosting red-channel contrast by this factor recovers the strokes for both Tesseract and TrOCR. 3.0 measured on a real faint scan; higher = more aggressive. |
| `ocr_min_resolution` | integer (≥0, ≤8000) | `0` | F-8: upscale a boosted page so its SHORTER side is at least this many pixels before OCR (0 = off). Floors resolution on physically small scans that rasterise too small to read. Never downscales. |
| `ocr_correct_orientation` | boolean | `False` | F-8: correct 90/180/270° page rotation before OCR using Tesseract OSD (best-effort; needs the 'osd' traineddata). Off by default. |
| `ocr_deskew` | boolean | `False` | F-8: correct small scan skew before OCR via a Pillow projection-profile search (±8°). Off by default. |
| `handwriting_ocr_engine` | string | `'tesseract'` | F-7: OCR engine for DETECTED handwritten/mixed pages. 'tesseract'/'none' = no specialised recogniser (multi-PSM boost only); 'trocr' = use a LOCAL TrOCR handwritten model when its weights + torch are present, else fall back to Tesseract. Override: HANDWRITING_OCR_ENGINE. |
| `trocr_weights_path` | string (optional) | `None` | F-7: local directory holding the TrOCR model snapshot (processor + weights). Loaded offline (local_files_only); never downloaded (G-2). None -> TrOCR unavailable, handwriting uses Tesseract. |
| `trocr_device` | string | `'auto'` | F-7: TrOCR inference device — auto (CUDA if available else CPU), cuda, or cpu. |
| `trocr_detect_psm` | integer (≥0, ≤13) | `11` | F-7: Tesseract page-seg mode used to DETECT text lines for TrOCR (TrOCR reads one line at a time and has no detector). 11 = sparse text. |
| `trocr_max_lines` | integer (≥1, ≤500) | `40` | F-7: max text lines TrOCR reads per page (caps runtime on a noisy detection). |
| `trocr_max_new_tokens` | integer (≥8, ≤512) | `64` | F-7: max tokens TrOCR generates PER LINE. Overrides the transformers default (21), which silently truncates long handwritten title lines and drops the keywords the classifier needs (-> 'unknown'). A line is one row of text, so 64 is generous headroom without exploding runtime. |
| `patterns` | mapping | `{}` | Layout-signal regex groups: form_code, revision, signature, notary, page_x_of_y (case-insensitive). Defaults applied per-group when omitted. |

### `scoring`

G-3 scoring-harness targets.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `accuracy_target` | number (≥0.0, ≤1.0) | `0.8` | Per-type accuracy at/above this passes; below it the type is flagged for client review in the score report (06 §6.3 — TBC in Phase 1). |
| `per_type_targets` | mapping | `{}` | Optional per-document-type target overrides ({type name -> target in [0,1]}); unlisted types use accuracy_target. |

### `auth`

Identity & Access settings (Epic M).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `user_db` | string | `'var/users.db'` | SQLite store of accounts + server-side sessions (app-global; the DOCSORT_USER_DB env var overrides it). |
| `access_audit_db` | string | `'var/access_audit.db'` | Global access/account audit log (same hash-chained substrate as the per-run audit; consumed by a later task). |
| `idle_timeout_minutes` | integer (≥1) | `30` | Minutes of inactivity after which a session expires (AC7). |
| `lockout_threshold` | integer (≥1) | `5` | Consecutive failed sign-ins before an account is locked (consumed by a later task; AC6). |
| `lockout_minutes` | integer (≥1) | `15` | Minutes an account stays locked after too many failures (consumed by a later task; AC6). |

### `delivery`

End-State Delivery settings (Epic N / N-COMBINED).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `drop_separators` | boolean | `True` | Exclude blank/separator pages (those whose exception_reason is blank/separator) from the delivery package; every drop is still recorded so the manifest accounts for it (N-COMBINED AC2). Set false to keep such pages in the split output. |
| `needs_review_policy` | string | `'hold'` | How to treat a document instance that still contains a needs_review page before packaging (N-COMBINED AC3): 'hold' keeps it OUT of the final package until resolved; 'include_flagged' ships it but marks it flagged — never silently as resolved/final. |
| `naming_template` | string | `'{family}/{type}/{document_date}_{form_code}_{instance_id}.pdf'` | Output path convention for each document, rendered from record fields (N-COMBINED AC4). Placeholders: {family}, {type}, {document_date}, {form_code}, {instance_id} (the record-field names document_family/document_type/document_instance_id also work). '/' defines folders; field values are sanitized and null fields use null_field_placeholder. |
| `null_field_placeholder` | string | `'NA'` | Rendered in place of a null/empty template field (e.g. a missing document_date or form_code) so a path never contains the literal 'None' or an empty segment that would collapse it (N-COMBINED §0.7 / AC4). |
| `sanitize_replacement` | string | `'_'` | Character(s) that replace illegal filename characters (<>:"/\|?* and control chars) in a rendered template field (N-COMBINED AC4). |
| `package_format` | string | `'folder'` | Delivery package layout (N-COMBINED T5): 'folder' writes a folder tree of the output PDFs; 'zip' writes a single package.zip of the same tree. Either way manifest.csv + manifest.jsonl (with a SHA-256 per PDF) sit beside it. |

#### `delivery.handoff`

Direct hand-off to the client's ingestion process (N-COMBINED-2 N-6).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `connector` | string | `'watched_folder'` | Hand-off connector: 'watched_folder' copies the package tree/zip to an on-prem path; 'api_push'/'repository_connector' are pluggable but ship disabled for the demo (on-prem constraint, N-COMBINED-2 §0.3). |
| `destination` | string | `'./tmp/handoff'` | watched_folder target — a local or mounted on-prem path the package is copied into (created if absent). Must be inside allowed_destinations (AC7). |
| `enabled` | boolean | `True` | Master switch for hand-off. The watched-folder connector ships enabled; a network connector must be explicitly enabled AND allowlisted (N-COMBINED-2 §0.3). |
| `allowed_destinations` | list of string | `['./tmp/handoff']` | Allowlist of destinations a hand-off may write to. A destination outside this list is refused loudly (AC7) — the demo cannot deliver off-prem. |
| `on_success_move` | boolean | `False` | After a successful copy, true = move (retire) the package from the output dir; false = leave the built package in place (copy). |
| `overwrite` | boolean | `False` | Refuse to clobber an existing hand-off directory at the destination unless true. |

### `duplicates`

O-6 cross-wave duplicate + near-duplicate detection.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | boolean | `True` | Compute a content fingerprint per page and flag pages whose content was already seen (exception_reason=duplicate, routed to review). False disables the feature entirely — no fingerprints computed, recorded, or looked up, and output is byte-identical to pre-O-6 behaviour. |
| `near_enabled` | boolean | `True` | Also flag NEAR-duplicates (a re-scan of the same physical page is a different byte stream but the same document, so exact hashing alone misses it). False = exact content-hash matching only. |
| `near_threshold` | number (≥0.0, ≤1.0) | `0.88` | Minimum fingerprint agreement (0..1) for a near-duplicate match. Identical text = 1.0; a re-scan with light OCR divergence typically lands 0.90-0.97; two different pages of the same form type land well below 0.85. Raising toward 1.0 misses re-scans; below ~0.85 starts flagging same-template different-content pages. See backend/duplicates.py. |
| `scope` | string | `'global'` | Matching scope: 'global' (default) compares against every page ever fingerprinted, across all waves — the cross-wave guarantee; 'wave' restricts matching to the current wave, for a deployment that treats each wave as an independent delivery. |
| `on_duplicate` | string | `'review'` | What to do with a detected duplicate: 'review' (default) flags it and routes it to a human, who can clear a false positive; 'exclude' also flags it but keeps it out of the delivery package without review. Either way the page is recorded, linked to its prior instance, and accounted for in reconciliation — it is never silently discarded. |

### `retention`

S-5 artifact retention windows (storage governance).

#### `retention.run_artifacts`

Per-run pipeline outputs (page records, exports, review queue). Manifests + audit trail are excluded in code.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | boolean | `False` | Enforce retention for this class. Default False = keep indefinitely (fail-closed). |
| `retention_days` | integer (≥1) | `365` | Delete artifacts of this class older than this many days. |

#### `retention.thumbnails`

Per-page preview images generated for the review UI.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | boolean | `False` | Enforce retention for this class. Default False = keep indefinitely (fail-closed). |
| `retention_days` | integer (≥1) | `365` | Delete artifacts of this class older than this many days. |

#### `retention.packages`

Bundled hand-off deliverables (package.zip / per-document PDFs). The package manifest + reconciliation are excluded in code.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | boolean | `False` | Enforce retention for this class. Default False = keep indefinitely (fail-closed). |
| `retention_days` | integer (≥1) | `365` | Delete artifacts of this class older than this many days. |

### `observability`

S-1 health/metrics/structured-logging settings.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `log_format` | string | `'json'` | Log line format: 'json' (one JSON object per line, for log aggregators — the deployment default) or 'text' (human-readable console, for local development). PII scrubbing applies to both. |
| `log_level` | string | `'INFO'` | Root log level. Overridden by the PAGEIQ_LOG_LEVEL env var so an operator can raise verbosity without editing config. |
| `metrics_enabled` | boolean | `True` | Serve GET /metrics. Disable only where a Prometheus endpoint is prohibited; health checks are unaffected. |
| `max_field_chars` | integer (≥20, ≤2000) | `200` | Hard cap on any single logged string. The backstop against unstructured document text reaching a log: operational values (ids, statuses, error classes) fit well under it, a page of text does not. Longer values are truncated with an explicit marker. |
| `redact_patterns` | list of string | `[]` | ADDITIONAL regexes redacted from every log line, on top of the built-in SSN / member-id / name / email / phone patterns. For site-specific identifiers (a claim-number format, say). Cannot disable the built-ins — redaction is not an opt-out. |

## Environment variables

Some settings live in the environment rather than `settings.yaml` — they select infrastructure (which database, which paths) at deploy time. Env vars win over the corresponding YAML value.

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `sqlite:///var/pageiq.db` | **Selects the database engine.** Unset ⇒ a local SQLite file (dev/test; no socket, so the air-gapped offline test runs). Production sets a Postgres URL: `postgresql+psycopg://pageiq:PASSWORD@dbhost:5432/pageiq`. The *same code* runs on either — no Postgres-only SQL lives in application code. Schema is applied with `alembic upgrade head` (never hand-created on Postgres); see `docs/DEPLOYMENT_NOTES.md` §11. |
| `DOCSORT_USER_DB` | (unset) | Overrides where accounts + sessions live. A path (SQLite file) or a full DB URL. When unset, the user store follows `DATABASE_URL` if it was explicitly set (prod Postgres), else falls back to `auth.user_db`. |
| `DOCSORT_ACCESS_AUDIT_DB` | (unset) | Overrides where the access-audit log lives. When unset, it follows `DATABASE_URL` if explicitly set (so identity and its audit trail share one engine), else falls back to `auth.access_audit_db`. |
| `DOCSORT_SESSION_SECRET` | (dev fallback) | Secret that signs the session cookie. **Required in production** — set a long random value. |
| `DOCSORT_ENV` | `dev` | Set to `production` for a real deployment. Gates the session-secret fail-fast, the `Secure` cookie attribute, and the CORS fail-closed behaviour below. |
| `DOCSORT_CORS_ORIGINS` | (dev: Vite origins) | Comma-separated browser origins allowed to call the API **with credentials**. In production this must be set explicitly: the localhost dev origins are never used there, because `allow_credentials=True` plus a localhost origin would let a page on a developer's machine call production with the user's session cookie. |
| `DOCSORT_DB_SSLMODE` | (unset) | Postgres TLS mode (`require`, `verify-full`, …). Folded into the connection URL, because psycopg 3 silently ignores `sslmode` passed as a connect argument. An explicit `?sslmode=` already in `DATABASE_URL` always wins. |
| `DOCSORT_DB_SSLROOTCERT` | (unset) | Path to the CA bundle that verifies the server certificate — required for `verify-ca` / `verify-full`. |
| `DOCSORT_DB_POOL_SIZE` / `DOCSORT_DB_MAX_OVERFLOW` | `10` / `20` | Postgres connection-pool sizing (replaces SQLAlchemy's implicit 5 + 10, too small for a threaded server plus batch workers). A malformed value logs a warning and falls back to the default rather than failing startup. |
| `DOCSORT_DB_POOL_TIMEOUT` / `DOCSORT_DB_POOL_RECYCLE` | `30` / `1800` | Seconds to wait for a pooled connection, and the age at which one is reconnected — `pool_recycle` avoids an idle firewall or pgbouncer silently dropping a long-lived connection. |
| `DOCSORT_DB_CONNECT_TIMEOUT` | `10` | Seconds psycopg waits for the TCP connect before failing. Without it, a powered-off or firewall-dropped database host hangs on the OS default (~130s on Windows) while holding a worker thread, so one unreachable database can stall requests that never touch it. The API turns the bounded failure into a **503** with `Retry-After`, not a 500. |
| `DOCSORT_BOOTSTRAP_ADMIN` / `DOCSORT_BOOTSTRAP_PASSWORD` | (unset) | First-admin credentials, used once when the account store is empty. |
| `TESSERACT_CMD` | (unset) | Path to the Tesseract binary when not on `PATH` (also `extract.tesseract_cmd`). |
| `TAXONOMY_CONFIG_PATH` / `SETTINGS_CONFIG_PATH` | (unset) | Override the location of `taxonomy.yaml` / `settings.yaml`. |

## `taxonomy.yaml`

The taxonomy is a 4-level tree — **family → type → keyword → form_code_pattern** — validated by `backend/taxonomy_schema.py`. Top-level fields:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `classifier_version` | string | *(required)* | Version tag of the classifier config. |
| `families` | list of Family | *(required)* | Top-level families (>= 1). |
| `exception_classes` | list of string | `[]` | First-class exception outputs (03 §3.4), e.g. 'unknown'. |

Each `families[]` entry has `name`, optional `description`, and `types[]`; each type has `name` and `keywords[]`; each keyword has `text`, optional `weight`, and `form_code_patterns[]` (`pattern` + `pattern_type`: exact | partial | regex). See `config/taxonomy.yaml` for the shipped example.
