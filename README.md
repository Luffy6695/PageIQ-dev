# DocSort

**Page-level document classification and tagging for the NYC Fire Pension Fund (NYCFPF) document migration.**

DocSort ingests PDF *blobs* — single files containing many unlabeled document types stacked together — classifies every page by document type, segments pages into document instances, tags them with migration-ready metadata, scores confidence, and routes uncertain or sensitive pages to a human review workbench. Confident pages auto-file; everything else is reviewed by a person before the tagged output feeds the client's migration tooling. **DocSort tags and hands off; it does not store documents.**


## 🧭 Project Overview

NYCFPF is migrating documents off a cloud Kofax system onto an on-premise repository. The PDFs arrive as blobs — many document types in one file, unlabeled. DocSort turns each blob into per-page, migration-ready metadata.

> **One-sentence model:** a PDF blob goes in → every page comes out tagged with a document type and a confidence score → confident pages auto-file, uncertain pages go to a human review queue → tagged output feeds the migration tooling.

The pipeline runs in six stages plus supporting components:

```
PDF blobs → 1.Ingest → 2.Extract → 3.Classify → 4.Segment → 5.Tag+Score → 6.Route → export
                                     (swappable)                                │
                                                        needs_review → Review queue → corrections
```

| Component | Module | Role |
|-----------|--------|------|
| C1 Ingest | [`backend/ingest.py`](backend/ingest.py) | Split blobs into pages, stable source refs |
| C2 Extract | [`backend/extract.py`](backend/extract.py) | Text layer / OCR + layout features |
| C3 Classify | [`backend/classify/`](backend/classify/) | **Swappable** baseline → ML/LLM |
| C4 Segment | [`backend/segment.py`](backend/segment.py) | Group pages into document instances |
| C5 Tag | [`backend/tag.py`](backend/tag.py) | Assemble the page record |
| C6 Route | [`backend/route.py`](backend/route.py) | Threshold + always-review rules |
| C7 Review | [`backend/review.py`](backend/review.py), [`backend/api/`](backend/api/), [`frontend/`](frontend/) | Review queue + correction import (API + React workbench) |
| C8 Export | [`backend/export.py`](backend/export.py) | CSV + JSONL + instance rollups |
| C9 Audit | [`backend/audit.py`](backend/audit.py) | Append-only, hash-chained audit log |
| C10 Orchestrate | [`backend/orchestrator.py`](backend/orchestrator.py) | Run the batch + scoring harness |

> **Note:** The classifier (C3) is **swappable**. A simple baseline runs the whole pipeline end to end today; upgrade the classifier against real pilot data without changing any other stage.

### Tech stack

| Tier | Tech | Role |
|------|------|------|
| Pipeline core | **Python 3.11.9** | The 6-stage classification/tagging pipeline |
| API | **FastAPI** | HTTP layer over the pipeline + review queue |
| Workbench UI | **React 18** (Vite + TypeScript) | The C7 human-validation review screen|
| OCR | **Tesseract** (via `pytesseract`) | Scanned-page fallback in Extract (C2) |

## ✨ Features

- **Blob ingestion** — split multi-document PDFs into individually tracked pages with stable, content-hashed source references.
- **Native text + OCR extraction** — read the embedded text layer where present; fall back to Tesseract OCR for scanned pages, and flag image-only pages that can't be read.
- **Swappable classification** — a config-driven baseline classifier (keyword + form-code + layout signals) that can be replaced with an ML/LLM model without touching the rest of the pipeline.
- **Document segmentation** — group consecutive same-type pages into document instances, with a conservative bias that never silently merges across members.
- **Confidence scoring + routing** — auto-approve confident pages; route low-confidence and always-review (sensitive) pages to human review.
- **Human-in-the-loop review workbench** — a React UI to view each source page, confirm, correct, or reject a classification, with the row leaving the queue on apply.
- **Auditability** — every classification and correction is written to an append-only, SHA-256 hash-chained audit log (tamper-evident).
- **Configurable taxonomy** — document families and types are configuration, not code.
- **On-premise / offline** — no third-party SaaS for processing or storage; runs fully offline (provable with `docker run --network=none`).
- **PII off by default** — member fields are extracted and exported only when policy explicitly enables them.
- **Reproducible runs** — re-running identical input with a frozen timestamp produces byte-identical output.

## 🚀 Prerequisites

Before setting up the project, ensure the following are installed. Verify each with the command shown.

### 1. Git

Check if Git is installed:

```bash
git -v
```

Not installed? Download and install from [git-scm.com](https://git-scm.com/downloads).

### 2. Python (v3.11.9)

Check if Python is installed and verify the version:

```bash
python -V
```

Not installed? Download and install [Python 3.11.9](https://www.python.org/downloads/release/python-3119/).

> **Note:** `3.11.9` is the pinned, primary-tested target (see [`.python-version`](.python-version)), but it is a recommendation, not a hard requirement. Other 3.11.x releases work, and the pipeline also runs clean on 3.12.

### 3. Node.js & NPM

Check if Node and NPM are installed:

```bash
node -v
npm -v
```

Not installed? Download and install from [nodejs.org](https://nodejs.org/) (Node 18+ recommended).

### 4. Tesseract OCR (scanned pages only)

Needed only for the scanned-page OCR fallback in the Extract stage (C2). The `pytesseract` package is a wrapper; the **Tesseract binary is a separate system install** located via `PATH`. Pages with a text layer skip OCR entirely.

| Spec | Value |
|------|-------|
| Engine | Tesseract (via `pytesseract`) |
| Version | any 4.x / 5.x (not pinned) |
| Language pack | `eng` only |
| Discovery | Auto: `extract.tesseract_cmd` (settings.yaml) → `TESSERACT_CMD` env → `PATH` → common install locations |

Install:

```bash
# Linux (Debian/Ubuntu)
sudo apt-get update && sudo apt-get install -y tesseract-ocr

# macOS
brew install tesseract

# Windows (UB-Mannheim build)
winget install --id UB-Mannheim.TesseractOCR -e
```

Verify (`--list-langs` must include `eng`):

```bash
tesseract --version
tesseract --list-langs
```


## ⚙️ Installation & Setup

Open a terminal in the directory where you want to save the project, then clone the repository and install dependencies for both the backend and frontend.

```bash
git clone git@github.com:DWPGlobalCorp/DocSort.git
cd DocSort
```

### Backend (Python 3.11.9)

```bash
python -m venv .venv

# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# macOS / Linux (bash):
source .venv/bin/activate

pip install -r requirements-dev.txt
pip install -e .
pytest -q          # optional: confirm the install with the test suite
```

Installing the package (`pip install -e .`) provides two console scripts:

- `docsort` — the pipeline CLI (run / extract / review / corrections / score). (`pageiq` also works — a backward-compatible alias.)
- `docsort-api` — the FastAPI server for the review workbench.

### Frontend (React 18)

```bash
cd frontend
npm install
```

> **Note:** Runtime dependencies are pinned in [`requirements.lock`](requirements.lock) (regenerate with `pip freeze --exclude-editable`). The canonical dependency list lives in [`pyproject.toml`](pyproject.toml); [`requirements.txt`](requirements.txt) mirrors it for a plain `pip` workflow.

## 🛠️ Configuration

Everything the client controls lives in [`config/`](config/) — **all key behavior is config, not code.** Both files are validated at startup and **every** invalid field is reported at once (not just the first).

| File | What it controls | Override env var |
|------|------------------|------------------|
| [`config/taxonomy.yaml`](config/taxonomy.yaml) | Document families → types, plus the form-code and keyword signals the classifier uses | `TAXONOMY_CONFIG_PATH` |
| [`config/settings.yaml`](config/settings.yaml) | Confidence thresholds, always-review rules, PII policy, output formats, OCR, segmentation, classifier tuning, and paths | `SETTINGS_CONFIG_PATH` |

Other useful overrides:

| Env var | Purpose |
|---------|---------|
| `OUTPUT_DIR` | Override the configured output directory for a run |
| `TESSERACT_CMD` | Full path to `tesseract.exe` / `tesseract` when it isn't on `PATH` |
| `CLASSIFIER_IMPL` | Which C3 classifier to run: `baseline` (default), `vision`, or `ml` |

### Vision classifier (deep-vision, layout-based)

`CLASSIFIER_IMPL=vision` swaps the C3 stage from the text/keyword baseline to a
**deep-vision** classifier that reads each page from its *rendered image* — a Vision
Transformer (DiT/ViT) embedding classified by nearest-centroid over per-type visual
prototypes, plus a consecutive-page embedding-similarity boundary detector. It slots
behind the same interface, so no other stage changes.

It runs **fully offline** (no runtime model downloads — the pipeline runs with
networking disabled) and degrades safely:

- **Default (no extra deps):** a deterministic **mock** embedding backend runs the
  whole vision path with no `torch` and no weights — so CI and the offline container
  test pass torch-free. Accuracy is reduced but the pipeline is fully exercised.
- **Real inference:** install the optional extra **and** provision a *local* model
  snapshot, then point `settings.vision.weights_path` at it. GPU-accelerated when a
  CUDA device is present, CPU otherwise.

  ```bash
  pip install -e ".[vision]"          # or: pip install -r requirements-vision.txt
  # provision a local snapshot on a networked host, move it on-prem, then set
  # settings.vision.weights_path: /opt/models/dit-base
  ```

- **Any unreadable page** (corrupt / encrypted / invalid image, or a model that
  can't load) falls back to the text **baseline** — never worse than baseline.

See the `vision:` block in [`config/settings.yaml`](config/settings.yaml) for all
knobs (backend, model, device, batch size, boundary threshold).

### Handwritten & poorly-scanned pages

Handwriting (cursive especially) OCRs badly — Tesseract turns "Application for
Disability Retirement" into "A ppicaion fos Disdoly Cplaevent", which exact keyword
matching misses. Enable **fuzzy keyword matching** for handwriting-heavy batches:

```yaml
classify:
  fuzzy_keywords: true      # match keywords by similarity, not exact substring
  fuzzy_threshold: 0.72     # high enough that only confident recoveries match
```

Each taxonomy keyword phrase is then matched against sliding windows of the page
text by similarity (stdlib `difflib`, fully offline — no new model). A confidently
-recovered phrase still classifies; short keywords stay exact-only and mangled pages
remain `unknown` → review, so noise is never mis-filed.

Handwritten pages are also handled by three stacked, offline layers before any model:
**modality detection** (from the OCR confidence distribution), a lower **quality floor**
for handwritten pages, and **multi-PSM OCR boosting** (re-OCR across render scales +
Tesseract page-segmentation modes + light preprocessing, keeping the best-classifying
result). These recover *legible* handwriting.

For cursive that Tesseract destroys at the character level (some titles never survive),
enable the **TrOCR handwriting model** — a real handwritten-text recogniser used only
for detected handwritten/mixed pages:

```yaml
extract:
  handwriting_ocr_engine: trocr
  trocr_weights_path: /opt/models/trocr-base-handwritten   # local snapshot (offline)
```

```bash
pip install -e ".[handwriting]"   # or: pip install -r requirements-handwriting.txt
```

TrOCR is **optional and weights-gated**: without the extra + a *local* snapshot it is
unavailable and handwritten pages fall back to Tesseract, so the default install, CI,
and the `--network=none` container test are unaffected (runtime downloads are forbidden
— G-2). Provision the snapshot on a networked host and move it on-prem (see
[`requirements-handwriting.txt`](requirements-handwriting.txt)). OCR is engine-swappable
via `backend/ocr/` — TrOCR and Tesseract implement the same `OcrEngine` interface, so
another engine (EasyOCR, PaddleOCR) can be added the same way.

### Splitting a blob into per-document PDFs

A single scanned blob usually contains several unrelated documents back-to-back with
**no separator pages**. `split` runs C1–C4 (ingest → extract → classify → segment)
over the blob, detects where one document ends and the next begins, and writes **one
PDF per detected document** — each containing that document's original pages,
**unmodified** (pages are copied, never re-rendered).

```bash
docsort split --input Blob.pdf --output output/
# output/
#   Application_Disability.pdf   (source pages 1-2)
#   Physician_Statement.pdf      (source pages 3-5)
#   Nomination_Form.pdf          (source pages 6-7)
```

Or over HTTP — `POST /api/split` accepts an uploaded PDF and returns a ZIP of the
per-document PDFs, with a JSON manifest (types + source page numbers) in the
`X-Split-Manifest` response header:

```bash
curl -F file=@Blob.pdf http://localhost:8000/api/split -o split_documents.zip -D -
```

Filenames are derived from the detected `document_type` (collision-safe, so two
Physician Statements become `Physician_Statement.pdf` and `Physician_Statement_2.pdf`)
and the whole operation is deterministic — re-running on the same blob yields the same
files. Boundary detection uses the configured classifier (`CLASSIFIER_IMPL`); with
`vision` it is corroborated by consecutive-page visual similarity. The segmenter is
deliberately conservative — when it cannot confirm that two same-type pages belong to
the same document, it splits rather than risk merging two people's records (those
boundaries are flagged for review in a full pipeline run).

**Full field reference:** [`docs/CONFIG_REFERENCE.md`](docs/CONFIG_REFERENCE.md) documents every field with its type, default, and description. It is **auto-generated** from the Pydantic schemas — regenerate after any config change:

```bash
python scripts/gen_config_reference.py            # regenerate the reference
python scripts/gen_config_reference.py --check     # CI: fail if it is stale
```

## ▶️ Running the Application

The web workbench needs **two terminals** open at once — one for the backend API and one for the frontend dev server.

### Step 1: Start the Backend Server

From the project root, with the virtualenv activated:

```bash
cd backend 
docsort-api --reload          # serves http://127.0.0.1:8000
```

Keep this window open.

### Step 2: Start the Frontend Server

In a second terminal:

```bash
cd frontend
npm run dev                  # serves http://localhost:5173
```

The dev server proxies `/api` requests to the backend on port `8000`. Keep this window open too.

### Step 3: Access the Application

Once both servers are running, open your browser and navigate to:

👉 **http://localhost:5173**

### Step 4: Sign in (seed the dev accounts)

The app requires a login. Accounts live in `var/users.db`, which is **gitignored on
purpose** — it holds password hashes and is never committed, so it does *not* travel
through git and each checkout starts with an empty store. To get a shared, known set of
logins on every machine, seed them once (with the virtualenv activated, from the project
root):

```bash
python scripts/seed_dev_users.py
```

This creates (or password-resets) one account per role. Sign in with any of:

| Role     | Username   | Password          |
|----------|------------|-------------------|
| Admin    | `admin`    | `Admin@dev123`    |
| Operator | `operator` | `Operator@dev123` |
| Reviewer | `reviewer` | `Reviewer@dev123` |
| Auditor  | `auditor`  | `Auditor@dev123`  |

Re-running is safe (idempotent) — it always converges to the passwords above. Point it at
the same store the backend uses; override the path with `DOCSORT_USER_DB` if needed
(`python scripts/seed_dev_users.py --list` shows what's currently in the store).

> ⚠️ **Dev only.** These are throwaway credentials for local development. Never seed them
> against a production/staging store, and never reuse these passwords elsewhere.




