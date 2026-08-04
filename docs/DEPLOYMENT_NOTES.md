# DocSort — Deployment Notes (Pilot)

> **For:** whoever installs and runs DocSort on the pilot machine.
> **Read this first, in full.** DocSort is a **local, on-premise pilot build with no authentication**.
> Deploying it wrong (on a shared host, or against the full backlog) is the main risk — see the
> hard rules in §5. Companion doc: [`CONFIG_REFERENCE.md`](CONFIG_REFERENCE.md).

---

## 1. What you are deploying

A 6-stage pipeline (extract → classify → segment → tag → route → export) plus a local web review
workbench (FastAPI backend + React frontend). It reads a folder of PDF blobs and writes tagged,
per-page metadata + a human review queue. **It tags and hands off — it does not store the source
documents.** It runs fully offline (no third-party SaaS).

---

## 2. Prerequisites

| Need | Version | Notes |
|---|---|---|
| Python | **3.11.9 recommended** (3.11.x / 3.12 also work) | Pin is a recommendation, not a hard requirement. |
| Node.js + npm | Node 18+ | Only for the review-workbench frontend. |
| Tesseract OCR | optional | **Only** needed for image-only/scanned PDFs. Text-layer PDFs need nothing. If used, install the binary and either put it on `PATH` or set `TESSERACT_CMD` / `extract.tesseract_cmd`. |
| Git | any | To pull the repo. |

---

## 3. Install

```powershell
# --- Backend ---
python -m venv .venv
.venv\Scripts\Activate.ps1            # mac/linux: source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .                       # REQUIRED — this creates the `docsort` / `docsort-api` commands
pytest -q                              # confirm the install: expect "560 passed, 1 skipped"

# --- Frontend ---
cd frontend
npm install
cd ..
```

> If `docsort` isn't found after install, the venv isn't active or `pip install -e .` didn't run.
> `pageiq` is an accepted alias for the same tool.

### 3.1 Handwriting OCR (TrOCR) — which environment runs the pipeline

The handwriting recogniser (TrOCR / ICR) loads **only** when all three hold in the
**same interpreter that runs the pipeline**:

1. `extract.handwriting_ocr_engine: trocr` in settings, **and**
2. a local weights snapshot exists at `extract.trocr_weights_path` (offline; never
   downloaded — G-2), **and**
3. `torch` + `transformers` are importable (the `handwriting` extra:
   `pip install -r requirements-handwriting.txt`).

**Canonical environment:** the project-root **`.venv`** is the environment the pipeline
runs in and the one that must carry the handwriting extra. A second venv (e.g.
`backend/.venv`) without `torch` will silently fall back to Tesseract and read
handwritten pages differently — the classic dev-vs-prod classification drift. Always
launch `docsort` / `docsort-api` from `.venv`.

**Confirming it loaded:** on startup the factory logs, at INFO,
`handwriting OCR engine 'trocr' is ACTIVE (weights=..., device=...)`. If instead you see
the `... configured but is UNAVAILABLE ...` WARNING, one of the three conditions above
is not met on this host.

**Fail-fast for production:** set the `STRICT_HTR=1` environment variable so a
configured-but-unavailable TrOCR raises `HandwritingEngineUnavailableError` at startup
instead of silently degrading to Tesseract. Use this on any run where an invisible
handwriting-accuracy regression would be unacceptable.

---

## 4. Post-install smoke test (must pass before you hand it over)

```powershell
docsort run   --input test.docs --output output --log-level ERROR
docsort score --predictions output\page_records.jsonl --ground-truth test.docs\ground_truth.csv --output output
cat output\score_report.txt
```
**Expected:** the run ends with `... 8 auto-approved, 29 to review; 0 unreadable file(s).`, and the
report shows `auto-filed pages: 8`, `review rate: 0.7838`, `auto accuracy: 1.0000`. If you see
**0 auto-approved**, the config was altered — check §6.

---

## 5. HARD RULES (do not violate during the pilot)

1. **Localhost only. No auth exists.** Run the API on `127.0.0.1` (the default). **Never** pass
   `--host 0.0.0.0`, never put it behind a public URL, never expose it on a shared network. Anyone
   who can reach the port has full access.
2. **Pilot-sized batches only.** The batch is processed in memory (including page text). Fine for
   pilot volumes; do **not** point it at the full historical backlog — it will exhaust RAM.
3. **PII stays OFF unless the client authorizes it in writing.** `pii.enabled` defaults to `false`
   and member identifier/name are stripped from every export. Enabling it is a deliberate,
   documented decision — do not flip it to demo.
4. **OCR/scanned accuracy is unproven.** The pilot fixture is text-layer. Treat scanned-document
   results as unvalidated until proven on the client's real scans (Phase 1).

---

## 6. Configuration to review before go-live

Everything the client controls is in [`config/`](../config/) — **all key behavior is config, not
code**, validated at startup (every invalid field reported at once). Full field reference:
[`CONFIG_REFERENCE.md`](CONFIG_REFERENCE.md).

| Setting (in `config/settings.yaml`) | Shipped value | Action before go-live |
|---|---|---|
| `routing.confidence_threshold` | `0.40` | **Provisional pilot default**, calibrated to the current baseline classifier — NOT a production target. Leave as-is for the pilot; set the real per-type bars with the client in Phase 1 (`routing.per_type_thresholds`). Keep it at the calibrated pilot value; raising it back toward 0.85 would send effectively all pages to review. |
| `routing.always_review_families` | Legal/Notary, Beneficiary & Death Benefit | Sensitive families always reviewed. Confirm the client agrees with the list. |
| `routing.ambiguous_type_pairs` | Physician Statement / Medical Evidence | Interim: both route to review. Remove or merge once the client decides one-type-vs-two. |
| `pii.*` | disabled | Keep off until written client policy (see rule #3). |
| `config/taxonomy.yaml` form codes | FPF 142, FPF 185 only | **Do not invent form codes.** The remaining real codes come from the client's redacted samples in Phase 2; a guard rejects keyword-echo fakes. |
| `paths.*` | `test.docs` in, `output` out | Point `input_dir`/`output_dir` at the real pilot folders. Note the **output dir holds extracted page text + the audit DB** — place it on approved storage. |

Env overrides (no code change): `SETTINGS_CONFIG_PATH`, `TAXONOMY_CONFIG_PATH`, `OUTPUT_DIR`,
`TESSERACT_CMD`. After any config edit, regenerate the reference: `python scripts\gen_config_reference.py`.

---

## 7. Running the review workbench (two terminals)

```powershell
# Terminal A — backend (localhost only)
docsort-api                     # serves http://127.0.0.1:8000   (add --reload for dev)

# Terminal B — frontend
cd frontend
npm run dev                     # serves http://localhost:5173, proxies /api -> :8000
```
Open **http://localhost:5173**. (For a longer-lived local build instead of the dev server:
`npm run build` then `npm run preview`.)

---

## 8. Optional: Docker (fully-offline proof)

A [`Dockerfile`](../Dockerfile) is provided (entrypoint is the `pageiq` alias). To prove the pipeline
runs with **no network access**:
```powershell
docker build -t docsort .
docker run --rm --network=none -v ${PWD}\test.docs:/data/input -v ${PWD}\output:/data/output docsort run --input /data/input --output /data/output
```
Note: the Docker image runs the batch pipeline (CLI), not the web workbench.

---

## 9. Naming — expected, not a bug

**DocSort** is the product name and canonical command (`docsort`, `docsort-api`). **`pageiq` /
`pageiq-api` are kept as working aliases**, and some internal identifiers (the Docker entrypoint,
`*.audit.log` filenames, some module docstrings) still read `pageiq` on purpose. Seeing `pageiq`
in internals is expected — not something to "fix" during deployment.

---

## 10. Rollback

All pilot behavior is config. To revert the auto-file calibration, restore
`routing.confidence_threshold` in `config/settings.yaml` (git has the history) and re-run §4. No code
rollback is required for any config change. Runs are reproducible: add
`--run-timestamp <ISO-8601>` to `docsort run` for byte-identical output.

---

## 11. Database (SQLite by default; PostgreSQL in production)

By default the app uses a local **SQLite** file (`var/pageiq.db`) — no setup, no socket,
and it is what the offline container test uses. **Production runs on self-hosted
PostgreSQL**, selected purely by the `DATABASE_URL` environment variable; the same code
runs on either engine (no Postgres-only SQL in application code).

**What the database owner provides**
- A reachable on-prem PostgreSQL server (v14+), with the port open to the app host only.
- A database and a login role:
  ```sql
  CREATE ROLE pageiq WITH LOGIN PASSWORD '<STRONG_PASSWORD>';
  CREATE DATABASE pageiq OWNER pageiq ENCODING 'UTF8';
  ```
- The connection string, in psycopg-3 form — the `+psycopg` suffix is **required**
  (a bare `postgresql://` asks for psycopg2, which is not installed):
  `postgresql+psycopg://pageiq:<PASSWORD>@<HOST>:5432/pageiq` (append `?sslmode=require`
  if TLS is enforced). Treat it as a **secret** — set it on the host, never commit it.

**Deploy**
```powershell
$env:DATABASE_URL = "postgresql+psycopg://pageiq:<PASSWORD>@<HOST>:5432/pageiq"
$env:DOCSORT_SESSION_SECRET = "<long-random-string>"   # required in production
$env:DOCSORT_ENV = "production"                        # hardens cookies + CORS
$env:DOCSORT_CORS_ORIGINS = "https://docsort.dwpglobalcorp.com"
$env:DOCSORT_DB_SSLMODE = "require"                    # or verify-full + SSLROOTCERT
pip install -e .
alembic upgrade head        # create/upgrade the schema
alembic current             # expect the latest revision, "(head)"
docsort-api
```

**`DOCSORT_ENV=production` is not optional.** It gates three separate hardening
switches that all fail *open* without it: the session-secret fail-fast, the `Secure`
cookie attribute, and the CORS allowlist. Because the API sends
`allow_credentials=true`, leaving the localhost dev origins on the allowlist in
production would let a page on any developer's machine call the production API with
the signed-in user's session cookie. With `DOCSORT_ENV=production` the allowlist
comes only from `DOCSORT_CORS_ORIGINS` and is otherwise **empty** — a visible
failure (no cross-origin browser access) rather than a silent hole.

**TLS.** Set `DOCSORT_DB_SSLMODE` rather than appending `?sslmode=` by hand if you
prefer keeping the URL clean — both work, and an explicit `?sslmode=` in the URL
always wins. Note that `sslmode` *cannot* be passed through SQLAlchemy
`connect_args`: the psycopg-3 dialect silently discards it, so the connection would
run in cleartext while looking configured. `backend/db.py` folds the environment
setting into the URL query string for exactly this reason. For `verify-ca` /
`verify-full`, also set `DOCSORT_DB_SSLROOTCERT` to the CA bundle path.

**Connection pool.** Defaults are 10 connections + 20 overflow with a 1800s recycle
(`DOCSORT_DB_POOL_SIZE`, `DOCSORT_DB_MAX_OVERFLOW`, `DOCSORT_DB_POOL_TIMEOUT`,
`DOCSORT_DB_POOL_RECYCLE`). Size Postgres `max_connections` above
`pool_size + max_overflow` **per app process**; a batch run with N workers in the
same process shares this one pool. `pool_recycle` matters on-prem where an idle
firewall or pgbouncer drops long-lived connections without telling the client.
Schema is managed by **Alembic** — never hand-create tables on Postgres. If the DBA
must run the DDL by hand (no app access), use
[`backend/migrations/provision.sql`](../backend/migrations/provision.sql) — the exact
DDL for the current migration head, which also stamps the version so a later
`alembic upgrade head` is a no-op.

**Rollback:** `alembic downgrade -1`, or restore a `pg_dump` taken before the upgrade.
Dev/test is unchanged: leave `DATABASE_URL` unset and everything uses SQLite.

**Local `.env`.** For development, `DATABASE_URL` and the `DOCSORT_*` settings can go in
a `.env` file in the repo root instead of being exported per shell — copy
`.env.example` and fill it in. `.env` is git-ignored because it holds the database
password; **never** commit it. The real environment always wins over the file, so a
container's `Environment=` entry or an exported variable still overrides it — which is
what production should rely on. The test suite forces its own throwaway SQLite
database (`tests/conftest.py`) so a developer's `.env` can never point pytest at a
shared or production server.

**When the database is unreachable** the API returns **503** with `Retry-After`, not
500 — a dependency outage is not an application bug, and the distinction is what tells
an operator to check the database rather than the app. The response body carries only a
generic message plus the correlation id (the driver's error text names the host, port,
and user, and `/api/auth/login` is reachable pre-authentication); the detail goes to the
server log under that same id. `DOCSORT_DB_CONNECT_TIMEOUT` (default 10s) bounds the
connect so a powered-off host cannot hold a worker thread for the OS default (~130s).
