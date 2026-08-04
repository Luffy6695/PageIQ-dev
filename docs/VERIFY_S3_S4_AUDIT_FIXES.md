# Verifying the audit-trail fixes (S-3 / S-4)

How to check that the two code-side findings from the architecture review are actually
gone. Every check below is a command you can run and a result you can compare against.

**Scope.** This document covers the two findings that were fixable in code:

| Finding | Story | Status |
|---|---|---|
| The scale path doesn't write the audit log | **S-4** | Fixed — verify with §2 |
| Audit is still SQLite while everything else moved to Postgres | **S-3** | Fixed — verify with §3 |
| The container cannot run the review workbench | S-5 | **NOT fixed here** — deployment owner's call, see [`DEPLOY_ACTIONS_S3_S4.md`](DEPLOY_ACTIONS_S3_S4.md) |

---

## 0. Prerequisites

```powershell
pip install -r requirements.txt      # prometheus_client is required and easy to miss
pip install -e .                     # creates the docsort / docsort-batch commands
```

If `python -m pytest` dies at collection with `ModuleNotFoundError: prometheus_client`,
that is the missing install above — not a code fault.

---

## 1. The fast check: run the two new test modules

```powershell
python -m pytest tests/test_s4_batch_audit_parity.py tests/test_s3_audit_shared_engine.py -v
```

Expected: **25 passed** (8 for S-4, 17 for S-3). These are the regression tests for the
findings; if they pass, both defects are closed. Everything below is how to confirm it
by hand, which is worth doing once because a test you didn't watch fail proves less than
one you did.

### Prove the tests are load-bearing

A test that passes for the wrong reason is worse than no test. Break the fix and watch
them fail:

```powershell
# 1. Stop the batch path writing audit entries: comment out the two audit_scope /
#    audit_row arguments in BatchCoordinator._process_claimed
#    (backend/batch/coordinator.py, the commit_page_result call).
python -m pytest tests/test_s4_batch_audit_parity.py -q
#    Expected: FAILED test_batch_run_writes_one_classified_entry_per_page
#              (0 entries != 7) — i.e. exactly the reviewed defect, reproduced.

# 2. Remove the atomicity: move the append_in_session call in
#    CheckpointStore._commit_page_result_once out of the transaction.
python -m pytest tests/test_s4_batch_audit_parity.py::test_rolled_back_page_commit_leaves_no_orphan_audit_row -q
#    Expected: FAILED — an orphan audit row survives a failed page commit.

# Then `git checkout -- backend/batch/` to restore.
```

---

## 2. Finding: "the scale path doesn't write the audit log" (S-4)

### 2.1 Run a real batch and read the trail

```powershell
mkdir tmp\verify\in
copy test.docs\blob_01.pdf tmp\verify\in\
copy test.docs\blob_02.pdf tmp\verify\in\

$env:BATCH_RUN_DIR = "tmp\verify\runs"
$env:BATCH_WORKER_COUNT = "3"
docsort-batch start --run-id verify1 --input tmp\verify\in --state-db tmp\verify\state.db
```

**What to look for in the output** (this is the line the review said did not exist):

```
run verify1: 17/17 done (0 error, 0 remaining) across 3 worker(s) ... chain_verified=True
```

`chain_verified=True` on a **batch** run is the fix. Before S-4 the batch summary had no
such field, because nothing in `backend/batch/` ever called `verify_chain()`.

### 2.2 Confirm the artifact set matches the sequential path

```powershell
docsort run --input tmp\verify\in --output tmp\verify\seq
dir /b tmp\verify\seq
dir /b tmp\verify\runs\verify1
```

Both listings must contain all of:

```
audit.db
ingest_errors.json
page_records.csv
page_records.jsonl
page_records.original.jsonl
page_text.jsonl
review_queue.jsonl
rollup.csv
rollup.jsonl
```

The batch listing additionally has no `corrections.db` — correct, a batch run has no
corrections step. Everything else matching is the artifact-parity fix.
`page_records.original.jsonl`, `page_text.jsonl`, and `ingest_errors.json` are the three
the batch path used to skip; `backend/retention.py` governs the first two, so the
retention sweep was quietly a no-op for batch runs before this.

### 2.3 Verify the trail contents, not just its existence

```powershell
docsort audit verify --run-dir tmp\verify\runs\verify1
```

Expected:

```
OK: scope dir:<32-hex>: 17 entries, chain intact
```

One entry per page, with the *same fields* the sequential path writes:

```powershell
python -c "from backend.audit import AuditWriter; w=AuditWriter('tmp/verify/runs/verify1/audit.db'); e=w.all_entries(); print(len(e),'entries'); print(sorted({x.action for x in e})); print(e[0]); w.close()"
```

Expect `17 entries`, `['classified']`, and an entry whose `actor_id` is the classifier
version, `after_value` is the predicted document type, and `confidence` is the
classification confidence — matching `docsort run`. An entry recording the worker id as
the actor would be an audit trail of the wrong thing.

### 2.4 Verify atomicity: kill a run and check for gaps

This is the property that matters most, and the one you cannot see from a clean run. The
automated version is
`tests/test_s4_batch_audit_parity.py::test_every_done_page_has_exactly_one_audit_entry_after_a_real_kill`,
which launches a real child process, `kill()`s it mid-batch, and asserts:

* every page the checkpoint says is `done` has **exactly one** audit entry;
* every audit entry corresponds to a `done` page (no orphans);
* the chain still verifies after the hard kill;
* after `docsort-batch resume`, there are still exactly N entries for N pages — the
  resume does not re-audit pages it correctly skips.

To do it by hand: start a batch over a large input, `Ctrl-C` (or kill the process) after
a few seconds, then:

```powershell
docsort audit verify --run-dir tmp\verify\runs\<run-id>
docsort-batch status --run-id <run-id> --state-db tmp\verify\state.db
```

The audit entry count must equal the `done` count. They cannot drift, because the page
result, its `done` checkpoint, and its audit entry are now committed in one transaction
(`CheckpointStore.commit_page_result`). Then resume and re-verify:

```powershell
docsort-batch interrupt --run-id <run-id> --state-db tmp\verify\state.db
docsort-batch resume    --run-id <run-id> --actor <username> --state-db tmp\verify\state.db
docsort audit verify --run-dir tmp\verify\runs\<run-id>
```

---

## 3. Finding: "audit is still SQLite while everything else moved to Postgres" (S-3)

### 3.1 Confirm the audit table is created by the migration

```powershell
$env:DATABASE_URL = "sqlite:///$PWD/tmp/verify/shared.db"
python -m alembic upgrade head
python -m alembic current          # expect 0004 (head)
python -c "import sqlalchemy as sa,os; e=sa.create_engine(os.environ['DATABASE_URL']); print(sorted(sa.inspect(e).get_table_names()))"
```

`audit_log` must appear **in the same database** as `users`, `sessions`,
`batch_checkpoint`, `batch_runs`, and `batch_page_result`. That is the whole point: one
engine, one backup, one restore drill.

Also confirm the migration matches the models with no drift:

```powershell
python -m alembic check              # expect "No new upgrade operations detected."
python -m alembic downgrade 0003     # the downgrade works...
python -m alembic upgrade head       # ...and re-applies cleanly
```

> `alembic check` prints two `uq_users_username_ci` warnings about an expression-based
> index SQLite cannot reflect. Pre-existing and unrelated — the line that matters is
> "No new upgrade operations detected."

### 3.2 Confirm there is no raw `sqlite3` connection left

```powershell
python -c "from backend.audit import AuditWriter; w=AuditWriter(scope='check'); print(type(w._engine)); print('has _conn:', hasattr(w,'_conn')); w.close()"
```

Expected: a `sqlalchemy.engine.Engine`, and `has _conn: False`. The finding was
specifically that `audit.py` opened `sqlite3.connect(...)` against a file path; that call
site is gone. Pinned by `test_writer_has_no_raw_sqlite3_connection`.

### 3.3 Confirm appends are safe across PROCESSES, not just threads

This was the load-bearing half of the finding: the old lock was a per-process
`threading.Lock`, which protects N worker threads and nothing else.

```powershell
python -m pytest tests/test_s3_audit_shared_engine.py::test_two_processes_appending_concurrently_keep_one_intact_chain -v
python -m pytest tests/test_s3_audit_shared_engine.py::test_chain_position_is_claimed_by_the_primary_key -v
```

The first spawns **two real OS processes**, has each append 25 entries to one chain, and
asserts all 50 are present, positions are exactly 1..50 with no duplicates, the chain
verifies end-to-end, and both processes' writes survived. The second pins the
*mechanism* — a hand-rolled INSERT at an already-taken chain position must be rejected —
because on SQLite the single-writer lock could produce the right answer even if the
constraint were missing, whereas on Postgres the `PRIMARY KEY (scope, log_id)` is the
only thing standing between two workers and a forked chain.

### 3.4 Confirm the log is still immutable, on both engines

```powershell
python -m pytest tests/test_s3_audit_shared_engine.py -k append_only -v
```

`UPDATE` and `DELETE` are refused by database triggers, not just by the Python API — so
an operator at a `sqlite3` or `psql` prompt is equally blocked. SQLite gets
`RAISE(ABORT)` triggers; Postgres gets a `plpgsql` trigger pair installed by migration
0004.

### 3.5 Confirm a pre-S-3 `audit.db` imports with its hashes intact

The one-shot data migration for audit files written before this change. Deliberately a
command an operator runs and sees the result of — **not** something the schema upgrade
does silently, because it moves evidence.

```powershell
docsort audit verify --file <old-run>\audit.db                       # is the source sound?
docsort audit import --file <old-run>\audit.db --run-dir <old-run>   # import it
docsort audit verify --run-dir <old-run>                             # verify in its new home
```

Expected: `imported N audit entries into scope dir:<hex>` and
`chain verified after import: True`.

**Verify the hashes were preserved, not recomputed** — a migration that re-hashed the
trail would produce a log that verifies against itself and proves nothing:

```powershell
docsort audit export --run-dir <old-run> --out tmp\verify\roundtrip.db
python -c "import sqlite3; h=lambda p:[r[0] for r in sqlite3.connect(p).execute('SELECT entry_hash FROM audit_log ORDER BY log_id')]; a=h(r'<old-run>\audit.db'); b=h(r'tmp\verify\roundtrip.db'); print('hashes preserved:', a==b)"
```

Expected: `hashes preserved: True`.

### 3.6 Confirm the import fails loudly when it should

```powershell
# A tampered source must be refused, and nothing written to the target.
docsort audit import --file <tampered>\audit.db --scope fresh-scope
echo $LASTEXITCODE      # expect 2
# A target scope that already holds a chain must be refused.
docsort audit import --file <old-run>\audit.db --run-dir <old-run>
echo $LASTEXITCODE      # expect 2
```

Both print the reason and the offending entry. Covered by
`test_import_refuses_a_broken_source_and_writes_nothing` and
`test_import_refuses_a_target_scope_that_already_has_a_chain`.

---

## 4. Regression check: nothing else broke

```powershell
python -m pytest tests/ -q
```

**Expected at the time of writing: `1069 passed, 2 skipped`, plus 6 failures that are
NOT from this work** — 5 in `tests/test_classifier_factory.py` and 1 in
`tests/test_g4_config.py::test_config_reference_doc_exists_and_is_current`. Those come
from the in-flight R-1 (ML classifier) branch: the factory tests hit the new
`MLEngineNotBenchmarkedError` gate, and the generated config reference is stale against
R-1's new `classify.impl` / `ml.*` settings. Confirm they are unrelated by deselecting
them:

```powershell
python -m pytest tests/ -q --deselect tests/test_classifier_factory.py `
  --deselect tests/test_g4_config.py::test_config_reference_doc_exists_and_is_current
# expect: 1069 passed, 2 skipped
```

Once R-1 lands its benchmark artifact and runs
`python scripts\gen_config_reference.py`, those 6 should go green on their own. Do not
"fix" them as part of reviewing this work.

---

## 5. What changed, for reviewers

### New files

| File | Why |
|---|---|
| `backend/migrations/versions/0004_audit_log.py` | Creates `audit_log` on the shared engine + Postgres append-only triggers |
| `backend/batch/artifacts.py` | `PageTextSidecar` — thread-safe incremental E-2 sidecar writer |
| `tests/test_s3_audit_shared_engine.py` | S-3 regression tests (17) |
| `tests/test_s4_batch_audit_parity.py` | S-4 regression tests (8) |
| `tests/helpers/s3_append_process.py` | Child process for the two-process concurrency test |

### Changed files

| File | Change |
|---|---|
| `backend/audit.py` | `AuditWriter` on SQLAlchemy; `scope` + `log_id` composite PK; retry-on-conflict append; `append_in_session()`; import/export; `scope_for_output_dir()`; `open_run_audit()` |
| `backend/batch/store.py` | `commit_page_result` now commits result + checkpoint + **audit entry** in one transaction, with replay on conflict; `audit_writer()` binds audit to the store's engine |
| `backend/batch/coordinator.py` | Passes the per-page audit row; verifies + exports the chain at finalize; writes the sidecar, original snapshot, and ingest manifest |
| `backend/batch/audit.py` | Now the batch path's whole audit surface (`classified` + `run_resumed`), not just resume |
| `backend/batch/worker.py` | `process(..., text_sink=...)` so page text can reach the sidecar without riding on `PageRecord` |
| `backend/orchestrator.py` | Sequential run/corrections/reset write to the shared chain, then export the portable `audit.db` |
| `backend/api/app.py` | Audit trail read from the shared store; CSV + `audit.db` refreshed together |
| `backend/auth/access_audit.py` | Access log on the shared engine under `ACCESS_SCOPE` in production |
| `backend/cli.py` | New `docsort audit import|export|verify` |
| `backend/migrations/env.py` | Imports `backend.audit` so `audit_log` is in autogenerate's metadata |

### Two design decisions worth knowing about

**The per-run `audit.db` file still exists, but it is now a derived export, not the
system of record.** The shared database holds the chain; `audit.db` is written into each
run's output directory from it. That keeps the workbench download, the retention sweep,
and operator hand-off working, and it means an auditor can still verify a run with
nothing but `sqlite3`. Anything that appends to a run's chain re-exports the file, so
the two cannot drift.

**Page text is deliberately NOT persisted to the database.** The E-2 sidecar is written
incrementally to `page_text.jsonl` as pages are classified. Putting full page text in a
table that gets backed up off-box would widen PII exposure considerably for a sidecar
whose only consumer is correction snippets. The cost is that the sidecar is the one batch
artifact not rebuildable from the store: a hard kill loses the text of pages committed
since the last flush, so those pages' later corrections carry no snippet.
`load_page_texts` already tolerates missing entries. Flushed per page, so the loss window
is one page, not one run.
