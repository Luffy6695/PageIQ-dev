# Deployment actions — audit log moved onto the shared database (S-3 / S-4)

For whoever owns the deployment. Two code fixes have landed that change what a deploy
has to do, and one reviewed finding is **entirely yours to decide** because it is a
deployment-shape question, not a code bug.

Nothing here has been changed in the container image or any deployment config — the
`Dockerfile` is untouched. Everything below is a decision or an action for you.

---

## A. Blocking — must happen at the next deploy

### A1. Run the new migration

The audit log is now a table in the application database instead of loose SQLite files.

```powershell
$env:DATABASE_URL = "postgresql+psycopg://pageiq:<PASSWORD>@<HOST>:5432/pageiq"
alembic upgrade head
alembic current            # expect 0004 (head)
```

**New revision: `0004_audit_log`.** It only CREATEs — one table, one index, and a
`plpgsql` trigger pair that blocks UPDATE/DELETE. No existing table is touched, so there
is nothing to backfill and no lock taken on live data. Safe to run online.

Make `alembic upgrade head` a **deploy gate**, not a manual step someone remembers. If
the app starts without it, every audit write fails: the table will not exist.

> **Note for whoever sequences releases:** another branch (R-1, the ML classifier) is in
> flight. If it also adds a migration, the two will both claim `down_revision = '0003'`
> and Alembic will refuse with "multiple heads". Whichever merges second must be renumbered
> to revise the other. Worth checking before the release, not during it.

### A2. Update the S-2 restore drill — and this is the part that actually changed

The old drill had to cover two engines: Postgres for users/sessions/batch, plus loose
`audit.db` files on disk for the tamper-evident trail. **It no longer does** — restoring
the database now restores the audit trail with it.

But the drill gains a new required step: **a restored database whose audit chain does not
verify is a FAILED restore.** Add this after every restore:

```powershell
# Per restored run:
docsort audit verify --run-dir <run-output-dir>
# The app-global access/account log:
docsort audit verify --scope access
```

Exit code `0` = chain intact. Exit code `2` = broken, and it names the offending entry.
Script the exit code; do not rely on someone reading the output. A restore that brought
back the rows but silently broke the chain is exactly the failure mode this catches, and
it is invisible to a row count.

### A3. Postgres backup now carries the audit trail — check the retention policy

Audit rows are now inside the database dump. Two consequences:

- Whatever PITR / dump retention you have applies to the audit trail. Audit data usually
  carries a **longer** legal retention obligation than session or batch state. Confirm the
  DB backup retention is at least as long as the audit retention NYCFPF requires — if it
  is shorter, the trail now expires with the backups.
- Backups now contain the classification trail for every page. Confirm backup storage
  meets the same on-prem/no-egress constraint as the application (00 §constraint 1).

### A4. One-shot import of existing audit files (only if pilot-era runs matter)

Audit files written before this change are **not** migrated automatically — deliberately.
Moving evidence is an operator action you can see the result of, not something a schema
upgrade should do silently. If any existing run's trail needs to be queryable through the
app:

```powershell
# 1. Is the source sound? (Do this first — do not import a chain you have not checked.)
docsort audit verify --file <run-dir>\audit.db

# 2. Import it. Row hashes are preserved exactly, never recomputed.
docsort audit import --file <run-dir>\audit.db --run-dir <run-dir>

# 3. Confirm it verifies in its new home.
docsort audit verify --run-dir <run-dir>
```

Exit code `2` means it was refused and **nothing was written** — either the source chain
is broken, or that scope already holds a chain. Both are safe to retry after you fix the
cause.

If pilot-era trails do not need to be online, do nothing: the old files remain on disk
and remain independently verifiable with `docsort audit verify --file`.

---

## B. Your decision — the container / workbench finding (not fixed in code)

The review found this, and it is unchanged:

- `Dockerfile` copies `backend/`, `config/`, `scripts/` and has **zero** references to
  `frontend/`.
- The API serves no static assets — no `StaticFiles`, no mount, no `dist`.
- `ENTRYPOINT ["pageiq"]` makes every `docker run <image> <cmd>` a *subcommand* of the
  pipeline CLI. But `docsort-api` and `docsort-batch` are **sibling console scripts**, not
  `docsort` subcommands. So:
  - `docker run <image> docsort-api` → runs `pageiq docsort-api` → argparse "invalid
    choice". Not a working command.
  - `docker run <image> docsort-batch start ...` → same failure. **The archive-scale batch
    path has no working container invocation at all.**

Two things are worth separating here.

**B1. The workbench-in-a-container question is already resolved in the docs, in your
favour.** `docs/DEPLOYMENT_NOTES.md` §7 documents the workbench as two host processes
(`docsort-api` + `npm run dev`/`preview`), and §8 states plainly that the image runs the
CLI, not the workbench. So the in-repo docs and the image now agree. **If the PoC proposal
document still promises a single-container deployment serving the workbench, that
document is the only place with the contradiction** — it is external to this repo, so
correcting it is a hand-off, not a code change. Worth doing before Week 3, when the
proposal puts NYCFPF staff in the review queue.

**B2. The batch path being unreachable in the container is a straightforward gap**, and
it matters more than it looks: `docsort-batch` is the path for a 2M-page archive, and it
is the path whose audit trail S-4 just fixed. Today the only way to run it in the image is
to override the entrypoint:

```powershell
docker run --rm --network=none -v /path/to/pdfs:/data/input -v /path/to/out:/data/output `
  -e BATCH_RUN_DIR=/data/output/runs `
  --entrypoint docsort-batch <image> start --run-id nightly-01 --input /data/input
```

That works today with no image change — verify it before relying on it. If you would
rather it work without `--entrypoint`, that is an image change and I have not made one;
raise it as its own ticket and say which shape you want:

| Option | What it means |
|---|---|
| Leave as-is, document the `--entrypoint` override | Zero change. Anyone who tries `docker run <image> docsort-batch ...` still gets an opaque argparse error first. |
| Add an entrypoint dispatcher | `docsort-batch` works directly; `docsort-api` fails with a *reason* and a pointer to §7 instead of an argparse error. ~40 lines of shell, no Python change. |
| Build the frontend into the image and serve it from the API | Reverses the documented two-process decision. Bigger: needs a Node build stage, `StaticFiles` mounting, and a re-look at §7/§8. Only worth it if the PoC genuinely needs single-container. |

Also worth noting whichever you pick: the image does **not** currently copy `alembic.ini`,
so `alembic upgrade head` cannot run inside the container. Not a problem while migrations
run on the host (A1), but it rules out a container-only deploy.

---

## C. Verification you can run after deploying

```powershell
# 1. Schema is at head and audit_log is in the SAME database as everything else.
alembic current
psql -c "\dt"          # expect audit_log alongside users, sessions, batch_*

# 2. Append-only is enforced by the database, not just the app.
psql -c "UPDATE audit_log SET actor_id='x';"    # expect: ERROR ... append-only
psql -c "DELETE FROM audit_log;"                # expect: ERROR ... append-only

# 3. A real run produces a verified trail (this line is the S-4 fix).
docsort-batch start --run-id smoke-01 --input <small-input-dir>
#    expect: "... chain_verified=True" in the summary
docsort audit verify --run-dir <BATCH_RUN_DIR>\smoke-01

# 4. The offline guarantee still holds (G-2 acceptance, unchanged).
docker run --rm --network=none -v <in>:/data/input -v <out>:/data/output `
  <image> run --input /data/input --output /data/output
```

Step 2 is worth actually running once. It is the difference between "the app won't let you
edit the audit log" and "the audit log cannot be edited", and it is the claim you would
have to defend.

---

## D. Config settings that are now interpreted differently

No new environment variables. Two existing settings changed meaning:

| Setting | Before | Now |
|---|---|---|
| `auth.access_audit_db` | Always the access-log file path | Used only when `DATABASE_URL` is **not** explicitly set (dev). With `DATABASE_URL` set — i.e. production — the access log goes to the shared database under scope `access`. Mirrors how `auth.user_db` already behaves. |
| `paths.audit_db` | The audit log file | Still honoured for file-mode tooling; the retention job's audit entries now go to the shared database. |
| `DOCSORT_ACCESS_AUDIT_DB` | Override for the access-log path | Unchanged — still forces a standalone file. Test-isolation and ops escape hatch. |

The per-run `audit.db` file **still appears in every run's output directory**. It is now a
derived export of the chain rather than the system of record, so:

- the workbench's `audit_db` / `audit.csv` downloads work exactly as before;
- the retention sweep still ages out `audit.db` files as configured;
- an auditor can still verify a run's trail with nothing but `sqlite3` — offline,
  independently of the application database;
- **deleting a run's output folder no longer deletes its audit trail.** That is an
  improvement for compliance, but flag it to anyone whose cleanup scripts assumed
  otherwise. Removing a trail is now an explicit database operation, which is the point.

---

## E. Not done, and not planned by me

- **No container or deployment config changed.** `Dockerfile` is byte-identical to `main`.
- **The PoC proposal document** (external to this repo) may still promise a
  single-container workbench — see B1.
- **`routing.confidence_threshold` is still at the provisional 0.40 demo calibration.**
  Unrelated to this work, but it is the value NYCFPF staff will experience in the Week 3
  review queue, so confirm it before they see it.
- **Load characterisation of the audit write path.** The chain is per-scope, so N batch
  workers on one run serialize briefly on the chain head; contention is bounded by worker
  count and the retry budget is 25. Fine at pilot scale and untested at 2M pages —
  measure `pages_per_hour` on a representative run before committing to a throughput
  number, and if the chain head becomes the ceiling, the fix is to raise
  `BATCH_CHECKPOINT_INTERVAL` or shard the scope, not to widen a lock.
