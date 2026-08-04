# PostgreSQL server hardening — the remaining operational gaps

The application side is complete: schema, indexes, append-only guard, TLS in the
connection, least-privilege role, and a 503 (not 500) on database outage are all in
place and verified against the live server.

What is left is **server configuration on the PostgreSQL host**. None of it can be
changed from pgAdmin or from the application — each item needs an edit to
`postgresql.conf` on that machine, and two of them need a Postgres **restart**, which
disconnects every client. On a shared server that is a coordinated action, not a
unilateral one.

Check the current state at any time from the Query Tool:

```sql
SELECT name, setting FROM pg_settings
WHERE name IN ('archive_mode','logging_collector','log_connections',
               'log_disconnections','log_min_duration_statement','ssl');
```

---

## 1. No backups — the one urgent item

**Severity: HIGH.** `archive_mode = off`, so there is no point-in-time recovery. If the
host fails, everything since the last manual dump is gone — and there is no evidence a
dump has ever been taken.

Every other gap on this page costs you visibility. This one costs you the data.

### Minimum viable: a nightly dump

Cheap, needs no restart, and turns "total loss" into "lose at most a day":

```bash
sudo mkdir -p /var/backups/pageiq && sudo chown postgres /var/backups/pageiq

sudo -u postgres crontab -e
# 02:30 daily, custom format (-F c) so pg_restore can do selective restores.
30 2 * * * pg_dump -d pageiqdev -F c -f /var/backups/pageiq/pageiqdev_$(date +\%F).dump && find /var/backups/pageiq -name '*.dump' -mtime +14 -delete
```

Verify a dump can actually be **restored** — an unverified backup is a guess:

```bash
sudo -u postgres createdb restore_test
sudo -u postgres pg_restore -d restore_test /var/backups/pageiq/pageiqdev_<date>.dump
sudo -u postgres psql -d restore_test -c "select count(*) from users;"
sudo -u postgres dropdb restore_test
```

### Proper: WAL archiving (point-in-time recovery)

Recovers to any moment, not just to last night. Needs a **restart**:

```conf
# postgresql.conf
archive_mode = on
archive_command = 'test ! -f /var/lib/postgresql/wal_archive/%f && cp %p /var/lib/postgresql/wal_archive/%f'
wal_level = replica
```

For anything beyond a single host, prefer **pgBackRest** or **WAL-G** over hand-rolled
`archive_command` — retention, compression, and verification are the parts that are easy
to get wrong.

---

## 2. Server logging is off

**Severity: MEDIUM.** `logging_collector = off` and `log_connections = off`.

Two consequences, one of which you have already seen: **pgAdmin's Dashboard → Logs tab
is permanently empty.** It reads server log files, and none are being written. That tab
is not broken; there is nothing to read.

The other is that there is no record of who connected and when — the first thing you
want during an incident review, and the thing you cannot reconstruct after the fact.

```conf
# postgresql.conf
logging_collector = on              # RESTART required
log_directory = 'log'
log_filename = 'postgresql-%Y-%m-%d.log'
log_rotation_age = 1d
log_rotation_size = 100MB

log_connections = on                # reload is enough
log_disconnections = on             # session duration
log_min_duration_statement = 1000   # log statements slower than 1s
log_line_prefix = '%m [%p] %q%u@%d '
```

Apply the reload-only settings without downtime:

```sql
SELECT pg_reload_conf();
```

`logging_collector` is the one that needs `sudo systemctl restart postgresql`.

**Note on `log_statement`:** do *not* set it to `all` on this database. Statement text
would capture parameter values, and this schema holds password hashes and audit
content. `log_min_duration_statement` gives you slow-query visibility without logging
every value.

---

## 3. Only one active admin account

**Severity: LOW, but trivially fixable — and it is an application concern, not a server
one.**

A single `admin` account is a lockout risk: five failed sign-ins locks it
(`auth.lockout_threshold`), and with no second admin there is nobody who can reset it.
Recovery then means direct SQL against the database.

Fix it in the running app, which takes under a minute:

1. Sign in as `admin`
2. **User management** → Username, Role = `admin` → **Create account**
3. Note the temporary password it returns; that account must change it at first sign-in

This is deliberately left to a human: it creates a real credential on a shared database,
so the password must be chosen by someone who will keep it.

---

## 4. Expired session rows — CLOSED (application side)

**Was:** expired sessions were rejected at request time but their rows were never
deleted, so the table only ever grew.

**Now:** `UserStore.delete_expired_sessions()` reclaims them, called from the API
lifespan on startup (`_sweep_expired_sessions`). Startup is the right hook for the same
reason `_reconcile_interrupted_jobs` runs there: no scheduler needed, and restarts are
what actually accumulate rows. Failures are logged and swallowed — housekeeping must
never stop the app from serving.

Covered by `tests/test_session_sweep.py`, including the boundary case that would
otherwise sign out a live user.

---

## Ownership

Items 1 and 2 require root on the PostgreSQL host and a service restart. If someone else
administers that machine, send them this page — the backup item first. Item 3 is yours
and needs no coordination.
