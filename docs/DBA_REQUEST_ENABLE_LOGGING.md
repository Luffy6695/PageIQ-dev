# DBA request — enable connection & slow-query logging on the PageIQ database

**Server:** the on-prem Ubuntu PostgreSQL host serving the `pageiqdev` database
(PostgreSQL 16.14, Ubuntu 24.04)
**Requested by:** PageIQ application team
**Impact:** three of the four settings apply with a config *reload* (no downtime). One
(`logging_collector`) needs a service restart, which briefly disconnects clients.

---

## Why

The server currently writes **no log files**: `logging_collector = off` and
`log_connections = off`. Two consequences:

1. **There is no record of who connected, from where, or when.** That is the first thing
   anyone needs during an incident or access review, and it cannot be reconstructed
   afterwards — the information is simply never recorded.
2. **pgAdmin's Dashboard → Logs tab is permanently empty** for every user of this
   server, because there is no log file for it to read.

There is no application-side substitute. Connection logging is produced by the server
itself; the app cannot record a connection that was refused before it got a session.

---

## Requested changes

In `postgresql.conf` (Ubuntu default:
`/etc/postgresql/16/main/postgresql.conf`):

```conf
# --- capture logs to files (this one needs a RESTART) ---
logging_collector = on
log_directory = 'log'
log_filename = 'postgresql-%Y-%m-%d.log'
log_rotation_age = 1d
log_rotation_size = 100MB

# --- these three apply with a RELOAD, no downtime ---
log_connections = on
log_disconnections = on
log_min_duration_statement = 1000        # log statements slower than 1s
log_line_prefix = '%m [%p] %q%u@%d '
```

Apply the no-downtime settings first:

```sql
SELECT pg_reload_conf();
```

Then schedule the restart for `logging_collector`:

```bash
sudo systemctl restart postgresql
```

Verify afterwards:

```sql
SELECT name, setting FROM pg_settings
WHERE name IN ('logging_collector','log_connections','log_disconnections',
               'log_min_duration_statement');
SELECT pg_current_logfile();
```

---

## Please do NOT set `log_statement = 'all'`

It is tempting as "more logging", but on this database it would be a data-protection
problem: statement text includes parameter values, and this schema holds Argon2id
password hashes, session identifiers, and audit content. Those would be written to
plaintext log files with weaker access controls than the database itself.

`log_min_duration_statement = 1000` gives slow-query visibility without logging every
value.

---

## Disk-space note

`log_rotation_age`/`log_rotation_size` are included above deliberately — without them,
`log_connections = on` grows a single log file indefinitely. Please also confirm the
partition holding `log_directory` has headroom, or point `log_directory` at one that
does.

---

## Related, and more urgent than logging

`archive_mode = off` on this server, so there is **no point-in-time recovery**. The
application team has since started taking client-side `pg_dump` backups
(`scripts/backup_db.ps1`), which bounds the loss to one day — but that is a stopgap, not
a substitute for WAL archiving on the host. See `docs/POSTGRES_SERVER_HARDENING.md` §1.

If you are already changing configuration on this host, `archive_mode` is worth doing in
the same maintenance window, since it also needs a restart.
