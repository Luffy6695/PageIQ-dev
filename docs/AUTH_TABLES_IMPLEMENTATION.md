# How the four auth tables are implemented

A walkthrough of `users`, `sessions`, `login_attempts`, and `access_audit_log` — what
each layer does, why it is built that way, and how to add a table of your own using the
same pattern.

These tables already exist and are live. Nothing here needs building; this document
explains the code that is running.

---

## 1. The four layers

Every table in this codebase passes through the same four layers. Understanding this
stack is the whole pattern:

| Layer | File | Responsibility |
|-------|------|----------------|
| **1. Engine** | `backend/db.py` | Picks SQLite or Postgres from `DATABASE_URL`. One place, nowhere else. |
| **2. ORM model** | `backend/auth/models_db.py` | Python classes describing the tables (columns, indexes, foreign keys). |
| **3. Migration** | `backend/migrations/versions/*.py` | Versioned SQL that creates them in a real database. |
| **4. Store (repository)** | `backend/auth/store.py` | The only code that queries them. Routes never write SQL. |

The rule that keeps it maintainable: **HTTP routes call the store; only the store
touches the database.** A route never builds a query. That is why swapping SQLite for
Postgres changed no route code at all.

---

## 2. `users` — the accounts

`backend/auth/models_db.py`:

```python
class UserRow(Base):
    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String, primary_key=True)
    username: Mapped[str] = mapped_column(String, nullable=False)
    password_hash: Mapped[str] = mapped_column(String, nullable=False)
    role: Mapped[str] = mapped_column(String, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    must_change_password: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[str] = mapped_column(String, nullable=False)
    deactivated_at: Mapped[str | None] = mapped_column(String, nullable=True)

# Case-insensitive UNIQUE on username.
Index("uq_users_username_ci", func.lower(UserRow.username), unique=True)
```

Three decisions worth understanding:

**`password_hash`, never a password.** The column stores an Argon2id hash
(`backend/auth/passwords.py`). Plaintext is never written, never logged, and cannot be
recovered — a password reset issues a new temporary one rather than revealing the old.

**The functional unique index.** SQLite has `COLLATE NOCASE`; Postgres does not. Indexing
`lower(username)` instead gives case-insensitive uniqueness on *both* engines from one
definition — so `Ashish` and `ashish` cannot both exist. The store matches this by
querying `lower(username) = lower(:input)`; an index the query cannot use is decoration.

**`is_active` + `deactivated_at`, not DELETE.** Deactivation disables an account and keeps
the row. This is what "deactivation preserves history" means on the admin screen: audit
entries and past work stay attributable to a real account instead of pointing at a
deleted id.

---

## 3. `sessions` — who is signed in

```python
class SessionRow(Base):
    __tablename__ = "sessions"

    session_id: Mapped[str] = mapped_column(String, primary_key=True)
    user_id: Mapped[str] = mapped_column(String, ForeignKey("users.user_id"), nullable=False)
    created_at: Mapped[str] = mapped_column(String, nullable=False)
    last_seen_at: Mapped[str] = mapped_column(String, nullable=False)
    expires_at: Mapped[str] = mapped_column(String, nullable=False)

    __table_args__ = (Index("idx_sessions_user", "user_id"),)
```

**Sessions are server-side.** The browser cookie holds only a signed, opaque
`session_id` — never the username, never the role. So a user cannot edit a cookie to
become an admin: the server looks the id up here and reads the role from `users`.

**The foreign key** to `users.user_id` means a session cannot exist for an account that
does not. Postgres enforces this always; on SQLite it needs `PRAGMA foreign_keys=ON`,
which `backend/db.py` sets on every connection so both engines behave identically.

**Idle timeout** is a sliding window: each authenticated request pushes `expires_at`
forward (`touch_session`). Signing out deletes the row, so access is revoked immediately
rather than waiting for expiry.

---

## 4. `login_attempts` — lockout accounting

```python
class LoginAttemptRow(Base):
    __tablename__ = "login_attempts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String, nullable=False)
    ts: Mapped[str] = mapped_column(String, nullable=False)
    outcome: Mapped[str] = mapped_column(String, nullable=False)   # success | failed | locked
    source_ip: Mapped[str | None] = mapped_column(String, nullable=True)

    __table_args__ = (
        Index("idx_login_attempts_user", "username"),
        Index("idx_login_attempts_lockout", func.lower(username), "outcome", "ts"),
    )
```

**Why `username` and not `user_id`:** a failed attempt may name an account that does not
exist. Storing the typed username records attacks against non-existent accounts too,
which a foreign key would make impossible.

**The composite index exists for one query.** Lockout counts failures for a username, with
`outcome='failed'`, inside a time window — and it runs on *every* sign-in. This table is
append-only and never pruned, so indexing `username` alone means that count re-scans
every attempt the account ever made, forever. The three-column index covers the whole
`WHERE` clause, so the cost stays flat as the table grows. It matters most during a
brute-force attempt: exactly when the table grows fastest.

---

## 5. `access_audit_log` — the tamper-evident trail

```python
class AccessAuditRow(Base):
    __tablename__ = "access_audit_log"

    log_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[str] = mapped_column(String, nullable=False)
    action: Mapped[str] = mapped_column(String, nullable=False)
    actor_id: Mapped[str] = mapped_column(String, nullable=False)
    outcome: Mapped[str | None] = mapped_column(String, nullable=True)
    source_ip: Mapped[str | None] = mapped_column(String, nullable=True)
    prev_hash: Mapped[str] = mapped_column(String, nullable=False)
    entry_hash: Mapped[str] = mapped_column(String, nullable=False)
    # ... page_id, before_value, after_value, confidence
```

This is the one table with a property the others do not have: **you can prove it has not
been edited.** Two mechanisms, deliberately independent.

### The hash chain

Each row stores `prev_hash` (the previous row's `entry_hash`) and its own `entry_hash`,
computed over its content *plus* `prev_hash`. Rows are therefore linked like a
blockchain: changing any field changes that row's hash, which breaks every row after it.

`verify_chain()` recomputes the whole chain from a known genesis value and reports the
first broken link. It needs no database support at all — which is the point. Tamper
evidence that depended on the database trusting itself would be worth much less.

### The database-level append-only guard

Enforced by the database, not by application code, so it holds against direct SQL —
someone with `psql` access cannot quietly rewrite history:

```sql
CREATE OR REPLACE FUNCTION access_audit_log_append_only()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'access_audit_log is append-only: % is forbidden', TG_OP;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER access_audit_log_no_update BEFORE UPDATE ON access_audit_log
    FOR EACH ROW EXECUTE FUNCTION access_audit_log_append_only();
CREATE TRIGGER access_audit_log_no_delete BEFORE DELETE ON access_audit_log
    FOR EACH ROW EXECUTE FUNCTION access_audit_log_append_only();
```

SQLite has no PL/pgSQL, so the same guarantee is built there with `RAISE(ABORT)`
triggers. `install_append_only_guard()` picks the right one per engine — the sole place
engine-specific SQL is allowed outside `backend/db.py` and the migrations.

Consequence to be aware of: `DELETE FROM access_audit_log` **fails by design**. Removing
rows requires disabling the trigger first, which is an auditable act in itself.

---

## 6. How a single login touches all four

`backend/auth/routes.py` — the clearest illustration of the layering:

```python
@router.post("/login")
def login(request: Request, body: LoginIn) -> UserOut:
    store = get_user_store(request)

    # (1) login_attempts — already locked? Reject WITHOUT checking the password.
    if store.recent_failed_logins(username, window_minutes=...) >= threshold:
        store.record_login_attempt(username, "locked", source_ip=ip)
        log_access_event(request, AuditAction.SIGN_IN_FAILED, outcome="locked")
        raise HTTPException(401, "Account is temporarily locked...")

    # (2) users — look up, then verify the Argon2id hash.
    user = store.get_user_by_username(username)
    if user is None or not user.is_active or not verify_password(user.password_hash, body.password):
        store.record_login_attempt(username, "failed", source_ip=ip)     # login_attempts
        log_access_event(request, ..., outcome="denied")                 # access_audit_log
        raise HTTPException(401, "Invalid username or password.")        # ONE message

    # (3) success: record it, open a session, audit it.
    store.record_login_attempt(username, "success", source_ip=ip)        # login_attempts
    login_session(request, store, user)                                  # sessions
    log_access_event(request, AuditAction.SIGNED_IN, outcome="success")  # access_audit_log
    return _user_out(user)
```

Two security details in that flow:

**One 401 for every failure.** Unknown username, wrong password, deactivated account, and
locked account all return the identical message. Distinguishing them would let an
attacker enumerate valid usernames.

**The lock is checked before the password.** A locked account is rejected without the
password being verified at all, so lockout cannot be probed as an oracle.

Notice there is no SQL in this function. Every database touch goes through `store`.

---

## 7. From model to real table: migrations

An ORM class is only a Python description. Alembic turns it into real tables.

```powershell
# 1. Generate a migration by diffing models against the database
alembic revision --autogenerate -m "add my_table"

# 2. READ the generated file in backend/migrations/versions/ before applying it.
#    Autogenerate is a good first draft, not a finished migration.

# 3. Apply it
alembic upgrade head
alembic current            # expect: <latest revision> (head)
```

Four rules this project follows, each learned from a real failure:

**Never hand-create tables on Postgres.** The schema is Alembic's. Hand-made tables drift
from the models and the next `upgrade` conflicts.

**Register every model module in `backend/migrations/env.py`.** Autogenerate diffs models
against the database — a model module that is not imported there looks like a table that
"is not in the models", and autogenerate emits `DROP TABLE` for it. This exact bug was
found and fixed in this codebase.

**One revision id per migration.** Two files claiming the same id create two heads and
`alembic upgrade head` refuses to run. Also hit and fixed here — revisions were
renumbered into a single linear chain.

**Autogenerate cannot see expression indexes.** SQLite cannot reflect
`lower(username)`, so `uq_users_username_ci` and `idx_login_attempts_lockout` are written
by hand with `sa.text('lower(username)')`. Use `op.create_index` for these, not
`batch_alter_table` — a batch operation rebuilds the table and silently drops them.

---

## 8. Adding your own table — the recipe

1. **Define the model** next to the others, inheriting `Base` from `backend.db`. Use
   `String` for timestamps (ISO-8601) to match the existing convention.
2. **Import the module** in `backend/migrations/env.py`, or autogenerate will try to drop
   your table.
3. **Generate and read** the migration: `alembic revision --autogenerate -m "..."`.
4. **Add indexes for the queries you will actually run** — check the `WHERE` clause, not
   just the primary key.
5. **Write a store class** for it. Keep every query inside; routes call methods.
6. **Apply**: `alembic upgrade head`, then `alembic check` to confirm no drift remains.

---

## 9. Inspecting the live tables

```sql
-- accounts (matches the User management screen)
SELECT username, role, is_active, created_at, deactivated_at
FROM users ORDER BY lower(username);

-- who is signed in now
SELECT u.username, s.last_seen_at, s.expires_at
FROM sessions s JOIN users u ON u.user_id = s.user_id;

-- sign-in history
SELECT ts, username, outcome, source_ip
FROM login_attempts ORDER BY id DESC LIMIT 20;

-- the audit trail
SELECT log_id, timestamp, action, actor_id, outcome, source_ip
FROM access_audit_log ORDER BY log_id DESC LIMIT 30;
```

Verifying the chain is not a SQL query — it is a recomputation:

```python
from backend.auth.access_audit_store import AccessAuditStore
AccessAuditStore().verify_chain()   # True, or raises ChainIntegrityError(log_id)
```
