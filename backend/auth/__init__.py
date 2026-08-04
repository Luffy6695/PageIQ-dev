"""Identity & Access (Epic M) — the application's front door.

T1 (this task) delivers the session foundation: Argon2id password hashing
(:mod:`backend.auth.passwords`), an app-global accounts + server-side session
store (:mod:`backend.auth.store`), session creation/validation with a
configurable idle timeout (:mod:`backend.auth.session`), and the ``/api/auth/*``
login/logout/me routes (:mod:`backend.auth.routes`).

Server-side sessions: the signed cookie carries only an opaque session id; the
authenticated identity and role are read from the store, never trusted from the
client. Role enforcement (``require_role``), the admin account-lifecycle
endpoints, ``current_actor()`` wiring, and the access-audit log are later tasks in
this epic and are intentionally NOT built here.
"""
