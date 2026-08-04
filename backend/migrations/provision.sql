-- PageIQ — PostgreSQL schema provisioning
--
-- Exact DDL produced by the Alembic migrations in versions/ at head revision 0006,
-- captured with `alembic upgrade head --sql`. Use it to provision a fresh database
-- by hand in a SQL client when running the migrations programmatically is not an
-- option; otherwise prefer `alembic upgrade head`.
--
-- Creates: users, sessions, login_attempts, batch_runs (incl. the O-2 checkpoint
-- marker + resume provenance columns), batch_checkpoint, batch_page_result,
-- access_audit_log (plus its append-only trigger guard), and alembic_version
-- (stamped to head, so a subsequent `alembic upgrade head` is a no-op instead of a
-- conflict). Assumes a fresh/empty database — run once.
--
-- Optional role + database bootstrap (run as a superuser on the `postgres`
-- database, each statement individually — CREATE DATABASE cannot run in a
-- transaction), then reconnect to the target database before running the block below:
--     CREATE ROLE pageiq WITH LOGIN PASSWORD '<STRONG_PASSWORD>'
--         NOSUPERUSER NOCREATEDB NOCREATEROLE;
--     CREATE DATABASE pageiq OWNER pageiq ENCODING 'UTF8';
--
-- App connection string: postgresql+psycopg://pageiq:<PASSWORD>@<HOST>:5432/pageiq
-- Regenerate after adding migrations:
--     DATABASE_URL="postgresql+psycopg://.../pageiq" \
--         alembic upgrade head --sql > backend/migrations/provision.sql
BEGIN;

CREATE TABLE alembic_version (
    version_num VARCHAR(32) NOT NULL, 
    CONSTRAINT alembic_version_pkc PRIMARY KEY (version_num)
);

-- Running upgrade  -> 0001

CREATE TABLE login_attempts (
    id SERIAL NOT NULL, 
    username VARCHAR NOT NULL, 
    ts VARCHAR NOT NULL, 
    outcome VARCHAR NOT NULL, 
    source_ip VARCHAR, 
    PRIMARY KEY (id)
);

CREATE INDEX idx_login_attempts_user ON login_attempts (username);

CREATE TABLE users (
    user_id VARCHAR NOT NULL, 
    username VARCHAR NOT NULL, 
    password_hash VARCHAR NOT NULL, 
    role VARCHAR NOT NULL, 
    is_active BOOLEAN NOT NULL, 
    must_change_password BOOLEAN NOT NULL, 
    created_at VARCHAR NOT NULL, 
    deactivated_at VARCHAR, 
    PRIMARY KEY (user_id)
);

CREATE UNIQUE INDEX uq_users_username_ci ON users (lower(username));

CREATE TABLE sessions (
    session_id VARCHAR NOT NULL, 
    user_id VARCHAR NOT NULL, 
    created_at VARCHAR NOT NULL, 
    last_seen_at VARCHAR NOT NULL, 
    expires_at VARCHAR NOT NULL, 
    PRIMARY KEY (session_id), 
    FOREIGN KEY(user_id) REFERENCES users (user_id)
);

CREATE INDEX idx_sessions_user ON sessions (user_id);

INSERT INTO alembic_version (version_num) VALUES ('0001') RETURNING alembic_version.version_num;

-- Running upgrade 0001 -> 0002

CREATE TABLE batch_checkpoint (
    run_id VARCHAR NOT NULL, 
    page_id VARCHAR NOT NULL, 
    status VARCHAR NOT NULL, 
    worker_id VARCHAR, 
    source_file_id VARCHAR NOT NULL, 
    source_file_name VARCHAR NOT NULL, 
    source_file_path VARCHAR NOT NULL, 
    source_page_number INTEGER NOT NULL, 
    started_at VARCHAR, 
    completed_at VARCHAR, 
    error_message VARCHAR, 
    PRIMARY KEY (run_id, page_id)
);

CREATE INDEX idx_batch_checkpoint_run_status ON batch_checkpoint (run_id, status);

CREATE TABLE batch_page_result (
    page_id VARCHAR NOT NULL, 
    source_file_id VARCHAR NOT NULL, 
    source_page_number INTEGER NOT NULL, 
    predicted_type VARCHAR NOT NULL, 
    document_family VARCHAR, 
    classification_confidence FLOAT, 
    record_json VARCHAR NOT NULL, 
    classified_at VARCHAR, 
    classifier_version VARCHAR, 
    run_id VARCHAR, 
    PRIMARY KEY (page_id)
);

CREATE TABLE batch_runs (
    run_id VARCHAR NOT NULL, 
    batch_id VARCHAR NOT NULL, 
    status VARCHAR NOT NULL, 
    worker_count INTEGER NOT NULL, 
    input_dir VARCHAR, 
    started_at VARCHAR, 
    completed_at VARCHAR, 
    total_pages INTEGER NOT NULL, 
    duration_seconds FLOAT, 
    pages_per_hour FLOAT, 
    PRIMARY KEY (run_id)
);

UPDATE alembic_version SET version_num='0002' WHERE alembic_version.version_num = '0001';

-- Running upgrade 0002 -> 0003

ALTER TABLE batch_runs ADD COLUMN last_checkpoint_position INTEGER DEFAULT '0' NOT NULL;

ALTER TABLE batch_runs ADD COLUMN last_checkpoint_at VARCHAR;

ALTER TABLE batch_runs ADD COLUMN resume_count INTEGER DEFAULT '0' NOT NULL;

ALTER TABLE batch_runs ADD COLUMN last_resumed_at VARCHAR;

ALTER TABLE batch_runs ADD COLUMN last_resumed_by VARCHAR;

CREATE INDEX idx_batch_page_result_run ON batch_page_result (run_id);

UPDATE alembic_version SET version_num='0003' WHERE alembic_version.version_num = '0002';

-- Running upgrade 0003 -> 0004

ALTER TABLE batch_checkpoint ADD COLUMN quarantine_reason VARCHAR;

ALTER TABLE batch_checkpoint ADD COLUMN quarantine_stage VARCHAR;

ALTER TABLE batch_checkpoint ADD COLUMN quarantined_at VARCHAR;

ALTER TABLE batch_checkpoint ADD COLUMN quarantine_attempts INTEGER DEFAULT '0' NOT NULL;

UPDATE batch_checkpoint
           SET status = 'quarantined',
               quarantine_reason = 'unexpected_error',
               quarantine_stage = 'unknown',
               quarantined_at = completed_at,
               quarantine_attempts = 1
         WHERE status = 'error';

UPDATE alembic_version SET version_num='0004' WHERE alembic_version.version_num = '0003';

-- Running upgrade 0004 -> 0005

CREATE TABLE access_audit_log (
    log_id SERIAL NOT NULL, 
    timestamp VARCHAR NOT NULL, 
    action VARCHAR NOT NULL, 
    page_id VARCHAR, 
    actor_id VARCHAR NOT NULL, 
    before_value VARCHAR, 
    after_value VARCHAR, 
    confidence FLOAT, 
    source_ip VARCHAR, 
    outcome VARCHAR, 
    prev_hash VARCHAR NOT NULL, 
    entry_hash VARCHAR NOT NULL, 
    PRIMARY KEY (log_id)
);

CREATE INDEX idx_access_audit_action ON access_audit_log (action);

CREATE INDEX idx_access_audit_actor ON access_audit_log (actor_id);

CREATE INDEX idx_access_audit_timestamp ON access_audit_log (timestamp);

CREATE OR REPLACE FUNCTION access_audit_log_append_only()
            RETURNS TRIGGER AS $$
            BEGIN
                RAISE EXCEPTION 'access_audit_log is append-only: % is forbidden', TG_OP;
            END;
            $$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS access_audit_log_no_update ON access_audit_log;

CREATE TRIGGER access_audit_log_no_update
                BEFORE UPDATE ON access_audit_log
                FOR EACH ROW EXECUTE FUNCTION access_audit_log_append_only();

DROP TRIGGER IF EXISTS access_audit_log_no_delete ON access_audit_log;

CREATE TRIGGER access_audit_log_no_delete
                BEFORE DELETE ON access_audit_log
                FOR EACH ROW EXECUTE FUNCTION access_audit_log_append_only();

UPDATE alembic_version SET version_num='0005' WHERE alembic_version.version_num = '0004';

-- Running upgrade 0005 -> 0006

CREATE INDEX idx_login_attempts_lockout ON login_attempts (lower(username), outcome, ts);

UPDATE alembic_version SET version_num='0006' WHERE alembic_version.version_num = '0005';

COMMIT;

