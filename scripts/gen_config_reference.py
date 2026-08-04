"""Generate ``docs/CONFIG_REFERENCE.md`` from the Pydantic config schemas (G-4 Task 2).

The reference is DERIVED from the schema field descriptions — never hand-written —
so it can never drift from the code. Run it after changing any config field::

    python scripts/gen_config_reference.py        # writes docs/CONFIG_REFERENCE.md
    python scripts/gen_config_reference.py --check # CI: fail if the doc is stale

Every leaf field is documented with its type, default, and description (TC-G4-05).
Sources: :mod:`backend.settings_schema` (settings.yaml) and
:mod:`backend.taxonomy_schema` (taxonomy.yaml).
"""
from __future__ import annotations

import argparse
import sys
import typing
from pathlib import Path

from pydantic import BaseModel
from pydantic_core import PydanticUndefined

REPO_ROOT = Path(__file__).resolve().parent.parent
DOC_PATH = REPO_ROOT / "docs" / "CONFIG_REFERENCE.md"


def _is_model(annotation) -> bool:
    return isinstance(annotation, type) and issubclass(annotation, BaseModel)


def _type_label(annotation, metadata) -> str:
    """Human-readable type + range constraints for a field."""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)

    if origin is list:
        inner = args[0] if args else str
        base = f"list of {_scalar_name(inner)}"
    elif origin is dict:
        base = "mapping"
    elif origin in (typing.Union, getattr(__import__("types"), "UnionType", ())):
        non_none = [a for a in args if a is not type(None)]
        base = _scalar_name(non_none[0]) + " (optional)" if non_none else "any"
    else:
        base = _scalar_name(annotation)

    bounds = []
    for m in metadata or ():
        for attr, sym in (("ge", "≥"), ("gt", ">"), ("le", "≤"), ("lt", "<")):
            val = getattr(m, attr, None)
            if val is not None:
                bounds.append(f"{sym}{val}")
    return f"{base} ({', '.join(bounds)})" if bounds else base


def _scalar_name(annotation) -> str:
    return {
        float: "number",
        int: "integer",
        bool: "boolean",
        str: "string",
    }.get(annotation, getattr(annotation, "__name__", str(annotation)))


def _default_label(field) -> str:
    if field.default is not PydanticUndefined:
        return f"`{field.default!r}`"
    if field.default_factory is not None:
        return f"`{field.default_factory()!r}`"
    return "*(required)*"


def _render_model(model: type[BaseModel], prefix: str, out: list[str]) -> None:
    """Render one model as a leaf-field table, then recurse into nested models."""
    leaves = []
    nested = []
    for name, field in model.model_fields.items():
        if _is_model(field.annotation):
            nested.append((f"{prefix}.{name}", field))
        else:
            leaves.append((name, field))

    if leaves:
        out.append("| Field | Type | Default | Description |")
        out.append("|-------|------|---------|-------------|")
        for name, field in leaves:
            desc = (field.description or "").replace("\n", " ").strip()
            out.append(
                f"| `{name}` | {_type_label(field.annotation, field.metadata)} "
                f"| {_default_label(field)} | {desc} |"
            )
        out.append("")

    for sub_prefix, field in nested:
        desc = (field.description or "").replace("\n", " ").strip()
        out.append(f"#### `{sub_prefix}`")
        out.append("")
        if desc:
            out.append(f"{desc}")
            out.append("")
        _render_model(field.annotation, sub_prefix, out)


def build_reference() -> str:
    """Return the full config reference as a Markdown string."""
    from backend.settings_schema import SettingsSchema
    from backend.taxonomy_schema import Taxonomy as TaxonomySchema

    out: list[str] = [
        "# Configuration reference",
        "",
        "> **Auto-generated** by `scripts/gen_config_reference.py` from the Pydantic "
        "schemas in `backend/settings_schema.py` and `backend/taxonomy_schema.py`. "
        "Do not edit by hand — change the schema and regenerate.",
        "",
        "DocSort behavior is driven entirely by configuration (G-4). Two files, both "
        "validated at startup — every invalid field is reported at once, not just the "
        "first:",
        "",
        "- **`config/settings.yaml`** — thresholds, review rules, PII policy, output "
        "formats, OCR, segmentation, classifier tuning, paths.",
        "- **`config/taxonomy.yaml`** — the document families / types / keywords / "
        "form-code patterns (`TAXONOMY_CONFIG_PATH` overrides the location).",
        "",
        "## `settings.yaml`",
        "",
    ]

    for name, field in SettingsSchema.model_fields.items():
        desc = (field.description or "").replace("\n", " ").strip()
        out.append(f"### `{name}`")
        out.append("")
        if desc:
            out.append(desc)
            out.append("")
        if _is_model(field.annotation):
            _render_model(field.annotation, name, out)
        else:
            # A mapping-typed section (e.g. `extraction`, a document_type -> config
            # map) has no fixed sub-fields to expand — render its type/default as a
            # single leaf row; the description above documents the shape.
            out.append("| Field | Type | Default | Description |")
            out.append("|-------|------|---------|-------------|")
            out.append(
                f"| `{name}` | {_type_label(field.annotation, field.metadata)} "
                f"| {_default_label(field)} | {desc} |"
            )
            out.append("")

    out.append("## Environment variables")
    out.append("")
    out.append(
        "Some settings live in the environment rather than `settings.yaml` — they "
        "select infrastructure (which database, which paths) at deploy time. Env "
        "vars win over the corresponding YAML value."
    )
    out.append("")
    out.append("| Variable | Default | Description |")
    out.append("|----------|---------|-------------|")
    out.append(
        "| `DATABASE_URL` | `sqlite:///var/pageiq.db` | **Selects the database "
        "engine.** Unset ⇒ a local SQLite file (dev/test; no socket, so the "
        "air-gapped offline test runs). Production sets a Postgres URL: "
        "`postgresql+psycopg://pageiq:PASSWORD@dbhost:5432/pageiq`. The *same code* "
        "runs on either — no Postgres-only SQL lives in application code. Schema is "
        "applied with `alembic upgrade head` (never hand-created on Postgres); see "
        "`docs/DEPLOYMENT_NOTES.md` §11. |"
    )
    out.append(
        "| `DOCSORT_USER_DB` | (unset) | Overrides where accounts + sessions live. A "
        "path (SQLite file) or a full DB URL. When unset, the user store follows "
        "`DATABASE_URL` if it was explicitly set (prod Postgres), else falls back to "
        "`auth.user_db`. |"
    )
    out.append(
        "| `DOCSORT_ACCESS_AUDIT_DB` | (unset) | Overrides where the access-audit log "
        "lives. When unset, it follows `DATABASE_URL` if explicitly set (so identity "
        "and its audit trail share one engine), else falls back to "
        "`auth.access_audit_db`. |"
    )
    out.append(
        "| `DOCSORT_SESSION_SECRET` | (dev fallback) | Secret that signs the session "
        "cookie. **Required in production** — set a long random value. |"
    )
    out.append(
        "| `DOCSORT_ENV` | `dev` | Set to `production` for a real deployment. Gates the "
        "session-secret fail-fast, the `Secure` cookie attribute, and the CORS "
        "fail-closed behaviour below. |"
    )
    out.append(
        "| `DOCSORT_CORS_ORIGINS` | (dev: Vite origins) | Comma-separated browser "
        "origins allowed to call the API **with credentials**. In production this must "
        "be set explicitly: the localhost dev origins are never used there, because "
        "`allow_credentials=True` plus a localhost origin would let a page on a "
        "developer's machine call production with the user's session cookie. |"
    )
    out.append(
        "| `DOCSORT_DB_SSLMODE` | (unset) | Postgres TLS mode (`require`, "
        "`verify-full`, …). Folded into the connection URL, because psycopg 3 "
        "silently ignores `sslmode` passed as a connect argument. An explicit "
        "`?sslmode=` already in `DATABASE_URL` always wins. |"
    )
    out.append(
        "| `DOCSORT_DB_SSLROOTCERT` | (unset) | Path to the CA bundle that verifies the "
        "server certificate — required for `verify-ca` / `verify-full`. |"
    )
    out.append(
        "| `DOCSORT_DB_POOL_SIZE` / `DOCSORT_DB_MAX_OVERFLOW` | `10` / `20` | Postgres "
        "connection-pool sizing (replaces SQLAlchemy's implicit 5 + 10, too small for a "
        "threaded server plus batch workers). A malformed value logs a warning and "
        "falls back to the default rather than failing startup. |"
    )
    out.append(
        "| `DOCSORT_DB_POOL_TIMEOUT` / `DOCSORT_DB_POOL_RECYCLE` | `30` / `1800` | "
        "Seconds to wait for a pooled connection, and the age at which one is "
        "reconnected — `pool_recycle` avoids an idle firewall or pgbouncer silently "
        "dropping a long-lived connection. |"
    )
    out.append(
        "| `DOCSORT_DB_CONNECT_TIMEOUT` | `10` | Seconds psycopg waits for the TCP "
        "connect before failing. Without it, a powered-off or firewall-dropped database "
        "host hangs on the OS default (~130s on Windows) while holding a worker thread, "
        "so one unreachable database can stall requests that never touch it. The API "
        "turns the bounded failure into a **503** with `Retry-After`, not a 500. |"
    )
    out.append(
        "| `DOCSORT_BOOTSTRAP_ADMIN` / `DOCSORT_BOOTSTRAP_PASSWORD` | (unset) | "
        "First-admin credentials, used once when the account store is empty. |"
    )
    out.append(
        "| `TESSERACT_CMD` | (unset) | Path to the Tesseract binary when not on "
        "`PATH` (also `extract.tesseract_cmd`). |"
    )
    out.append(
        "| `TAXONOMY_CONFIG_PATH` / `SETTINGS_CONFIG_PATH` | (unset) | Override the "
        "location of `taxonomy.yaml` / `settings.yaml`. |"
    )
    out.append("")
    out.append("## `taxonomy.yaml`")
    out.append("")
    out.append(
        "The taxonomy is a 4-level tree — **family → type → keyword → "
        "form_code_pattern** — validated by `backend/taxonomy_schema.py`. Top-level "
        "fields:"
    )
    out.append("")
    _render_model(TaxonomySchema, "taxonomy", out)
    out.append(
        "Each `families[]` entry has `name`, optional `description`, and `types[]`; "
        "each type has `name` and `keywords[]`; each keyword has `text`, optional "
        "`weight`, and `form_code_patterns[]` (`pattern` + `pattern_type`: "
        "exact | partial | regex). See `config/taxonomy.yaml` for the shipped example."
    )
    out.append("")

    return "\n".join(out).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if docs/CONFIG_REFERENCE.md is out of date (for CI).",
    )
    args = parser.parse_args(argv)

    content = build_reference()
    if args.check:
        current = DOC_PATH.read_text(encoding="utf-8") if DOC_PATH.exists() else ""
        if current != content:
            print(
                f"{DOC_PATH.relative_to(REPO_ROOT)} is out of date; "
                "run: python scripts/gen_config_reference.py",
                file=sys.stderr,
            )
            return 1
        print(f"{DOC_PATH.relative_to(REPO_ROOT)} is up to date.")
        return 0

    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOC_PATH.write_text(content, encoding="utf-8")
    print(f"Wrote {DOC_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
