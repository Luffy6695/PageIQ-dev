"""N-COMBINED-2 (N-6) — direct hand-off of the finished delivery package.

The last mile of End-State Delivery: take the reconciliation-certified package a
run produced (N-COMBINED :mod:`backend.delivery.package`) and deliver it to the
client's ingestion process. This module is a thin, auditable delivery step over
the finished package — it never splits, names, or re-reconciles; it moves bytes.

On-prem constraint (N-COMBINED-2 §0.3 / AC7)
--------------------------------------------
DocSort "tags and hands off — it does not store documents", and the API is
localhost-only. Only the **watched-folder** connector is implemented for the demo:
it copies the package tree/zip to a configured local or mounted on-prem path. The
``api_push`` and ``repository_connector`` connectors are a declared, pluggable
interface but ship **disabled** — enabling a real network connector is
client-specific Phase-1 work. Every destination is checked against the
``delivery.handoff.allowed_destinations`` allowlist, so the demo can never deliver
off-prem.

Gated by reconciliation (N-COMBINED-2 §1 / AC5)
-----------------------------------------------
A hand-off cannot proceed unless the package reconciled (``pages_in == out +
dropped + held`` with zero unexplained remainder). The package builder already
raises :class:`~backend.errors.ReconciliationError` before writing anything, so a
:class:`~backend.delivery.package.PackageResult` in hand only exists for a balanced
package; :func:`deliver` re-checks defensively and refuses loudly otherwise. A
disabled connector or a disallowed destination raises
:class:`~backend.errors.HandoffError`.

The hand-off is a hand-off, not a store: delivering the package retires DocSort's
role. The caller (the API) logs the outcome to the run's hash-chained audit log.
"""
from __future__ import annotations

import logging
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from backend.config import HandoffConfig
from backend.delivery.package import PackageResult
from backend.errors import HandoffError, ReconciliationError

logger = logging.getLogger(__name__)

# Connectors that are declared but intentionally not implemented for the demo
# (on-prem constraint §0.3): a real integration is client-specific config work.
_NETWORK_CONNECTORS = ("api_push", "repository_connector")


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #
@dataclass
class HandoffResult:
    """The outcome of a hand-off — success or failure — for the panel + audit log.

    Carries enough to certify the delivery: which ``connector`` delivered, the
    ``destination`` it wrote to, how many files landed, the frozen
    ``run_timestamp`` the delivery is stamped with, and the reconciliation summary
    (``pages_in == out + dropped + held``) that gated it. ``success`` is False for a
    recorded failure (e.g. a reconciliation mismatch that reached this far).
    """

    success: bool
    connector: str
    destination: str
    run_timestamp: str | None
    delivered_files: int
    message: str
    reconciliation: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Structured form for ``delivery_status.json`` / the API response."""
        return {
            "success": self.success,
            "connector": self.connector,
            "destination": self.destination,
            "run_timestamp": self.run_timestamp,
            "delivered_files": self.delivered_files,
            "message": self.message,
            "reconciliation": self.reconciliation,
        }


# --------------------------------------------------------------------------- #
# Connector interface + the demo (watched-folder) implementation
# --------------------------------------------------------------------------- #
class HandoffConnector(ABC):
    """A pluggable delivery mechanism for the finished package (N-6).

    Implementations copy/push the built package (a folder tree or a ``package.zip``,
    with its manifests and ``reconciliation.json``) to the client's ingestion. The
    demo ships only :class:`WatchedFolderConnector`; network connectors are declared
    in the config schema but not implemented here (§0.3).
    """

    #: Config value (`delivery.handoff.connector`) that selects this connector.
    name: str

    @abstractmethod
    def deliver(
        self,
        package_result: PackageResult,
        destination: Path,
        *,
        overwrite: bool,
        move: bool,
    ) -> int:
        """Deliver the package to ``destination``; return the number of files written."""


class WatchedFolderConnector(HandoffConnector):
    """Copy the package tree/zip into a watched on-prem folder (the demo connector).

    The client's ingestion watches ``destination`` and picks the package up. Copies
    the whole package directory (PDF tree or ``package.zip``, plus ``manifest.csv``,
    ``manifest.jsonl`` and ``reconciliation.json``) so the delivered folder is the
    exact, self-describing hand-off artifact — matching the built package byte for
    byte (AC4). No network, no store: a local/mounted filesystem copy only.
    """

    name = "watched_folder"

    def deliver(
        self,
        package_result: PackageResult,
        destination: Path,
        *,
        overwrite: bool,
        move: bool,
    ) -> int:
        source = Path(package_result.output_dir)
        if not source.is_dir():
            raise HandoffError(
                f"package directory not found: {source} — build the package first."
            )
        if destination.exists() and any(destination.iterdir()) and not overwrite:
            raise HandoffError(
                f"hand-off destination already exists and is not empty: {destination} "
                "(set delivery.handoff.overwrite: true to replace it)."
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        # dirs_exist_ok honors an overwrite into a pre-existing folder; when
        # overwrite is false we have already refused a non-empty destination above.
        shutil.copytree(source, destination, dirs_exist_ok=True)
        delivered = sum(1 for p in destination.rglob("*") if p.is_file())
        if move:
            # Retire the built package from the run's output dir after a clean copy.
            shutil.rmtree(source, ignore_errors=True)
        logger.info(
            "delivery.handoff: watched_folder delivered %d file(s) -> %s%s",
            delivered,
            destination,
            " (source retired)" if move else "",
        )
        return delivered


#: Only the demo connector is registered. Selecting a network connector raises a
#: HandoffError in :func:`deliver` (they are declared in config but not enabled).
_CONNECTORS: dict[str, HandoffConnector] = {
    WatchedFolderConnector.name: WatchedFolderConnector(),
}


# --------------------------------------------------------------------------- #
# Allowlist + top-level deliver()
# --------------------------------------------------------------------------- #
def _is_allowed(destination: Path, allowed: list[str]) -> bool:
    """True when ``destination`` is one of, or inside, an allowlisted path (AC7).

    Both sides are resolved against the same base so a relative config path
    (``./tmp/handoff``) and the destination compare consistently.
    """
    dest = destination.resolve()
    for entry in allowed:
        base = Path(entry).resolve()
        if dest == base or base in dest.parents:
            return True
    return False


def deliver(
    package_result: PackageResult,
    config: HandoffConfig,
    *,
    run_timestamp: datetime | None = None,
    destination: Path | str | None = None,
) -> HandoffResult:
    """Deliver a reconciled package via the configured connector (N-6).

    Refuses loudly (does not deliver) when: the package did not reconcile
    (:class:`ReconciliationError`); hand-off is disabled, the connector is not
    implemented, or the destination is outside the allowlist
    (:class:`HandoffError`, AC7). ``destination`` overrides ``config.destination``
    (still allowlist-checked). On success returns a :class:`HandoffResult`; the
    caller logs the audited outcome. ``run_timestamp`` stamps the result (never
    ``datetime.now()`` — reuse the run's frozen timestamp, §0.7).
    """
    recon = package_result.reconciliation
    recon_dict = recon.to_dict() if recon is not None else {}
    ts_iso = run_timestamp.isoformat() if run_timestamp is not None else None

    # AC5 — a hand-off cannot proceed unless the package reconciles. The builder
    # already enforces this before writing; re-check so hand-off can never ship a
    # package that does not balance, whatever produced the PackageResult.
    if recon is None or not recon.ok:
        raise ReconciliationError(
            "hand-off refused: package did not reconcile "
            f"({'no reconciliation report' if recon is None else recon.to_text()}).",
            report=recon,
        )

    if not config.enabled:
        raise HandoffError(
            f"hand-off is disabled (delivery.handoff.enabled: false) for connector "
            f"{config.connector!r}."
        )

    connector = _CONNECTORS.get(config.connector)
    if connector is None:
        hint = (
            " — it is a pluggable connector that ships disabled for the demo "
            "(on-prem constraint); a real integration is client-specific config."
            if config.connector in _NETWORK_CONNECTORS
            else ""
        )
        raise HandoffError(f"hand-off connector {config.connector!r} is not available{hint}.")

    dest = Path(destination) if destination is not None else Path(config.destination)
    if not _is_allowed(dest, config.allowed_destinations):
        raise HandoffError(
            f"hand-off destination {dest} is not in the allowlist "
            f"(delivery.handoff.allowed_destinations={config.allowed_destinations}) — "
            "refusing to deliver off-prem (AC7)."
        )

    delivered = connector.deliver(
        package_result, dest, overwrite=config.overwrite, move=config.on_success_move
    )
    return HandoffResult(
        success=True,
        connector=connector.name,
        destination=str(dest),
        run_timestamp=ts_iso,
        delivered_files=delivered,
        message=(
            f"Delivered {delivered} file(s) to {dest} via the {connector.name} connector."
        ),
        reconciliation=recon_dict,
    )
