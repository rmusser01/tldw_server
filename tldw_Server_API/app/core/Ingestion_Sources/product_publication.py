"""Commit independently persisted product changes with their catalog handoff."""

from uuid import uuid4

from tldw_Server_API.app.core.Sync.v2.server_origin_batch import load_server_origin_mutation_batch_manifest

from .sinks.notes_sink import _active_organization_coordinator, _expected_version


class _DetachedConflict(Exception):
    """Leave a publication that a note conflict has already made rollback-only."""


def commit_product(receipts, attempt, apply, *, binding, previous, change, policy, pending=None):
    """Use the native transaction or the idempotent canonical Notes command."""
    product = receipts.product
    receipt = {
        "receipt_id": str(uuid4()),
        "job_uuid": attempt.job_uuid,
        "jid": attempt.jid,
        "path": change["relative_path"],
        "event": change["event_type"],
        "hash": change.get("content_hash"),
    }
    args = {"binding": binding, "previous": previous, "change": change, "policy": policy}
    with attempt.guard():
        coordinator = None if receipts.media else _active_organization_coordinator(product)
        canonical = coordinator is not None
        if pending or canonical:
            # Canonical Sync projects through a separate connection. Retain the exact command
            # until its existing idempotent batch and the product handoff have both committed.
            if coordinator is None:
                raise RuntimeError("Canonical Notes sync unavailable for a pending ingestion mutation")
            if pending:
                manifest = load_server_origin_mutation_batch_manifest(
                    service=coordinator.service,
                    dataset_id=pending["dataset_id"],
                    source="notes-ingestion",
                    idempotency_key=pending["receipt_id"],
                )
                if manifest is None:
                    # The process died before canonical append. Let this delivery's
                    # current diff decide whether it still wants the mutation.
                    with product.transaction() as conn:
                        receipts.discard_pending(conn, pending)
                    return pending.get("prior")
                if coordinator.require_ready().dataset_id != pending["dataset_id"]:
                    raise RuntimeError("Canonical Notes dataset changed during ingestion recovery")
                receipt = {k: v for k, v in pending.items() if k not in {"intent", "prior", "dataset_id"}}
            else:
                with product.transaction() as conn:
                    # The Notes command needs only its text, path and optimistic binding.
                    # Extractor metadata may contain local paths or non-JSON objects.
                    retained = {
                        k: change.get(k) for k in ("source_id", "event_type", "relative_path", "text", "content_hash")
                    }
                    prior = {"sync_status": previous.get("sync_status")} if previous else None
                    prior_receipt = receipts.previous(conn, receipt["path"])
                    receipts.save(
                        conn,
                        dict(
                            receipt,
                            intent=dict(args, change=retained, previous=prior),
                            prior=prior_receipt,
                            dataset_id=coordinator.require_ready().dataset_id,
                        ),
                    )
            args["change"] = dict(change, source_receipt_id=receipt["receipt_id"])
            complete = {**receipt, **apply(**args)}
            if complete["action"] in {"created", "updated"}:
                # A delayed replay may observe a later manual edit. Bind the committed
                # ingestion version so the next sync still detects that edit.
                complete["binding"]["current_version"] = (
                    1 if complete["action"] == "created" else 1 + _expected_version(binding)
                )
            with product.transaction() as conn:
                receipts.save(conn, complete)
        else:
            # Note writes refuse a plain outer transaction: they must join a keyword publication.
            scope = product.transaction() if receipts.media else product._keyword_publication()
            try:
                with scope as conn:
                    complete = {**receipt, **apply(**args)}
                    if complete["action"] == "detached_conflict":
                        raise _DetachedConflict
                    receipts.save(conn, complete)
            except _DetachedConflict:
                # The note was left unchanged, so only the detached handoff needs to commit.
                with product.transaction() as conn:
                    receipts.save(conn, complete)
    return complete
