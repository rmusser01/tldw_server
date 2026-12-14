"""Bound Sync repair reads by selected domains on SQLite and PostgreSQL."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.adapters import StaticSyncAdapter, SyncAdapterRegistry
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
from tldw_Server_API.app.core.Sync.v2.materializers import MaterializationResult
from tldw_Server_API.app.core.Sync.v2.materializers.media_metadata import MediaMetadataMaterializer
from tldw_Server_API.app.core.Sync.v2.models import SyncDatasetCreate, SyncDomain, SyncEnvelope, SyncEnvelopeCreate
from tldw_Server_API.app.core.Sync.v2.mutation_group_validation import mutation_group_plan_hash
from tldw_Server_API.app.core.Sync.v2.replay import SyncReplayRepairer
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store

pytestmark = pytest.mark.integration
DOMAINS = ["notes.note", "media.item", "media.keyword"]


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[SyncV2Store]:
    """Give both owners datasets in the same journal."""
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        db = SyncDatabase(backend=backend)
    else:
        db = SyncDatabase(sqlite_path=tmp_path / "sync.sqlite")
    sync = SyncV2Store(db)
    try:
        for owner in ("alice", "bob"):
            sync.enroll_dataset(SyncDatasetCreate(dataset_id=owner, owner_user_id=owner, domains=DOMAINS))
        yield sync
    finally:
        db.backend.get_pool().close_all()


def _append(
    store: SyncV2Store, sequence: int, domain: SyncDomain, *, dataset: str = "alice", conflict: bool = False
) -> SyncEnvelope:
    """Store independent objects with globally ordered cursors."""
    return store.insert_envelope(
        SyncEnvelopeCreate(
            dataset_id=dataset,
            client_envelope_id=f"env-{sequence}",
            device_id="device",
            client_sequence=sequence,
            domain=domain,
            operation="upsert",
            object_id=f"obj-{sequence}",
            payload_hash=f"sha256:item-{sequence}",
            status="conflict" if conflict else "accepted",
            apply_status="conflict" if conflict else "pending",
        )
    )


def _repairer(store: SyncV2Store, applied: list[str]) -> SyncReplayRepairer:
    """Isolate journal reads by recording projection and receipt writes in memory."""

    def record(envelope: SyncEnvelope, _: SyncV2Store | None) -> MaterializationResult:
        applied.append(envelope.object_id)
        return MaterializationResult(status="applied")

    return SyncReplayRepairer(
        store=store,
        materializers={domain: MediaMetadataMaterializer(domain) for domain in ("media.item", "media.keyword")},
        materialize=record,
        snapshot=lambda envelope, _: replace(envelope, apply_status="applied"),
        scan_limit=2,
    )


def test_sparse_limit_reads_only_matching_page_and_resumes(store: SyncV2Store, monkeypatch: pytest.MonkeyPatch) -> None:
    for index in range(100):
        _append(store, index, "notes.note")
    first = _append(store, 100, "media.item")
    _append(store, 101, "notes.note")
    last = _append(store, 102, "media.item")
    _append(store, 103, "notes.note")
    reads = Mock(wraps=store.db.execute)
    monkeypatch.setattr(store.db, "execute", reads)
    applied = []
    repairer = _repairer(store, applied)

    result = repairer.run(dataset_id="alice", domains=["media.item"], limit=1)
    assert applied == ["obj-100"]
    assert result.scanned_count == result.applied_count == 1
    assert result.to_cursor == first.server_cursor
    assert 1 <= reads.call_count <= 2

    reads.reset_mock()
    resumed = repairer.run(dataset_id="alice", domains=["media.item"], since_cursor=result.to_cursor)
    assert applied == ["obj-100", "obj-102"]
    assert resumed.scanned_count == resumed.applied_count == 1
    assert resumed.to_cursor == last.server_cursor
    assert 1 <= reads.call_count <= 2


def test_mixed_domains_keep_server_order_and_failed_only_counts(store: SyncV2Store) -> None:
    _append(store, 1, "media.item", dataset="bob")
    first = _append(store, 2, "media.keyword")
    second = _append(store, 3, "media.item")
    _append(store, 4, "notes.note")
    _append(store, 5, "media.item", conflict=True)
    last = _append(store, 6, "media.keyword")
    store.mark_envelope_apply_status(first.server_cursor, apply_status="applied")
    store.mark_envelope_apply_status(second.server_cursor, apply_status="failed")
    applied = []
    repairer = _repairer(store, applied)
    domains = ["media.item", "media.keyword"]

    result = repairer.run(dataset_id="alice", domains=domains, failed_only=True, limit=2)
    assert result.to_cursor == second.server_cursor
    assert result.scanned_count == 2 and result.attempted_count == result.applied_count == 1
    assert [(r.domain, r.scanned_count, r.attempted_count) for r in result.domain_results] == [
        ("media.item", 1, 1),
        ("media.keyword", 1, 0),
    ]
    resumed = repairer.run(dataset_id="alice", domains=domains, since_cursor=result.to_cursor)
    assert applied == ["obj-3", "obj-6"]
    applied.clear()
    repairer.run(dataset_id="alice", domains=domains)
    assert applied == ["obj-2", "obj-3", "obj-6"]
    assert resumed.scanned_count == 1 and resumed.to_cursor == last.server_cursor
    assert [e.object_id for e in store.list_accepted_envelopes_for_replay("alice")] == [
        "obj-2",
        "obj-3",
        "obj-4",
        "obj-6",
    ]


def test_empty_effective_selection_reads_nothing(store: SyncV2Store, monkeypatch: pytest.MonkeyPatch) -> None:
    _append(store, 1, "media.item")
    _append(store, 2, "notes.note")
    reads = Mock(wraps=store.db.execute)
    monkeypatch.setattr(store.db, "execute", reads)
    result = _repairer(store, []).run(dataset_id="alice", domains=[], since_cursor=1)
    assert result.scanned_count == 0 and result.domain_results == []
    assert result.to_cursor == 1
    assert reads.call_count == 0


def test_service_resolves_empty_request_and_keeps_owner_scope(store: SyncV2Store) -> None:
    first = _append(store, 1, "media.item")
    _append(store, 2, "media.item", dataset="bob")
    service = SyncV2Service(
        store=store,
        adapters=SyncAdapterRegistry([StaticSyncAdapter(domain="media.item")]),
        materializers={"media.item": MediaMetadataMaterializer()},
    )
    with pytest.raises(SyncStoreError, match="not found or is not accessible"):
        service.repair(user_id="bob", dataset_id="alice", domains=[])
    unmatched = service.repair(user_id="alice", dataset_id="alice", domains=["media.keyword_link"])
    assert unmatched.to_cursor == unmatched.scanned_count == 0
    all_enrolled = service.repair(user_id="alice", dataset_id="alice", domains=[])
    assert all_enrolled.applied_count == 1 and all_enrolled.to_cursor == first.server_cursor
    assert store.get_object_state("alice", "media.item", "obj-1") is not None
    assert store.get_object_state("bob", "media.item", "obj-2") is None


@pytest.mark.parametrize("resume_inside_group", [False, True])
def test_group_budget_never_advances_over_unprocessed_matching_rows(
    store: SyncV2Store, resume_inside_group: bool
) -> None:
    """A selected group member admits its siblings, consuming the entire page budget."""
    plan = [
        SyncEnvelopeCreate(
            dataset_id="alice",
            client_envelope_id=f"group-{step}",
            domain=domain,
            operation="upsert",
            object_id=f"group-item-{step}",
            device_id="server-origin",
            object_revision=1,
            payload_hash=f"sha256:group-{step}",
            mutation_group_id="server-origin-repair",
            mutation_step=step,
            mutation_step_count=2,
            mutation_plan_hash="0" * 64,
        )
        for step, domain in enumerate(("media.keyword", "media.item"))
    ]
    digest = mutation_group_plan_hash(plan)
    group = store.insert_envelopes_atomic([replace(member, mutation_plan_hash=digest) for member in plan])
    tail = _append(store, 3, "media.item")
    applied = []
    repairer = _repairer(store, applied)
    page = repairer.run(
        dataset_id="alice",
        domains=["media.item"],
        since_cursor=group[0].server_cursor if resume_inside_group else 0,
        limit=2,
    )
    assert page.scanned_count == 2
    assert page.domains == ["media.item", "media.keyword"]
    assert applied == ["group-item-0", "group-item-1"]
    assert page.to_cursor == group[-1].server_cursor
    resumed = repairer.run(dataset_id="alice", domains=["media.item"], since_cursor=page.to_cursor)
    assert applied[-1] == "obj-3"
    assert resumed.to_cursor == tail.server_cursor
