"""Explicit reading and review actions over authenticated, versioned entry selections."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict

from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import (
    AffectedFeed,
    FolderSelectionRequest,
    ReadCommand,
    ReaderAction,
    ReadResult,
)
from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import next_reader_sequence
from tldw_Server_API.app.core.DB_Management.watchlist_reader_state import ReaderConflict, ReaderState
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import ScrapedItemRow, WatchlistsDatabase


class SelectionIntent(BaseModel):
    """Immutable action and origin, with explicit and expanded IDs resolved by the server."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    action: ReaderAction
    origin: Literal["source", "run", "saved_view", "folder", "collections"]
    folder_uid: UUID | None = None
    revision: int | None = None
    tracking_mode: Literal["shared", "independent"] = "shared"
    explicit_ids: tuple[UUID, ...] = ()
    expanded_ids: tuple[UUID, ...] = ()
    folder_request: FolderSelectionRequest | None = None
    membership_version: str | None = None


class Selection(BaseModel):
    """Server-only snapshot. Public actions reference it by selection_id alone."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    selection_id: UUID
    owner: str
    target_uids: tuple[UUID, ...]
    versions: tuple[tuple[int, int, str], ...]
    frozen_seq: int
    expires_at: datetime
    intent: SelectionIntent
    group_count: int | None = None
    preference_version: int | None = None
    links: tuple[tuple[UUID, UUID, int, str], ...] = ()
    articles: tuple[tuple[UUID, int, str | None, bool], ...] = ()
    skipped: tuple[UUID, ...] = ()
    feeds: tuple[AffectedFeed, ...] = ()
    local_versions: tuple[int, ...] = ()


def _versions(rows: list[ScrapedItemRow]) -> tuple[tuple[int, int, str], ...]:
    """Compare both decision channels and visibility for each ordered target."""
    return tuple((row.read_version, row.review_writer, row.status) for row in rows)


def _validate_scope(intent: SelectionIntent, ids: tuple[UUID, ...], *, collections: bool = False) -> None:
    """Only explicit copies are supported before folder membership is available."""
    supported = {"source", "run", "saved_view"}
    if collections:
        supported.add("collections")
    if (
        intent.origin not in supported
        or intent.tracking_mode != "shared"
        or intent.folder_uid is not None
        or intent.revision is not None
        or intent.expanded_ids
        or intent.folder_request is not None
        or intent.membership_version is not None
        or (intent.explicit_ids and intent.explicit_ids != ids)
    ):
        raise ReaderConflict("unsupported_reader_scope")


class ReaderService:
    """Freeze owner-authorized entries and apply a verified intent at most once."""

    def __init__(self, db: WatchlistsDatabase) -> None:
        self.db = db

    def freeze_entries(self, ids: list[UUID], intent: SelectionIntent) -> Selection:
        """Resolve all explicitly selected entry identities before issuing a snapshot."""
        targets = tuple(dict.fromkeys(ids))
        if not targets or len(targets) > 5000:
            raise ValueError("invalid_reader_selection_size")
        _validate_scope(intent, targets)
        with self.db.transaction() as conn:
            store = ReaderState(self.db, conn)
            store.lock()
            seq = next_reader_sequence(self.db, conn)
            rows = self.db.reader_targets(targets, conn, seq)
            if len(rows) != len(targets):
                raise KeyError("item_not_found")
            snapshot = Selection(
                selection_id=uuid4(),
                owner=self.db.user_id,
                target_uids=targets,
                versions=_versions(rows),
                frozen_seq=seq,
                expires_at=datetime.now(timezone.utc) + timedelta(minutes=10),
                intent=intent.model_copy(update={"explicit_ids": targets}),
            )
            store.save_selection(snapshot.selection_id, snapshot.expires_at, snapshot.model_dump_json())
            return snapshot

    def apply(self, command: ReadCommand) -> ReadResult:
        """Retry by operation ID or commit a fresh decision against the exact snapshot."""
        with self.db.transaction() as conn:
            store = ReaderState(self.db, conn)
            store.lock()
            serialized = command.model_dump_json()
            prior = store.receipt(command.operation_id, serialized)
            if prior is not None:
                receipt: ReadResult = ReadResult.model_validate_json(prior)
                return receipt
            snapshot = Selection.model_validate_json(store.selection(command.selection_id))
            intent = snapshot.intent
            _validate_scope(intent, snapshot.target_uids)
            if (
                snapshot.owner != self.db.user_id
                or snapshot.preference_version is not None
                or snapshot.selection_id != command.selection_id
                or snapshot.expires_at <= datetime.now(timezone.utc)
                or intent.action != command.action
                or intent.folder_uid != command.folder_uid
                or intent.explicit_ids != snapshot.target_uids
            ):
                raise ReaderConflict("reader_selection_mismatch")
            rows = self.db.reader_targets(snapshot.target_uids, conn, snapshot.frozen_seq)
            if _versions(rows) != snapshot.versions:
                raise ReaderConflict("stale_reader_selection")
            return self.apply_verified(store, command, rows)

    @staticmethod
    def apply_verified(
        store: ReaderState, command: ReadCommand, rows: list[ScrapedItemRow], *, local_folder: UUID | None = None
    ) -> ReadResult:
        """Use the exact preauthorized source set, without following any outgoing links."""
        result = store.apply_flags(
            rows,
            operation_id=command.operation_id,
            command=command.model_dump_json(),
            is_read={"read": True, "unread": False, "read_and_review": True}.get(command.action),
            reviewed={"review": True, "unreview": False, "read_and_review": True}.get(command.action),
            local_folder=local_folder,
        )
        decision: ReadResult = ReadResult.model_validate(result)
        return decision

    def shared_read_at(self, entry_uid: UUID, eligible_seq: int) -> bool:
        """Return the shared read value inherited by an independently tracked entry."""
        with self.db.transaction() as conn:
            return ReaderState(self.db, conn).shared_read_at(entry_uid, eligible_seq)

    def local_read(self, folder_uid: UUID, entry_uid: UUID, eligible_seq: int) -> bool:
        """Return a retained Local decision or its Shared seed at eligibility."""
        from ..DB_Management.smart_folders import get_folder

        with self.db.transaction() as conn:
            state = ReaderState(self.db, conn)
            state.lock()
            if not get_folder(self.db, folder_uid, connection=conn).independent:
                raise ReaderConflict("not_independent")
            local = state.local(folder_uid, entry_uid)
            if local:
                return bool(local["is_read"])
            return state.shared_read_at(entry_uid, eligible_seq)
