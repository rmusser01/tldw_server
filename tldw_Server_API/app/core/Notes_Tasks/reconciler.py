"""Reconcile parsed note checklist items with durable task records."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError
from tldw_Server_API.app.core.Notes_Tasks.markdown_parser import parse_note_checklists
from tldw_Server_API.app.core.Notes_Tasks.models import (
    ParsedChecklistItem,
    ReconciliationResult,
    TaskActor,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.chacha.task_store import TaskConnection
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


@dataclass(frozen=True)
class _ProjectedTask:
    task: dict[str, Any]
    projection: dict[str, Any]


class _ProjectionIndex:
    """Match against one live snapshot, consuming each projection at most once."""

    def __init__(self, live_tasks: list[_ProjectedTask], items: list[ParsedChecklistItem]) -> None:
        self._parsed_counts = Counter(item.locator.normalized_text_hash for item in items)
        self._live_counts: Counter[str] = Counter()
        self._by_locator: dict[tuple[int, int, str, int], int | None] = {}
        self._by_block: dict[tuple[str, int, str], int] = {}
        self.matched: set[int] = set()
        for index, projected in enumerate(live_tasks):
            row = projected.projection
            text_hash = row["normalized_text_hash"]
            occurrence = row["occurrence_index"]
            self._live_counts[text_hash] += 1
            key = (row["line_number"], row["start_offset"], text_hash, occurrence)
            # A colliding locator cannot be consumed by fallback either, because
            # its hash is duplicated in the original live snapshot.
            self._by_locator[key] = None if key in self._by_locator else index
            self._by_block[text_hash, occurrence, row["block_fingerprint"]] = index

    def is_ambiguous(self, item: ParsedChecklistItem) -> bool:
        """Fallback requires unique text on both sides, even after earlier matches."""
        text_hash = item.locator.normalized_text_hash
        return self._parsed_counts[text_hash] > 1 or self._live_counts[text_hash] > 1

    def take(self, item: ParsedChecklistItem) -> int | None:
        """Prefer an exact location even for duplicate text or edited child content."""
        locator = item.locator
        index = self._by_locator.get(
            (locator.line_number, locator.start_offset, locator.normalized_text_hash, locator.occurrence_index)
        )
        if index is None and not self.is_ambiguous(item):
            index = self._by_block.get(
                (locator.normalized_text_hash, locator.occurrence_index, locator.block_fingerprint)
            )
        if index is None or index in self.matched:
            return None
        self.matched.add(index)
        return index


ProjectionDecision = Literal[
    "no_change",
    "task_to_note",
    "note_to_task",
    "same_result",
    "drift",
]


def classify_managed_projection(
    *,
    item: ParsedChecklistItem,
    anchor_revision: int,
    anchor_hash: str,
    anchor_payload: Mapping[str, object],
    current_revision: int,
    current_hash: str,
    current_payload: Mapping[str, object],
) -> ProjectionDecision:
    """Classify one managed checklist line against its last-common task base."""

    marker = item.marker
    if (
        item.marker_reason_code is not None
        or marker is None
        or marker.revision != anchor_revision
        or marker.object_hash != anchor_hash
    ):
        return "drift"
    anchor_projection = _projectable_task_values(anchor_payload)
    current_projection = _projectable_task_values(current_payload)
    note_projection = {
        "title": item.text,
        "status": "done" if item.checked else "open",
        "priority": item.metadata.get("priority"),
        "due_date": item.metadata.get("due_date"),
        "estimate": item.metadata.get("estimate"),
    }
    task_changed = (
        current_revision != anchor_revision or current_hash != anchor_hash
    )
    note_changed = note_projection != anchor_projection
    if not task_changed and not note_changed:
        return "no_change"
    if task_changed and not note_changed:
        return "task_to_note"
    if not task_changed:
        return "note_to_task"
    if current_projection == note_projection:
        return "same_result"
    return "drift"


def _projectable_task_values(
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Return the canonical subset represented by one Markdown checklist line."""

    return {
        "title": payload.get("title"),
        "status": payload.get("status"),
        "priority": payload.get("priority"),
        "due_date": payload.get("due_date"),
        "estimate": payload.get("estimate"),
    }


class NotesTaskReconciler:
    """Apply parsed markdown checklist projections to task storage."""

    def reconcile_note(
        self,
        *,
        db: CharactersRAGDB,
        note_id: str,
        note_version: int,
        content: str,
        actor: TaskActor,
        owner_user_id: str,
        dataset_id: str,
    ) -> ReconciliationResult:
        parsed = parse_note_checklists(note_id=note_id, note_version=note_version, content=content)

        with db.transaction() as conn:
            self._require_current_note(
                db=db,
                conn=conn,
                note_id=note_id,
                note_version=note_version,
                content=content,
                owner_user_id=owner_user_id,
                dataset_id=dataset_id,
            )
            live_tasks = self._load_live_projected_tasks(
                db=db,
                conn=conn,
                note_id=note_id,
                owner_user_id=owner_user_id,
                dataset_id=dataset_id,
            )
            projections = _ProjectionIndex(live_tasks, parsed.items)
            matched_task_ids: list[str] = []
            created_task_ids: list[str] = []
            unlinked_task_ids: list[str] = []
            created_count = 0
            updated_count = 0
            ambiguous_count = 0
            placeholder_warning_count = 0

            for item in parsed.items:
                if not item.text.strip():
                    placeholder_warning_count += 1
                    continue

                match_index = projections.take(item)
                if match_index is None:
                    if projections.is_ambiguous(item):
                        ambiguous_count += 1
                    task = db.create_task(
                        owner_user_id=owner_user_id,
                        dataset_id=dataset_id,
                        note_id=note_id,
                        text=item.text,
                        status=self._status_for_item(item),
                        metadata=item.metadata,
                        actor_type=actor.actor_type,
                        actor_id=actor.actor_id,
                        tool_name=actor.tool_name,
                        policy_mode=actor.policy_mode,
                        approval_id=actor.approval_id,
                        idempotency_key=actor.idempotency_key,
                        conn=conn,
                    )
                    db.set_task_projection(
                        owner_user_id=owner_user_id,
                        dataset_id=dataset_id,
                        task_id=task["id"],
                        note_id=note_id,
                        note_version=note_version,
                        line_number=item.locator.line_number,
                        start_offset=item.locator.start_offset,
                        end_offset=item.locator.end_offset,
                        normalized_text_hash=item.locator.normalized_text_hash,
                        occurrence_index=item.locator.occurrence_index,
                        block_fingerprint=item.locator.block_fingerprint,
                        raw_line=item.raw_line,
                        has_child_content=item.has_child_content,
                        conn=conn,
                    )
                    created_count += 1
                    created_task_ids.append(task["id"])
                    continue

                projected = live_tasks[match_index]
                task = projected.task
                changed_task = self._task_record_differs(task, item)
                if changed_task:
                    task = db.update_task_record(
                        owner_user_id=owner_user_id,
                        dataset_id=dataset_id,
                        task_id=task["id"],
                        expected_version=int(task["version"]),
                        text=item.text,
                        status=self._status_for_item(item),
                        metadata=item.metadata,
                        actor_type=actor.actor_type,
                        actor_id=actor.actor_id,
                        tool_name=actor.tool_name,
                        policy_mode=actor.policy_mode,
                        approval_id=actor.approval_id,
                        idempotency_key=actor.idempotency_key,
                        conn=conn,
                    )
                    updated_count += 1
                db.set_task_projection(
                    owner_user_id=owner_user_id,
                    dataset_id=dataset_id,
                    task_id=task["id"],
                    note_id=note_id,
                    note_version=note_version,
                    line_number=item.locator.line_number,
                    start_offset=item.locator.start_offset,
                    end_offset=item.locator.end_offset,
                    normalized_text_hash=item.locator.normalized_text_hash,
                    occurrence_index=item.locator.occurrence_index,
                    block_fingerprint=item.locator.block_fingerprint,
                    raw_line=item.raw_line,
                    has_child_content=item.has_child_content,
                    conn=conn,
                )
                matched_task_ids.append(task["id"])

            for index, projected in enumerate(live_tasks):
                if index in projections.matched:
                    continue
                task = projected.task
                unlinked = db.mark_task_unlinked(
                    owner_user_id=owner_user_id,
                    dataset_id=dataset_id,
                    task_id=task["id"],
                    expected_version=int(task["version"]),
                    actor_type=actor.actor_type,
                    actor_id=actor.actor_id,
                    tool_name=actor.tool_name,
                    policy_mode=actor.policy_mode,
                    approval_id=actor.approval_id,
                    idempotency_key=actor.idempotency_key,
                    conn=conn,
                )
                unlinked_task_ids.append(unlinked["id"])

            parser_warning_count = sum(len(item.warnings) for item in parsed.items)
            warning_count = parser_warning_count + ambiguous_count + placeholder_warning_count
            db.set_reconciliation_state(
                owner_user_id=owner_user_id,
                dataset_id=dataset_id,
                note_id=note_id,
                note_version=note_version,
                status="clean" if warning_count == 0 else "warnings",
                item_count=len(parsed.items),
                warning_count=warning_count,
                conn=conn,
            )

        return ReconciliationResult(
            note_id=note_id,
            note_version=note_version,
            parsed_count=len(parsed.items),
            created_count=created_count,
            updated_count=updated_count,
            unlinked_count=len(unlinked_task_ids),
            ambiguous_count=ambiguous_count,
            matched_task_ids=matched_task_ids,
            created_task_ids=created_task_ids,
            unlinked_task_ids=unlinked_task_ids,
            warning_count=warning_count,
        )

    @staticmethod
    def _status_for_item(item: ParsedChecklistItem) -> str:
        return "done" if item.checked else "open"

    @staticmethod
    def _task_record_differs(task: dict[str, Any], item: ParsedChecklistItem) -> bool:
        return (
            task["text"] != item.text
            or task["status"] != NotesTaskReconciler._status_for_item(item)
            or (task.get("metadata_json") or {}) != item.metadata
        )

    @staticmethod
    def _require_current_note(
        *,
        db: CharactersRAGDB,
        conn: TaskConnection,
        note_id: str,
        note_version: int,
        content: str,
        owner_user_id: str,
        dataset_id: str,
    ) -> None:
        note = db.task_store.get_note_reconciliation_snapshot(
            note_id=note_id,
            owner_user_id=owner_user_id,
            dataset_id=dataset_id,
            conn=conn,
        )
        if note is None or bool(note["deleted"]):
            raise ConflictError("Note not found for task reconciliation.", entity="notes", entity_id=note_id)
        if int(note["version"]) != int(note_version):
            raise ConflictError(
                (
                    f"Note version mismatch for task reconciliation. "
                    f"Expected {note_version}, found {note['version']}."
                ),
                entity="notes",
                entity_id=note_id,
            )
        if note["content"] != content:
            raise ConflictError(
                "Note content changed before task reconciliation.",
                entity="notes",
                entity_id=note_id,
            )

    @staticmethod
    def _load_live_projected_tasks(
        *,
        db: CharactersRAGDB,
        conn: TaskConnection,
        note_id: str,
        owner_user_id: str,
        dataset_id: str,
    ) -> list[_ProjectedTask]:
        projected_pairs = db.task_store.list_live_projected_tasks(
            note_id=note_id,
            owner_user_id=owner_user_id,
            dataset_id=dataset_id,
            conn=conn,
        )
        return [
            _ProjectedTask(task=pair["task"], projection=pair["projection"])
            for pair in projected_pairs
        ]
