"""OpenWebUI SQLite database import adapter."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from tldw_Server_API.app.core.DB_Management.OpenWebUI_DB import (
    iter_openwebui_chats_for_user as _iter_chats_for_user,
    load_openwebui_folders_for_user as _load_folders_for_user,
    load_openwebui_user as _load_user,
    load_openwebui_users as _load_users,
    open_validated_openwebui_db as _open_validated_db,
)

from .openwebui import (
    OpenWebUIConversationPlan,
    OpenWebUIMessagePlan,
    _build_title,
    _is_branched,
    _parse_message,
)


UNFILED_FOLDER_PATH = ["Unfiled"]
MAX_PREVIEW_WARNINGS_PER_USER = 100
MAX_PREVIEW_WARNINGS_TOTAL = 500
MAX_OPENWEBUI_DB_BYTES = 512 * 1024 * 1024
MAX_OPENWEBUI_DB_USERS = 1_000
MAX_OPENWEBUI_DB_CHATS_PER_USER = 10_000
MAX_OPENWEBUI_DB_MESSAGES_PER_CHAT = 20_000
MAX_OPENWEBUI_DB_TOTAL_MESSAGES_PER_USER = 200_000


@dataclass
class _PreviewWarningAccumulator:
    """Count all preview warnings while retaining only bounded details."""

    detail_limit: int
    truncation_message: str
    count: int = 0
    warnings: list[str] = field(default_factory=list)
    truncated: bool = False

    def extend(self, warning_items: list[str]) -> None:
        """Record warnings without allowing response warning arrays to grow unbounded."""
        for warning in warning_items:
            self.count += 1
            if len(self.warnings) < self.detail_limit:
                self.warnings.append(warning)
                continue
            if not self.truncated:
                self.warnings.append(self.truncation_message)
                self.truncated = True


@dataclass(frozen=True)
class OpenWebUIDatabaseUserPreview:
    """Aggregate preview for one OpenWebUI source user."""

    source_user_id: str
    display_label: str
    email: str | None
    chat_count: int
    folder_count: int
    message_count: int
    branched_chat_count: int
    duplicate_chat_count: int
    archived_chat_count: int
    pinned_chat_count: int
    attachment_reference_count: int
    warning_count: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable user preview without chat/message content."""
        return {
            "source_user_id": self.source_user_id,
            "display_label": self.display_label,
            "email": self.email,
            "chat_count": self.chat_count,
            "folder_count": self.folder_count,
            "message_count": self.message_count,
            "branched_chat_count": self.branched_chat_count,
            "duplicate_chat_count": self.duplicate_chat_count,
            "archived_chat_count": self.archived_chat_count,
            "pinned_chat_count": self.pinned_chat_count,
            "attachment_reference_count": self.attachment_reference_count,
            "warning_count": self.warning_count,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class OpenWebUIDatabasePreview:
    """OpenWebUI database preview grouped by source user."""

    users: list[OpenWebUIDatabaseUserPreview]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable database preview."""
        return {
            "user_count": len(self.users),
            "users": [user.to_dict() for user in self.users],
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class OpenWebUIDatabaseFolderPlan:
    """OpenWebUI source folder placement for a normalized conversation."""

    source_folder_id: str | None
    source_parent_id: str | None
    source_path: list[str]
    source_meta: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class OpenWebUIDatabaseExtractionResult:
    """Selected-user OpenWebUI database extraction result."""

    selected_user_id: str
    selected_user_label: str
    chats: list[OpenWebUIConversationPlan]
    folder_plans_by_external_ref: dict[str, OpenWebUIDatabaseFolderPlan]
    warnings: list[str] = field(default_factory=list)


def _check_db_file_size(file_path: str | Path, max_bytes: int) -> None:
    if max_bytes <= 0:
        return
    try:
        if Path(file_path).stat().st_size > max_bytes:
            raise ValueError(f"OpenWebUI database is too large; maximum is {max_bytes} bytes")
    except OSError as exc:
        raise ValueError("Unable to read OpenWebUI database") from exc


def _enforce_message_limits(
    chat_plan: OpenWebUIConversationPlan,
    *,
    user_id: str,
    current_total: int,
    max_messages_per_chat: int,
    max_total_messages: int,
) -> None:
    message_count = len(chat_plan.messages)
    if max_messages_per_chat > 0 and message_count > max_messages_per_chat:
        raise ValueError(
            f"OpenWebUI chat {chat_plan.external_ref} for user {user_id} has too many OpenWebUI messages; "
            f"maximum is {max_messages_per_chat}"
        )
    if max_total_messages > 0 and current_total + message_count > max_total_messages:
        raise ValueError(
            f"OpenWebUI user {user_id} has too many OpenWebUI messages; maximum is {max_total_messages}"
        )


def preview_openwebui_db(
    file_path: str | Path,
    duplicate_lookup: Callable[[str], bool] | None = None,
    *,
    max_bytes: int = MAX_OPENWEBUI_DB_BYTES,
    max_users: int = MAX_OPENWEBUI_DB_USERS,
    max_chats_per_user: int = MAX_OPENWEBUI_DB_CHATS_PER_USER,
    max_messages_per_chat: int = MAX_OPENWEBUI_DB_MESSAGES_PER_CHAT,
    max_total_messages_per_user: int = MAX_OPENWEBUI_DB_TOTAL_MESSAGES_PER_USER,
) -> OpenWebUIDatabasePreview:
    """Build a per-user preview for an uploaded OpenWebUI SQLite database."""
    duplicate_lookup = duplicate_lookup or (lambda _external_ref: False)
    _check_db_file_size(file_path, max_bytes)
    with _open_validated_db(file_path) as conn:
        users = _load_users(conn)
        if max_users > 0 and len(users) > max_users:
            raise ValueError(f"OpenWebUI database has too many users; maximum is {max_users}")
        user_previews: list[OpenWebUIDatabaseUserPreview] = []
        warnings = _PreviewWarningAccumulator(
            MAX_PREVIEW_WARNINGS_TOTAL,
            f"Warnings truncated (showing first {MAX_PREVIEW_WARNINGS_TOTAL} total warnings).",
        )
        for user in users:
            user_id = str(user["id"])
            folders = _FolderIndex(_load_folders_for_user(conn, user_id), preview=True)
            user_warnings = _PreviewWarningAccumulator(
                MAX_PREVIEW_WARNINGS_PER_USER,
                f"Warnings truncated (showing first {MAX_PREVIEW_WARNINGS_PER_USER} warnings for this user).",
            )
            chat_count = 0
            message_count = 0
            branched_chat_count = 0
            duplicate_chat_count = 0
            archived_chat_count = 0
            pinned_chat_count = 0
            attachment_reference_count = 0
            scanned_chat_count = 0

            for chat_row in _iter_chats_for_user(conn, user_id):
                scanned_chat_count += 1
                if max_chats_per_user > 0 and scanned_chat_count > max_chats_per_user:
                    raise ValueError(
                        f"OpenWebUI user {user_id} has too many OpenWebUI chats; "
                        f"maximum is {max_chats_per_user}"
                    )
                if _sqlite_truthy(chat_row["archived"]):
                    archived_chat_count += 1
                if _sqlite_truthy(chat_row["pinned"]):
                    pinned_chat_count += 1
                chat_plan, chat_warnings = _conversation_plan_from_chat_row(chat_row)
                if chat_plan is None:
                    user_warnings.extend(chat_warnings)
                    warnings.extend(chat_warnings)
                    continue
                _enforce_message_limits(
                    chat_plan,
                    user_id=user_id,
                    current_total=message_count,
                    max_messages_per_chat=max_messages_per_chat,
                    max_total_messages=max_total_messages_per_user,
                )
                user_warnings.extend(chat_warnings)
                warnings.extend(chat_warnings)
                _, folder_warnings = folders.resolve_chat(chat_row)
                user_warnings.extend(folder_warnings)
                warnings.extend(folder_warnings)
                chat_count += 1
                message_count += len(chat_plan.messages)
                branched_chat_count += int(chat_plan.is_branched)
                duplicate_chat_count += int(duplicate_lookup(chat_plan.external_ref))
                attachment_reference_count += chat_plan.attachment_reference_count

            user_previews.append(
                OpenWebUIDatabaseUserPreview(
                    source_user_id=user_id,
                    display_label=_display_label_for_user(user),
                    email=_optional_str(user["email"]),
                    chat_count=chat_count,
                    folder_count=len(folders.rows),
                    message_count=message_count,
                    branched_chat_count=branched_chat_count,
                    duplicate_chat_count=duplicate_chat_count,
                    archived_chat_count=archived_chat_count,
                    pinned_chat_count=pinned_chat_count,
                    attachment_reference_count=attachment_reference_count,
                    warning_count=user_warnings.count,
                    warnings=list(user_warnings.warnings),
                )
            )

        return OpenWebUIDatabasePreview(users=user_previews, warnings=list(warnings.warnings))


def extract_openwebui_db_user(
    file_path: str | Path,
    *,
    selected_user_id: str,
    max_bytes: int = MAX_OPENWEBUI_DB_BYTES,
    max_chats: int = MAX_OPENWEBUI_DB_CHATS_PER_USER,
    max_messages_per_chat: int = MAX_OPENWEBUI_DB_MESSAGES_PER_CHAT,
    max_total_messages: int = MAX_OPENWEBUI_DB_TOTAL_MESSAGES_PER_USER,
) -> OpenWebUIDatabaseExtractionResult:
    """Extract normalized conversations for one selected OpenWebUI source user."""
    if not selected_user_id or not str(selected_user_id).strip():
        raise ValueError("selected_user_id is required for OpenWebUI database imports")

    _check_db_file_size(file_path, max_bytes)
    with _open_validated_db(file_path) as conn:
        user = _load_user(conn, selected_user_id)
        if user is None:
            raise ValueError("Selected OpenWebUI user was not found in the database")

        folders = _FolderIndex(_load_folders_for_user(conn, selected_user_id))
        chats: list[OpenWebUIConversationPlan] = []
        folder_plans_by_external_ref: dict[str, OpenWebUIDatabaseFolderPlan] = {}
        warnings: list[str] = []
        scanned_chat_count = 0
        total_messages = 0

        for chat_row in _iter_chats_for_user(conn, selected_user_id):
            scanned_chat_count += 1
            if max_chats > 0 and scanned_chat_count > max_chats:
                raise ValueError(
                    f"OpenWebUI user {selected_user_id} has too many OpenWebUI chats; "
                    f"maximum is {max_chats}"
                )
            chat_plan, chat_warnings = _conversation_plan_from_chat_row(
                chat_row,
                source_user_id=selected_user_id,
            )
            warnings.extend(chat_warnings)
            if chat_plan is None:
                continue
            _enforce_message_limits(
                chat_plan,
                user_id=selected_user_id,
                current_total=total_messages,
                max_messages_per_chat=max_messages_per_chat,
                max_total_messages=max_total_messages,
            )
            total_messages += len(chat_plan.messages)

            folder_plan = folders.plan_for_chat(chat_row)
            warnings.extend(folder_plan.warnings)
            folder_plans_by_external_ref[chat_plan.external_ref] = folder_plan
            chats.append(chat_plan)

        return OpenWebUIDatabaseExtractionResult(
            selected_user_id=selected_user_id,
            selected_user_label=_display_label_for_user(user),
            chats=chats,
            folder_plans_by_external_ref=folder_plans_by_external_ref,
            warnings=warnings,
        )

def _conversation_plan_from_chat_row(
    row: sqlite3.Row,
    *,
    source_user_id: str | None = None,
) -> tuple[OpenWebUIConversationPlan | None, list[str]]:
    external_ref = str(row["id"])
    warnings: list[str] = []
    try:
        chat_payload = json.loads(row["chat"] or "{}")
    except (TypeError, json.JSONDecodeError):
        return None, [f"OpenWebUI chat {external_ref} has malformed chat JSON and was skipped."]

    if not isinstance(chat_payload, dict):
        return None, [f"OpenWebUI chat {external_ref} chat payload is not an object and was skipped."]

    history = chat_payload.get("history")
    messages_map = history.get("messages") if isinstance(history, dict) else None
    if not isinstance(messages_map, dict):
        return None, [f"OpenWebUI chat {external_ref} does not contain history.messages and was skipped."]

    messages: list[OpenWebUIMessagePlan] = []
    for source_key, value in messages_map.items():
        message = _parse_message(str(source_key), value)
        if message is None:
            warnings.append(f"OpenWebUI chat {external_ref} message {source_key} is malformed and was skipped.")
            continue
        messages.append(message)

    meta = _loads_json_object(row["meta"])
    folder_id = _optional_str(row["folder_id"])
    chat_payload["title"] = row["title"] or chat_payload.get("title")
    attachment_count = sum(len(message.attachment_refs) for message in messages)
    return (
        OpenWebUIConversationPlan(
            external_ref=external_ref,
            title=_build_title(chat_payload, messages),
            messages=messages,
            history_current_id=_optional_str(history.get("currentId") or history.get("current_id")),
            is_branched=_is_branched(messages),
            attachment_reference_count=attachment_count,
            source_metadata={
                "source_kind": "openwebui_db",
                "source_user_id": source_user_id or _optional_str(row["user_id"]),
                "row_id": external_ref,
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "share_id": _optional_str(row["share_id"]),
                "archived": _sqlite_truthy(row["archived"]),
                "pinned": _sqlite_truthy(row["pinned"]),
                "folder_id": folder_id,
                "meta": meta,
                "models": chat_payload.get("models"),
                "options": chat_payload.get("options"),
            },
            warnings=warnings,
        ),
        warnings,
    )


@dataclass(frozen=True)
class _ResolvedFolder:
    """Stable folder data. Diagnostics still need the current chat ID."""

    path: tuple[str, ...] = ()
    chat_ids: frozenset[str] = frozenset()
    problem: str | None = None


@dataclass
class _FolderIndex:
    """Resolve only folders referenced by valid chats in one source user's scan."""

    rows: dict[str, sqlite3.Row]
    preview: bool = False
    _resolved: dict[str, _ResolvedFolder] = field(default_factory=dict, init=False)

    def _resolve(self, folder: sqlite3.Row) -> _ResolvedFolder:
        path: list[str] = []
        current = folder
        seen: set[str] = set()
        while True:
            current_id = str(current["id"])
            if current_id in seen:
                return _ResolvedFolder(problem=f"OpenWebUI folder cycle detected at folder {current_id}")
            seen.add(current_id)
            # Preview needs diagnostics only. Avoid retaining all paths in a deep tree.
            if not self.preview:
                path.append(str(current["name"] or current_id))
            parent_id = _optional_str(current["parent_id"])
            if not parent_id:
                break
            if parent_id not in self.rows:
                return _ResolvedFolder(problem=f"OpenWebUI folder {current_id} references missing parent {parent_id}")
            current = self.rows[parent_id]

        return _ResolvedFolder(
            path=tuple(reversed(path)),
            chat_ids=frozenset(str(item) for item in _loads_json_array(folder["items"])),
        )

    def resolve_chat(self, chat_row: sqlite3.Row) -> tuple[_ResolvedFolder | None, list[str]]:
        """Resolve a placement once, preserving the source's diagnostic precedence."""
        folder_id = _optional_str(chat_row["folder_id"])
        if not folder_id:
            return None, []
        chat_id = str(chat_row["id"])
        if folder_id not in self.rows:
            return None, [f"OpenWebUI chat {chat_id} references missing folder {folder_id}; routed to Unfiled."]
        if folder_id not in self._resolved:
            self._resolved[folder_id] = self._resolve(self.rows[folder_id])
        folder = self._resolved[folder_id]
        if folder.problem:
            return folder, [f"{folder.problem}; routed chat {chat_id} to Unfiled."]
        if chat_id not in folder.chat_ids:
            return folder, [
                f"OpenWebUI folder.items drift for chat {chat_id}: chat.folder_id {folder_id} is authoritative."
            ]
        return folder, []

    def plan_for_chat(self, chat_row: sqlite3.Row) -> OpenWebUIDatabaseFolderPlan:
        """Give each imported chat its own mutable path, metadata and warnings."""
        resolved, warnings = self.resolve_chat(chat_row)
        folder_id = _optional_str(chat_row["folder_id"])
        folder = self.rows.get(folder_id) if folder_id else None
        return OpenWebUIDatabaseFolderPlan(
            source_folder_id=folder_id,
            source_parent_id=_optional_str(folder["parent_id"]) if folder is not None else None,
            source_path=list(resolved.path) if resolved and resolved.path else list(UNFILED_FOLDER_PATH),
            source_meta=_loads_json_object(folder["meta"]) if folder is not None else {},
            warnings=warnings,
        )


def _loads_json_object(value: Any) -> dict[str, Any]:
    if value in (None, ""):
        return {}
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _loads_json_array(value: Any) -> list[Any]:
    if value in (None, ""):
        return []
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def _display_label_for_user(user: sqlite3.Row) -> str:
    for key in ("name", "email", "id"):
        value = _optional_str(user[key])
        if not value:
            continue
        if key == "email":
            return value.split("@", 1)[0] or value
        return value
    return "OpenWebUI user"


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _sqlite_truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "t", "yes", "y", "on"}
    return bool(value)
