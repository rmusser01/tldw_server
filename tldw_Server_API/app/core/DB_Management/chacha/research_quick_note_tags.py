"""Ordinary tags shared by active Research placements of one canonical Note."""

import base64
import json

from ...Utils.sync_wire.research_quick_notes import token
from ..ChaChaNotes_DB import ConflictError

_MESSAGE = "research-message-id:"


def message_keyword(message_id: str) -> str:
    """Match the opaque, unpadded URL-safe keywords used by Research clients."""
    return _MESSAGE + base64.urlsafe_b64encode(token(message_id).encode()).decode("ascii").rstrip("=")


def split_keywords(raw: str) -> tuple[list[str], list[str]]:
    """Separate local workspace references before propagating ordinary tags to siblings."""
    values = json.loads(raw)
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError("Invalid Research keywords")
    tags: list[str] = []
    messages: list[str] = []
    for value in values:
        if not value.startswith(_MESSAGE):
            tags.append(value)
            continue
        encoded = value[len(_MESSAGE) :]
        message = base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True).decode()
        if value != message_keyword(message) or message in messages or len(messages) >= 20:
            raise ValueError("Invalid Research message reference")
        messages.append(message)
    return tags, sorted(messages)


def _siblings(conn, owner, note_id):
    return conn.execute(
        """SELECT l.workspace_id,l.native_note,l.tags_json FROM research_quick_note_links l
           JOIN workspace_notes w ON w.workspace_id=l.workspace_id AND w.id=l.native_note
           WHERE l.owner_id=? AND l.note_id=? AND NOT w.deleted ORDER BY l.workspace_id""",
        (owner, note_id),
    ).fetchall()


def _tags(value):
    if not isinstance(value, list) or not all(isinstance(tag, str) and not tag.startswith(_MESSAGE) for tag in value):
        raise ConflictError("Unrepresentable Research tags", entity="workspace_notes")
    return sorted(value)


def initial_tags(conn, owner, note_id, requested):
    """Attach to the same canonical tag set, holding preexisting independent values for review."""
    expected = _tags(requested) if requested is not None else None
    for sibling in _siblings(conn, owner, note_id):
        actual = _tags(json.loads(sibling["tags_json"]))
        if expected is not None and expected != actual:
            raise ConflictError("Research tags require review", entity="workspace_notes")
        expected = actual
    return expected or []


def propagate(conn, owner, note_id, *, workspace_id, previous, updated, now):
    """Change all clean memberships atomically, retaining each workspace's provenance."""
    previous, updated = _tags(previous), _tags(updated)
    if previous == updated:
        return
    siblings = _siblings(conn, owner, note_id)
    if not any(s["workspace_id"] == workspace_id for s in siblings):
        raise ConflictError("Research placement is unavailable", entity="workspace_notes")
    if any(_tags(json.loads(s["tags_json"])) != previous for s in siblings):
        raise ConflictError("Research tags changed independently", entity="workspace_notes")
    for sibling in siblings:
        changed = conn.execute(
            """UPDATE research_quick_note_links SET tags_json=?
               WHERE owner_id=? AND workspace_id=? AND native_note=? AND tags_json=?""",
            (
                json.dumps(updated, ensure_ascii=False),
                owner,
                sibling["workspace_id"],
                sibling["native_note"],
                sibling["tags_json"],
            ),
        )
        if changed.rowcount != 1:
            raise ConflictError("Research tags changed concurrently", entity="workspace_notes")
        if sibling["workspace_id"] != workspace_id:
            changed = conn.execute(
                """UPDATE workspace_notes SET version=version+1,last_modified=? WHERE workspace_id=? AND id=? AND NOT deleted""",
                (now, sibling["workspace_id"], sibling["native_note"]),
            )
            if changed.rowcount != 1:
                raise ConflictError("Research placement changed concurrently", entity="workspace_notes")
