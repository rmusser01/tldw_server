"""Translate native Studio drafts without exporting Study, review or generation authority."""

from typing import Any

from ..Sync_Contracts.research_studio import translate, validate_record
from .research_chat_citations import _links
from .research_source_exchange import _workspace

_TEXT_FIELDS = ("title", "content", "content_type", "preview_text", "summary")
_NATIVE_DATA = {"deckId", "workspaceId", "quizId", "sourceBundle", "claimVerification", "sourceCount", "workspaceTag"}
_GROUPS = ("usableSources", "skippedSources", "truncatedSources")


def _require(condition):
    if not condition:
        raise ValueError("Unsupported native Studio snapshot")


def _mapping(value):
    _require(isinstance(value, dict))
    return value


def _rows(value):
    _require(isinstance(value, list))
    return value


def _client(row):
    version = _mapping(row.get("version_metadata", {}))
    if "workspaceClient" not in version:
        return {}
    client = _mapping(version["workspaceClient"])
    schema = client.get("schemaVersion")
    _require(type(schema) is int and schema == 1 and type(client.get("removedFromStudio", False)) is bool)
    return client


def _sources(db, conn, workspace_uid):
    acknowledged = _links(db, conn, workspace_uid)
    rows = conn.execute(
        "SELECT id,media_id FROM workspace_sources WHERE workspace_id=?", (_workspace(db, conn, workspace_uid)["id"],)
    ).fetchall()
    return {r["id"]: (r["media_id"], *acknowledged[r["media_id"]]) for r in rows}


def _provenance(db, conn, workspace_uid, row, metadata, data):
    lineage = _mapping(row.get("source_lineage", {}))
    _require(lineage.keys() <= {"sources"})
    explicit = _rows(lineage.get("sources", []))
    # Generated quizzes can have Media references only in the study payload.
    media = list(_rows(data.get("sourceMediaIds", [])))
    for question in _rows(data.get("questions", [])):
        if _mapping(question).get("sourceMediaId") is not None:
            media.append(question["sourceMediaId"])
    coverage = _mapping(metadata.get("sourceCoverage", {}))
    ids = list(_rows(coverage.get("selectedSourceIds", [])))
    for group in _GROUPS:
        ids.extend(_mapping(item).get("sourceId") for item in _rows(coverage.get(group, [])))
    if not (explicit or media or ids):
        return [], {}
    _require(all(isinstance(_mapping(source).get("sourceId"), str) for source in explicit))
    links = _sources(db, conn, workspace_uid)
    inverse = {info[0]: key for key, info in links.items()}
    details = {}
    for source in explicit:
        fields = dict(_mapping(source))
        key = fields.pop("sourceId", None)
        _require(isinstance(key, str) and key in links and key not in details)
        native = fields.pop("mediaId", links[key][0])
        _require(type(native) is int and native == links[key][0])
        details[key] = fields
    for key in ids:
        _require(isinstance(key, str) and key in links)
        details.setdefault(key, {})
    for native in media:
        _require(type(native) is int and native in inverse)
        details.setdefault(inverse[native], {})
    if any(details.values()):
        metadata["sourceDetails"] = list(details.values())
    return list(details), links


def capture(db: Any, conn: Any, workspace_uid: str, artifact_row: dict) -> dict:
    """Read the portable subset of a saved artifact, resolving every source in its parent."""
    row = artifact_row
    client = _client(row)
    removed = client.get("removedFromStudio", False)
    _require(not removed or row.get("review_state") == "archived")
    record = {"v": 1, "workspace_id": workspace_uid, "deleted": removed, "artifact": None}
    if removed:
        return validate_record(record)
    redaction = _mapping(row.get("redaction", {}))
    _require(redaction.get("redacted", False) is False and not redaction.get("redacted_fields"))
    data = {k: v for k, v in _mapping(client.get("data", {})).items() if k not in _NATIVE_DATA}
    metadata = {}
    if "sourceCoverage" in client:
        metadata["sourceCoverage"] = client["sourceCoverage"]
    ids, links = _provenance(db, conn, workspace_uid, row, metadata, data)
    artifact = {key: row.get(key) for key in _TEXT_FIELDS}
    artifact.update(artifact_type=row["artifact_type"], source_ids=ids, metadata=metadata, data=data)
    record["artifact"] = translate(artifact, links, to_wire=True)
    return validate_record(record)


def restore(db: Any, conn: Any, record: dict, *, native_id: str, previous: dict | None = None) -> dict:
    """Build a native create or update. The caller owns the version check and transaction."""
    validate_record(record)
    row = previous or {}
    client = {"schemaVersion": 1, "id": native_id, **_client(row)}
    version = {**row.get("version_metadata", {}), "workspaceClient": client}
    if record["deleted"]:
        _require(previous is not None)
        client["removedFromStudio"] = True
        return {"version_metadata": version, "review_state": "archived"}
    artifact = record["artifact"]
    links = _sources(db, conn, record["workspace_id"]) if artifact["source_ids"] else {}
    native = translate(artifact, links, to_wire=False)
    fields = {key: native[key] for key in _TEXT_FIELDS}
    if previous is None:
        fields.update(
            id=native_id,
            status="completed",
            owner_scope="user",
            owner_id=db.owner_user_id,
            artifact_type=native["artifact_type"],
        )
    else:
        # Only the home reviewer may reopen a reviewed version for editing.
        _require(previous.get("review_state", "draft") == "draft")
        _require(previous["artifact_type"] == native["artifact_type"])
    # Retain local publishing handles. Verification of an earlier answer is not valid for a new draft.
    local = {
        k: v for k, v in _mapping(client.get("data", {})).items() if k in _NATIVE_DATA and k != "claimVerification"
    }
    client["data"] = {**local, **native["data"]}
    client.pop("sourceCoverage", None)
    meta = native["metadata"]
    if "sourceCoverage" in meta:
        client["sourceCoverage"] = meta["sourceCoverage"]
    details = meta.get("sourceDetails")
    sources = [
        dict(sourceId=key, mediaId=links[key][0], **(details[i] if details else {}))
        for i, key in enumerate(native["source_ids"])
    ]
    return dict(fields, version_metadata=version, source_lineage={"sources": sources})
