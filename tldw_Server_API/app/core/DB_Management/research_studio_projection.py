"""Translate native Studio drafts without exporting Study, review or generation authority."""

from collections.abc import Callable
from typing import Any

from ..Utils.sync_wire.research_studio import translate, validate_artifact, validate_record
from ..Utils.sync_wire.research_studio_files import FILE_TYPES, validate_file
from .research_chat_citations import _links
from .research_source_exchange import _workspace
from .research_studio_native import native_file as native_file
from .research_studio_native import presentation_media

_TEXT_FIELDS = ("title", "content", "content_type", "preview_text", "summary")
_NATIVE_DATA = {"deckId", "workspaceId", "quizId", "sourceBundle", "claimVerification", "sourceCount", "workspaceTag"}
_AUDIO_DATA = {"requestedBackend", "actualBackend", "fallbackUsed"}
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


def _job_coverage(lineage: dict) -> dict:
    """Translate the source lists written by Research Workspace output jobs."""
    _require(
        lineage.keys()
        == {
            "selected_source_ids",
            "usable_source_ids",
            "skipped_source_ids",
            "media_ids",
            "context_char_limit",
            "context_truncated",
        }
    )
    selected = _rows(lineage["selected_source_ids"])
    usable = _rows(lineage["usable_source_ids"])
    skipped = _rows(lineage["skipped_source_ids"])
    media = _rows(lineage["media_ids"])
    _require(all(isinstance(k, str) for k in selected + usable + skipped))
    _require(usable and len(usable) == len(media) and len(set(usable + skipped)) == len(usable + skipped))
    _require(set(selected) == set(usable + skipped))
    return {
        "selectedSourceIds": selected,
        "minimumUsableSourcesMet": True,
        "usableSources": [{"sourceId": key, "mediaId": mid} for key, mid in zip(usable, media, strict=True)],
        "skippedSources": [{"sourceId": key, "reason": "unknown"} for key in skipped],
        # The producer only records a global truncation flag. It does not identify affected rows.
        "truncatedSources": [],
    }


def _provenance(row, metadata, data, sources):
    lineage = _mapping(row.get("source_lineage", {}))
    if row["artifact_type"] in ("video_overview", "infographic") and "selected_source_ids" in lineage:
        _require("sourceCoverage" not in metadata)
        metadata["sourceCoverage"] = _job_coverage(lineage)
        lineage = {}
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
    links = sources()
    inverse = {info[0]: key for key, info in links.items()}
    _require(len(inverse) == len(links))
    for group in _GROUPS:
        for item in coverage.get(group, []):
            if "mediaId" in item:
                key = item.get("sourceId")
                _require(isinstance(key, str) and key in links and item["mediaId"] == links[key][0])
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


def _include_deck_source(db: Any, row: dict, client: dict, data: dict) -> None:
    if row["artifact_type"] != "slides" or "studioFile" in row.get("version_metadata", {}):
        return
    if "presentationId" in client or "presentationVersion" in client:
        media = presentation_media(int(db.owner_user_id), client)
        if media is not None:
            _require(data.setdefault("sourceMediaIds", [media]) == [media])


def _file_fields(row: dict, version: dict, descriptor: dict) -> dict:
    # The previous specialist handles refer to another revision. Keep them in history only.
    version["studioFile"] = descriptor
    client = version["workspaceClient"]
    handles = ("presentationId", "presentationVersion", "serverId", "audioFormat")
    updates = {"version_metadata": version, "export_refs": []}
    # A verification verdict describes the old slide text, never the replacement.
    if (
        row.get("artifact_type") == "slides"
        and _mapping(row.get("producer_metadata", {})).get("producerType") == "research_workspace_claim_verification"
    ):
        updates["producer_metadata"] = {}
    if row.get("export_refs") or any(key in client for key in handles):
        updates["producer_metadata"] = {}
    for key in handles:
        client.pop(key, None)
    return updates


def native_file_updates(db: Any, row: dict, descriptor: dict) -> dict:
    """Replace an original without retaining references to stale exports or breaking its source links."""
    validate_file(row["artifact_type"], descriptor)
    client = {"schemaVersion": 1, "id": row["id"], **_client(row)}
    data = {k: v for k, v in _mapping(client.get("data", {})).items() if k not in _AUDIO_DATA}
    _include_deck_source(db, row, client, data)
    if row["artifact_type"] == "slides":
        data.pop("claimVerification", None)
    client["data"] = data
    version = {**row.get("version_metadata", {}), "workspaceClient": client}
    old = _mapping(version.get("studioFile", {}))
    updates = _file_fields(row, version, descriptor)
    if row["content_type"] == old.get("mime_type") or row["content_type"] not in (
        "text/plain",
        "text/markdown",
        "application/json",
    ):
        updates["content_type"] = descriptor["mime_type"]
    return updates


def capture(db: Any, conn: Any, workspace_uid: str, artifact_row: dict, *, file: dict | None = None) -> dict:
    """Read the portable subset of a saved artifact, resolving every source in its parent."""
    row = artifact_row
    client = _client(row)
    removed = client.get("removedFromStudio", False)
    _require(not removed or row.get("review_state") == "archived")
    extended = row["artifact_type"] in FILE_TYPES
    record = {"v": 2 if extended else 1, "workspace_id": workspace_uid, "deleted": removed, "artifact": None}
    if removed:
        return validate_record(record, files=extended)
    artifact, links = snapshot(db, row, file, lambda: _sources(db, conn, workspace_uid))
    record["artifact"] = translate(artifact, links, to_wire=True)
    return validate_record(record, files=extended)


def snapshot(db: Any, row: dict, file: dict | None, sources: Callable[[], dict]) -> tuple[dict, dict]:
    """Select only passive native fields, loading source associations when referenced."""
    client = _client(row)
    _require(not client.get("removedFromStudio"))
    extended = row["artifact_type"] in FILE_TYPES
    _require(extended == (file is not None))
    redaction = _mapping(row.get("redaction", {}))
    _require(redaction.get("redacted", False) is False and not redaction.get("redacted_fields"))
    local = _NATIVE_DATA | _AUDIO_DATA if row["artifact_type"] == "audio_overview" else _NATIVE_DATA
    data = {k: v for k, v in _mapping(client.get("data", {})).items() if k not in local}
    _include_deck_source(db, row, client, data)
    metadata = {}
    if "sourceCoverage" in client:
        metadata["sourceCoverage"] = client["sourceCoverage"]
    ids, links = _provenance(row, metadata, data, sources)
    artifact = {key: row.get(key) for key in _TEXT_FIELDS}
    if extended:
        artifact["file"] = file
        if artifact["content"] is None:
            artifact["content"] = ""
    artifact.update(artifact_type=row["artifact_type"], source_ids=ids, metadata=metadata, data=data)
    return validate_artifact(artifact), links


def restore(db: Any, conn: Any, record: dict, *, native_id: str, previous: dict | None = None) -> dict:
    """Build a native create or update. The caller owns the version check and transaction."""
    validate_record(record, files=True)
    if record["deleted"]:
        if previous is None:
            raise ValueError("Unsupported native Studio snapshot")
        _require((record["v"] == 2) == (previous["artifact_type"] in FILE_TYPES))
        client = {"schemaVersion": 1, "id": native_id, **_client(previous), "removedFromStudio": True}
        version = {**previous.get("version_metadata", {}), "workspaceClient": client}
        return {"version_metadata": version, "review_state": "archived"}
    artifact = record["artifact"]
    links = _sources(db, conn, record["workspace_id"]) if artifact["source_ids"] else {}
    native = translate(artifact, links, to_wire=False)
    return restore_native(db, native, links, native_id=native_id, previous=previous)


def restore_native(db: Any, native: dict, links: dict, *, native_id: str, previous: dict | None = None) -> dict:
    """Apply validated passive fields without importing another revision's private handles."""
    row = previous or {}
    client = {"schemaVersion": 1, "id": native_id, **_client(row)}
    version = {**row.get("version_metadata", {}), "workspaceClient": client}
    fields = {key: native[key] for key in _TEXT_FIELDS}
    if "file" in native:
        fields.update(_file_fields(row, version, native["file"]))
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
