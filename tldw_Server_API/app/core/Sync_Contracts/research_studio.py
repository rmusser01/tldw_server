"""Bounded, passive snapshots of saved Research Studio outputs."""

from copy import deepcopy
from uuid import UUID

from .owned_workspaces import encoded
from .owned_workspaces import fingerprint as fingerprint

FEATURE = "research_workspace_studio_v1"
ROUTE = "/api/v1/sync/research-workspace-studio"
MAX_BYTES = 4 * 1024 * 1024
MAX_ENTRIES = 4096
ARTIFACT_TYPES = ("summary", "report", "compare_sources", "flashcards", "quiz", "mindmap", "timeline", "data_table")
_FIELDS = {
    "artifact_type",
    "title",
    "content",
    "content_type",
    "preview_text",
    "summary",
    "source_ids",
    "metadata",
    "data",
}


def _check(ok: object) -> None:
    if not ok:
        raise ValueError("Invalid or unsupported Research Studio snapshot")


def _text(value: object, *, empty: bool = False, limit: int = MAX_BYTES) -> None:
    _check(isinstance(value, str) and len(value) <= limit and "\0" not in value and (empty or value.strip()))


def _uuid(value: str) -> None:
    _check(isinstance(value, str) and len(value) == 36 and str(UUID(value)) == value)


def _rows(value: object) -> list:
    if not isinstance(value, list) or len(value) > MAX_ENTRIES:
        raise ValueError("Invalid or unsupported Research Studio snapshot")
    return value


def _source_details(row: dict) -> None:
    _check(isinstance(row, dict) and row.keys() <= {"title", "sourceType", "label", "citationCount", "coverageNotes"})
    for key, value in row.items():
        if key == "citationCount":
            _check(type(value) is int and 0 <= value <= 2**31 - 1)
        else:
            _text(value, empty=True)


def _coverage(coverage: dict, refs: dict) -> None:
    groups = ("usableSources", "skippedSources", "truncatedSources")
    required = {"selectedSourceIds", "minimumUsableSourcesMet", *groups}
    _check(isinstance(coverage, dict) and required <= coverage.keys() <= required | {"sourceContextCharLimit"})
    _check(type(coverage["minimumUsableSourcesMet"]) is bool)
    selected = _rows(coverage["selectedSourceIds"])
    _check(all(isinstance(k, str) and k in refs for k in selected) and len(set(selected)) == len(selected))
    for group in groups:
        for entry in _rows(coverage[group]):
            allowed = {"sourceId", "mediaId", "title"}
            if group == "skippedSources":
                allowed.add("reason")
                _check(
                    isinstance(entry, dict)
                    and entry.get("reason") in ("missing_text", "unready", "context_limit", "unknown")
                )
            _check(isinstance(entry, dict) and entry.keys() <= allowed)
            key = entry.get("sourceId")
            _check(isinstance(key, str) and key in refs)
            if "title" in entry:
                _text(entry["title"], empty=True)
            if "mediaId" in entry:
                _check_media(entry["mediaId"], refs[key])
    if "sourceContextCharLimit" in coverage:
        limits = coverage["sourceContextCharLimit"]
        _check(
            isinstance(limits, dict)
            and limits.keys() == {"perSource", "total"}
            and all(type(v) is int and 0 <= v <= 2**53 - 1 for v in limits.values())
        )


def _check_media(value, expected):
    if expected is None:
        _check(type(value) is int and 0 < value <= 2**53 - 1)
    else:
        _check(value == expected)


def _data(kind: str, data: dict, refs: dict, portable: bool) -> None:
    allowed = {"sourceMediaIds"}
    if kind in ("quiz", "flashcards"):
        allowed.add("questions" if kind == "quiz" else "flashcards")
    if kind == "mindmap":
        allowed.add("mermaid")
    if kind == "data_table":
        allowed.add("table")
    _check(isinstance(data, dict) and data.keys() <= allowed)
    if "mermaid" in data:
        _text(data["mermaid"])
    if "table" in data:
        table = data["table"]
        _check(isinstance(table, dict) and table.keys() == {"headers", "rows"})
        headers = _rows(table["headers"])
        _check(headers)
        for name in headers:
            _text(name)
        rows = _rows(table["rows"])
        _check(rows)
        for cells in rows:
            _check(len(_rows(cells)) == len(headers))
            for cell in cells:
                _text(cell, empty=True)
    targets = set(refs.values())

    def media(value):
        _check(refs)
        if portable:
            _uuid(value)
            _check(value in targets)
        else:
            _check(type(value) is int and 0 < value <= 2**53 - 1)

    if "sourceMediaIds" in data:
        ids = _rows(data["sourceMediaIds"])
        for value in ids:
            media(value)
        _check(len(ids) == len(set(ids)))
    if "flashcards" in data:
        _check(_rows(data["flashcards"]))
        for card in data["flashcards"]:
            _check(isinstance(card, dict) and card.keys() == {"front", "back"})
            _text(card["front"])
            _text(card["back"])
    if "questions" in data:
        _check(_rows(data["questions"]))
        for q in data["questions"]:
            _check(
                isinstance(q, dict)
                and {"question", "answer"}
                <= q.keys()
                <= {"question", "answer", "options", "explanation", "sourceMediaId"}
            )
            _text(q["question"])
            _text(q["answer"])
            for option in _rows(q.get("options", [])):
                _text(option)
            if q.get("explanation") is not None:
                _text(q["explanation"], empty=True)
            if q.get("sourceMediaId") is not None:
                media(q["sourceMediaId"])


def validate_artifact(artifact: dict, *, portable: bool = False) -> dict:
    """Validate one complete native or portable output, including structured study data."""
    from .research_studio_files import FILE_TYPES, validate_file

    _check(isinstance(artifact, dict))
    kind = artifact.get("artifact_type")
    if not isinstance(kind, str):
        raise ValueError("Invalid or unsupported Research Studio snapshot")
    extended = kind in FILE_TYPES
    _check(artifact.keys() == (_FIELDS | {"file"} if extended else _FIELDS))
    content_types: tuple[str, ...] = ("text/markdown", "text/plain", "application/json")
    if extended:
        content_types += (validate_file(kind, artifact["file"])["mime_type"],)
    else:
        _check(kind in ARTIFACT_TYPES)
    _check(artifact["content_type"] in content_types)
    _text(artifact["title"], limit=1024)
    _text(artifact["content"], empty=extended)
    for key in ("preview_text", "summary"):
        if artifact[key] is not None:
            _text(artifact[key], empty=True)
    refs = {}
    for item in _rows(artifact["source_ids"]):
        if portable:
            _check(isinstance(item, dict) and item.keys() == {"id", "media_id"})
            _uuid(item["id"])
            _uuid(item["media_id"])
            key, value = item["id"], item["media_id"]
        else:
            _text(item, limit=1024)
            key, value = item, None
        _check(key not in refs)
        refs[key] = value
    if portable:
        _check(len(set(refs.values())) == len(refs))
    meta = artifact["metadata"]
    _check(isinstance(meta, dict) and meta.keys() <= {"sourceDetails", "sourceCoverage"})
    if "sourceDetails" in meta:
        details = _rows(meta["sourceDetails"])
        _check(len(details) == len(refs) and any(details))
        for row in details:
            _source_details(row)
    if "sourceCoverage" in meta:
        _coverage(meta["sourceCoverage"], refs)
    _data(kind, artifact["data"], refs, portable)
    _check(len(encoded(artifact)) <= MAX_BYTES)
    return artifact


def supports_history(artifact: dict) -> bool:
    """Keep editable JSON presentations on their embedded project timeline."""
    kind = artifact.get("artifact_type")
    if kind in ARTIFACT_TYPES:
        return True
    from .research_studio_files import FILE_TYPES

    if kind not in FILE_TYPES or not artifact.get("file"):
        return False
    return bool(kind != "slides" or artifact["file"]["mime_type"] != "application/json")


def originals(artifact: dict, history: list[dict]) -> list[dict]:
    """Order unique originals current-first, then by first use among prior snapshots."""
    from .research_studio_files import MAX_FILE_BYTES

    seen: dict[str, dict] = {}
    for item in (artifact, *history):
        descriptor = item["file"]
        previous = seen.setdefault(descriptor["sha256"], descriptor)
        _check(previous["size_bytes"] == descriptor["size_bytes"] and previous["mime_type"] == descriptor["mime_type"])
    _check(sum(d["size_bytes"] for d in seen.values()) <= 2 * MAX_FILE_BYTES)
    return list(seen.values())


def file_manifest(record: dict) -> dict:
    """Bind staged chunks to every descriptor while retaining single-file compatibility."""
    descriptors = originals(record["artifact"], record.get("history", []))
    return descriptors[0] if len(descriptors) == 1 else {"originals": descriptors}


def validate_history(artifact: dict, history: list[dict], *, portable: bool = False) -> None:
    """Apply current artifact rules to every saved state and bound the entire timeline."""
    validate_artifact(artifact, portable=portable)
    _rows(history)
    if not history:
        return
    _check(supports_history(artifact))
    previous = None
    for prior in history:
        validate_artifact(prior, portable=portable)
        _check(prior["artifact_type"] == artifact["artifact_type"] and supports_history(prior))
        _check(prior != previous)
        previous = prior
    _check(previous != artifact)
    # Reserve the fixed-size workspace envelope before committing a local save.
    record = {
        "v": 2 if "file" in artifact else 1,
        "workspace_id": "0" * 36,
        "deleted": False,
        "artifact": artifact,
        "history": history,
    }
    _check(len(encoded(record)) <= MAX_BYTES)
    if "file" in artifact:
        originals(artifact, history)


def validate_record(record: dict, *, files: bool = False) -> dict:
    """Redact a removed item. Keep prior states on the same live output only."""
    required = {"v", "workspace_id", "deleted", "artifact"}
    _check(isinstance(record, dict) and required <= record.keys() <= required | {"history"})
    _check(
        type(record["v"]) is int
        and (record["v"] == 1 or (files and record["v"] == 2))
        and type(record["deleted"]) is bool
    )
    _uuid(record["workspace_id"])
    if record["deleted"]:
        _check(record["artifact"] is None and "history" not in record)
    else:
        _check("history" not in record or record["history"])
        validate_history(record["artifact"], record.get("history", []), portable=True)
        _check(("file" in record["artifact"]) == (record["v"] == 2))
    _check(len(encoded(record)) <= MAX_BYTES)
    return record


def translate(artifact: dict, links: dict[str, tuple[int, str, str]], *, to_wire: bool) -> dict:
    """Translate nested references only through exact, acknowledged association and Media pairs."""
    result = deepcopy(validate_artifact(artifact, portable=not to_wire))
    pairs = {(a, m): (key, media) for key, (media, a, m) in links.items()}
    _check(len(pairs) == len(links))
    sources: dict[str, tuple[str, int | str]] = {}
    media_ids: dict[str | int, str | int] = {}
    targets: list[str | dict[str, str]] = []
    try:
        for ref in result["source_ids"]:
            if to_wire:
                media, assoc, uid = links[ref]
                targets.append({"id": assoc, "media_id": uid})
                sources[ref] = assoc, media
                media_ids[media] = uid
            else:
                key, media = pairs[ref["id"], ref["media_id"]]
                targets.append(key)
                sources[ref["id"]] = key, ref["media_id"]
                media_ids[ref["media_id"]] = media
        result["source_ids"] = targets
        data = result["data"]
        if "sourceMediaIds" in data:
            data["sourceMediaIds"] = [media_ids[i] for i in data["sourceMediaIds"]]
        for question in data.get("questions", []):
            if question.get("sourceMediaId") is not None:
                question["sourceMediaId"] = media_ids[question["sourceMediaId"]]
        if coverage := result["metadata"].get("sourceCoverage"):
            coverage["selectedSourceIds"] = [sources[k][0] for k in coverage["selectedSourceIds"]]
            for key in ("usableSources", "skippedSources", "truncatedSources"):
                for row in coverage[key]:
                    row["sourceId"], expected = sources[row["sourceId"]]
                    if "mediaId" in row:
                        _check(row["mediaId"] == expected)
                        row["mediaId"] = media_ids[expected]
    except KeyError:
        raise ValueError("Studio source needs synchronization") from None
    return validate_artifact(result, portable=to_wire)
