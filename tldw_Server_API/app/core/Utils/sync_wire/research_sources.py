"""Portable order and selection of an owned workspace's Research associations."""

from uuid import UUID

FEATURE = "research_workspace_sources_v1"
ROUTE = "/api/v1/sync/research-workspace-sources"
MAX_SOURCES = 4096
MAX_PAGE_BYTES = 1 << 20


def canonical_id(value: object) -> str:
    if not isinstance(value, str) or len(value) != 36 or str(UUID(value)) != value:
        raise ValueError("Expected a canonical UUID")
    return value


def validate_record(record: dict) -> dict:
    if not isinstance(record, dict) or record.keys() != {"v", "sources", "selection"}:
        raise ValueError("Invalid Research source fields")
    rows = record["sources"]
    if type(record["v"]) is not int or record["v"] != 1 or not isinstance(rows, list) or len(rows) > MAX_SOURCES:
        raise ValueError("Invalid Research source version or count")
    ids, media = set(), set()
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"id", "media_id"}:
            raise ValueError("Invalid Research association fields")
        source, target = canonical_id(row["id"]), canonical_id(row["media_id"])
        if source in ids or target in media:
            raise ValueError("Repeated Research association or target")
        ids.add(source)
        media.add(target)
    selected = record["selection"]
    if selected is not None:
        if not isinstance(selected, list) or len(selected) > len(rows):
            raise ValueError("Invalid Research selection")
        subset = {canonical_id(source) for source in selected}
        if selected != [row["id"] for row in rows if row["id"] in subset]:
            raise ValueError("Selection must be a unique ordered subset")
    return record
