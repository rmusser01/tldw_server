"""Metadata probes for refusing unmanaged replacement of conversation preference state."""

import re

PREFERENCE_RESTORE_BLOCKED = "conversation_preference_restore_requires_offline_handoff"
SQLITE_PREFERENCE_PROBE = (
    "SELECT EXISTS (SELECT 1 FROM main.sqlite_master WHERE name = 'conversation_tool_preferences' COLLATE NOCASE)"
)
POSTGRES_PREFERENCE_PROBE_ARGS = (
    "-XAtqw", "-v", "ON_ERROR_STOP=1",
    "-c", "BEGIN READ ONLY",
    "-c", "SET LOCAL search_path = pg_catalog",
    "-c", """SELECT EXISTS (SELECT 1 FROM pg_catalog.pg_class
             WHERE pg_catalog.lower(relname COLLATE pg_catalog."C") = 'conversation_tool_preferences')""",
    "-c", "ROLLBACK",
)
_POSTGRES_PREFERENCE_RELATION = re.compile(
    r"(?<![a-z0-9_$])conversation_tool_preferences(?![a-z0-9_$])", re.ASCII | re.IGNORECASE
)
_POSTGRES_TOC_ENTRY = re.compile(r"^\d+;\s+\d+\s+\d+\s+(\S.*)$", re.ASCII)
_POSTGRES_RELATION_ENTRY = re.compile(
    r"^(?:(?:FOREIGN TABLE|TABLE|MATERIALIZED VIEW)(?: DATA)?|SEQUENCE(?: SET)?|VIEW|INDEX)\s+\S+\s+(\S+)\s+\S+$",
    re.ASCII,
)
# Indexes created by primary-key, unique, and exclusion constraints can appear only here.
_POSTGRES_CONSTRAINT_ENTRY = re.compile(r"^(?:(?:FK|CHECK) )?CONSTRAINT\s+\S+\s+\S+\s+(\S+)\s+\S+$", re.ASCII)
_POSTGRES_NONRELATION_PREFIXES = (
    "SCHEMA ", "DEFAULT ", "TRIGGER ", "RULE ", "POLICY ", "ROW SECURITY ", "SEQUENCE OWNED BY ", "COMMENT ", "ACL ",
)
_POSTGRES_EXTENSION_ENTRY = re.compile(r'^EXTENSION\s+-\s+("?)([a-z][a-z0-9_-]*)\1$', re.ASCII)
# Only the standard packages expected by the stock PostgreSQL and application images.
_SUPPORTED_POSTGRES_EXTENSIONS = frozenset({"plpgsql", "pgcrypto", "pg_trgm", "uuid-ossp", "vector"})


def postgres_archive_mentions_preferences(listing: str) -> bool | None:
    """Return protected state, or None if output is not a recognized TOC listing."""
    lines = listing.splitlines()
    entries = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith(";")]
    if not entries and "; Selected TOC Entries:" not in lines:
        return None
    for entry in entries:
        match = _POSTGRES_TOC_ENTRY.fullmatch(entry)
        if not match:
            return None
        item = match[1]
        if item.startswith("EXTENSION "):
            extension = _POSTGRES_EXTENSION_ENTRY.fullmatch(item)
            if not extension or extension[2] not in _SUPPORTED_POSTGRES_EXTENSIONS:
                return None
        if not _POSTGRES_PREFERENCE_RELATION.search(item):
            continue
        if named_object := _POSTGRES_RELATION_ENTRY.fullmatch(item) or _POSTGRES_CONSTRAINT_ENTRY.fullmatch(item):
            if _POSTGRES_PREFERENCE_RELATION.fullmatch(named_object[1].strip('"')):
                return True
        elif not item.startswith(_POSTGRES_NONRELATION_PREFIXES):
            # Don't treat an ambiguous object name or listing as clearance.
            return True
    return False
