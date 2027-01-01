"""Shared identity rules for live character memories and new chat snapshots."""

from __future__ import annotations

CHARACTER_MEMORY_PROFILE_FILTER = """
    persona_id IN (
        SELECT id FROM persona_profiles
        WHERE user_id = ? AND deleted = FALSE
          AND (origin_character_id IS NULL OR origin_character_id = ?)
          AND (character_card_id IS NULL OR character_card_id = ?)
          AND substr(id, 1, 5) = 'char:' AND length(id) > 5
          AND ltrim(substr(id, 6), '0') = ?
    )
"""

# The same owner-scoped subquery is used for new roleplay snapshots and live recall.
CHARACTER_MEMORY_SNAPSHOT_QUERY = " ".join(
    (
        "SELECT id, memory_type, content, source_conversation_id, salience, last_modified, version",
        "FROM persona_memory_entries WHERE user_id = ? AND",
        CHARACTER_MEMORY_PROFILE_FILTER,
        "AND archived = FALSE AND deleted = FALSE ORDER BY last_modified DESC, id ASC LIMIT 200",
    )
)


def character_memory_profile_params(user_id: str, persona_id: str) -> tuple[str, int, int, str]:
    """Match an owner's canonical and zero-padded profiles before ordering or pagination.

    Match the complete suffix as text. Casting a stored ID to an integer would
    accept partial matches in SQLite and raise on malformed IDs in PostgreSQL.
    Existing profiles and their other dependent records stay untouched.
    """
    if not persona_id.startswith("char:"):
        raise ValueError("Character memory requires a character profile")
    card_id = int(persona_id[5:])
    return (user_id, card_id, card_id, str(card_id).lstrip("0"))
