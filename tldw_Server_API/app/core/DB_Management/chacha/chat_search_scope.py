"""Shared conversation predicates for native title and message search."""

import json


def chat_scope_filters(
    *, postgres: bool, conversation_ids: set[str] | None, character_ids: set[int] | None
) -> tuple[list[str], list[str]]:
    """Bind each allowed set once, including empty sets that match nothing."""
    clauses: list[str] = []
    params: list[str] = []
    if conversation_ids is not None:
        clauses.append(
            "c.id IN (SELECT jsonb_array_elements_text(CAST(? AS JSONB)))"
            if postgres
            else "c.id IN (SELECT value FROM json_each(?))"
        )
        params.append(json.dumps(sorted(conversation_ids)))
    if character_ids is not None:
        clauses.append(
            "c.character_id IN (SELECT CAST(jsonb_array_elements_text(CAST(? AS JSONB)) AS BIGINT))"
            if postgres
            else "c.character_id IN (SELECT value FROM json_each(?))"
        )
        params.append(json.dumps(sorted(character_ids)))
    return clauses, params
