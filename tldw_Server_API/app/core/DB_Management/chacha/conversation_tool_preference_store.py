"""Committed revision reads for the proposed private tool preference slot."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tldw_Server_API.app.core.DB_Management.chacha.conversation_store import ConversationScopeRevision
from tldw_Server_API.app.core.DB_Management.chacha.conversation_tool_preference_schema import (
    MAX_TOOL_DISABLES_JSON,
    POSTGRES_PREFERENCE_GUARD_BODY,
    SQLITE_PREFERENCE_GUARDS,
    SQLITE_PREFERENCE_TABLE,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext

_SQLITE_READ = """
    SELECT p.revision, p.disabled_names_json
    FROM main.conversations AS c JOIN main.conversation_tool_preferences AS p
        ON p.conversation_id = c.id AND p.owner_id = c.client_id
           AND p.source_incarnation_id = c.source_incarnation_id
    WHERE c.id = ? AND c.client_id = ? AND NOT c.deleted AND c.scope_type = 'workspace'
      AND c.workspace_id = ? AND c.source_incarnation_id = ? AND CAST(c.scope_epoch AS TEXT) = ?
"""
_POSTGRES_READ = """
    SELECT p.revision, p.disabled_names_json
    FROM public.conversations AS c JOIN public.conversation_tool_preferences AS p
        ON p.conversation_id = c.id AND p.owner_id = c.client_id
           AND p.source_incarnation_id = c.source_incarnation_id
    WHERE c.id = ? AND c.client_id = ? AND NOT c.deleted AND c.scope_type = 'workspace'
      AND c.workspace_id = ? AND c.source_incarnation_id = ? AND CAST(c.scope_epoch AS TEXT) = ?
"""

_SQLITE_PARENT_GUARDS = (
    (
        "conversation_incarnation_input",
        """CREATE TRIGGER conversation_incarnation_input BEFORE INSERT ON conversations
            WHEN NEW.source_incarnation_id IS NOT NULL BEGIN
            SELECT RAISE(ABORT, 'conversation_incarnation_reserved'); END""",
    ),
    (
        "conversation_incarnation_create",
        """CREATE TRIGGER conversation_incarnation_create AFTER INSERT ON conversations BEGIN
            UPDATE conversations SET source_incarnation_id = lower(hex(randomblob(16))) WHERE id = NEW.id; END""",
    ),
    (
        "conversation_incarnation_immutable",
        """CREATE TRIGGER conversation_incarnation_immutable BEFORE UPDATE OF source_incarnation_id ON conversations
            WHEN OLD.source_incarnation_id IS NOT NULL AND NEW.source_incarnation_id IS NOT OLD.source_incarnation_id BEGIN
            SELECT RAISE(ABORT, 'conversation_incarnation_immutable'); END""",
    ),
    (
        "conversation_scope_epoch_advance",
        """CREATE TRIGGER conversation_scope_epoch_advance
           AFTER UPDATE OF scope_type, workspace_id, client_id, deleted ON conversations
           WHEN OLD.scope_type IS NOT NEW.scope_type OR OLD.workspace_id IS NOT NEW.workspace_id
             OR OLD.client_id IS NOT NEW.client_id OR OLD.deleted IS NOT NEW.deleted
           BEGIN
               UPDATE conversations SET scope_epoch = OLD.scope_epoch + 1 WHERE id = NEW.id;
           END""",
    ),
)
# Verify the existing V81/V90 (SQLite) and V85/V96 (PostgreSQL) parent
# proofs; future changes to those storage contracts must not be silently trusted.
_PG_CONVERSATION_INCARNATION_BODY = (
    "BEGIN IF TG_OP = 'INSERT' THEN NEW.source_incarnation_id := gen_random_uuid()::text; "
    "ELSIF NEW.source_incarnation_id IS DISTINCT FROM OLD.source_incarnation_id THEN "
    "RAISE EXCEPTION 'conversation_incarnation_immutable'; END IF; RETURN NEW; END;"
)
_PG_CONVERSATION_EPOCH_BODY = "BEGIN NEW.scope_epoch := OLD.scope_epoch + 1; RETURN NEW; END;"
# PostgreSQL's catalog form preserves the grouping of this predicate.
_PG_CONVERSATION_EPOCH_WHEN = (
    "(((old.scope_type IS DISTINCT FROM new.scope_type) OR (old.workspace_id IS DISTINCT FROM new.workspace_id) "
    "OR (old.client_id IS DISTINCT FROM new.client_id) OR (old.deleted IS DISTINCT FROM new.deleted)))"
)
_PG_OWNER_POLICY_EXPR = "(owner_id = current_setting('app.current_user_id'::text, true))"

_SQLITE_GUARD = """
    AND (p.disabled_names_json IS NULL OR (
        length(CAST(p.disabled_names_json AS BLOB)) <= CAST(? AS INTEGER) AND instr(p.disabled_names_json, char(0)) = 0
    ))
    AND EXISTS (
        SELECT 1 FROM main.sqlite_master
        WHERE type = 'table' AND name = 'conversation_tool_preferences' AND sql = ?
    )
    AND 4 = (
        SELECT count(*) FROM main.sqlite_master WHERE type = 'trigger' AND tbl_name = 'conversations'
          AND ((name = ? AND sql = ?) OR (name = ? AND sql = ?) OR (name = ? AND sql = ?) OR (name = ? AND sql = ?))
    )
    AND 3 = (
        SELECT count(*) FROM main.sqlite_master WHERE type = 'trigger' AND tbl_name = 'conversation_tool_preferences'
          AND ((name = ? AND sql = ?) OR (name = ? AND sql = ?) OR (name = ? AND sql = ?))
    )
"""
# Trigger masks 19, 23 and 31 are row-level BEFORE UPDATE, INSERT/UPDATE, and INSERT/UPDATE/DELETE.
_POSTGRES_GUARD = """
    AND (p.disabled_names_json IS NULL OR pg_catalog.octet_length(p.disabled_names_json) <= CAST(? AS INTEGER))
    AND pg_catalog.current_setting('app.current_user_id', true) = c.client_id
    AND 2 = (
        SELECT count(*) FROM pg_catalog.pg_trigger AS t
        JOIN pg_catalog.pg_proc AS f ON f.oid = t.tgfoid
        WHERE t.tgrelid = 'public.conversations'::pg_catalog.regclass
          AND t.tgenabled IN ('O', 'A') AND NOT t.tgisinternal AND t.tgnargs = 0
          AND f.pronamespace = 'public'::pg_catalog.regnamespace AND NOT f.prosecdef AND f.proconfig IS NULL
          AND (
            (t.tgname = 'conversation_incarnation_guard' AND f.proname = 'conversation_source_incarnation_guard'
             AND t.tgtype = 23 AND t.tgqual IS NULL
             AND pg_catalog.btrim(pg_catalog.regexp_replace(f.prosrc, '[[:space:]]+', ' ', 'g')) = ?
             AND ARRAY(SELECT a.attname::text FROM pg_catalog.pg_attribute AS a
                       WHERE a.attrelid = t.tgrelid AND a.attnum = ANY(t.tgattr::pg_catalog.int2[]))
                 = ARRAY['source_incarnation_id'])
            OR
            (t.tgname = 'conversation_scope_epoch_advance' AND f.proname = 'advance_conversation_scope_epoch'
             AND t.tgtype = 19 AND t.tgqual IS NOT NULL
             AND pg_catalog.btrim(pg_catalog.regexp_replace(f.prosrc, '[[:space:]]+', ' ', 'g')) = ?
             AND ARRAY(SELECT a.attname::text FROM pg_catalog.pg_attribute AS a
                       WHERE a.attrelid = t.tgrelid AND a.attnum = ANY(t.tgattr::pg_catalog.int2[]) ORDER BY a.attname::text)
                 = ARRAY['client_id', 'deleted', 'scope_type', 'workspace_id']
             AND pg_catalog.split_part(pg_catalog.split_part(pg_catalog.pg_get_triggerdef(t.oid),
                 ' WHEN ', 2), ' EXECUTE FUNCTION ', 1) = ?)
          )
    )
    AND EXISTS (
        SELECT 1 FROM pg_catalog.pg_policy AS policy
        WHERE policy.polrelid = 'public.conversation_tool_preferences'::pg_catalog.regclass
          AND policy.polname = 'conversation_tool_preferences_read_owner'
          AND policy.polcmd = 'r' AND policy.polpermissive AND policy.polroles = ARRAY[0::pg_catalog.oid]
          AND policy.polwithcheck IS NULL AND pg_catalog.pg_get_expr(policy.polqual, policy.polrelid) = ?
          AND NOT EXISTS (
              SELECT 1 FROM pg_catalog.pg_policy AS other
              WHERE other.polrelid = policy.polrelid AND other.oid <> policy.oid
          )
    )
    AND EXISTS (
        SELECT 1 FROM pg_catalog.pg_trigger AS t
        JOIN pg_catalog.pg_proc AS f ON f.oid = t.tgfoid
        JOIN pg_catalog.pg_class AS rel ON rel.oid = t.tgrelid
        WHERE rel.oid = 'public.conversation_tool_preferences'::pg_catalog.regclass
          AND rel.relkind = 'r' AND rel.relrowsecurity AND rel.relforcerowsecurity
          AND f.pronamespace = rel.relnamespace AND f.proname = 'guard_conversation_tool_preference_revision'
          AND NOT f.prosecdef AND f.prosrc = ?
          AND t.tgname = 'conversation_tool_preference_guard' AND t.tgenabled IN ('O', 'A')
          AND t.tgtype = 31 AND NOT t.tgisinternal AND t.tgnargs = 0 AND t.tgqual IS NULL
          AND pg_catalog.cardinality(t.tgattr::pg_catalog.int2[]) = 0
    )
"""


def read_owned_conversation_tool_preference(
    ctx: ChaChaContext, *, scope: ConversationScopeRevision,
) -> tuple[int, str | None] | None:
    """Read a ready slot for the verified owner and scope; never provision or update it."""
    if (
        type(scope) is not ConversationScopeRevision or not scope._is_well_formed()
        or scope.scope_type != "workspace" or scope.workspace_id is None or scope.owner_id != ctx.owner_user_id
    ):
        return None
    try:
        row = ctx.read_committed_revision_row(
            _SQLITE_READ,
            params=(scope.conversation_id, scope.owner_id, scope.workspace_id, scope.source_incarnation_id,
                    str(scope.scope_epoch)),
            owner_id=scope.owner_id,
            postgres_query=_POSTGRES_READ,
            postgres_guard=_POSTGRES_GUARD,
            postgres_guard_params=(
                str(MAX_TOOL_DISABLES_JSON), _PG_CONVERSATION_INCARNATION_BODY, _PG_CONVERSATION_EPOCH_BODY,
                _PG_CONVERSATION_EPOCH_WHEN, _PG_OWNER_POLICY_EXPR, POSTGRES_PREFERENCE_GUARD_BODY,
            ),
            sqlite_guard=_SQLITE_GUARD,
            sqlite_guard_params=(
                str(MAX_TOOL_DISABLES_JSON), SQLITE_PREFERENCE_TABLE,
                *(value for pair in (*_SQLITE_PARENT_GUARDS, *SQLITE_PREFERENCE_GUARDS) for value in pair),
            ),
        )
    except CharactersRAGDBError:
        return None
    if row is None:
        return None
    revision, payload = row["revision"], row["disabled_names_json"]
    if type(revision) is not int or revision < 1:
        return None
    if payload is not None:
        if type(payload) is not str or len(payload) > MAX_TOOL_DISABLES_JSON or "\0" in payload:
            return None
        if len(payload.encode("utf-8", errors="surrogatepass")) > MAX_TOOL_DISABLES_JSON:
            return None
    return revision, payload
