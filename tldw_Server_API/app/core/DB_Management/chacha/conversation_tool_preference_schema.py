"""Unregistered schema for proving private conversation preference revisions.

No bootstrap invokes these statements. Install only in the disposable contract
tests until the persistence and provisioner are separately reviewed.
"""

MAX_TOOL_DISABLES_JSON = 512

SQLITE_PREFERENCE_TABLE = f"""CREATE TABLE conversation_tool_preferences (
    conversation_id TEXT PRIMARY KEY NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
    owner_id TEXT NOT NULL,
    source_incarnation_id TEXT NOT NULL,
    revision INTEGER NOT NULL CHECK (typeof(revision) = 'integer' AND revision > 0),
    disabled_names_json TEXT CHECK (
        disabled_names_json IS NULL OR
        (typeof(disabled_names_json) = 'text' AND instr(disabled_names_json, char(0)) = 0
         AND length(CAST(disabled_names_json AS BLOB)) <= {MAX_TOOL_DISABLES_JSON})
    )
) WITHOUT ROWID"""

SQLITE_PREFERENCE_GUARDS = (
    (
        "conversation_tool_preference_insert",
        """CREATE TRIGGER conversation_tool_preference_insert
BEFORE INSERT ON conversation_tool_preferences
WHEN NEW.revision IS NOT 1
 OR EXISTS (SELECT 1 FROM conversation_tool_preferences WHERE conversation_id = NEW.conversation_id)
 OR NOT EXISTS (
    SELECT 1 FROM conversations
    WHERE id = NEW.conversation_id AND client_id = NEW.owner_id
      AND source_incarnation_id = NEW.source_incarnation_id AND scope_type = 'workspace' AND NOT deleted
 )
BEGIN
    SELECT RAISE(ABORT, 'Invalid conversation tool preference insert');
END""",
    ),
    (
        "conversation_tool_preference_update",
        """CREATE TRIGGER conversation_tool_preference_update
BEFORE UPDATE ON conversation_tool_preferences
WHEN NEW.conversation_id IS NOT OLD.conversation_id OR NEW.owner_id IS NOT OLD.owner_id
 OR NEW.source_incarnation_id IS NOT OLD.source_incarnation_id OR NEW.revision IS NOT OLD.revision + 1
BEGIN
    SELECT RAISE(ABORT, 'Invalid conversation tool preference revision');
END""",
    ),
    (
        "conversation_tool_preference_delete",
        """CREATE TRIGGER conversation_tool_preference_delete
BEFORE DELETE ON conversation_tool_preferences
WHEN EXISTS (SELECT 1 FROM conversations WHERE id = OLD.conversation_id)
BEGIN
    SELECT RAISE(ABORT, 'Reset must retain the conversation tool preference row');
END""",
    ),
)

POSTGRES_PREFERENCE_GUARD_BODY = """
BEGIN
    IF TG_OP = 'DELETE' THEN
        IF EXISTS (SELECT 1 FROM public.conversations WHERE id = OLD.conversation_id) THEN
            RAISE EXCEPTION 'Reset must retain the conversation tool preference row' USING ERRCODE = '23514';
        END IF;
        RETURN OLD;
    ELSIF TG_OP = 'INSERT' THEN
        IF NEW.revision IS DISTINCT FROM 1 OR NOT EXISTS (
            SELECT 1 FROM public.conversations
            WHERE id = NEW.conversation_id AND client_id = NEW.owner_id
              AND source_incarnation_id = NEW.source_incarnation_id AND scope_type = 'workspace' AND NOT deleted
        ) THEN
            RAISE EXCEPTION 'Invalid conversation tool preference insert' USING ERRCODE = '23514';
        END IF;
    ELSIF NEW.conversation_id IS DISTINCT FROM OLD.conversation_id
       OR NEW.owner_id IS DISTINCT FROM OLD.owner_id
       OR NEW.source_incarnation_id IS DISTINCT FROM OLD.source_incarnation_id
       OR NEW.revision IS DISTINCT FROM OLD.revision + 1 THEN
        RAISE EXCEPTION 'Invalid conversation tool preference revision' USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END;
"""


def conversation_tool_preference_schema(*, postgres: bool) -> tuple[str, ...]:
    """Return the proposed storage and revision guards without executing any of them."""
    if not postgres:
        return (SQLITE_PREFERENCE_TABLE, *(ddl for _, ddl in SQLITE_PREFERENCE_GUARDS))
    return (
        f"""CREATE TABLE public.conversation_tool_preferences (
            conversation_id TEXT PRIMARY KEY REFERENCES public.conversations (id) ON DELETE CASCADE,
            owner_id TEXT NOT NULL,
            source_incarnation_id TEXT NOT NULL,
            revision BIGINT NOT NULL CHECK (revision > 0),
            disabled_names_json TEXT CHECK (pg_catalog.octet_length(disabled_names_json) <= {MAX_TOOL_DISABLES_JSON})
        )""",
        "ALTER TABLE public.conversation_tool_preferences ENABLE ROW LEVEL SECURITY",
        "ALTER TABLE public.conversation_tool_preferences FORCE ROW LEVEL SECURITY",
        """CREATE POLICY conversation_tool_preferences_read_owner ON public.conversation_tool_preferences
           FOR SELECT USING (owner_id = pg_catalog.current_setting('app.current_user_id', true))""",
        "CREATE FUNCTION public.guard_conversation_tool_preference_revision() RETURNS trigger LANGUAGE plpgsql "
        f"AS $${POSTGRES_PREFERENCE_GUARD_BODY}$$",
        """CREATE TRIGGER conversation_tool_preference_guard
           BEFORE INSERT OR UPDATE OR DELETE ON public.conversation_tool_preferences
           FOR EACH ROW EXECUTE FUNCTION public.guard_conversation_tool_preference_revision()""",
    )
