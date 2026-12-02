"""Versioned guards also used to verify unbound Workspace evidence."""

POSTGRES_V94_TOOL_BINDING_GUARD_BODY = """
BEGIN
    IF TG_OP = 'INSERT' THEN
        NEW.tool_policy_binding_revision := pg_catalog.replace(pg_catalog.gen_random_uuid()::text, '-', '');
    ELSIF OLD.id IS DISTINCT FROM NEW.id OR OLD.client_id IS DISTINCT FROM NEW.client_id
        OR OLD.deleted IS DISTINCT FROM NEW.deleted OR OLD.archived IS DISTINCT FROM NEW.archived
        OR OLD.native_chat_admission_closed IS DISTINCT FROM NEW.native_chat_admission_closed
        OR OLD.system_operation_state IS DISTINCT FROM NEW.system_operation_state
        OR OLD.tool_policy_profile_id IS DISTINCT FROM NEW.tool_policy_profile_id
        OR OLD.tool_policy_profile_eligibility_epoch IS DISTINCT FROM NEW.tool_policy_profile_eligibility_epoch
    THEN
        NEW.tool_policy_binding_revision := pg_catalog.replace(pg_catalog.gen_random_uuid()::text, '-', '');
    ELSE
        NEW.tool_policy_binding_revision := OLD.tool_policy_binding_revision;
    END IF;
    RETURN NEW;
END;
"""

SQLITE_V88_TOOL_BINDING_GUARDS = {
    "workspaces_tool_binding_revision_insert": """CREATE TRIGGER workspaces_tool_binding_revision_insert
       AFTER INSERT ON workspaces
       BEGIN
           UPDATE workspaces SET tool_policy_binding_revision = lower(hex(randomblob(16))) WHERE id = NEW.id;
       END""",
    "workspaces_tool_binding_revision_advance": """CREATE TRIGGER workspaces_tool_binding_revision_advance
       AFTER UPDATE OF id, client_id, deleted, archived, native_chat_admission_closed, system_operation_state,
         tool_policy_profile_id, tool_policy_profile_eligibility_epoch ON workspaces
       WHEN OLD.id IS NOT NEW.id OR OLD.client_id IS NOT NEW.client_id OR OLD.deleted IS NOT NEW.deleted
         OR OLD.archived IS NOT NEW.archived OR OLD.native_chat_admission_closed IS NOT NEW.native_chat_admission_closed
         OR OLD.system_operation_state IS NOT NEW.system_operation_state
         OR OLD.tool_policy_profile_id IS NOT NEW.tool_policy_profile_id
         OR OLD.tool_policy_profile_eligibility_epoch IS NOT NEW.tool_policy_profile_eligibility_epoch
       BEGIN
           UPDATE workspaces SET tool_policy_binding_revision = lower(hex(randomblob(16))) WHERE id = NEW.id;
       END""",
}
