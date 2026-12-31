"""Owner-only PostgreSQL policies installed under the ChaCha schema lock."""

from typing import Any

from ..backends.base import DatabaseError

CLIENT_TABLES = (
    "chat_grammars",
    "manuscript_ai_analyses",
    "manuscript_annotations",
    "manuscript_chapters",
    "manuscript_character_relationships",
    "manuscript_characters",
    "manuscript_citations",
    "manuscript_parts",
    "manuscript_plot_events",
    "manuscript_plot_holes",
    "manuscript_plot_lines",
    "manuscript_projects",
    "manuscript_scene_characters",
    "manuscript_scene_world_info",
    "manuscript_scenes",
    "manuscript_versions",
    "manuscript_world_info",
    "prompt_presets",
    "quiz_attempts",
    "quiz_questions",
    "quiz_remediation_conversions",
    "quizzes",
    "study_assistant_messages",
    "study_assistant_threads",
    "suggestion_generation_links",
    "suggestion_snapshots",
    "writing_wordclouds",
)
USER_TABLES = (
    "chat_macro_registry",
    "chat_macro_runs",
    "chat_macro_settings",
    "chatbook_daily_usage",
    "chatbook_dispatches",
    "chatbook_sync_leases",
    "persona_buddies",
    "persona_exemplars",
    "persona_live_voice_events",
    "persona_live_voice_session_summaries",
    "persona_memory_entries",
    "persona_policy_rules",
    "persona_profiles",
    "persona_scope_rules",
    "persona_sessions",
    "persona_setup_events",
    "persona_visual_assets",
    "persona_visual_candidates",
    "persona_visual_library_items",
    "persona_visual_packs",
    "voice_command_events",
    "voice_commands",
    "voice_sessions",
)
# These rows belong to the workspace. Actor IDs are audit metadata and must
# never confer access by themselves.
WORKSPACE_TABLES = ("workspace_operations", "workspace_runtime_bindings", "workspace_activity_events")
# pg_rls_policies.build_workspace_execution_rls_sql also publishes these two and
# requires the actor as well. Permissive policies are ORed, so there must be one.
_WORKSPACE_ACTORS = {"workspace_operations": "user_id", "workspace_runtime_bindings": "client_id"}
PRIVATE_TABLES = CLIENT_TABLES + USER_TABLES + WORKSPACE_TABLES + ("flashcard_keywords",)

_PERSONA_SETUP_DDL = (
    """
    CREATE TABLE IF NOT EXISTS persona_setup_events(
      id BIGSERIAL PRIMARY KEY,
      event_id TEXT NOT NULL UNIQUE,
      user_id BIGINT NOT NULL,
      persona_id TEXT NOT NULL,
      run_id TEXT NOT NULL,
      event_type TEXT NOT NULL,
      event_key TEXT,
      step TEXT,
      completion_type TEXT,
      detour_source TEXT,
      action_target TEXT,
      metadata_json TEXT,
      created_at TEXT NOT NULL
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_persona_setup_events_event_key
    ON persona_setup_events(user_id, persona_id, run_id, event_key)
    WHERE event_key IS NOT NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_persona_setup_events_persona_created
    ON persona_setup_events(user_id, persona_id, created_at, id)
    """,
)

_CHATBOOK_ADMISSION_DDL = (
    """
    CREATE TABLE IF NOT EXISTS chatbook_daily_usage (
        user_id TEXT PRIMARY KEY,
        usage_day TEXT NOT NULL,
        exports BIGINT NOT NULL,
        imports BIGINT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS chatbook_sync_leases (
        user_id TEXT NOT NULL,
        lease_id TEXT NOT NULL,
        expires_at DOUBLE PRECISION NOT NULL,
        PRIMARY KEY (user_id, lease_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS chatbook_dispatches (
        user_id TEXT NOT NULL,
        job_id TEXT NOT NULL,
        source_uuid TEXT NOT NULL,
        operation TEXT NOT NULL,
        usage_day TEXT NOT NULL,
        check_after DOUBLE PRECISION NOT NULL,
        PRIMARY KEY (user_id, job_id)
    )
    """,
)

_OWNER = "NULLIF(current_setting('app.current_user_id', true), '')"
_PARENTS = {
    **dict.fromkeys(WORKSPACE_TABLES, (("workspaces", "workspace_id"),)),
    "flashcard_keywords": (("flashcards", "card_id"), ("chacha_keywords", "keyword_id")),
    "quiz_questions": (("quizzes", "quiz_id"),),
    "quiz_attempts": (("quizzes", "quiz_id"),),
    "quiz_remediation_conversions": (
        ("quizzes", "quiz_id"),
        ("quiz_attempts", "attempt_id"),
        ("quiz_questions", "question_id"),
    ),
    "study_assistant_messages": (("study_assistant_threads", "thread_id"),),
    "suggestion_generation_links": (("suggestion_snapshots", "snapshot_id"),),
    "manuscript_versions": (("manuscript_projects", "project_id"),),
}


def _policy(table: str) -> str:
    """Name the sole policy allowed on a private table."""
    return f"{table}_tenant_isolation" if table in _WORKSPACE_ACTORS else "private_owner"


def _predicate(table: str) -> str:
    """Constrain both the row and its required parents."""
    if table in _WORKSPACE_ACTORS:
        # Must stay equal to build_workspace_execution_rls_sql, which migrations replay.
        owner = "current_setting('app.current_user_id', true)"
        return (
            f"{_WORKSPACE_ACTORS[table]} = {owner} AND EXISTS ("  # nosec B608
            f"SELECT 1 FROM public.workspaces AS workspace WHERE workspace.id = {table}.workspace_id "
            f"AND workspace.client_id = {owner})"
        )
    clauses = []
    if table in CLIENT_TABLES:
        clauses.append(f"client_id = {_OWNER}")
    elif table in USER_TABLES:
        clauses.append(f"user_id::text = {_OWNER}")
    for parent, key in _PARENTS.get(table, ()):
        # Identifiers come exclusively from the schema constants above.
        clauses.append(
            f"EXISTS (SELECT 1 FROM public.{parent} p "  # nosec B608
            f"WHERE p.id = {table}.{key} AND p.client_id = {_OWNER})"
        )
    return " AND ".join(clauses)


def _ready(ctx: Any, conn: Any) -> bool:
    """Check the live expressions, flags and complete policy set, including drift."""
    rows = ctx.backend.execute(
        """
        SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity, p.polname, p.polcmd,
               p.polpermissive, p.polroles = ARRAY[0::oid] AS public_role,
               pg_get_expr(p.polqual,c.oid) AS read_rule,
               pg_get_expr(p.polwithcheck,c.oid) AS write_rule
        FROM pg_class c LEFT JOIN pg_policy p ON p.polrelid=c.oid
        WHERE c.relnamespace='public'::regnamespace AND c.relname = ANY(%s)
        """,
        (list(PRIVATE_TABLES),),
        connection=conn,
    ).rows
    if len(rows) != len(PRIVATE_TABLES) or {row["relname"] for row in rows} != set(PRIVATE_TABLES):
        return False
    normalize = ctx.normalize_postgres_catalog_expression
    for row in rows:
        expected = normalize(_predicate(row["relname"]).replace("public.", ""))
        if not (
            row["relrowsecurity"]
            and row["relforcerowsecurity"]
            and row["polname"] == _policy(row["relname"])
            and row["polcmd"] == "*"
            and row["polpermissive"]
            and row["public_role"]
            and normalize(row["read_rule"]) == expected
            and normalize(row["write_rule"]) == expected
        ):
            return False
    return True


def _install(ctx: Any, conn: Any, table: str) -> None:
    """Install a single all-commands policy on a fixed schema table."""
    rule = _predicate(table)
    ctx.backend.execute(f"ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY", connection=conn)
    ctx.backend.execute(f"ALTER TABLE public.{table} FORCE ROW LEVEL SECURITY", connection=conn)
    ctx.backend.execute(f"DROP POLICY IF EXISTS {_policy(table)} ON public.{table}", connection=conn)
    if table in _WORKSPACE_ACTORS:
        ddl = f"CREATE POLICY {_policy(table)} ON public.{table} USING ({rule}) WITH CHECK ({rule})"
    else:
        # A literal name lets rls_coverage_ratchet.py see these policies.
        ddl = f"CREATE POLICY private_owner ON public.{table} USING ({rule}) WITH CHECK ({rule})"
    ctx.backend.execute(ddl, connection=conn)


def ensure_private_scope(ctx: Any, conn: Any, *, migrate: bool) -> bool:
    """Only the migration owner may publish or repair protected schema."""
    if _ready(ctx, conn):
        return True
    if not migrate:
        return False
    from .manuscript_version_schema import install_manuscript_versions

    # These normally follow the versioned schema. Create them first so that
    # they are never visible without a policy.
    install_manuscript_versions(lambda statement: ctx.backend.execute(statement, connection=conn), postgres=True)
    ctx.db.ensure_chat_grammars_table(connection=conn)
    ctx.db.persona_state_store._ensure_persona_live_voice_session_summaries_table(connection=conn)
    for statement in _PERSONA_SETUP_DDL:
        ctx.backend.execute(statement, connection=conn)
    for statement in _CHATBOOK_ADMISSION_DDL:
        ctx.backend.execute(statement, connection=conn)
    for table in CLIENT_TABLES:
        _install(ctx, conn, table)
    for table in USER_TABLES:
        _install(ctx, conn, table)
    for table in WORKSPACE_TABLES:
        _install(ctx, conn, table)
    _install(ctx, conn, "flashcard_keywords")
    if not _ready(ctx, conn):
        raise DatabaseError("Private records require verified PostgreSQL owner policies")
    return True
