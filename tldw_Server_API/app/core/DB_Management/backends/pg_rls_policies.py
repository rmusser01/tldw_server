"""
Helpers to apply Postgres RLS policies for per-tenant isolation (Prompt Studio & ChaChaNotes).

Usage (programmatic):
  from .pg_rls_policies import ensure_prompt_studio_rls
  ensure_prompt_studio_rls(backend)  # idempotent

This module builds and applies SQL similar to Docs/Deployment/Database/postgres-rls-policies.sql.
"""
from __future__ import annotations

import contextlib
import re

try:
    from .base import DatabaseBackend, DatabaseError
except Exception:  # pragma: no cover
    DatabaseBackend = object  # type: ignore
    class DatabaseError(Exception): ...  # type: ignore


QUICK_INGEST_PLAN_TABLES = ("quick_ingest_plans", "quick_ingest_plan_sources", "quick_ingest_plan_attempts")
COLLECTIONS_LEDGER_OWNER = "user_id = NULLIF(current_setting('app.current_user_id'::text, true), ''::text)"
QUICK_INGEST_PLAN_OWNER = COLLECTIONS_LEDGER_OWNER


def build_quick_ingest_plan_rls_sql() -> list[str]:
    """Bind every plan ledger to its authenticated owner in the Collections migration transaction."""
    statements: list[str] = []
    for table in QUICK_INGEST_PLAN_TABLES:
        statements.extend((
            f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;",
            f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY;",
            f"DROP POLICY IF EXISTS quick_ingest_owner ON {table};",
            f"CREATE POLICY quick_ingest_owner ON {table} "
            f"USING ({COLLECTIONS_LEDGER_OWNER}) WITH CHECK ({COLLECTIONS_LEDGER_OWNER});",
        ))
    return statements


OWNED_EPHEMERAL_COLLECTION_OWNER = "user_id = NULLIF(current_setting('app.current_user_id'::text, true), ''::text)"


def build_owned_ephemeral_collections_rls_sql() -> list[str]:
    """Bind shared PostgreSQL ephemeral collection ownership rows to their authenticated owner."""
    return [
        "ALTER TABLE owned_ephemeral_collections ENABLE ROW LEVEL SECURITY;",
        "ALTER TABLE owned_ephemeral_collections FORCE ROW LEVEL SECURITY;",
        "DROP POLICY IF EXISTS owned_ephemeral_collections_owner ON owned_ephemeral_collections;",
        "CREATE POLICY owned_ephemeral_collections_owner ON owned_ephemeral_collections "
        f"USING ({OWNED_EPHEMERAL_COLLECTION_OWNER}) "
        f"WITH CHECK ({OWNED_EPHEMERAL_COLLECTION_OWNER});",
    ]


COLLECTIONS_OWNER_TABLES = (
    "personal_collection_versions",
    "personal_collections", "personal_collection_creations", "personal_collection_devices", "personal_collection_receipts",
    "file_artifact_export_cleanup", "reading_import_receipts", "removed_presentation_renders",
    "audio_studio_section_audio",
    "audio_studio_section_audio_stages",
    "audio_studio_section_source_pins",
    "audio_studio_ready_export_attempts",
    "reading_bookmark_devices", "reading_bookmark_items", "reading_bookmark_receipts",
    "reading_content_devices", "reading_content_items", "reading_content_receipts",
    "watchlist_output_versions",
)


def build_collections_owner_rls_sql() -> list[str]:
    """Bind Collections ledgers to their owner in the migration transaction."""
    statements: list[str] = []
    for table in COLLECTIONS_OWNER_TABLES:
        statements.extend((
            f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;",
            f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY;",
            f"DROP POLICY IF EXISTS collections_owner ON {table};",
            f"CREATE POLICY collections_owner ON {table} "
            f"USING ({COLLECTIONS_LEDGER_OWNER}) WITH CHECK ({COLLECTIONS_LEDGER_OWNER});",
        ))
    return statements


def build_prompt_studio_rls_sql() -> list[str]:
    stmts: list[str] = []

    def add(sql: str) -> None:
        stmts.append(sql.strip())

    # Projects
    add("ALTER TABLE IF EXISTS prompt_studio_projects ENABLE ROW LEVEL SECURITY;")
    add("ALTER TABLE IF EXISTS prompt_studio_projects FORCE ROW LEVEL SECURITY;")
    add("DROP POLICY IF EXISTS ps_projects_tenant_isolation ON prompt_studio_projects;")
    add(
        """
        CREATE POLICY ps_projects_tenant_isolation ON prompt_studio_projects
          USING (user_id = current_setting('app.current_user_id', true));
        """
    )
    # Prompts
    add("ALTER TABLE IF EXISTS prompt_studio_prompts ENABLE ROW LEVEL SECURITY;")
    add("ALTER TABLE IF EXISTS prompt_studio_prompts FORCE ROW LEVEL SECURITY;")
    add("DROP POLICY IF EXISTS ps_prompts_tenant_isolation ON prompt_studio_prompts;")
    add(
        """
        CREATE POLICY ps_prompts_tenant_isolation ON prompt_studio_prompts
          USING (
            EXISTS (
              SELECT 1 FROM prompt_studio_projects p
              WHERE p.id = prompt_studio_prompts.project_id
                AND p.user_id = current_setting('app.current_user_id', true)
            )
          );
        """
    )
    # Signatures
    add("ALTER TABLE IF EXISTS prompt_studio_signatures ENABLE ROW LEVEL SECURITY;")
    add("ALTER TABLE IF EXISTS prompt_studio_signatures FORCE ROW LEVEL SECURITY;")
    add("DROP POLICY IF EXISTS ps_signatures_tenant_isolation ON prompt_studio_signatures;")
    add(
        """
        CREATE POLICY ps_signatures_tenant_isolation ON prompt_studio_signatures
          USING (
            EXISTS (
              SELECT 1 FROM prompt_studio_projects p
              WHERE p.id = prompt_studio_signatures.project_id
                AND p.user_id = current_setting('app.current_user_id', true)
            )
          );
        """
    )
    # Test cases
    add("ALTER TABLE IF EXISTS prompt_studio_test_cases ENABLE ROW LEVEL SECURITY;")
    add("ALTER TABLE IF EXISTS prompt_studio_test_cases FORCE ROW LEVEL SECURITY;")
    add("DROP POLICY IF EXISTS ps_test_cases_tenant_isolation ON prompt_studio_test_cases;")
    add(
        """
        CREATE POLICY ps_test_cases_tenant_isolation ON prompt_studio_test_cases
          USING (
            EXISTS (
              SELECT 1 FROM prompt_studio_projects p
              WHERE p.id = prompt_studio_test_cases.project_id
                AND p.user_id = current_setting('app.current_user_id', true)
            )
          );
        """
    )
    # Test runs
    add("ALTER TABLE IF EXISTS prompt_studio_test_runs ENABLE ROW LEVEL SECURITY;")
    add("ALTER TABLE IF EXISTS prompt_studio_test_runs FORCE ROW LEVEL SECURITY;")
    add("DROP POLICY IF EXISTS ps_test_runs_tenant_isolation ON prompt_studio_test_runs;")
    add(
        """
        CREATE POLICY ps_test_runs_tenant_isolation ON prompt_studio_test_runs
          USING (
            EXISTS (
              SELECT 1 FROM prompt_studio_projects p
              WHERE p.id = prompt_studio_test_runs.project_id
                AND p.user_id = current_setting('app.current_user_id', true)
            )
          );
        """
    )
    # Evaluations
    add("ALTER TABLE IF EXISTS prompt_studio_evaluations ENABLE ROW LEVEL SECURITY;")
    add("ALTER TABLE IF EXISTS prompt_studio_evaluations FORCE ROW LEVEL SECURITY;")
    add("DROP POLICY IF EXISTS ps_evals_tenant_isolation ON prompt_studio_evaluations;")
    add(
        """
        CREATE POLICY ps_evals_tenant_isolation ON prompt_studio_evaluations
          USING (
            EXISTS (
              SELECT 1 FROM prompt_studio_projects p
              WHERE p.id = prompt_studio_evaluations.project_id
                AND p.user_id = current_setting('app.current_user_id', true)
            )
          );
        """
    )
    # Optimizations
    add("ALTER TABLE IF EXISTS prompt_studio_optimizations ENABLE ROW LEVEL SECURITY;")
    add("ALTER TABLE IF EXISTS prompt_studio_optimizations FORCE ROW LEVEL SECURITY;")
    add("DROP POLICY IF EXISTS ps_opts_tenant_isolation ON prompt_studio_optimizations;")
    add(
        """
        CREATE POLICY ps_opts_tenant_isolation ON prompt_studio_optimizations
          USING (
            EXISTS (
              SELECT 1 FROM prompt_studio_projects p
              WHERE p.id = prompt_studio_optimizations.project_id
                AND p.user_id = current_setting('app.current_user_id', true)
            )
          );
        """
    )
    # Optimization iterations
    add("ALTER TABLE IF EXISTS prompt_studio_optimization_iterations ENABLE ROW LEVEL SECURITY;")
    add("ALTER TABLE IF EXISTS prompt_studio_optimization_iterations FORCE ROW LEVEL SECURITY;")
    add("DROP POLICY IF EXISTS ps_iter_tenant_isolation ON prompt_studio_optimization_iterations;")
    add(
        """
        CREATE POLICY ps_iter_tenant_isolation ON prompt_studio_optimization_iterations
          USING (
            EXISTS (
              SELECT 1
              FROM prompt_studio_optimizations o
              JOIN prompt_studio_projects p ON p.id = o.project_id
              WHERE o.id = prompt_studio_optimization_iterations.optimization_id
                AND p.user_id = current_setting('app.current_user_id', true)
            )
          );
        """
    )
    # Job queue
    add("ALTER TABLE IF EXISTS prompt_studio_job_queue ENABLE ROW LEVEL SECURITY;")
    add("ALTER TABLE IF EXISTS prompt_studio_job_queue FORCE ROW LEVEL SECURITY;")
    add("DROP POLICY IF EXISTS ps_jobq_tenant_isolation ON prompt_studio_job_queue;")
    add(
        """
        CREATE POLICY ps_jobq_tenant_isolation ON prompt_studio_job_queue
          USING (
            (client_id = current_setting('app.current_user_id', true))
            OR EXISTS (
              SELECT 1 FROM prompt_studio_projects p
              WHERE p.id = prompt_studio_job_queue.project_id
                AND p.user_id = current_setting('app.current_user_id', true)
            )
          );
        """
    )
    # Idempotency (own + NULL scope)
    add("ALTER TABLE IF EXISTS prompt_studio_idempotency ENABLE ROW LEVEL SECURITY;")
    add("ALTER TABLE IF EXISTS prompt_studio_idempotency FORCE ROW LEVEL SECURITY;")
    add("DROP POLICY IF EXISTS ps_idem_tenant_isolation ON prompt_studio_idempotency;")
    add(
        """
        CREATE POLICY ps_idem_tenant_isolation ON prompt_studio_idempotency
          USING (
            user_id = current_setting('app.current_user_id', true)
          )
          WITH CHECK (
            user_id = current_setting('app.current_user_id', true)
          );
        """
    )
    return stmts


def build_source_review_rls_sql() -> list[str]:
    """Build tenant policies for source-review plans and occurrences."""
    return [
        """
        DO $source_review_plans_rls$
        BEGIN
          IF to_regclass('source_review_plans') IS NULL THEN
            RETURN;
          END IF;
          EXECUTE 'ALTER TABLE IF EXISTS source_review_plans ENABLE ROW LEVEL SECURITY';
          EXECUTE 'ALTER TABLE IF EXISTS source_review_plans FORCE ROW LEVEL SECURITY';
          EXECUTE 'DROP POLICY IF EXISTS source_review_plans_tenant_isolation ON source_review_plans';
          EXECUTE $plan_policy$
            CREATE POLICY source_review_plans_tenant_isolation ON source_review_plans
              USING (client_id = current_setting('app.current_user_id', true))
              WITH CHECK (client_id = current_setting('app.current_user_id', true))
          $plan_policy$;
        END
        $source_review_plans_rls$;
        """.strip(),
        """
        DO $source_review_occurrences_rls$
        BEGIN
          IF to_regclass('source_review_occurrences') IS NULL THEN
            RETURN;
          END IF;
          EXECUTE 'ALTER TABLE IF EXISTS source_review_occurrences ENABLE ROW LEVEL SECURITY';
          EXECUTE 'ALTER TABLE IF EXISTS source_review_occurrences FORCE ROW LEVEL SECURITY';
          EXECUTE 'DROP POLICY IF EXISTS source_review_occurrences_tenant_isolation ON source_review_occurrences';
          EXECUTE $occurrence_policy$
            CREATE POLICY source_review_occurrences_tenant_isolation ON source_review_occurrences
              USING (
                client_id = current_setting('app.current_user_id', true)
                AND EXISTS (
                  SELECT 1 FROM source_review_plans p
                  WHERE p.id = source_review_occurrences.plan_id
                    AND p.client_id = current_setting('app.current_user_id', true)
                )
              )
              WITH CHECK (
                client_id = current_setting('app.current_user_id', true)
                AND EXISTS (
                  SELECT 1 FROM source_review_plans p
                  WHERE p.id = source_review_occurrences.plan_id
                    AND p.client_id = current_setting('app.current_user_id', true)
                )
              )
          $occurrence_policy$;
        END
        $source_review_occurrences_rls$;
        """.strip(),
    ]


def build_workspace_execution_rls_sql() -> list[str]:
    """Build explicit forced PostgreSQL RLS policies for workspace root, op, runtime, and inventory tables.

    Written out per table (never via loop variable) so static RLS coverage ratchets see every table.
    """
    return [
        """
        DO $workspace_project_roots_rls$
        BEGIN
          IF to_regclass('workspace_project_roots') IS NULL THEN RETURN; END IF;
          EXECUTE 'ALTER TABLE IF EXISTS workspace_project_roots ENABLE ROW LEVEL SECURITY';
          EXECUTE 'ALTER TABLE IF EXISTS workspace_project_roots FORCE ROW LEVEL SECURITY';
          EXECUTE 'DROP POLICY IF EXISTS workspace_project_roots_tenant_isolation ON workspace_project_roots';
          EXECUTE $policy$
            CREATE POLICY workspace_project_roots_tenant_isolation ON workspace_project_roots
              USING (
                EXISTS (
                  SELECT 1 FROM workspaces AS workspace
                  WHERE workspace.id = workspace_project_roots.workspace_id
                    AND workspace.client_id = current_setting('app.current_user_id', true)
                )
              )
              WITH CHECK (
                EXISTS (
                  SELECT 1 FROM workspaces AS workspace
                  WHERE workspace.id = workspace_project_roots.workspace_id
                    AND workspace.client_id = current_setting('app.current_user_id', true)
                )
              )
          $policy$;
        END
        $workspace_project_roots_rls$;
        """.strip(),
        """
        DO $workspace_operations_rls$
        BEGIN
          IF to_regclass('workspace_operations') IS NULL THEN RETURN; END IF;
          EXECUTE 'ALTER TABLE IF EXISTS workspace_operations ENABLE ROW LEVEL SECURITY';
          EXECUTE 'ALTER TABLE IF EXISTS workspace_operations FORCE ROW LEVEL SECURITY';
          EXECUTE 'DROP POLICY IF EXISTS workspace_operations_tenant_isolation ON workspace_operations';
          EXECUTE $policy$
            CREATE POLICY workspace_operations_tenant_isolation ON workspace_operations
              USING (
                workspace_operations.user_id = current_setting('app.current_user_id', true)
                AND EXISTS (
                  SELECT 1 FROM workspaces AS workspace
                  WHERE workspace.id = workspace_operations.workspace_id
                    AND workspace.client_id = current_setting('app.current_user_id', true)
                )
              )
              WITH CHECK (
                workspace_operations.user_id = current_setting('app.current_user_id', true)
                AND EXISTS (
                  SELECT 1 FROM workspaces AS workspace
                  WHERE workspace.id = workspace_operations.workspace_id
                    AND workspace.client_id = current_setting('app.current_user_id', true)
                )
              )
          $policy$;
        END
        $workspace_operations_rls$;
        """.strip(),
        """
        DO $workspace_runtime_bindings_rls$
        BEGIN
          IF to_regclass('workspace_runtime_bindings') IS NULL THEN RETURN; END IF;
          EXECUTE 'ALTER TABLE IF EXISTS workspace_runtime_bindings ENABLE ROW LEVEL SECURITY';
          EXECUTE 'ALTER TABLE IF EXISTS workspace_runtime_bindings FORCE ROW LEVEL SECURITY';
          EXECUTE 'DROP POLICY IF EXISTS workspace_runtime_bindings_tenant_isolation ON workspace_runtime_bindings';
          EXECUTE $policy$
            CREATE POLICY workspace_runtime_bindings_tenant_isolation ON workspace_runtime_bindings
              USING (
                workspace_runtime_bindings.client_id = current_setting('app.current_user_id', true)
                AND EXISTS (
                  SELECT 1 FROM workspaces AS workspace
                  WHERE workspace.id = workspace_runtime_bindings.workspace_id
                    AND workspace.client_id = current_setting('app.current_user_id', true)
                )
              )
              WITH CHECK (
                workspace_runtime_bindings.client_id = current_setting('app.current_user_id', true)
                AND EXISTS (
                  SELECT 1 FROM workspaces AS workspace
                  WHERE workspace.id = workspace_runtime_bindings.workspace_id
                    AND workspace.client_id = current_setting('app.current_user_id', true)
                )
              )
          $policy$;
        END
        $workspace_runtime_bindings_rls$;
        """.strip(),
        """
        DO $workspace_file_inventory_scans_rls$
        BEGIN
          IF to_regclass('workspace_file_inventory_scans') IS NULL THEN RETURN; END IF;
          EXECUTE 'ALTER TABLE IF EXISTS workspace_file_inventory_scans ENABLE ROW LEVEL SECURITY';
          EXECUTE 'ALTER TABLE IF EXISTS workspace_file_inventory_scans FORCE ROW LEVEL SECURITY';
          EXECUTE 'DROP POLICY IF EXISTS workspace_file_inventory_scans_tenant_isolation ON workspace_file_inventory_scans';
          EXECUTE $policy$
            CREATE POLICY workspace_file_inventory_scans_tenant_isolation ON workspace_file_inventory_scans
              USING (
                EXISTS (
                  SELECT 1 FROM workspaces AS workspace
                  WHERE workspace.id = workspace_file_inventory_scans.workspace_id
                    AND workspace.client_id = current_setting('app.current_user_id', true)
                )
              )
              WITH CHECK (
                EXISTS (
                  SELECT 1 FROM workspaces AS workspace
                  WHERE workspace.id = workspace_file_inventory_scans.workspace_id
                    AND workspace.client_id = current_setting('app.current_user_id', true)
                )
              )
          $policy$;
        END
        $workspace_file_inventory_scans_rls$;
        """.strip(),
        """
        DO $workspace_file_inventory_items_rls$
        BEGIN
          IF to_regclass('workspace_file_inventory_items') IS NULL THEN RETURN; END IF;
          EXECUTE 'ALTER TABLE IF EXISTS workspace_file_inventory_items ENABLE ROW LEVEL SECURITY';
          EXECUTE 'ALTER TABLE IF EXISTS workspace_file_inventory_items FORCE ROW LEVEL SECURITY';
          EXECUTE 'DROP POLICY IF EXISTS workspace_file_inventory_items_tenant_isolation ON workspace_file_inventory_items';
          EXECUTE $policy$
            CREATE POLICY workspace_file_inventory_items_tenant_isolation ON workspace_file_inventory_items
              USING (
                EXISTS (
                  SELECT 1 FROM workspaces AS workspace
                  WHERE workspace.id = workspace_file_inventory_items.workspace_id
                    AND workspace.client_id = current_setting('app.current_user_id', true)
                )
              )
              WITH CHECK (
                EXISTS (
                  SELECT 1 FROM workspaces AS workspace
                  WHERE workspace.id = workspace_file_inventory_items.workspace_id
                    AND workspace.client_id = current_setting('app.current_user_id', true)
                )
              )
          $policy$;
        END
        $workspace_file_inventory_items_rls$;
        """.strip(),
    ]


def build_workspace_source_saved_view_rls_sql() -> list[str]:
    """Build the guarded owner-and-active-workspace saved-view policy."""
    return [
        """
        DO $workspace_source_saved_views_rls$
        BEGIN
          IF to_regclass('workspace_source_saved_views') IS NULL THEN
            RETURN;
          END IF;
          EXECUTE 'ALTER TABLE IF EXISTS workspace_source_saved_views ENABLE ROW LEVEL SECURITY';
          EXECUTE 'ALTER TABLE IF EXISTS workspace_source_saved_views FORCE ROW LEVEL SECURITY';
          EXECUTE 'DROP POLICY IF EXISTS workspace_source_saved_views_tenant_isolation ON workspace_source_saved_views';
          EXECUTE $saved_view_policy$
            CREATE POLICY workspace_source_saved_views_tenant_isolation
              ON workspace_source_saved_views
              USING (
                owner_user_id = current_setting('app.current_user_id', true)
                AND EXISTS (
                  SELECT 1 FROM workspaces w
                  WHERE w.id = workspace_source_saved_views.workspace_id
                    AND w.client_id = current_setting('app.current_user_id', true)
                    AND w.deleted = false
                )
              )
              WITH CHECK (
                owner_user_id = current_setting('app.current_user_id', true)
                AND EXISTS (
                  SELECT 1 FROM workspaces w
                  WHERE w.id = workspace_source_saved_views.workspace_id
                    AND w.client_id = current_setting('app.current_user_id', true)
                    AND w.deleted = false
                )
              )
          $saved_view_policy$;
        END
        $workspace_source_saved_views_rls$;
        """.strip()
    ]


def build_web_clipper_rls_sql() -> list[str]:
    """Owner policies for shared PostgreSQL Web Clipper sidecars."""

    document_owner = """
        client_id = current_setting('app.current_user_id', true)
        AND EXISTS (
          SELECT 1 FROM notes AS note
          WHERE note.id = note_clipper_documents.note_id
            AND note.client_id = current_setting('app.current_user_id', true)
        )
    """.strip()
    placement_owner = """
        client_id = current_setting('app.current_user_id', true)
        AND EXISTS (
          SELECT 1 FROM note_clipper_documents AS document
          WHERE document.client_id = note_clipper_workspace_placements.client_id
            AND document.clip_id = note_clipper_workspace_placements.clip_id
            AND document.note_id = note_clipper_workspace_placements.source_note_id
        )
        AND EXISTS (
          SELECT 1 FROM workspaces AS workspace
          WHERE workspace.id = note_clipper_workspace_placements.workspace_id
            AND workspace.client_id = current_setting('app.current_user_id', true)
        )
        AND EXISTS (
          SELECT 1 FROM notes AS note
          WHERE note.id = note_clipper_workspace_placements.source_note_id
            AND note.client_id = current_setting('app.current_user_id', true)
        )
    """.strip()
    return [
        "ALTER TABLE IF EXISTS note_clipper_documents ENABLE ROW LEVEL SECURITY;",
        "ALTER TABLE IF EXISTS note_clipper_documents FORCE ROW LEVEL SECURITY;",
        "DROP POLICY IF EXISTS note_clipper_documents_tenant_isolation ON note_clipper_documents;",
        "CREATE POLICY note_clipper_documents_tenant_isolation ON "
        f"note_clipper_documents USING ({document_owner}) WITH CHECK ({document_owner});",
        "ALTER TABLE IF EXISTS note_clipper_workspace_placements ENABLE ROW LEVEL SECURITY;",
        "ALTER TABLE IF EXISTS note_clipper_workspace_placements FORCE ROW LEVEL SECURITY;",
        "DROP POLICY IF EXISTS note_clipper_workspace_placements_tenant_isolation "
        "ON note_clipper_workspace_placements;",
        "CREATE POLICY note_clipper_workspace_placements_tenant_isolation ON "
        "note_clipper_workspace_placements "
        f"USING ({placement_owner}) WITH CHECK ({placement_owner});",
    ]


def build_shared_workspace_chat_rls_sql() -> list[str]:
    """Build guarded recipient policies for shared workspace chat state."""

    thread_owner = """
        shared_workspace_chat_threads.recipient_user_id =
          current_setting('app.current_user_id', true)
        AND EXISTS (
          SELECT 1 FROM conversations AS conversation
          WHERE conversation.id = shared_workspace_chat_threads.conversation_id
            AND conversation.client_id = current_setting('app.current_user_id', true)
            AND conversation.client_id = shared_workspace_chat_threads.recipient_user_id
            AND conversation.deleted = false
        )
    """.strip()
    request_owner = """
        shared_workspace_chat_requests.recipient_user_id =
          current_setting('app.current_user_id', true)
        AND EXISTS (
          SELECT 1 FROM shared_workspace_chat_threads AS thread
          WHERE thread.recipient_user_id = shared_workspace_chat_requests.recipient_user_id
            AND thread.share_id = shared_workspace_chat_requests.share_id
            AND thread.conversation_id = shared_workspace_chat_requests.conversation_id
        )
        AND EXISTS (
          SELECT 1 FROM conversations AS conversation
          WHERE conversation.id = shared_workspace_chat_requests.conversation_id
            AND conversation.client_id = current_setting('app.current_user_id', true)
            AND conversation.client_id = shared_workspace_chat_requests.recipient_user_id
            AND conversation.deleted = false
        )
        AND (
          shared_workspace_chat_requests.user_message_id IS NULL
          OR EXISTS (
            SELECT 1 FROM messages AS user_message
            WHERE user_message.id = shared_workspace_chat_requests.user_message_id
              AND user_message.conversation_id = shared_workspace_chat_requests.conversation_id
              AND user_message.client_id = current_setting('app.current_user_id', true)
              AND user_message.client_id = shared_workspace_chat_requests.recipient_user_id
          )
        )
        AND (
          shared_workspace_chat_requests.assistant_message_id IS NULL
          OR EXISTS (
            SELECT 1 FROM messages AS assistant_message
            WHERE assistant_message.id = shared_workspace_chat_requests.assistant_message_id
              AND assistant_message.conversation_id = shared_workspace_chat_requests.conversation_id
              AND assistant_message.client_id = current_setting('app.current_user_id', true)
              AND assistant_message.client_id = shared_workspace_chat_requests.recipient_user_id
          )
        )
    """.strip()
    return [
        f"""
        DO $shared_workspace_chat_threads_rls$
        BEGIN
          IF to_regclass('shared_workspace_chat_threads') IS NULL THEN
            RETURN;
          END IF;
          EXECUTE 'ALTER TABLE IF EXISTS shared_workspace_chat_threads ENABLE ROW LEVEL SECURITY';
          EXECUTE 'ALTER TABLE IF EXISTS shared_workspace_chat_threads FORCE ROW LEVEL SECURITY';
          EXECUTE 'DROP POLICY IF EXISTS shared_workspace_chat_threads_tenant_isolation ON shared_workspace_chat_threads';
          EXECUTE $thread_policy$
            CREATE POLICY shared_workspace_chat_threads_tenant_isolation
              ON shared_workspace_chat_threads
              USING ({thread_owner})
              WITH CHECK ({thread_owner})
          $thread_policy$;
        END;
        $shared_workspace_chat_threads_rls$;
        """.strip(),
        f"""
        DO $shared_workspace_chat_requests_rls$
        BEGIN
          IF to_regclass('shared_workspace_chat_requests') IS NULL THEN
            RETURN;
          END IF;
          EXECUTE 'ALTER TABLE IF EXISTS shared_workspace_chat_requests ENABLE ROW LEVEL SECURITY';
          EXECUTE 'ALTER TABLE IF EXISTS shared_workspace_chat_requests FORCE ROW LEVEL SECURITY';
          EXECUTE 'DROP POLICY IF EXISTS shared_workspace_chat_requests_tenant_isolation ON shared_workspace_chat_requests';
          EXECUTE $request_policy$
            CREATE POLICY shared_workspace_chat_requests_tenant_isolation
              ON shared_workspace_chat_requests
              USING ({request_owner})
              WITH CHECK ({request_owner})
          $request_policy$;
        END;
        $shared_workspace_chat_requests_rls$;
        """.strip(),
    ]


def build_core_chat_rls_sql() -> list[str]:
    """Tenant isolation for the conversation and keyword tables.

    These are the most-read tables in the product and had no policy at all,
    while sitting next to `notes`, which has had one since the beginning. They
    were not overlooked for lack of a tenant column: `conversations` and
    `messages` are already referenced *inside* other tables' policies, so their
    ownership was understood. They simply never got policies of their own.

    On SQLite this changes nothing, because each account holds its own database
    file. On PostgreSQL the whole ChaCha schema is transpiled into one shared
    database, so until now the only thing separating one account's chat history
    from another's was whichever WHERE clause a query happened to carry.

    `messages` is scoped through its conversation as well as its own client_id,
    matching how note_attachments is scoped through its note: a row must belong
    to the caller *and* hang off a parent that does, so a mismatched pair
    cannot be read or written by either side.
    """
    stmts: list[str] = []

    def add(sql: str) -> None:
        stmts.append(sql.strip())

    # Written out per table rather than generated from a loop variable. The RLS
    # coverage ratchet scans source text, so DDL assembled from an f-string is
    # invisible to it and the table would still read as unprotected.
    tenant = "client_id = current_setting('app.current_user_id', true)"

    add("ALTER TABLE IF EXISTS conversations ENABLE ROW LEVEL SECURITY;")
    add("ALTER TABLE IF EXISTS conversations FORCE ROW LEVEL SECURITY;")
    add("DROP POLICY IF EXISTS conversations_tenant_isolation ON conversations;")
    add(
        f"""
        CREATE POLICY conversations_tenant_isolation ON conversations
          USING ({tenant})
          WITH CHECK ({tenant});
        """
    )

    # chacha_keywords, not keywords. PostgreSQL creates this relation under the
    # namespaced name and renames any legacy `keywords` into it during the v55
    # migration; plain `keywords` only exists on SQLite, which needs no policy.
    # Targeting the wrong name is not a no-op: DROP POLICY has no IF EXISTS for
    # the *table*, so an undefined relation aborts the transaction and rolls back
    # every policy installed before it, including conversations and messages.
    add("ALTER TABLE IF EXISTS chacha_keywords ENABLE ROW LEVEL SECURITY;")
    add("ALTER TABLE IF EXISTS chacha_keywords FORCE ROW LEVEL SECURITY;")
    add("DROP POLICY IF EXISTS chacha_keywords_tenant_isolation ON chacha_keywords;")
    add(
        f"""
        CREATE POLICY chacha_keywords_tenant_isolation ON chacha_keywords
          USING ({tenant})
          WITH CHECK ({tenant});
        """
    )

    add("ALTER TABLE IF EXISTS keyword_collections ENABLE ROW LEVEL SECURITY;")
    add("ALTER TABLE IF EXISTS keyword_collections FORCE ROW LEVEL SECURITY;")
    add(
        "DROP POLICY IF EXISTS keyword_collections_tenant_isolation "
        "ON keyword_collections;"
    )
    add(
        f"""
        CREATE POLICY keyword_collections_tenant_isolation ON keyword_collections
          USING ({tenant})
          WITH CHECK ({tenant});
        """
    )

    add("ALTER TABLE IF EXISTS sync_log ENABLE ROW LEVEL SECURITY;")
    add("ALTER TABLE IF EXISTS sync_log FORCE ROW LEVEL SECURITY;")
    add("DROP POLICY IF EXISTS sync_log_tenant_isolation ON sync_log;")
    add(
        f"""
        CREATE POLICY sync_log_tenant_isolation ON sync_log
          USING ({tenant})
          WITH CHECK ({tenant});
        """
    )

    message_owner = """
    messages.client_id = current_setting('app.current_user_id', true)
    AND EXISTS (
      SELECT 1 FROM conversations AS parent
      WHERE parent.id = messages.conversation_id
        AND parent.client_id = current_setting('app.current_user_id', true)
        AND parent.client_id = messages.client_id
    )
    """.strip()
    add("ALTER TABLE IF EXISTS messages ENABLE ROW LEVEL SECURITY;")
    add("ALTER TABLE IF EXISTS messages FORCE ROW LEVEL SECURITY;")
    add("DROP POLICY IF EXISTS messages_tenant_isolation ON messages;")
    add(
        f"""
        CREATE POLICY messages_tenant_isolation ON messages
          USING ({message_owner})
          WITH CHECK ({message_owner});
        """
    )
    return stmts


def build_notes_provenance_receipts_rls_sql() -> list[str]:
    """Retain acknowledgments for their authenticated owner, even after later edits."""
    return [
        """DO $notes_provenance_receipts_rls$
        BEGIN
          IF to_regclass('notes_provenance_receipts') IS NULL THEN RETURN; END IF;
          ALTER TABLE notes_provenance_receipts ENABLE ROW LEVEL SECURITY;
          ALTER TABLE notes_provenance_receipts FORCE ROW LEVEL SECURITY;
          DROP POLICY IF EXISTS notes_provenance_receipts_owner ON notes_provenance_receipts;
          CREATE POLICY notes_provenance_receipts_owner ON notes_provenance_receipts
            USING (owner_user_id = current_setting('app.current_user_id', true))
            WITH CHECK (owner_user_id = current_setting('app.current_user_id', true));
        END $notes_provenance_receipts_rls$;"""
    ]


def build_notes_provenance_rls_sql() -> list[str]:
    """Require the authenticated owner on the sidecar and its retained parent."""
    predicate = """owner_user_id = current_setting('app.current_user_id', true)
        AND EXISTS (SELECT 1 FROM notes AS note
                    WHERE note.id = notes_knowledge_provenance.note_id
                      AND note.client_id = notes_knowledge_provenance.owner_user_id)"""
    return [f"""DO $notes_provenance_rls$
        BEGIN
          IF to_regclass('notes_knowledge_provenance') IS NULL THEN RETURN; END IF;
          ALTER TABLE notes_knowledge_provenance ENABLE ROW LEVEL SECURITY;
          ALTER TABLE notes_knowledge_provenance FORCE ROW LEVEL SECURITY;
          DROP POLICY IF EXISTS notes_provenance_owner ON notes_knowledge_provenance;
          CREATE POLICY notes_provenance_owner ON notes_knowledge_provenance
            USING ({predicate}) WITH CHECK ({predicate});
        END $notes_provenance_rls$;"""]


def build_research_study_rls_sql() -> list[str]:
    """Restrict Study publication receipts to their authenticated owner."""
    return ["""
        DO $research_study_rls$
        BEGIN
          IF to_regclass('research_study_outputs') IS NULL THEN RETURN; END IF;
          ALTER TABLE research_study_outputs ENABLE ROW LEVEL SECURITY;
          ALTER TABLE research_study_outputs FORCE ROW LEVEL SECURITY;
          DROP POLICY IF EXISTS research_study_owner ON research_study_outputs;
          CREATE POLICY research_study_owner ON research_study_outputs
            USING (owner_user_id = current_setting('app.current_user_id', true))
            WITH CHECK (owner_user_id = current_setting('app.current_user_id', true));
        END
        $research_study_rls$;
    """]


def build_workspace_chat_startup_rls_sql() -> list[str]:
    """Keep orphan receipts owner-visible while denying absent or foreign scope."""
    return ["""
        DO $workspace_chat_startup_rls$
        BEGIN
          IF to_regclass('workspace_chat_startup_receipts') IS NULL THEN RETURN; END IF;
          ALTER TABLE workspace_chat_startup_receipts ENABLE ROW LEVEL SECURITY;
          ALTER TABLE workspace_chat_startup_receipts FORCE ROW LEVEL SECURITY;
          DROP POLICY IF EXISTS workspace_chat_startup_owner ON workspace_chat_startup_receipts;
          CREATE POLICY workspace_chat_startup_owner ON workspace_chat_startup_receipts
            USING (owner_user_id = current_setting('app.current_user_id', true))
            WITH CHECK (owner_user_id = current_setting('app.current_user_id', true));
        END
        $workspace_chat_startup_rls$;
    """]


def build_dictionary_rls_sql() -> list[str]:
    """Install catalog isolation only once its registered tables exist."""
    from tldw_Server_API.app.core.DB_Management.chacha.dictionary_schema import dictionary_owner_predicates

    return [
        (
            f"DO $dictionary_rls$ BEGIN IF to_regclass('{table}') IS NOT NULL "  # nosec B608 - fixed table/predicate inventory
            "AND EXISTS (SELECT 1 FROM information_schema.columns "
            "WHERE table_schema=current_schema() AND table_name='chat_dictionaries' "
            "AND column_name='client_id') THEN "
            f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY; "
            f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY; "
            f"DROP POLICY IF EXISTS {table}_tenant_isolation ON {table}; "
            f"CREATE POLICY {table}_tenant_isolation ON {table} "
            f"USING ({predicate}) WITH CHECK ({predicate}); "
            "END IF; END $dictionary_rls$;"
        )
        for table, predicate in dictionary_owner_predicates().items()
    ]


def build_study_owner_policy(table: str) -> str:
    """Build the private owner policy for an internal Study table."""
    study_owner = "client_id = NULLIF(current_setting('app.current_user_id', true), '')"
    return f"""
        DO $study_rls$
        BEGIN
          IF to_regclass('{table}') IS NULL THEN RETURN; END IF;
          ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;
          ALTER TABLE {table} FORCE ROW LEVEL SECURITY;
          DROP POLICY IF EXISTS {table}_tenant_isolation ON {table};
          CREATE POLICY {table}_tenant_isolation ON {table}
            USING ({study_owner}) WITH CHECK ({study_owner});
        END
        $study_rls$;
    """.strip()


def _build_guarded_chacha_owner_rls_sql() -> list[str]:
    """Build owner policies safe to replay before study and Media tables exist."""
    stmts: list[str] = []

    # Workspace verification counts stay owner-only, even for app admins.
    stmts.append("""
        DO $claims_verification_counts_rls$
        BEGIN
          IF to_regclass('claims_verification_counts') IS NULL THEN RETURN; END IF;
          ALTER TABLE claims_verification_counts ENABLE ROW LEVEL SECURITY;
          ALTER TABLE claims_verification_counts FORCE ROW LEVEL SECURITY;
          DROP POLICY IF EXISTS claims_verification_counts_owner ON claims_verification_counts;
          CREATE POLICY claims_verification_counts_owner ON claims_verification_counts FOR ALL
            USING (owner_user_id = NULLIF(current_setting('app.current_user_id', true), ''))
            WITH CHECK (owner_user_id = NULLIF(current_setting('app.current_user_id', true), ''));
        END
        $claims_verification_counts_rls$;
    """.strip())
    stmts.append("""
        DO $claim_vector_work_rls$
        BEGIN
          IF to_regclass('claim_vector_work') IS NULL THEN RETURN; END IF;
          ALTER TABLE claim_vector_work ENABLE ROW LEVEL SECURITY;
          ALTER TABLE claim_vector_work FORCE ROW LEVEL SECURITY;
          DROP POLICY IF EXISTS claim_vector_media_access ON claim_vector_work;
          CREATE POLICY claim_vector_media_access ON claim_vector_work FOR ALL
            USING (COALESCE((SELECT current_setting('app.is_admin', true)), '0') = '1' OR EXISTS (
              SELECT 1 FROM media vm WHERE vm.id = claim_vector_work.media_id
              AND (claim_vector_work.owner_user_id = '' OR COALESCE(vm.owner_user_id::TEXT, vm.client_id) = claim_vector_work.owner_user_id)
            ))
            WITH CHECK (COALESCE((SELECT current_setting('app.is_admin', true)), '0') = '1' OR EXISTS (
              SELECT 1 FROM media vm WHERE vm.id = claim_vector_work.media_id
              AND (claim_vector_work.owner_user_id = '' OR COALESCE(vm.owner_user_id::TEXT, vm.client_id) = claim_vector_work.owner_user_id)
            ));
        END
        $claim_vector_work_rls$;
    """.strip())

    # Version migrations replay this set before post-migration study tables exist.
    for table in (
        "decks",
        "flashcards",
        "flashcard_reviews",
        "flashcard_review_sessions",
        "flashcard_assets",
        "flashcard_templates",
        "deck_shares",
        "study_packs",
        "study_pack_job_receipts",
        "study_pack_cards",
        "flashcard_citations",
    ):
        stmts.append(build_study_owner_policy(table))

    # Join and suggestion study tables: written out per table so static RLS
    # coverage ratchets see every ENABLE, FORCE, and CREATE POLICY statement.
    # Policy names and predicates must stay aligned with chacha/private_owner_rls.py
    # (`private_owner` + alias `p`) so ensure_private_scope() and ensure_chacha_rls()
    # agree on a single policy in any call order.
    stmts.append("""
        DO $flashcard_keywords_rls$
        BEGIN
          IF to_regclass('flashcard_keywords') IS NULL THEN RETURN; END IF;
          ALTER TABLE flashcard_keywords ENABLE ROW LEVEL SECURITY;
          ALTER TABLE flashcard_keywords FORCE ROW LEVEL SECURITY;
          DROP POLICY IF EXISTS flashcard_keywords_tenant_isolation ON flashcard_keywords;
          DROP POLICY IF EXISTS private_owner ON flashcard_keywords;
          CREATE POLICY private_owner ON flashcard_keywords
            USING (
              EXISTS (
                SELECT 1 FROM public.flashcards p
                WHERE p.id = flashcard_keywords.card_id
                  AND p.client_id = NULLIF(current_setting('app.current_user_id', true), '')
              )
              AND EXISTS (
                SELECT 1 FROM public.chacha_keywords p
                WHERE p.id = flashcard_keywords.keyword_id
                  AND p.client_id = NULLIF(current_setting('app.current_user_id', true), '')
              )
            )
            WITH CHECK (
              EXISTS (
                SELECT 1 FROM public.flashcards p
                WHERE p.id = flashcard_keywords.card_id
                  AND p.client_id = NULLIF(current_setting('app.current_user_id', true), '')
              )
              AND EXISTS (
                SELECT 1 FROM public.chacha_keywords p
                WHERE p.id = flashcard_keywords.keyword_id
                  AND p.client_id = NULLIF(current_setting('app.current_user_id', true), '')
              )
            );
        END
        $flashcard_keywords_rls$;
    """.strip())
    stmts.append("""
        DO $suggestion_snapshots_rls$
        BEGIN
          IF to_regclass('suggestion_snapshots') IS NULL THEN RETURN; END IF;
          ALTER TABLE suggestion_snapshots ENABLE ROW LEVEL SECURITY;
          ALTER TABLE suggestion_snapshots FORCE ROW LEVEL SECURITY;
          DROP POLICY IF EXISTS suggestion_snapshots_tenant_isolation ON suggestion_snapshots;
          DROP POLICY IF EXISTS private_owner ON suggestion_snapshots;
          CREATE POLICY private_owner ON suggestion_snapshots
            USING (client_id = NULLIF(current_setting('app.current_user_id', true), ''))
            WITH CHECK (client_id = NULLIF(current_setting('app.current_user_id', true), ''));
        END
        $suggestion_snapshots_rls$;
    """.strip())
    stmts.append("""
        DO $suggestion_generation_links_rls$
        BEGIN
          IF to_regclass('suggestion_generation_links') IS NULL THEN RETURN; END IF;
          ALTER TABLE suggestion_generation_links ENABLE ROW LEVEL SECURITY;
          ALTER TABLE suggestion_generation_links FORCE ROW LEVEL SECURITY;
          DROP POLICY IF EXISTS suggestion_generation_links_tenant_isolation ON suggestion_generation_links;
          DROP POLICY IF EXISTS private_owner ON suggestion_generation_links;
          CREATE POLICY private_owner ON suggestion_generation_links
            USING (
              client_id = NULLIF(current_setting('app.current_user_id', true), '')
              AND EXISTS (
                SELECT 1 FROM public.suggestion_snapshots p
                WHERE p.id = suggestion_generation_links.snapshot_id
                  AND p.client_id = NULLIF(current_setting('app.current_user_id', true), '')
              )
            )
            WITH CHECK (
              client_id = NULLIF(current_setting('app.current_user_id', true), '')
              AND EXISTS (
                SELECT 1 FROM public.suggestion_snapshots p
                WHERE p.id = suggestion_generation_links.snapshot_id
                  AND p.client_id = NULLIF(current_setting('app.current_user_id', true), '')
              )
            );
        END
        $suggestion_generation_links_rls$;
    """.strip())

    # Publication metadata stays owner-only, even for app admins, before Media v27.
    for table in ("claims_cluster_publication_heads", "claims_cluster_publication_receipts"):
        stmts.append(f"""
            DO $claims_cluster_publication_rls$
            BEGIN
              IF to_regclass('{table}') IS NULL THEN RETURN; END IF;
              ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;
              ALTER TABLE {table} FORCE ROW LEVEL SECURITY;
              DROP POLICY IF EXISTS {table}_owner ON {table};
              CREATE POLICY {table}_owner ON {table} FOR ALL
                USING (owner_user_id = NULLIF(current_setting('app.current_user_id', true), ''))
                WITH CHECK (owner_user_id = NULLIF(current_setting('app.current_user_id', true), ''));
            END
            $claims_cluster_publication_rls$;
        """.strip())
    return stmts


def build_chacha_rls_sql() -> list[str]:
    """RLS for ChaChaNotes (notes, character_cards) using client_id scoping."""
    stmts: list[str] = []

    def add(sql: str) -> None:
        stmts.append(sql.strip())

    def add_tenant_policy(table: str, predicate: str) -> None:
        add(f"ALTER TABLE IF EXISTS {table} ENABLE ROW LEVEL SECURITY;")
        add(f"ALTER TABLE IF EXISTS {table} FORCE ROW LEVEL SECURITY;")
        add(f"DROP POLICY IF EXISTS {table}_tenant_isolation ON {table};")
        add(
            f"""
            CREATE POLICY {table}_tenant_isolation ON {table}
              USING ({predicate})
              WITH CHECK ({predicate});
            """
        )

    for table in ("writing_sessions", "writing_templates", "writing_themes"):
        add_tenant_policy(table, "client_id = current_setting('app.current_user_id', true)")

    stmts.extend(_build_guarded_chacha_owner_rls_sql())

    # Notes
    add("ALTER TABLE IF EXISTS notes ENABLE ROW LEVEL SECURITY;")
    add("ALTER TABLE IF EXISTS notes FORCE ROW LEVEL SECURITY;")
    add("DROP POLICY IF EXISTS notes_tenant_isolation ON notes;")
    add(
        """
        CREATE POLICY notes_tenant_isolation ON notes
          USING (client_id = current_setting('app.current_user_id', true))
          WITH CHECK (client_id = current_setting('app.current_user_id', true));
        """
    )

    note_attachment_owner = """
    note_attachments.client_id = current_setting('app.current_user_id', true)
    AND EXISTS (
      SELECT 1 FROM notes AS note
      WHERE note.id = note_attachments.note_id
        AND note.client_id = current_setting('app.current_user_id', true)
        AND note.client_id = note_attachments.client_id
    )
    """.strip()
    add_tenant_policy("note_attachments", note_attachment_owner)

    task_scope = """
    note_tasks.owner_user_id = current_setting('app.current_user_id', true)
    AND note_tasks.dataset_id = current_setting('app.current_dataset_id', true)
    AND EXISTS (
      SELECT 1 FROM notes AS note
      WHERE note.id = note_tasks.note_id
        AND note.client_id = current_setting('app.current_user_id', true)
        AND note.client_id = note_tasks.owner_user_id
    )
    """.strip()
    add_tenant_policy("note_tasks", task_scope)

    projection_scope = """
    task_note_projections.owner_user_id = current_setting('app.current_user_id', true)
    AND task_note_projections.dataset_id = current_setting('app.current_dataset_id', true)
    AND EXISTS (
      SELECT 1 FROM note_tasks AS task
      WHERE task.owner_user_id = task_note_projections.owner_user_id
        AND task.dataset_id = task_note_projections.dataset_id
        AND task.id = task_note_projections.task_id
        AND task.note_id = task_note_projections.note_id
    )
    AND EXISTS (
      SELECT 1 FROM notes AS note
      WHERE note.id = task_note_projections.note_id
        AND note.client_id = current_setting('app.current_user_id', true)
        AND note.client_id = task_note_projections.owner_user_id
    )
    """.strip()
    add_tenant_policy("task_note_projections", projection_scope)

    event_scope = """
    task_events.owner_user_id = current_setting('app.current_user_id', true)
    AND task_events.dataset_id = current_setting('app.current_dataset_id', true)
    AND EXISTS (
      SELECT 1 FROM notes AS note
      WHERE note.id = task_events.note_id
        AND note.client_id = current_setting('app.current_user_id', true)
        AND note.client_id = task_events.owner_user_id
    )
    AND (
      task_events.task_id IS NULL
      OR EXISTS (
        SELECT 1 FROM note_tasks AS task
        WHERE task.owner_user_id = task_events.owner_user_id
          AND task.dataset_id = task_events.dataset_id
          AND task.id = task_events.task_id
          AND task.note_id = task_events.note_id
      )
    )
    """.strip()
    add_tenant_policy("task_events", event_scope)

    read_state_scope = """
    task_event_read_state.owner_user_id = current_setting('app.current_user_id', true)
    AND task_event_read_state.dataset_id = current_setting('app.current_dataset_id', true)
    AND task_event_read_state.user_id = task_event_read_state.owner_user_id
    AND EXISTS (
      SELECT 1 FROM task_events AS event
      WHERE event.owner_user_id = task_event_read_state.owner_user_id
        AND event.dataset_id = task_event_read_state.dataset_id
        AND event.id = task_event_read_state.event_id
    )
    """.strip()
    add_tenant_policy("task_event_read_state", read_state_scope)

    reconciliation_scope = """
    note_task_reconciliation_state.owner_user_id = current_setting('app.current_user_id', true)
    AND note_task_reconciliation_state.dataset_id = current_setting('app.current_dataset_id', true)
    AND EXISTS (
      SELECT 1 FROM notes AS note
      WHERE note.id = note_task_reconciliation_state.note_id
        AND note.client_id = current_setting('app.current_user_id', true)
        AND note.client_id = note_task_reconciliation_state.owner_user_id
    )
    """.strip()
    add_tenant_policy("note_task_reconciliation_state", reconciliation_scope)

    drift_scope = """
    task_projection_drifts.owner_user_id = current_setting('app.current_user_id', true)
    AND task_projection_drifts.dataset_id = current_setting('app.current_dataset_id', true)
    AND EXISTS (
      SELECT 1 FROM note_tasks AS task
      WHERE task.owner_user_id = task_projection_drifts.owner_user_id
        AND task.dataset_id = task_projection_drifts.dataset_id
        AND task.id = task_projection_drifts.task_id
        AND task.note_id = task_projection_drifts.note_id
    )
    AND EXISTS (
      SELECT 1 FROM notes AS note
      WHERE note.id = task_projection_drifts.note_id
        AND note.client_id = current_setting('app.current_user_id', true)
        AND note.client_id = task_projection_drifts.owner_user_id
    )
    """.strip()
    add_tenant_policy("task_projection_drifts", drift_scope)

    scope_authority_owner = """
    note_task_scope_authority.owner_user_id =
      current_setting('app.current_user_id', true)
    """.strip()
    add_tenant_policy("note_task_scope_authority", scope_authority_owner)

    moodboard_scope = """
    moodboards.owner_user_id = current_setting('app.current_user_id', true)
    AND moodboards.dataset_id = current_setting('app.current_dataset_id', true)
    """.strip()
    add_tenant_policy("moodboards", moodboard_scope)

    placement_scope = """
    moodboard_notes.owner_user_id = current_setting('app.current_user_id', true)
    AND moodboard_notes.dataset_id = current_setting('app.current_dataset_id', true)
    AND EXISTS (
      SELECT 1 FROM moodboards AS board
      WHERE board.owner_user_id = moodboard_notes.owner_user_id
        AND board.dataset_id = moodboard_notes.dataset_id
        AND board.id = moodboard_notes.moodboard_id
    )
    AND EXISTS (
      SELECT 1 FROM notes AS note
      WHERE note.id = moodboard_notes.note_id
        AND note.client_id = moodboard_notes.owner_user_id
    )
    """.strip()
    add_tenant_policy("moodboard_notes", placement_scope)

    studio_scope = """
    note_studio_documents.owner_user_id = current_setting('app.current_user_id', true)
    AND note_studio_documents.dataset_id = current_setting('app.current_dataset_id', true)
    AND EXISTS (
      SELECT 1 FROM notes AS note
      WHERE note.id = note_studio_documents.note_id
        AND note.client_id = note_studio_documents.owner_user_id
    )
    AND (
      note_studio_documents.source_note_id IS NULL
      OR EXISTS (
        SELECT 1 FROM notes AS source_note
        WHERE source_note.id = note_studio_documents.source_note_id
          AND source_note.client_id = note_studio_documents.owner_user_id
      )
    )
    """.strip()
    add_tenant_policy("note_studio_documents", studio_scope)

    note_edge_owner = """
    note_edges.user_id = current_setting('app.current_user_id', true)
    AND EXISTS (
      SELECT 1 FROM notes source_note
      WHERE source_note.id = note_edges.from_note_id
        AND source_note.client_id = current_setting('app.current_user_id', true)
    )
    AND EXISTS (
      SELECT 1 FROM notes target_note
      WHERE target_note.id = note_edges.to_note_id
        AND target_note.client_id = current_setting('app.current_user_id', true)
    )
    """.strip()
    add_tenant_policy("note_edges", note_edge_owner)

    for table in (
        "note_graph_dirty",
        "note_graph_note_state",
        "note_graph_projection_state",
        "note_graph_revisions",
    ):
        add_tenant_policy(
            table,
            "owner_user_id = current_setting('app.current_user_id', true)",
        )
    add_tenant_policy(
        "note_wikilink_edges",
        """
        owner_user_id = current_setting('app.current_user_id', true)
        AND EXISTS (
          SELECT 1 FROM notes source_note
          WHERE source_note.id = note_wikilink_edges.source_note_id
            AND source_note.client_id = current_setting('app.current_user_id', true)
        )
        """.strip(),
    )

    workspace_owner = """
    workspaces.client_id = current_setting('app.current_user_id', true)
    """.strip()
    add_tenant_policy("workspaces", workspace_owner)

    workspace_child_owners = {
        "workspace_sources": """
            EXISTS (
              SELECT 1 FROM workspaces AS workspace
              WHERE workspace.id = workspace_sources.workspace_id
                AND workspace.client_id = current_setting('app.current_user_id', true)
            )
        """.strip(),
        "workspace_notes": """
            EXISTS (
              SELECT 1 FROM workspaces AS workspace
              WHERE workspace.id = workspace_notes.workspace_id
                AND workspace.client_id = current_setting('app.current_user_id', true)
            )
        """.strip(),
        "workspace_artifacts": """
            EXISTS (
              SELECT 1 FROM workspaces AS workspace
              WHERE workspace.id = workspace_artifacts.workspace_id
                AND workspace.client_id = current_setting('app.current_user_id', true)
            )
        """.strip(),
        "workspace_artifact_versions": """
            EXISTS (
              SELECT 1 FROM workspaces AS workspace
              WHERE workspace.id = workspace_artifact_versions.workspace_id
                AND workspace.client_id = current_setting('app.current_user_id', true)
            )
        """.strip(),
    }
    for table, predicate in workspace_child_owners.items():
        add_tenant_policy(
            table,
            predicate,
        )

    for table in ("chacha_keywords", "keyword_collections", "note_folders"):
        add_tenant_policy(
            table,
            "client_id = current_setting('app.current_user_id', true)",
        )

    add_tenant_policy(
        "note_keywords",
        """
        EXISTS (
          SELECT 1 FROM notes note
          WHERE note.id = note_keywords.note_id
            AND note.client_id = current_setting('app.current_user_id', true)
        )
        AND EXISTS (
          SELECT 1 FROM chacha_keywords keyword
          WHERE keyword.id = note_keywords.keyword_id
            AND keyword.client_id = current_setting('app.current_user_id', true)
        )
        """.strip(),
    )
    add_tenant_policy(
        "conversation_keywords",
        """
        EXISTS (
          SELECT 1 FROM conversations conversation
          WHERE conversation.id = conversation_keywords.conversation_id
            AND conversation.client_id = current_setting('app.current_user_id', true)
        )
        AND EXISTS (
          SELECT 1 FROM chacha_keywords keyword
          WHERE keyword.id = conversation_keywords.keyword_id
            AND keyword.client_id = current_setting('app.current_user_id', true)
        )
        """.strip(),
    )
    add_tenant_policy(
        "collection_keywords",
        """
        EXISTS (
          SELECT 1 FROM keyword_collections collection
          WHERE collection.id = collection_keywords.collection_id
            AND collection.client_id = current_setting('app.current_user_id', true)
        )
        AND EXISTS (
          SELECT 1 FROM chacha_keywords keyword
          WHERE keyword.id = collection_keywords.keyword_id
            AND keyword.client_id = current_setting('app.current_user_id', true)
        )
        """.strip(),
    )
    folder_endpoint_tables = (
        "note_folder_memberships",
        "note_folder_source_memberships",
        "note_folder_sync_suppressions",
    )
    folder_endpoint_predicates = (
        """
        EXISTS (
          SELECT 1 FROM notes note
          WHERE note.id = note_folder_memberships.note_id
            AND note.client_id = current_setting('app.current_user_id', true)
        )
        AND EXISTS (
          SELECT 1 FROM note_folders folder
          WHERE folder.id = note_folder_memberships.folder_id
            AND folder.client_id = current_setting('app.current_user_id', true)
        )
        """.strip(),
        """
        EXISTS (
          SELECT 1 FROM notes note
          WHERE note.id = note_folder_source_memberships.note_id
            AND note.client_id = current_setting('app.current_user_id', true)
        )
        AND EXISTS (
          SELECT 1 FROM note_folders folder
          WHERE folder.id = note_folder_source_memberships.folder_id
            AND folder.client_id = current_setting('app.current_user_id', true)
        )
        """.strip(),
        """
        EXISTS (
          SELECT 1 FROM notes note
          WHERE note.id = note_folder_sync_suppressions.note_id
            AND note.client_id = current_setting('app.current_user_id', true)
        )
        AND EXISTS (
          SELECT 1 FROM note_folders folder
          WHERE folder.id = note_folder_sync_suppressions.folder_id
            AND folder.client_id = current_setting('app.current_user_id', true)
        )
        """.strip(),
    )
    for table, predicate in zip(
        folder_endpoint_tables,
        folder_endpoint_predicates,
        strict=True,
    ):
        add_tenant_policy(
            table,
            predicate,
        )
    add_tenant_policy(
        "note_folder_source_keys",
        """
        EXISTS (
          SELECT 1 FROM note_folders folder
          WHERE folder.id = note_folder_source_keys.folder_id
            AND folder.client_id = current_setting('app.current_user_id', true)
        )
        """.strip(),
    )

    stmts.extend(build_web_clipper_rls_sql())

    # Character cards
    add("ALTER TABLE IF EXISTS character_cards ENABLE ROW LEVEL SECURITY;")
    add("ALTER TABLE IF EXISTS character_cards FORCE ROW LEVEL SECURITY;")
    add("DROP POLICY IF EXISTS chars_tenant_isolation ON character_cards;")
    add(
        """
        CREATE POLICY chars_tenant_isolation ON character_cards
          USING (client_id = current_setting('app.current_user_id', true));
        """
    )

    add_tenant_policy(
        "workspace_resource_memberships",
        """
        workspace_resource_memberships.client_id = current_setting('app.current_user_id', true)
        AND EXISTS (
          SELECT 1 FROM workspaces AS workspace
          WHERE workspace.id = workspace_resource_memberships.workspace_id
            AND workspace.client_id = current_setting('app.current_user_id', true)
        )
        """.strip(),
    )
    stmts.extend(build_source_review_rls_sql())
    stmts.extend(build_workspace_execution_rls_sql())
    stmts.extend(build_workspace_source_saved_view_rls_sql())
    stmts.extend(build_shared_workspace_chat_rls_sql())
    stmts.extend(build_workspace_chat_startup_rls_sql())
    stmts.extend(build_research_study_rls_sql())
    stmts.extend(build_notes_provenance_rls_sql())
    stmts.extend(build_notes_provenance_receipts_rls_sql())
    stmts.extend(build_dictionary_rls_sql())
    # Native fork tables. Written out per table rather than looped over
    # NATIVE_CHAT_TABLES: the RLS coverage ratchet scans source text and cannot
    # see DDL assembled from a loop variable. Keep this list in step with
    # chacha/native_fork_schema.py (test_pg_rls_policies_contract checks it).
    add("""
        DO $native_chat_rls$
        BEGIN
          IF to_regclass('native_chat_operations') IS NULL THEN RETURN; END IF;
          EXECUTE 'ALTER TABLE native_chat_operations ENABLE ROW LEVEL SECURITY';
          EXECUTE 'ALTER TABLE native_chat_operations FORCE ROW LEVEL SECURITY';
          EXECUTE 'DROP POLICY IF EXISTS native_chat_operations_owner ON native_chat_operations';
          EXECUTE $policy$
            CREATE POLICY native_chat_operations_owner ON native_chat_operations
            USING (client_id = current_setting('app.current_user_id', true))
            WITH CHECK (client_id = current_setting('app.current_user_id', true))
          $policy$;
        END
        $native_chat_rls$;
    """)
    add("""
        DO $native_chat_rls$
        BEGIN
          IF to_regclass('native_chat_asset_candidates') IS NULL THEN RETURN; END IF;
          EXECUTE 'ALTER TABLE native_chat_asset_candidates ENABLE ROW LEVEL SECURITY';
          EXECUTE 'ALTER TABLE native_chat_asset_candidates FORCE ROW LEVEL SECURITY';
          EXECUTE 'DROP POLICY IF EXISTS native_chat_asset_candidates_owner ON native_chat_asset_candidates';
          EXECUTE $policy$
            CREATE POLICY native_chat_asset_candidates_owner ON native_chat_asset_candidates
            USING (client_id = current_setting('app.current_user_id', true))
            WITH CHECK (client_id = current_setting('app.current_user_id', true))
          $policy$;
        END
        $native_chat_rls$;
    """)
    add("""
        DO $native_chat_rls$
        BEGIN
          IF to_regclass('native_chat_asset_claims') IS NULL THEN RETURN; END IF;
          EXECUTE 'ALTER TABLE native_chat_asset_claims ENABLE ROW LEVEL SECURITY';
          EXECUTE 'ALTER TABLE native_chat_asset_claims FORCE ROW LEVEL SECURITY';
          EXECUTE 'DROP POLICY IF EXISTS native_chat_asset_claims_owner ON native_chat_asset_claims';
          EXECUTE $policy$
            CREATE POLICY native_chat_asset_claims_owner ON native_chat_asset_claims
            USING (client_id = current_setting('app.current_user_id', true))
            WITH CHECK (client_id = current_setting('app.current_user_id', true))
          $policy$;
        END
        $native_chat_rls$;
    """)
    add("""
        DO $native_chat_rls$
        BEGIN
          IF to_regclass('native_chat_asset_references') IS NULL THEN RETURN; END IF;
          EXECUTE 'ALTER TABLE native_chat_asset_references ENABLE ROW LEVEL SECURITY';
          EXECUTE 'ALTER TABLE native_chat_asset_references FORCE ROW LEVEL SECURITY';
          EXECUTE 'DROP POLICY IF EXISTS native_chat_asset_references_owner ON native_chat_asset_references';
          EXECUTE $policy$
            CREATE POLICY native_chat_asset_references_owner ON native_chat_asset_references
            USING (client_id = current_setting('app.current_user_id', true))
            WITH CHECK (client_id = current_setting('app.current_user_id', true))
          $policy$;
        END
        $native_chat_rls$;
    """)
    add("""
        DO $native_chat_rls$
        BEGIN
          IF to_regclass('native_chat_quota_intents') IS NULL THEN RETURN; END IF;
          EXECUTE 'ALTER TABLE native_chat_quota_intents ENABLE ROW LEVEL SECURITY';
          EXECUTE 'ALTER TABLE native_chat_quota_intents FORCE ROW LEVEL SECURITY';
          EXECUTE 'DROP POLICY IF EXISTS native_chat_quota_intents_owner ON native_chat_quota_intents';
          EXECUTE $policy$
            CREATE POLICY native_chat_quota_intents_owner ON native_chat_quota_intents
            USING (client_id = current_setting('app.current_user_id', true))
            WITH CHECK (client_id = current_setting('app.current_user_id', true))
          $policy$;
        END
        $native_chat_rls$;
    """)
    add("""
        DO $persona_companion_rls$
        BEGIN
          IF to_regclass('persona_buddy_preferences') IS NULL THEN RETURN; END IF;
          EXECUTE 'ALTER TABLE persona_buddy_preferences ENABLE ROW LEVEL SECURITY';
          EXECUTE 'ALTER TABLE persona_buddy_preferences FORCE ROW LEVEL SECURITY';
          EXECUTE 'DROP POLICY IF EXISTS persona_buddy_preferences_owner ON persona_buddy_preferences';
          EXECUTE $policy$
            CREATE POLICY persona_buddy_preferences_owner ON persona_buddy_preferences
            USING (user_id = current_setting('app.current_user_id', true))
            WITH CHECK (user_id = current_setting('app.current_user_id', true))
          $policy$;
        END
        $persona_companion_rls$;
    """)
    add("""
        DO $persona_companion_rls$
        BEGIN
          IF to_regclass('persona_visual_pack_reviews') IS NULL THEN RETURN; END IF;
          EXECUTE 'ALTER TABLE persona_visual_pack_reviews ENABLE ROW LEVEL SECURITY';
          EXECUTE 'ALTER TABLE persona_visual_pack_reviews FORCE ROW LEVEL SECURITY';
          EXECUTE 'DROP POLICY IF EXISTS persona_visual_pack_reviews_owner ON persona_visual_pack_reviews';
          EXECUTE $policy$
            CREATE POLICY persona_visual_pack_reviews_owner ON persona_visual_pack_reviews
            USING (user_id = current_setting('app.current_user_id', true))
            WITH CHECK (user_id = current_setting('app.current_user_id', true))
          $policy$;
        END
        $persona_companion_rls$;
    """)
    add("""
        DO $history_projection_rls$
        BEGIN
          IF to_regclass('conversation_history_projections') IS NULL THEN RETURN; END IF;
          EXECUTE 'ALTER TABLE conversation_history_projections ENABLE ROW LEVEL SECURITY';
          EXECUTE 'ALTER TABLE conversation_history_projections FORCE ROW LEVEL SECURITY';
          EXECUTE 'DROP POLICY IF EXISTS history_projection_owner ON conversation_history_projections';
          EXECUTE $policy$
            CREATE POLICY history_projection_owner ON conversation_history_projections
            USING (client_id = current_setting('app.current_user_id', true)
              AND EXISTS (SELECT 1 FROM conversations c
                WHERE c.id = conversation_history_projections.conversation_id
                AND c.client_id = current_setting('app.current_user_id', true) AND c.deleted = FALSE))
            WITH CHECK (client_id = current_setting('app.current_user_id', true)
              AND EXISTS (SELECT 1 FROM conversations c
                WHERE c.id = conversation_history_projections.conversation_id
                AND c.client_id = current_setting('app.current_user_id', true) AND c.deleted = FALSE))
          $policy$;
        END
        $history_projection_rls$;
    """)
    stmts.extend(build_core_chat_rls_sql())
    return stmts


_CREATE_POLICY_TABLE_RE = re.compile(
    r"CREATE\s+POLICY\s+([A-Za-z_][A-Za-z0-9_]*)\s+ON\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.IGNORECASE,
)

# Tables guarded in build_chacha_rls_sql() that are created by Media DB
# migrations rather than ChaChaNotes bootstrap. Startup verification still
# enforces FORCE RLS + expected policy whenever they exist in pg_class,
# without aborting a ChaCha-only schema that has not created Media tables yet.
CHACHA_RLS_MEDIA_OPTIONAL_TABLES: frozenset[str] = frozenset(
    {
        "claim_vector_work",
        "claims_verification_counts",
        "claims_cluster_publication_heads",
        "claims_cluster_publication_receipts",
    }
)


def get_chacha_rls_table_policies() -> dict[str, str]:
    """Return ``{table_name: policy_name}`` for every table in ``build_chacha_rls_sql()``."""
    policies: dict[str, str] = {}
    for statement in build_chacha_rls_sql():
        for policy_name, table_name in _CREATE_POLICY_TABLE_RE.findall(statement):
            key = table_name.lower()
            value = policy_name.lower()
            existing = policies.get(key)
            if existing is not None and existing != value:
                raise ValueError(
                    f"Conflicting ChaCha RLS policies defined for table '{key}': '{existing}' vs '{value}'"
                )
            policies[key] = value
    return policies


def _ensure_rls_policy_set(
    backend: DatabaseBackend,
    *,
    name: str,
    statements: list[str],
) -> bool:
    try:
        if not hasattr(backend, "backend_type") or backend.backend_type.name != "POSTGRESQL":
            return False
    except Exception:
        return False

    with backend.transaction() as conn:
        cur = conn.cursor()
        index = 0
        try:
            for statement in statements:
                index += 1
                cur.execute(statement)
            conn.commit()
            return True
        except Exception as exc:
            with contextlib.suppress(Exception):
                conn.rollback()
            raise DatabaseError(f"{name} RLS statement {index} failed: {exc}") from exc


def _ensure_prompt_studio_schema(backend: DatabaseBackend) -> None:
    """Run Prompt Studio migrations before standalone policy installation."""
    try:
        is_postgres = backend.backend_type.name == "POSTGRESQL"
    except AttributeError:
        return
    if not is_postgres:
        return
    from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase

    db = PromptStudioDatabase(":memory:", client_id="pg-rls-bootstrap", backend=backend)
    db.close()


def ensure_prompt_studio_rls(backend: DatabaseBackend) -> bool:
    """Apply Prompt Studio RLS statements if running against PostgreSQL.

    Returns True when the full policy set succeeds; False only for explicit no-op cases.
    """
    _ensure_prompt_studio_schema(backend)
    return _ensure_rls_policy_set(
        backend,
        name="prompt_studio",
        statements=build_prompt_studio_rls_sql(),
    )


def _ensure_chacha_schema(backend: DatabaseBackend) -> None:
    """Run ChaChaNotes migrations before standalone policy installation."""

    try:
        if not hasattr(backend, "backend_type") or backend.backend_type.name != "POSTGRESQL":
            return
    except Exception:
        return
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    db = CharactersRAGDB(":memory:", client_id="1", backend=backend)
    db.close_connection()


def ensure_chacha_rls(backend: DatabaseBackend) -> bool:
    _ensure_chacha_schema(backend)
    return _ensure_rls_policy_set(
        backend,
        name="chacha",
        statements=build_chacha_rls_sql(),
    )


SYNC_NOTES_PURGE_RLS_TABLES: tuple[str, ...] = (
    "sync_notes_deletion_barriers",
    "sync_notes_deletion_home",
    "sync_notes_purge_ack",
    "sync_notes_purge_attachment_ids",
    "sync_notes_purge_blob_receipts",
    "sync_notes_purge_plans",
    "sync_notes_purge_product_proofs",
    "sync_notes_purge_progress",
    "sync_notes_purge_replicas",
)
SYNC_NOTES_PURGE_OWNER = "owner_id = NULLIF(current_setting('app.current_user_id'::text, true), ''::text)"


def build_sync_notes_purge_rls_sql() -> list[str]:
    """Bind all 9 Sync_DB Notes deletion/purge tables to their owner on PostgreSQL (ADR-351)."""
    statements: list[str] = []
    for table in SYNC_NOTES_PURGE_RLS_TABLES:
        statements.extend((
            f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;",
            f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY;",
            f"DROP POLICY IF EXISTS sync_notes_purge_owner ON {table};",
            f"CREATE POLICY sync_notes_purge_owner ON {table} "
            f"USING ({SYNC_NOTES_PURGE_OWNER}) WITH CHECK ({SYNC_NOTES_PURGE_OWNER});",
        ))
    return statements


def _sync_notes_purge_rls_installed(
    backend: DatabaseBackend,
    *,
    connection: object | None = None,
) -> bool:
    """Return True when all 9 Sync Notes purge tables already have forced owner RLS installed."""
    placeholders = ", ".join(["%s"] * len(SYNC_NOTES_PURGE_RLS_TABLES))
    query = (
        "SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity, "  # nosec B608 -- placeholders only
        "       EXISTS("
        "         SELECT 1 FROM pg_policy p "
        "          WHERE p.polrelid = c.oid AND p.polname = 'sync_notes_purge_owner'"
        "       ) AS has_policy "
        "  FROM pg_class c "
        "  JOIN pg_namespace n ON n.oid = c.relnamespace "
        f" WHERE n.nspname = current_schema() AND c.relkind = 'r' AND c.relname IN ({placeholders})"
    )
    rows = backend.execute(query, SYNC_NOTES_PURGE_RLS_TABLES, connection=connection).rows or []
    by_name = {row["relname"]: row for row in rows if isinstance(row, dict) and "relname" in row}
    return all(
        (row := by_name.get(table)) is not None
        and bool(row.get("relrowsecurity"))
        and bool(row.get("relforcerowsecurity"))
        and bool(row.get("has_policy"))
        for table in SYNC_NOTES_PURGE_RLS_TABLES
    )


def ensure_sync_notes_purge_rls(backend: DatabaseBackend, *, connection: object | None = None) -> bool:
    """Install forced owner RLS policies for Sync Notes deletion/purge tables on PostgreSQL."""
    if not hasattr(backend, "backend_type") or backend.backend_type.name != "POSTGRESQL":
        return False
    if _sync_notes_purge_rls_installed(backend, connection=connection):
        return True
    statements = build_sync_notes_purge_rls_sql()
    if connection is not None:
        for statement in statements:
            backend.execute(statement, connection=connection)
        return True
    return _ensure_rls_policy_set(
        backend,
        name="sync_notes_purge",
        statements=statements,
    )
