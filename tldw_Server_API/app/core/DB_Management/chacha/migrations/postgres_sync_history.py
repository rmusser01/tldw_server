"""PostgreSQL catalog contracts for the two installed ChaCha v93–97 histories (ADR-152)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from tldw_Server_API.app.core.DB_Management.chacha import notes_purge_schema, notes_sync_receipt_schema
from tldw_Server_API.app.core.DB_Management.chacha.chat_files import POSTGRES_TABLE
from tldw_Server_API.app.core.DB_Management.chacha.migrations.sync_history import FORK_OBJECTS, identify
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

_OUTBOX_KIND = "CHECK ((kind = ANY (ARRAY['create'::text, 'tombstone'::text])))"
_OUTBOX_KIND_V111 = "CHECK ((kind = ANY (ARRAY['create'::text, 'update'::text, 'tombstone'::text])))"

# Actual shapes published by the two backends. Each column names its type and
# uses ! for NOT NULL. Constraints and index keys use PostgreSQL catalog syntax.
_TABLES = {
    "sync_outbox": (
        "seq bigint!, owner_id text!, object_domain text!, object_id text!, conversation_id text, kind text!, "
        "tombstone_payload_json text, state text!, attempts integer!, last_attempt_at text, last_error_code text, "
        "error_since text, created_at text!",
        {
            "CHECK (((kind = 'tombstone'::text) = (tombstone_payload_json IS NOT NULL)))",
            'CHECK ((attempts >= 0))',
            _OUTBOX_KIND,
            'CHECK ((length(object_id) > 0))',
            'CHECK ((length(owner_id) > 0))',
            "CHECK ((object_domain = ANY (ARRAY['chat.conversation'::text, 'chat.message'::text, 'notes.note'::text])))",
            "CHECK ((state = ANY (ARRAY['pending'::text, 'failed'::text])))",
            'PRIMARY KEY (seq)',
            'UNIQUE (owner_id, object_domain, object_id)',
        },
        {
            'idx_sync_outbox_owner_state_seq USING btree (owner_id, state, seq)',
            'sync_outbox_owner_id_object_domain_object_id_key USING btree (owner_id, object_domain, object_id)',
            'sync_outbox_pkey USING btree (seq)',
        },
    ),
    "document_chat_links": (
        "conversation_id text!, source_incarnation_id text!, owner_id text!, media_uuid text!",
        {
            "FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE",
            "PRIMARY KEY (conversation_id)",
        },
        {
            "document_chat_links_pkey USING btree (conversation_id)",
            "idx_document_chat_links_owner_media USING btree (owner_id, media_uuid)",
        },
    ),
    "message_files": (
        "message_id text!, position integer!, display_name text, mime_type text!, size_bytes integer!, sha256 text!, image_position integer, file_data bytea",
        {
            'CHECK ((("position" >= 0) AND ("position" < 16)))',
            "CHECK ((((image_position IS NULL) AND (file_data IS NOT NULL)) OR ((image_position IS NOT NULL) AND (file_data IS NULL))))",
            "CHECK ((size_bytes >= 0))",
            "FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE",
            'PRIMARY KEY (message_id, "position")',
        },
        {
            'message_files_pkey USING btree (message_id, "position")',
        },
    ),
    "notes_purge_export_receipts": (
        "owner_user_id text!, archive_digest text!, epoch text!",
        {
            "PRIMARY KEY (owner_user_id, archive_digest)",
        },
        {
            "notes_purge_export_receipts_pkey USING btree (owner_user_id, archive_digest)",
        },
    ),
    "notes_purge_first_link_roots": (
        "note_id text!, owner_user_id text!, root_receipt text!",
        {
            "FOREIGN KEY (note_id) REFERENCES notes_sync_first_create_receipts(note_id) ON DELETE CASCADE",
            "PRIMARY KEY (note_id)",
        },
        {
            "notes_purge_first_link_roots_pkey USING btree (note_id)",
        },
    ),
    "notes_purged_identities": (
        "owner_user_id text!, note_id text!, dataset_id text!, incarnation text!, purge_id text!",
        {
            "PRIMARY KEY (owner_user_id, note_id)",
        },
        {
            "notes_purged_identities_pkey USING btree (owner_user_id, note_id)",
        },
    ),
    "notes_sync_first_create_receipts": (
        "note_id text!, owner_user_id text!, receipt text!",
        {
            "FOREIGN KEY (note_id) REFERENCES notes(id) ON DELETE CASCADE",
            "PRIMARY KEY (note_id)",
        },
        {
            "notes_sync_first_create_receipts_pkey USING btree (note_id)",
        },
    ),
    "persona_visual_conversion_publications": (
        "source_id text!, user_id text!, persona_id text!, intent text!, authority_uuid text!, result_json text!",
        {
            "CHECK ((length(intent) = 64))",
            "FOREIGN KEY (source_id) REFERENCES persona_visual_conversion_sources(id) ON DELETE CASCADE",
            "PRIMARY KEY (source_id, intent)",
        },
        {
            "persona_visual_conversion_publications_pkey USING btree (source_id, intent)",
        },
    ),
    "persona_visual_conversion_sources": (
        "id text!, user_id text!, persona_id text!, checksum text!, byte_size bigint!, kind text!, created_at text!, expires_at text!, retained_at text, consumed_at text, authority_uuid text, publication_generation bigint!",
        {
            "CHECK (((byte_size > 0) AND (byte_size <= 104857600)))",
            "CHECK ((kind = ANY (ARRAY['video'::text, 'dsh_pet'::text])))",
            "CHECK ((length(checksum) = 64))",
            "FOREIGN KEY (persona_id) REFERENCES persona_profiles(id) ON DELETE CASCADE",
            "PRIMARY KEY (id)",
        },
        {
            "idx_persona_video_source_owner_expiry USING btree (user_id, persona_id, expires_at)",
            "persona_visual_conversion_sources_pkey USING btree (id)",
        },
    ),
    "research_study_outputs": (
        "owner_user_id text!, workspace_id text!, operation_id text!, request_fingerprint text!, output_kind text!, owner_id bigint!, generation_json text!, created_at text!",
        {
            "CHECK (((length(operation_id) >= 1) AND (length(operation_id) <= 256)))",
            "CHECK ((length(generation_json) <= 32768))",
            "CHECK ((length(request_fingerprint) = 64))",
            "CHECK ((output_kind = ANY (ARRAY['flashcards'::text, 'quiz'::text])))",
            "CHECK ((owner_id > 0))",
            "FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE",
            "PRIMARY KEY (owner_user_id, workspace_id, operation_id)",
            "UNIQUE (owner_user_id, workspace_id, output_kind, owner_id)",
        },
        {
            "research_study_output_page USING btree (owner_user_id, workspace_id, created_at DESC, operation_id)",
            "research_study_outputs_owner_user_id_workspace_id_output_ki_key USING btree (owner_user_id, workspace_id, output_kind, owner_id)",
            "research_study_outputs_pkey USING btree (owner_user_id, workspace_id, operation_id)",
        },
    ),
}

_VISUAL_CHECKS = {
    (
        "checkpoint",
        "persona_visual_assets_asset_role_check",
    ): "CHECK ((asset_role = ANY (ARRAY['frame'::text, 'still_pose'::text, 'sprite_sheet'::text, 'preview'::text, 'generated_candidate'::text])))",
    (
        "checkpoint",
        "persona_visual_packs_renderer_type_check",
    ): "CHECK ((renderer_type = ANY (ARRAY['sprite_frames'::text, 'sprite_sheet'::text, 'static_image'::text, 'live2d'::text])))",
    (
        "dev",
        "persona_visual_assets_asset_role_check",
    ): "CHECK ((asset_role = ANY (ARRAY['frame'::text, 'still_pose'::text, 'sprite_sheet'::text, 'preview'::text, 'generated_candidate'::text, 'video_clip'::text])))",
    (
        "dev",
        "persona_visual_packs_renderer_type_check",
    ): "CHECK ((renderer_type = ANY (ARRAY['sprite_frames'::text, 'sprite_sheet'::text, 'static_image'::text, 'live2d'::text, 'video_clips'::text])))",
}

_OWNER = "NULLIF(current_setting('app.current_user_id', true), '')"
_POLICIES = {
    "sync_outbox": ("sync_outbox_owner", "(owner_id = current_setting('app.current_user_id'::text, true))"),
    "document_chat_links": ("document_chat_links_owner", "owner_id = current_setting('app.current_user_id', true)"),
    "research_study_outputs": ("research_study_owner", "owner_user_id = current_setting('app.current_user_id', true)"),
    "persona_visual_conversion_sources": (
        "persona_video_sources_owner",
        "user_id = current_setting('app.current_user_id', true)",
    ),
    "persona_visual_conversion_publications": (
        "persona_video_publications_owner",
        "user_id = current_setting('app.current_user_id', true)",
    ),
    "notes_sync_first_create_receipts": (
        "notes_first_create_owner",
        f"{notes_sync_receipt_schema._OWNER} AND {notes_sync_receipt_schema._PARENT}",
    ),
    "notes_purge_first_link_roots": ("notes_purge_first_link_owner", f"owner_user_id = {_OWNER}"),
    "notes_purge_export_receipts": ("notes_purge_export_owner", f"owner_user_id = {_OWNER}"),
    "notes_purged_identities": ("notes_purged_identity_owner", f"owner_user_id = {_OWNER}"),
    "message_files": (
        "message_files_owner",
        "EXISTS (SELECT 1 FROM messages m WHERE m.id=message_files.message_id "
        "AND m.client_id=NULLIF(current_setting('app.current_user_id', true), ''))",
    ),
}


def verify_postgres_predecessor(ctx: Any, conn: Any, version: int) -> None:
    """Refuse a missing or stale marker paired with an already installed fork."""
    names = list(FORK_OBJECTS)
    if version < 92:
        names.extend(("research_study_outputs", "document_chat_links"))
    row = ctx.backend.execute(
        """SELECT EXISTS (SELECT 1 FROM pg_class WHERE relnamespace=current_schema()::regnamespace AND relname=ANY(%s))
               OR EXISTS (SELECT 1 FROM pg_proc WHERE pronamespace=current_schema()::regnamespace AND proname IN ('reject_purged_note_identity','advance_workspace_tool_binding_revision','advance_conversation_scope_epoch'))
               OR EXISTS (SELECT 1 FROM pg_attribute WHERE NOT attisdropped AND ((attrelid=to_regclass('conversations') AND attname='scope_epoch') OR (attrelid=to_regclass('workspaces') AND attname IN ('tool_policy_binding_revision','tool_policy_profile_id','tool_policy_profile_eligibility_epoch'))))
               OR EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid=to_regclass('persona_visual_packs')
                           AND conname='persona_visual_packs_renderer_type_check' AND strpos(pg_get_constraintdef(oid),%s)>0)""",
        (names, "'video_clips'"),
        connection=conn,
    )
    if row.scalar or _postgres_pins_present(ctx, conn):
        raise SchemaError(f"ChaCha PostgreSQL schema {version} already contains a later fork object.")
    if version == 92:
        postgres_history(ctx, conn, version)


def _guard(ctx: Any, conn: Any, required: bool) -> None:
    """Reject a missing, orphaned, disabled or replaced reservation trigger/function."""
    functions = ctx.backend.execute(
        """SELECT p.oid, p.prosrc, p.prosecdef, l.lanname, p.prorettype='trigger'::regtype AS returns_trigger,
                  p.proconfig, p.proowner = m.relowner AS owned
           FROM pg_proc p JOIN pg_language l ON l.oid=p.prolang CROSS JOIN pg_class m
           WHERE p.pronamespace=current_schema()::regnamespace AND p.proname='reject_purged_note_identity'
             AND m.oid='db_schema_version'::regclass""",
        connection=conn,
    ).rows
    triggers = ctx.backend.execute(
        """SELECT t.tgfoid, t.tgtype, t.tgenabled, t.tgqual IS NULL AND t.tgnargs=0 AS unconditional
           FROM pg_trigger t WHERE t.tgrelid='notes'::regclass AND t.tgname='notes_purged_write' AND NOT t.tgisinternal""",
        connection=conn,
    ).rows
    if not required and not functions and not triggers:
        return
    if required and len(functions) == len(triggers) == 1:
        f, t = functions[0], triggers[0]
        definition = next(sql for sql in notes_purge_schema.POSTGRES if sql.startswith("CREATE FUNCTION"))
        body = definition.split("$$")[1].strip()
        if (
            f["prosrc"].strip() == body
            and f["lanname"] == "plpgsql"
            and f["returns_trigger"]
            and f["owned"]
            and not f["prosecdef"]
            and f["proconfig"] is None
            and t["tgfoid"] == f["oid"]
            and t["tgtype"] == 23
            and t["tgenabled"] in ("A", "O")
            and t["unconditional"]
        ):
            return
    raise SchemaError("Incomplete or changed Notes purge reservation guard in PostgreSQL history.")


def _postgres_pins_present(ctx: Any, conn: Any) -> bool:
    """Accept the native nullable timestamp pair in the active schema."""
    rows = ctx.backend.execute(
        """SELECT c.relname, (a.atttypid='timestamptz'::regtype AND a.atttypmod=-1
                      AND NOT a.attnotnull AND NOT a.atthasdef AND a.attgenerated='' AND a.attidentity='') AS valid
             FROM pg_attribute a JOIN pg_class c ON c.oid=a.attrelid
            WHERE c.relnamespace=current_schema()::regnamespace AND c.relname IN ('notes','conversations')
              AND a.attname='pinned_at' AND NOT a.attisdropped""",
        connection=conn,
    ).rows
    if rows and {(row["relname"], row["valid"]) for row in rows} != {("notes", True), ("conversations", True)}:
        raise SchemaError("Unexpected PostgreSQL pin columns in ChaCha history.")
    return bool(rows)


def _review_undo_columns(ctx: Any, conn: Any) -> bool:
    """Both historical branches can predate dev's unversioned flashcard review Undo columns."""
    rows = ctx.backend.execute(
        """SELECT a.attname, format_type(a.atttypid,a.atttypmod) AS typ, a.attnotnull,
                  pg_get_expr(d.adbin,d.adrelid) AS default_expr
             FROM pg_attribute a LEFT JOIN pg_attrdef d ON (d.adrelid,d.adnum)=(a.attrelid,a.attnum)
            WHERE a.attrelid='flashcard_reviews'::regclass AND NOT a.attisdropped
              AND a.attname IN ('pre_review_state_json','deleted')""",
        connection=conn,
    ).rows
    if not rows:
        return False
    if {(r["attname"], r["typ"], r["attnotnull"], r["default_expr"]) for r in rows} != {
        ("pre_review_state_json", "text", False, None),
        ("deleted", "boolean", True, "false"),
    }:
        raise SchemaError("Unexpected PostgreSQL flashcard review Undo columns.")
    return True


def _postgres_revision_features(ctx: Any, conn: Any) -> tuple[bool, bool]:
    """Verify the released columns, constraints, trigger functions and row policies."""
    from ..workspace_tool_binding_schema import POSTGRES_V97_TOOL_BINDING_GUARD_BODY
    from .postgres_steps import POSTGRES_BINDING_GUARD, POSTGRES_SCOPE_EPOCH_BODY, POSTGRES_SCOPE_EPOCH_GUARD

    normalize = ctx.normalize_postgres_catalog_expression
    revisions = (
        (
            "conversations",
            {"scope_epoch": ("bigint", True, "0")},
            {"CHECK ((scope_epoch >= 0))"},
            "conversation_scope_epoch_advance",
            "advance_conversation_scope_epoch",
            POSTGRES_SCOPE_EPOCH_GUARD,
            POSTGRES_SCOPE_EPOCH_BODY,
        ),
        (
            "workspaces",
            {
                "tool_policy_profile_id": ("bigint", False, None),
                "tool_policy_profile_eligibility_epoch": ("text", False, None),
                "tool_policy_binding_revision": (
                    "text",
                    True,
                    "replace((gen_random_uuid())::text, '-'::text, ''::text)",
                ),
            },
            {"CHECK ((tool_policy_profile_id IS NULL))", "CHECK ((tool_policy_profile_eligibility_epoch IS NULL))"},
            "workspaces_tool_binding_revision_guard",
            "advance_workspace_tool_binding_revision",
            POSTGRES_BINDING_GUARD,
            POSTGRES_V97_TOOL_BINDING_GUARD_BODY,
        ),
    )
    present = []
    for table, expected, checks, trigger, function, guard_ddl, body in revisions:
        policies = ctx.backend.execute(
            """SELECT c.relrowsecurity, c.relforcerowsecurity, c.relowner=m.relowner AS owned,
                      p.policyname, p.qual, p.with_check, p.cmd, p.permissive, p.roles::text
                 FROM pg_class c JOIN pg_class m ON m.oid='db_schema_version'::regclass
                 LEFT JOIN pg_policies p ON p.tablename=c.relname AND p.schemaname=current_schema()
                WHERE c.oid=to_regclass(%s) AND c.relkind='r'""",
            (table,),
            connection=conn,
        ).rows
        predicate = normalize("client_id=current_setting('app.current_user_id',true)")
        if len(policies) != 1 or not all(
            (
                policies[0]["relrowsecurity"],
                policies[0]["relforcerowsecurity"],
                policies[0]["owned"],
                policies[0]["policyname"] == f"{table}_tenant_isolation",
                policies[0]["cmd"] == "ALL",
                policies[0]["permissive"] == "PERMISSIVE",
                policies[0]["roles"] == "{public}",
                normalize(policies[0]["qual"]) == predicate,
                normalize(policies[0]["with_check"]) == predicate,
            )
        ):
            raise SchemaError(f"Unsupported PostgreSQL tenant policy on {table}.")
        columns = ctx.backend.execute(
            """SELECT a.attname, format_type(a.atttypid,a.atttypmod) AS typ, a.attnotnull, a.attnum,
                      a.attidentity, a.attgenerated, pg_get_expr(d.adbin,d.adrelid) AS default_expr
                 FROM pg_attribute a LEFT JOIN pg_attrdef d ON (d.adrelid,d.adnum)=(a.attrelid,a.attnum)
                WHERE a.attrelid=to_regclass(%s) AND a.attname=ANY(%s) AND NOT a.attisdropped""",
            (table, list(expected)),
            connection=conn,
        ).rows
        keys = ctx.backend.execute(
            """SELECT pg_get_constraintdef(k.oid) AS definition, k.convalidated AND NOT k.condeferrable
                      AND coalesce((to_jsonb(k)->>'conenforced')::boolean,true) AS active
                 FROM pg_constraint k WHERE k.conrelid=to_regclass(%s) AND k.contype<>'n' AND k.conkey && %s::smallint[]""",
            (table, [c["attnum"] for c in columns]),
            connection=conn,
        ).rows
        functions = ctx.backend.execute(
            """SELECT p.oid, p.prosrc, l.lanname='plpgsql' AND p.prorettype='trigger'::regtype
                      AND p.proowner=c.relowner AND NOT p.prosecdef AND p.proconfig IS NULL AND p.pronargs=0 AS valid
                 FROM pg_proc p JOIN pg_language l ON l.oid=p.prolang JOIN pg_class c ON c.oid=to_regclass(%s)
                WHERE p.pronamespace=c.relnamespace AND p.proname=%s""",
            (table, function),
            connection=conn,
        ).rows
        triggers = ctx.backend.execute(
            """SELECT t.tgfoid, t.tgenabled IN ('O','A') AND NOT t.tgisinternal AS active,
                      pg_get_triggerdef(t.oid,true) AS definition, current_schema() AS schema_name
                 FROM pg_trigger t JOIN pg_class c ON c.oid=t.tgrelid
                WHERE c.relnamespace=current_schema()::regnamespace AND t.tgname=%s""",
            (trigger,),
            connection=conn,
        ).rows
        if not any((columns, keys, functions, triggers)):
            present.append(False)
            continue
        actual = {r["attname"]: (r["typ"], r["attnotnull"], r["default_expr"]) for r in columns}
        if (
            actual != expected
            or any(r["attidentity"] or r["attgenerated"] for r in columns)
            or {k["definition"] for k in keys} != checks
            or not all(k["active"] for k in keys)
            or len(triggers) != 1
            or len(functions) != 1
            or not triggers[0]["active"]
            or not functions[0]["valid"]
            or triggers[0]["tgfoid"] != functions[0]["oid"]
            or functions[0]["prosrc"] != body
            or normalize(triggers[0]["definition"].replace(triggers[0]["schema_name"] + ".", ""))
            != normalize(guard_ddl)
        ):
            raise SchemaError(f"Changed PostgreSQL revision columns or guards on {table}.")
        present.append(True)
    return present[0], present[1]


def postgres_history(
    ctx: Any, conn: Any, version: int, *, incoming: bool = False, require_outbox: bool = False
) -> str:
    """Read both branches' columns, keys, indexes, tenant authority and visual constraints."""
    has_undo_columns = _review_undo_columns(ctx, conn)
    pins = _postgres_pins_present(ctx, conn)
    names = list(_TABLES)

    def rows(sql: str):
        return ctx.backend.execute(sql, (names,), connection=conn).rows

    relations = {
        r["relname"]: r
        for r in rows(
            """SELECT c.relname,c.relkind,c.relrowsecurity,c.relforcerowsecurity,
                  c.relowner = (SELECT relowner FROM pg_class WHERE oid='db_schema_version'::regclass) AS owned
           FROM pg_class c WHERE c.relnamespace=current_schema()::regnamespace AND c.relname=ANY(%s)"""
        )
    }
    if (require_outbox or version >= 108) and "sync_outbox" not in relations:
        raise SchemaError("Missing PostgreSQL Sync outbox.")
    if incoming and "sync_outbox" in relations:
        if version != 99:
            raise SchemaError("Unexpected PostgreSQL outbox before the published version.")
        version = 98  # The deployed v99 outbox was added to either installed v98 history.
    columns = defaultdict(list)
    for r in rows(
        """SELECT c.relname, a.attname, format_type(a.atttypid,a.atttypmod) AS typ, a.attnotnull,
                  pg_get_expr(d.adbin,d.adrelid) AS default_expr, a.attidentity, a.attgenerated
           FROM pg_class c JOIN pg_attribute a ON a.attrelid=c.oid
           LEFT JOIN pg_attrdef d ON (d.adrelid,d.adnum)=(c.oid,a.attnum)
           WHERE c.relnamespace=current_schema()::regnamespace AND c.relname=ANY(%s) AND a.attnum>0 AND NOT a.attisdropped
           ORDER BY c.relname,a.attnum"""
    ):
        default = (
            "0"
            if (r["relname"], r["attname"]) == ("persona_visual_conversion_sources", "publication_generation")
            else None
        )
        identity = ""
        if r["relname"] == "sync_outbox":
            default = {"state": "'pending'::text", "attempts": "0"}.get(r["attname"])
            if version >= 111 and r["attname"] == "update_generation":
                default = "0"
            if r["attname"] == "seq":
                identity = "a"
        if r["default_expr"] != default or r["attidentity"] != identity or r["attgenerated"]:
            raise SchemaError(f"Changed PostgreSQL default or generated column on {r['relname']}.")
        columns[r["relname"]].append(r["attname"] + " " + r["typ"] + ("!" if r["attnotnull"] else ""))
    constraints = defaultdict(set)
    for r in rows(
        """SELECT c.relname,pg_get_constraintdef(k.oid) AS definition,
                  k.convalidated AND NOT k.condeferrable AND coalesce((to_jsonb(k)->>'conenforced')::boolean,true) AS active
           FROM pg_class c JOIN pg_constraint k ON k.conrelid=c.oid
           WHERE c.relnamespace=current_schema()::regnamespace AND c.relname=ANY(%s) AND k.contype <> 'n'"""
    ):
        if not r["active"]:
            raise SchemaError(f"Inactive constraint on {r['relname']}.")
        constraints[r["relname"]].add(r["definition"])
    indexes = defaultdict(set)
    for r in rows(
        """SELECT c.relname, i.relname AS name, pg_get_indexdef(i.oid) AS definition, x.indisready AND x.indisvalid AS active
           FROM pg_class c JOIN pg_index x ON x.indrelid=c.oid JOIN pg_class i ON i.oid=x.indexrelid
           WHERE c.relnamespace=current_schema()::regnamespace AND c.relname=ANY(%s)"""
    ):
        if not r["active"]:
            raise SchemaError(f"Inactive index on {r['relname']}.")
        indexes[r["relname"]].add(r["name"] + " USING " + r["definition"].partition(" USING ")[2])
    policies = defaultdict(list)
    for r in rows(
        """SELECT tablename,policyname,qual,with_check,cmd,permissive,roles::text FROM pg_policies
           WHERE schemaname=current_schema() AND tablename=ANY(%s)"""
    ):
        policies[r["tablename"]].append(r)

    for name, table in relations.items():
        cols, keys, idxs = _TABLES[name]
        if name == "sync_outbox" and version >= 111:
            cols += ", update_generation bigint!"
            keys = (keys - {_OUTBOX_KIND}) | {_OUTBOX_KIND_V111}
        if (
            table["relkind"] != "r"
            or not table["owned"]
            or ", ".join(columns[name]) != cols
            or keys != constraints[name]
            or idxs != indexes[name]
        ):
            raise SchemaError(f"Unsupported PostgreSQL columns, ownership, constraints or indexes for {name}.")
        if (
            name == "research_study_outputs"
            and version == 92
            and not (policies[name] or table["relrowsecurity"] or table["relforcerowsecurity"])
        ):
            # The unpublished Study-only v92 predecessor installed its table before the v93 owner-policy step.
            continue
        if name == "message_files" and version < 98:
            if policies[name] or table["relrowsecurity"] or table["relforcerowsecurity"]:
                raise SchemaError("Unrecognized PostgreSQL message_files owner policy in checkpoint history.")
            continue
        expected_name, expression = _POLICIES[name]
        normalize = ctx.normalize_postgres_catalog_expression
        if table["relrowsecurity"] and table["relforcerowsecurity"] and len(policies[name]) == 1:
            pol = policies[name][0]
            if (
                pol["policyname"] == expected_name
                and pol["cmd"] == "ALL"
                and pol["permissive"] == "PERMISSIVE"
                and pol["roles"] == "{public}"
                and normalize(pol["qual"]) == normalize(expression)
                and normalize(pol["with_check"]) == normalize(expression)
            ):
                continue
        raise SchemaError(f"Unsupported PostgreSQL tenant policy for {name}.")

    visual_checks = ctx.backend.execute(
        """SELECT k.conname,pg_get_constraintdef(k.oid) AS definition FROM pg_constraint k
           WHERE (k.conrelid,k.conname) IN (('persona_visual_packs'::regclass,'persona_visual_packs_renderer_type_check'),
                                            ('persona_visual_assets'::regclass,'persona_visual_assets_asset_role_check'))
             AND k.convalidated AND coalesce((to_jsonb(k)->>'conenforced')::boolean,true)""",
        connection=conn,
    ).rows
    checks = {r["conname"]: r["definition"] for r in visual_checks}
    candidates = [
        variant
        for variant in ("dev", "checkpoint")
        if checks == {k: v for (line, k), v in _VISUAL_CHECKS.items() if line == variant}
    ]
    if len(candidates) != 1:
        raise SchemaError("Unsupported PostgreSQL Persona visual constraints in ChaCha schema.")
    scope, binding = _postgres_revision_features(ctx, conn)
    chat = version in (92, 93, 98) and ctx.backend.table_exists("message_insertion_order", connection=conn)
    if chat:
        from .postgres_steps import verify_postgres_order_catalog

        verify_postgres_order_catalog(ctx, conn)
    if version == 92:
        if (
            not pins
            and not scope
            and not binding
            and (set(relations) in ({"document_chat_links"}, {"research_study_outputs"}) or (chat and not relations))
            and candidates == ["checkpoint"]
        ):
            _guard(ctx, conn, False)
            return "predecessor"
        raise SchemaError("Unrecognized Document Workspace/Study predecessor at PostgreSQL version 92.")
    if "document_chat_links" not in relations:
        raise SchemaError("Missing PostgreSQL Document Workspace chat links in ChaCha history.")

    def group(*tables: str) -> bool:
        found = set(tables).intersection(relations)
        if found and len(found) != len(tables):
            raise SchemaError("Incomplete PostgreSQL schema for " + ", ".join(tables))
        return bool(found)

    purge = group("notes_purged_identities", "notes_purge_export_receipts", "notes_purge_first_link_roots")
    _guard(ctx, conn, purge)
    history = identify(
        min(version, 99),  # Both histories are joined from v99 onward.
        (
            group("research_study_outputs"),
            candidates == ["dev"],
            group("persona_visual_conversion_sources", "persona_visual_conversion_publications"),
            scope,
            binding,
            group("notes_sync_first_create_receipts"),
            purge,
            group("message_files"),
        ),
        postgres=True,
        pins=pins,
        chat=chat,
    )
    if history in ("joined", "joined_before_pins") and not has_undo_columns:
        raise SchemaError("Missing PostgreSQL flashcard review Undo columns in joined catalog.")
    if (
        history == "checkpoint"
        and ctx.backend.execute(
            "SELECT EXISTS(SELECT 1 FROM db_schema_version WHERE schema_name='chat_document_generator') "
            "OR EXISTS(SELECT 1 FROM pg_class WHERE relnamespace=current_schema()::regnamespace "
            "AND relname='uq_flashcard_active_review_scope')",
            connection=conn,
        ).scalar
    ):
        raise SchemaError("Mixed ChaCha history: dev completed a later migration on the checkpoint database.")
    return history


def upgrade_postgres(ctx: Any, conn: Any, version: int) -> None:
    """Join both release ladders while holding the schema writer's PostgreSQL transaction."""
    from . import postgres_steps

    history = postgres_history(ctx, conn, version, incoming=True)
    if history == "joined":
        return
    if not _review_undo_columns(ctx, conn):
        ctx.backend.execute(
            "ALTER TABLE flashcard_reviews ADD COLUMN pre_review_state_json TEXT, "
            "ADD COLUMN deleted BOOLEAN NOT NULL DEFAULT FALSE",
            connection=conn,
        )
    if history in ("checkpoint", "chat_document"):
        postgres_steps.install_research_study(ctx, conn)
    if history == "checkpoint" or version == 93:
        postgres_steps.install_persona_video(ctx, conn)
    if history == "checkpoint" or version < 95:
        postgres_steps.install_persona_conversion(ctx, conn)
    if history == "checkpoint" or version < 96:
        postgres_steps.install_conversation_scope_epoch(ctx, conn)
    if history == "checkpoint" or version < 97:
        postgres_steps.install_workspace_tool_binding_revision(ctx, conn)
    for level, statements in (
        (93, notes_sync_receipt_schema.POSTGRES_DDL),
        (94, notes_purge_schema.POSTGRES),
        (95, (POSTGRES_TABLE,)),
    ):
        if history in ("chat", "chat_document", "dev") or version < level:
            for sql in statements:
                ctx.backend.execute(sql, connection=conn)
    if history != "joined_before_pins":
        name, predicate = _POLICIES["message_files"]
        for sql in (
            "ALTER TABLE message_files ENABLE ROW LEVEL SECURITY",
            "ALTER TABLE message_files FORCE ROW LEVEL SECURITY",
            f"CREATE POLICY {name} ON message_files USING ({predicate}) WITH CHECK ({predicate})",
        ):
            ctx.backend.execute(sql, connection=conn)
    # Checkpoint installations may predate the separately initialized dev surfaces.
    # Use their migration owners on this same connection before publishing v99.
    from tldw_Server_API.app.core.DB_Management.chacha import document_generator_schema, feedback_schema

    ctx.db.ensure_chat_grammars_table(connection=conn)
    feedback_schema.ensure_postgres_in_transaction(ctx.backend, conn)
    document_generator_schema.ensure_postgres_in_transaction(
        ctx.backend, conn, ctx.normalize_postgres_catalog_expression
    )
    if version < 98 or history in ("chat", "joined_before_pins"):
        postgres_steps.install_note_and_conversation_pins(ctx, conn)
    postgres_history(ctx, conn, 99)
    row = ctx.backend.execute(
        "UPDATE db_schema_version SET version=99 WHERE schema_name=%s AND version=%s RETURNING version",
        (ctx.schema_name, version),
        connection=conn,
    )
    if row.rowcount != 1:
        raise SchemaError("ChaCha PostgreSQL history changed during migration.")
