"""ChaCha study tables isolate accounts by RLS on a shared PostgreSQL.

On PostgreSQL every account's decks, flashcards, templates, study packs,
source-review plans, keywords, and study suggestions share one set of tables.
These tests run as a NOSUPERUSER NOBYPASSRLS role (a superuser is exempt from
RLS even under FORCE) against a real PostgreSQL instance to prove:

1. Read isolation (`USING`) across every study table (including join/suggestion tables).
2. Write isolation (`WITH CHECK`) rejects cross-user inserts on every study table.
3. `flashcard_templates` name uniqueness is scoped per owner `(client_id, name)`
   with idempotent upgrade from legacy global index and `ConflictError` mapping.
4. MCP Flashcards writes carry the calling user's `client_id` and isolate tenants.
5. Startup non-owner RLS verification passes against the bootstrapped schema.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import psycopg
import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import (
    BackendType,
    DatabaseBackend,
    DatabaseError,
)
from tldw_Server_API.app.core.DB_Management.chacha import postgres_schema
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    ConflictError,
)
from tldw_Server_API.app.core.MCP_unified.modules.implementations.flashcards_module import (
    FlashcardsModule,
)
from tldw_Server_API.app.services import startup_infra_services as infra

pytestmark = [pytest.mark.integration, pytest.mark.postgres, pytest.mark.owner_isolation]

OWNER_COLUMN_STUDY_TABLES = (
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
    "source_review_plans",
    "source_review_occurrences",
    "suggestion_snapshots",
    "suggestion_generation_links",
)

ALL_STUDY_TABLES = OWNER_COLUMN_STUDY_TABLES + ("flashcard_keywords",)


def _seed_every_study_table(db: CharactersRAGDB) -> dict[str, object]:
    deck = db.flashcard_store.add_deck("Alice private deck")
    card_uuid = db.flashcard_store.add_flashcard(
        {
            "deck_id": deck,
            "front": "Alice front",
            "back": "Alice back",
            "tags": ["alice-private-tag"],
        }
    )
    with db.transaction() as conn:
        card_id = int(
            conn.execute("SELECT id FROM flashcards WHERE uuid = ?", (card_uuid,)).fetchone()["id"]
        )
        kw_row = conn.execute(
            "SELECT keyword_id FROM flashcard_keywords WHERE card_id = ? LIMIT 1",
            (card_id,),
        ).fetchone()
    assert kw_row is not None
    keyword_id = int(kw_row["keyword_id"])

    db.flashcard_store.review_flashcard(card_uuid, 3)
    db.flashcard_store.add_flashcard_asset(image_bytes=b"alice-private", mime_type="image/png")
    template_id = db.flashcard_store.add_flashcard_template(
        name="Alice template",
        model_type="basic",
        front_template="Alice front",
        back_template="Alice back",
    )
    db.flashcard_store.upsert_deck_share(deck, user_id=4, shared_by=int(db.client_id))
    pack = db.flashcard_store.create_study_pack(
        title="Alice pack",
        workspace_id=None,
        deck_id=deck,
        source_bundle_json={"items": [{"source_type": "note", "source_id": "alice-note"}]},
        generation_options_json={"deck_mode": "new"},
    )
    db.flashcard_store.publish_study_pack_job(db.client_id, "uuid:shared", lambda: {"pack_id": pack})
    db.flashcard_store.add_study_pack_cards(pack, [card_uuid])
    db.flashcard_store.add_flashcard_citations(
        card_uuid,
        [{"source_type": "note", "source_id": "alice-note", "citation_text": "Alice evidence"}],
    )
    plan_id = db.workspace_store.create_source_review_plan(
        title="Alice review plan",
        starts_on="2026-12-22",
        timezone_name="UTC",
        source_bundle_json={"items": [{"source_type": "note", "source_id": "alice-note"}]},
        schedule=[
            {
                "offset_value": 1,
                "offset_unit": "day",
                "activity_type": "flashcards",
                "due_at": "2026-12-25T00:00:00Z",
            }
        ],
    )
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="flashcards",
        activity_type="flashcard_review_session",
        anchor_type="flashcard_review_session",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={"topics": [{"display_label": "Alice private topic"}]},
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=snapshot_id,
        target_service="flashcards",
        target_type="deck",
        target_id=f"deck:{deck}",
        selection_fingerprint="alice-fp",
    )
    return {
        "deck_id": deck,
        "card_uuid": card_uuid,
        "card_id": card_id,
        "keyword_id": keyword_id,
        "template_id": template_id,
        "pack_id": pack,
        "plan_id": plan_id,
        "snapshot_id": snapshot_id,
    }


def _owned_counts(db: CharactersRAGDB, owner: str) -> dict[str, int]:
    """Count ``owner``'s rows per table with no app-level owner filter."""
    with db.transaction() as conn:
        counts = {
            table: conn.execute(
                f"SELECT count(*) AS n FROM {table} WHERE client_id = ?",  # nosec B608 - fixed table list
                (owner,),
            ).fetchone()["n"]
            for table in OWNER_COLUMN_STUDY_TABLES
        }
        counts["flashcard_keywords"] = conn.execute(
            "SELECT count(*) AS n FROM flashcard_keywords"
        ).fetchone()["n"]
        return counts


def _assert_rls_rejected(exc: BaseException) -> None:
    """Confirm the error came from PostgreSQL RLS enforcement (42501)."""
    text = str(exc).lower()
    seen: list[BaseException] = []
    current: BaseException | None = exc
    sqlstates: set[str] = set()
    while current is not None and current not in seen:
        seen.append(current)
        code = getattr(current, "sqlstate", None) or getattr(current, "pgcode", None)
        if code:
            sqlstates.add(str(code))
        current = current.__cause__ or current.__context__
    assert "42501" in sqlstates or "row-level security" in text, (
        f"Expected PostgreSQL RLS rejection (42501), got {type(exc).__name__}: {exc}"
    )


def test_second_user_cannot_read_first_users_study_rows(
    pg_restricted_backend: DatabaseBackend,
) -> None:
    alice = CharactersRAGDB(db_path=":memory:", client_id="930001", backend=pg_restricted_backend)
    bob = CharactersRAGDB(db_path=":memory:", client_id="930002", backend=pg_restricted_backend)
    try:
        _seed_every_study_table(alice)

        seen_by_owner = _owned_counts(alice, alice.client_id)
        assert all(seen_by_owner.values()), f"seed missed a table: {seen_by_owner}"

        assert _owned_counts(bob, alice.client_id) == dict.fromkeys(ALL_STUDY_TABLES, 0)

        assert bob.flashcard_store.get_study_pack_job_result(alice.client_id, "uuid:shared") is None
        bob_result = {"pack_id": 702}
        assert (
            bob.flashcard_store.publish_study_pack_job(bob.client_id, "uuid:shared", lambda: bob_result)
            == bob_result
        )
        assert alice.flashcard_store.get_study_pack_job_result(alice.client_id, "uuid:shared") != bob_result

        with bob.transaction() as conn:
            forced = {
                row["relname"]
                for row in conn.execute(
                    "SELECT relname FROM pg_class WHERE relname = ANY(?) "
                    "AND relrowsecurity AND relforcerowsecurity",
                    (list(ALL_STUDY_TABLES),),
                ).fetchall()
            }
        assert forced == set(ALL_STUDY_TABLES)
    finally:
        alice.close_connection()
        bob.close_connection()


PRIVATE_STUDY = (
    "quizzes",
    "quiz_questions",
    "quiz_attempts",
    "quiz_remediation_conversions",
    "study_assistant_threads",
    "study_assistant_messages",
    "suggestion_snapshots",
    "suggestion_generation_links",
    "flashcard_keywords",
)


def test_private_study_policies_are_installed(pg_restricted_backend: DatabaseBackend) -> None:
    """Schema owners must be bound by the same policies as serving roles."""
    db = CharactersRAGDB(db_path=":memory:", client_id="930001", backend=pg_restricted_backend)
    try:
        with db.transaction() as conn:
            rows = conn.execute(
                "SELECT relname, relrowsecurity, relforcerowsecurity FROM pg_class "
                "WHERE relnamespace='public'::regnamespace AND relkind='r'"
            ).fetchall()
            from tldw_Server_API.app.core.DB_Management.chacha.private_owner_rls import PRIVATE_TABLES

            assert set(PRIVATE_STUDY) | {"chat_grammars", "manuscript_versions", "persona_setup_events"} <= set(
                PRIVATE_TABLES
            )
            assert set(PRIVATE_TABLES) <= {
                row["relname"] for row in rows if row["relrowsecurity"] and row["relforcerowsecurity"]
            }
    finally:
        db.close_connection()


def test_private_rows_and_parent_links_follow_session_owner(pg_restricted_backend):
    """Owner paths work and a second restricted checkout cannot read or attach to them."""
    from tldw_Server_API.app.core.DB_Management.backends.base import AuthorizationDeniedError

    alice = CharactersRAGDB(db_path=":memory:", client_id="930001", backend=pg_restricted_backend)
    bob = CharactersRAGDB(db_path=":memory:", client_id="930002", backend=pg_restricted_backend)
    try:
        with alice.transaction() as conn:
            snapshot = conn.execute(
                "INSERT INTO suggestion_snapshots(service,activity_type,anchor_type,anchor_id,suggestion_type,"
                "payload_json,client_id) VALUES ('study','read','note',1,'quiz','{}',?) RETURNING id",
                (alice.client_id,),
            ).fetchone()["id"]
            conn.execute("INSERT INTO quizzes(name,client_id) VALUES ('private',?)", (alice.client_id,))
            conn.execute("INSERT INTO persona_profiles(id,user_id,name) VALUES ('p',?,'private')", (alice.client_id,))
            conn.execute(
                "INSERT INTO manuscript_projects(id,title,client_id) VALUES ('m','private',?)", (alice.client_id,)
            )
            conn.execute(
                "INSERT INTO chat_grammars(id,name,grammar_text,client_id) VALUES ('g','test','test',?)",
                (alice.client_id,),
            )
            assert conn.execute("SELECT id FROM suggestion_snapshots").fetchone()["id"] == snapshot
        with bob.transaction() as conn:
            assert not conn.execute("SELECT id FROM suggestion_snapshots").fetchall()
            assert not conn.execute("SELECT id FROM chat_grammars").fetchall()
            assert not conn.execute("SELECT id FROM quizzes").fetchall()
            assert not conn.execute("SELECT id FROM persona_profiles").fetchall()
            assert not conn.execute("DELETE FROM manuscript_projects RETURNING id").fetchall()
        with pytest.raises(AuthorizationDeniedError), bob.transaction() as conn:
            conn.execute("INSERT INTO quizzes(name,client_id) VALUES ('wrong',?)", (alice.client_id,))
        with pytest.raises(AuthorizationDeniedError), bob.transaction() as conn:
            conn.execute(
                "INSERT INTO suggestion_generation_links(snapshot_id,target_service,target_type,target_id,"
                "selection_fingerprint,client_id) VALUES (?,'study','quiz','1','fp',?)",
                (snapshot, bob.client_id),
            )
    finally:
        bob.close_connection()
        alice.close_connection()


def test_owner_bootstrap_repairs_private_policy_drift(pg_restricted_backend: DatabaseBackend) -> None:
    """Reopen a current-version database whose write policy has drifted."""
    db = CharactersRAGDB(db_path=":memory:", client_id="930001", backend=pg_restricted_backend)
    try:
        with db.transaction() as conn:
            conn.execute("ALTER POLICY private_owner ON quizzes WITH CHECK (false)")
    finally:
        db.close_connection()
    reopened = CharactersRAGDB(db_path=":memory:", client_id="930001", backend=pg_restricted_backend)
    try:
        with reopened.transaction() as conn:
            conn.execute("INSERT INTO quizzes(name,client_id) VALUES ('owner',?)", (reopened.client_id,))
    finally:
        reopened.close_connection()


def test_workspace_children_follow_workspace_owner(pg_restricted_backend: DatabaseBackend) -> None:
    """The workspace grants access, even when a different actor is recorded."""
    from tldw_Server_API.app.core.DB_Management.backends.base import AuthorizationDeniedError

    alice = CharactersRAGDB(db_path=":memory:", client_id="930001", backend=pg_restricted_backend)
    bob = CharactersRAGDB(db_path=":memory:", client_id="930002", backend=pg_restricted_backend)
    insert = (
        "INSERT INTO workspace_activity_events(workspace_id,event_id,event_type,category,summary,client_id) "
        "VALUES ('w',?,'update','notes','record',?)"
    )
    try:
        with alice.transaction() as conn:
            conn.execute("INSERT INTO workspaces(id,name,client_id) VALUES ('w','private',?)", (alice.client_id,))
            conn.execute(insert, ("e", bob.client_id))
            assert conn.execute("SELECT event_id FROM workspace_activity_events").fetchone()["event_id"] == "e"
        with bob.transaction() as conn:
            assert not conn.execute("SELECT event_id FROM workspace_activity_events").fetchall()
        with pytest.raises(AuthorizationDeniedError), bob.transaction() as conn:
            conn.execute(insert, ("other", bob.client_id))
    finally:
        bob.close_connection()
        alice.close_connection()


def test_flashcard_keyword_requires_both_parents_and_a_bound_owner(pg_restricted_backend: DatabaseBackend) -> None:
    """A private card cannot confer access to a different user's keyword."""
    from tldw_Server_API.app.core.DB_Management.backends.base import AuthorizationDeniedError

    alice = CharactersRAGDB(db_path=":memory:", client_id="930001", backend=pg_restricted_backend)
    bob = CharactersRAGDB(db_path=":memory:", client_id="930002", backend=pg_restricted_backend)
    try:
        deck = alice.flashcard_store.add_deck("private")
        card_uuid = alice.flashcard_store.add_flashcard({"deck_id": deck, "front": "front", "back": "back"})
        create_keyword = "INSERT INTO chacha_keywords(sync_id,keyword,client_id) VALUES (?,?,?) RETURNING id"
        link = "INSERT INTO flashcard_keywords(card_id,keyword_id) VALUES (?,?)"
        with alice.transaction() as conn:
            card = conn.execute("SELECT id FROM flashcards WHERE uuid = ?", (card_uuid,)).fetchone()["id"]
            own = conn.execute(create_keyword, ("a", "own", alice.client_id)).fetchone()["id"]
            conn.execute(link, (card, own))
            assert conn.execute("SELECT card_id FROM flashcard_keywords").fetchone()["card_id"] == card
            conn.execute("SELECT set_config('app.current_user_id', '', true)")
            assert not conn.execute("SELECT card_id FROM flashcard_keywords").fetchall()
        with bob.transaction() as conn:
            other = conn.execute(create_keyword, ("b", "other", bob.client_id)).fetchone()["id"]
            assert not conn.execute("SELECT card_id FROM flashcard_keywords").fetchall()
        with pytest.raises(AuthorizationDeniedError), alice.transaction() as conn:
            conn.execute(link, (card, other))
        with pytest.raises(AuthorizationDeniedError), bob.transaction() as conn:
            conn.execute(link, (card, other))
    finally:
        bob.close_connection()
        alice.close_connection()


def test_with_check_rejects_cross_user_writes_on_every_study_table(
    pg_restricted_backend: DatabaseBackend,
) -> None:
    """WITH CHECK must reject cross-tenant INSERTs on every study table under a restricted role."""
    alice = CharactersRAGDB(db_path=":memory:", client_id="930011", backend=pg_restricted_backend)
    bob = CharactersRAGDB(db_path=":memory:", client_id="930012", backend=pg_restricted_backend)
    try:
        alice_ids = _seed_every_study_table(alice)
        bob_deck = bob.flashcard_store.add_deck("Bob own deck")
        bob_card_uuid = bob.flashcard_store.add_flashcard(
            {"deck_id": bob_deck, "front": "Bob front", "back": "Bob back", "tags": ["bob-own-tag"]}
        )
        with bob.transaction() as conn:
            bob_card_id = int(
                conn.execute("SELECT id FROM flashcards WHERE uuid = ?", (bob_card_uuid,)).fetchone()["id"]
            )
            bob_kw_id = int(
                conn.execute(
                    "SELECT keyword_id FROM flashcard_keywords WHERE card_id = ? LIMIT 1",
                    (bob_card_id,),
                ).fetchone()["keyword_id"]
            )
        bob_pack = bob.flashcard_store.create_study_pack(
            title="Bob pack",
            workspace_id=None,
            deck_id=bob_deck,
            source_bundle_json={"items": [{"source_type": "note", "source_id": "bob-note"}]},
            generation_options_json={"deck_mode": "new"},
        )
        bob_plan = bob.workspace_store.create_source_review_plan(
            title="Bob plan",
            starts_on="2026-12-22",
            timezone_name="UTC",
            source_bundle_json={"items": [{"source_type": "note", "source_id": "bob-note"}]},
            schedule=[
                {
                    "offset_value": 1,
                    "offset_unit": "day",
                    "activity_type": "flashcards",
                    "due_at": "2026-12-25T00:00:00Z",
                }
            ],
        )
        bob_snapshot = bob.flashcard_store.create_suggestion_snapshot(
            service="flashcards",
            activity_type="flashcard_review_session",
            anchor_type="flashcard_review_session",
            anchor_id=202,
            suggestion_type="study_suggestions",
            payload_json={"topics": []},
        )

        spoofed_uuid = str(uuid.uuid4())
        spoofed_asset_uuid = str(uuid.uuid4())
        cases: list[tuple[str, str, tuple[object, ...]]] = [
            (
                "decks",
                "INSERT INTO decks(name, client_id) VALUES(?, ?)",
                ("Spoofed deck", alice.client_id),
            ),
            (
                "flashcards",
                "INSERT INTO flashcards(uuid, deck_id, front, back, client_id) VALUES(?, ?, ?, ?, ?)",
                (spoofed_uuid, bob_deck, "Spoofed Q", "Spoofed A", alice.client_id),
            ),
            (
                "flashcard_reviews",
                "INSERT INTO flashcard_reviews(card_id, rating, client_id) VALUES(?, ?, ?)",
                (bob_card_id, 3, alice.client_id),
            ),
            (
                "flashcard_review_sessions",
                "INSERT INTO flashcard_review_sessions(client_id) VALUES(?)",
                (alice.client_id,),
            ),
            (
                "flashcard_assets",
                "INSERT INTO flashcard_assets(uuid, mime_type, byte_size, sha256, image_data, client_id) "
                "VALUES(?, ?, ?, ?, ?, ?)",
                (spoofed_asset_uuid, "image/png", 1, "a" * 64, b"x", alice.client_id),
            ),
            (
                "flashcard_templates",
                "INSERT INTO flashcard_templates(name, model_type, front_template, client_id) VALUES(?, ?, ?, ?)",
                ("Spoofed template", "basic", "Front", alice.client_id),
            ),
            (
                "deck_shares",
                "INSERT INTO deck_shares(deck_id, user_id, role, shared_by, client_id) VALUES(?, ?, ?, ?, ?)",
                (bob_deck, 99, "viewer", 930012, alice.client_id),
            ),
            (
                "study_packs",
                "INSERT INTO study_packs(title, deck_id, source_bundle_json, generation_options_json, client_id) "
                "VALUES(?, ?, ?, ?, ?)",
                ("Spoofed pack", bob_deck, "{}", "{}", alice.client_id),
            ),
            (
                "study_pack_job_receipts",
                "INSERT INTO study_pack_job_receipts(client_id, job_key) VALUES(?, ?)",
                (alice.client_id, "uuid:spoofed"),
            ),
            (
                "study_pack_cards",
                "INSERT INTO study_pack_cards(study_pack_id, flashcard_uuid, client_id) VALUES(?, ?, ?)",
                (bob_pack, bob_card_uuid, alice.client_id),
            ),
            (
                "flashcard_citations",
                "INSERT INTO flashcard_citations(flashcard_uuid, source_type, source_id, client_id) "
                "VALUES(?, ?, ?, ?)",
                (bob_card_uuid, "note", "n1", alice.client_id),
            ),
            (
                "source_review_plans",
                "INSERT INTO source_review_plans(title, starts_on, timezone, source_bundle_json, client_id) "
                "VALUES(?, ?, ?, ?, ?)",
                ("Spoofed plan", "2026-12-22", "UTC", "{}", alice.client_id),
            ),
            (
                "source_review_occurrences",
                "INSERT INTO source_review_occurrences(plan_id, offset_value, offset_unit, activity_type, "
                "due_at, status, client_id) VALUES(?, ?, ?, ?, ?, ?, ?)",
                (bob_plan, 1, "day", "flashcards", "2026-12-26T00:00:00Z", "pending", alice.client_id),
            ),
            (
                "source_review_occurrences(foreign_parent)",
                "INSERT INTO source_review_occurrences(plan_id, offset_value, offset_unit, activity_type, "
                "due_at, status, client_id) VALUES(?, ?, ?, ?, ?, ?, ?)",
                (alice_ids["plan_id"], 1, "day", "flashcards", "2026-12-26T00:00:00Z", "pending", bob.client_id),
            ),
            (
                "suggestion_snapshots",
                "INSERT INTO suggestion_snapshots(service, activity_type, anchor_type, anchor_id, "
                "suggestion_type, payload_json, client_id) VALUES(?, ?, ?, ?, ?, ?, ?)",
                ("flashcards", "review", "deck", 1, "study_suggestions", "{}", alice.client_id),
            ),
            (
                "suggestion_generation_links",
                "INSERT INTO suggestion_generation_links(snapshot_id, target_service, target_type, "
                "target_id, selection_fingerprint, client_id) VALUES(?, ?, ?, ?, ?, ?)",
                (bob_snapshot, "flashcards", "deck", "d1", "fp-spoof", alice.client_id),
            ),
            (
                "suggestion_generation_links(foreign_parent)",
                "INSERT INTO suggestion_generation_links(snapshot_id, target_service, target_type, "
                "target_id, selection_fingerprint, client_id) VALUES(?, ?, ?, ?, ?, ?)",
                (alice_ids["snapshot_id"], "flashcards", "deck", "d1", "fp-foreign", bob.client_id),
            ),
            (
                "flashcard_keywords(foreign_card)",
                "INSERT INTO flashcard_keywords(card_id, keyword_id) VALUES(?, ?)",
                (alice_ids["card_id"], bob_kw_id),
            ),
            (
                "flashcard_keywords(foreign_keyword)",
                "INSERT INTO flashcard_keywords(card_id, keyword_id) VALUES(?, ?)",
                (bob_card_id, alice_ids["keyword_id"]),
            ),
        ]

        checked_tables = {label.split("(")[0] for label, _, _ in cases}
        assert checked_tables == set(ALL_STUDY_TABLES)

        for label, sql, params in cases:
            pg_sql = sql.replace("?", "%s")
            with pytest.raises(psycopg.errors.InsufficientPrivilege) as exc_info:
                with pg_restricted_backend.transaction() as raw_conn, raw_conn.cursor() as cur:
                    cur.execute("SELECT set_config('app.current_user_id', %s, true)", (bob.client_id,))
                    cur.execute(pg_sql, params)
            _assert_rls_rejected(exc_info.value)

        # Bob can still write to his own flashcard_keywords, suggestion_snapshots, and links.
        bob_snapshot_2 = bob.flashcard_store.create_suggestion_snapshot(
            service="flashcards",
            activity_type="flashcard_review_session",
            anchor_type="flashcard_review_session",
            anchor_id=203,
            suggestion_type="study_suggestions",
            payload_json={"topics": []},
        )
        bob_link_id = bob.flashcard_store.create_suggestion_generation_link(
            snapshot_id=bob_snapshot_2,
            target_service="flashcards",
            target_type="deck",
            target_id=f"deck:{bob_deck}",
            selection_fingerprint="bob-valid",
        )
        assert bob_link_id > 0
        assert bob.flashcard_store.set_flashcard_tags(bob_card_uuid, ["bob-own-tag", "bob-second-tag"]) is True
    finally:
        alice.close_connection()
        bob.close_connection()


def test_flashcard_templates_name_uniqueness_is_per_owner_and_maps_conflict_error(
    pg_restricted_backend: DatabaseBackend,
    pg_database_config,
) -> None:
    """Two tenants may share template names; one tenant still gets ConflictError on duplicates."""
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    alice = CharactersRAGDB(db_path=":memory:", client_id="930021", backend=pg_restricted_backend)
    bob = CharactersRAGDB(db_path=":memory:", client_id="930022", backend=pg_restricted_backend)
    admin_backend = DatabaseBackendFactory.create_backend(pg_database_config)
    try:
        # 1. Two users can create active templates with the exact same name (no existence leak).
        alice_id = alice.flashcard_store.add_flashcard_template(
            name="Shared Template Name",
            model_type="basic",
            front_template="Alice front",
            back_template="Alice def",
        )
        bob_id = bob.flashcard_store.add_flashcard_template(
            name="Shared Template Name",
            model_type="basic",
            front_template="Bob front",
            back_template="Bob def",
        )
        assert alice_id != bob_id

        # 2. Same user creating a duplicate active name raises ConflictError on PostgreSQL.
        with pytest.raises(ConflictError):
            alice.flashcard_store.add_flashcard_template(
                name="Shared Template Name",
                model_type="basic",
                front_template="Duplicate",
                back_template="Duplicate",
            )

        # 3. Same user renaming a second template to conflict also raises ConflictError.
        alice_second = alice.flashcard_store.add_flashcard_template(
            name="Second Template",
            model_type="basic",
            front_template="Other",
            back_template="Other",
        )
        with pytest.raises(ConflictError):
            alice.flashcard_store.update_flashcard_template(
                alice_second,
                {"name": "Shared Template Name"},
                expected_version=1,
            )

        # 4. Verify partial per-owner unique index definition and idempotent migration from legacy global index.
        with admin_backend.transaction() as conn:
            index_def = admin_backend.execute(
                "SELECT indexdef FROM pg_indexes "
                "WHERE schemaname = current_schema() AND tablename = 'flashcard_templates' "
                "AND indexname = 'idx_flashcard_templates_name_active'",
                connection=conn,
            ).scalar
        assert index_def is not None
        assert "client_id" in index_def.lower()
        assert "deleted = false" in index_def.lower()

        # Simulate a legacy v110 DB that had only one user's row and the old global index on (name),
        # then verify CharactersRAGDB bootstrap automatically detects and migrates it on startup.
        with admin_backend.transaction() as conn:
            admin_backend.execute("DELETE FROM flashcard_templates WHERE client_id = '930022'", connection=conn)
            admin_backend.execute("DROP INDEX idx_flashcard_templates_name_active", connection=conn)
            admin_backend.execute(
                "CREATE UNIQUE INDEX idx_flashcard_templates_name_active "
                "ON flashcard_templates(name) WHERE deleted = FALSE",
                connection=conn,
            )
        admin_db = CharactersRAGDB(db_path=":memory:", client_id="930021", backend=admin_backend)
        try:
            with admin_backend.transaction() as conn:
                migrated_def = admin_backend.execute(
                    "SELECT indexdef FROM pg_indexes "
                    "WHERE schemaname = current_schema() AND tablename = 'flashcard_templates' "
                    "AND indexname = 'idx_flashcard_templates_name_active'",
                    connection=conn,
                ).scalar
            assert migrated_def is not None and "client_id" in migrated_def.lower()
            # Existing row survived the migration and Bob can again create the same name.
            assert alice.flashcard_store.get_flashcard_template(alice_id) is not None
            bob_id_after = bob.flashcard_store.add_flashcard_template(
                name="Shared Template Name",
                model_type="basic",
                front_template="Bob after upgrade",
                back_template="Bob def",
            )
            assert bob_id_after != alice_id
        finally:
            admin_db.close_connection()
    finally:
        alice.close_connection()
        bob.close_connection()
        admin_backend.get_pool().close_all()


@pytest.mark.asyncio
async def test_mcp_flashcards_writes_use_calling_user_client_id_and_isolate_tenants(
    pg_restricted_backend: DatabaseBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MCP flashcards writes carry the calling user's client_id and refuse missing owner on Postgres."""
    from tldw_Server_API.app.core.MCP_unified.modules import base as mcp_base
    from tldw_Server_API.app.core.MCP_unified.modules.implementations import (
        flashcards_module as mcp_flashcards,
    )

    real_ctor = CharactersRAGDB

    def _pg_ctor(*, db_path, client_id, **kwargs):
        return real_ctor(db_path=":memory:", client_id=client_id, backend=pg_restricted_backend)

    monkeypatch.setattr(mcp_flashcards, "CharactersRAGDB", _pg_ctor)

    module = FlashcardsModule(mcp_base.ModuleConfig(name="flashcards", enabled=True))
    alice_ctx = SimpleNamespace(user_id="930031", db_paths={"chacha": ":memory:"}, metadata={})
    bob_ctx = SimpleNamespace(user_id="930032", db_paths={"chacha": ":memory:"}, metadata={})
    anon_ctx = SimpleNamespace(user_id="", db_paths={"chacha": ":memory:"}, metadata={})

    deck_res = await module.execute_tool("flashcards.decks.create", {"name": "Alice MCP Deck"}, alice_ctx)
    assert deck_res["deck"]["client_id"] == "930031"

    card_res = await module.execute_tool(
        "flashcards.create",
        {"deck_id": deck_res["deck_id"], "front": "MCP Q", "back": "MCP A", "tags": ["mcp-tag"]},
        alice_ctx,
    )
    assert card_res["card"]["client_id"] == "930031"

    bob_decks = await module.execute_tool("flashcards.decks.list", {}, bob_ctx)
    assert bob_decks["decks"] == []
    bob_cards = await module.execute_tool("flashcards.list", {}, bob_ctx)
    assert bob_cards["cards"] == []

    with pytest.raises(ValueError, match="user ID"):
        await module.execute_tool("flashcards.decks.create", {"name": "No Owner"}, anon_ctx)


def test_startup_rls_presence_check_passes_on_bootstrapped_postgres_schema(
    pg_restricted_backend: DatabaseBackend,
) -> None:
    """Non-owner startup RLS probe must pass against a bootstrapped ChaCha PostgreSQL schema."""
    db = CharactersRAGDB(db_path=":memory:", client_id="930041", backend=pg_restricted_backend)
    try:
        infra._assert_pg_rls_policies_present(pg_restricted_backend, RuntimeError("must be owner"))
    finally:
        db.close_connection()


def test_study_rls_fails_closed_after_reset_all_and_blocks_cross_tenant_updates(
    pg_restricted_backend: DatabaseBackend,
) -> None:
    """Pooled RESET ALL (empty app.current_user_id) fails closed and cross-tenant UPDATE WITH CHECK rejects."""
    alice = CharactersRAGDB(db_path=":memory:", client_id="930051", backend=pg_restricted_backend)
    try:
        deck_id = alice.flashcard_store.add_deck("Alice Owned Deck", "Original")
        now_iso = "2026-12-22T00:00:00Z"

        # 1. After RESET ALL (or explicit empty string GUC), INSERT with client_id = '' must fail closed (42501).
        for label, sql, params in [
            (
                "decks_empty_guc",
                "INSERT INTO decks(name, description, created_at, last_modified, deleted, client_id, version) "
                "VALUES (%s, %s, %s, %s, FALSE, '', 1)",
                ("Unscoped Deck", "Should fail", now_iso, now_iso),
            ),
            (
                "suggestion_snapshots_empty_guc",
                "INSERT INTO suggestion_snapshots(service, activity_type, anchor_type, anchor_id, "
                "suggestion_type, payload_json, client_id) VALUES (%s, %s, %s, %s, %s, %s, '')",
                ("flashcards", "review", "deck", 1, "study_suggestions", "{}"),
            ),
        ]:
            with pytest.raises(psycopg.errors.InsufficientPrivilege) as exc_info:
                with pg_restricted_backend.transaction() as raw_conn, raw_conn.cursor() as cur:
                    cur.execute("SELECT set_config('app.current_user_id', '', true)")
                    cur.execute(sql, params)
            assert getattr(exc_info.value, "sqlstate", None) == "42501", label

        # 2. Cross-tenant UPDATE attempting to reassign client_id to another user must fail WITH CHECK (42501).
        with pytest.raises(psycopg.errors.InsufficientPrivilege) as update_exc:
            with pg_restricted_backend.transaction() as raw_conn, raw_conn.cursor() as cur:
                cur.execute("SELECT set_config('app.current_user_id', %s, true)", ("930051",))
                cur.execute("UPDATE decks SET client_id = '930052' WHERE id = %s", (deck_id,))
        assert getattr(update_exc.value, "sqlstate", None) == "42501"
    finally:
        alice.close_connection()
