"""ChaCha study tables isolate accounts by RLS on a shared PostgreSQL.

On PostgreSQL every account's decks, flashcards and study packs share one set
of tables. Until TASK-13950.3 they had no policy, so the owner filter each
query happened to carry was the only isolation. This reads with raw SQL that
carries no owner filter, as a NOSUPERUSER NOBYPASSRLS role (a superuser is
exempt from RLS even under FORCE), so only the policy can hide the rows.
"""

from __future__ import annotations

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseBackend
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = [pytest.mark.integration, pytest.mark.postgres, pytest.mark.owner_isolation]

STUDY_TABLES = (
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
)


def _seed_every_study_table(db: CharactersRAGDB) -> None:
    deck = db.flashcard_store.add_deck("Alice private deck")
    card = db.flashcard_store.add_flashcard({"deck_id": deck, "front": "Alice front", "back": "Alice back"})
    db.flashcard_store.review_flashcard(card, 3)
    db.flashcard_store.add_flashcard_asset(image_bytes=b"alice-private", mime_type="image/png")
    db.flashcard_store.add_flashcard_template(
        name="Alice template", model_type="basic", front_template="Alice front", back_template="Alice back"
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
    db.flashcard_store.add_study_pack_cards(pack, [card])
    db.flashcard_store.add_flashcard_citations(
        card, [{"source_type": "note", "source_id": "alice-note", "citation_text": "Alice evidence"}]
    )


def _owned_counts(db: CharactersRAGDB, owner: str) -> dict[str, int]:
    """Count ``owner``'s rows per table with no app-level owner filter."""
    with db.transaction() as conn:
        return {
            table: conn.execute(
                f"SELECT count(*) AS n FROM {table} WHERE client_id = ?",  # nosec B608 - fixed table list
                (owner,),
            ).fetchone()["n"]
            for table in STUDY_TABLES
        }


def test_second_user_cannot_read_first_users_study_rows(
    pg_restricted_backend: DatabaseBackend,
) -> None:
    alice = CharactersRAGDB(db_path=":memory:", client_id="930001", backend=pg_restricted_backend)
    bob = CharactersRAGDB(db_path=":memory:", client_id="930002", backend=pg_restricted_backend)
    try:
        _seed_every_study_table(alice)

        seen_by_owner = _owned_counts(alice, alice.client_id)
        assert all(seen_by_owner.values()), f"seed missed a table: {seen_by_owner}"

        assert _owned_counts(bob, alice.client_id) == dict.fromkeys(STUDY_TABLES, 0)

        assert bob.flashcard_store.get_study_pack_job_result(alice.client_id, "uuid:shared") is None
        bob_result = {"pack_id": 702}
        assert bob.flashcard_store.publish_study_pack_job(bob.client_id, "uuid:shared", lambda: bob_result) == bob_result
        assert alice.flashcard_store.get_study_pack_job_result(alice.client_id, "uuid:shared") != bob_result

        with bob.transaction() as conn:
            forced = {
                row["relname"]
                for row in conn.execute(
                    "SELECT relname FROM pg_class WHERE relname = ANY(?) AND relrowsecurity AND relforcerowsecurity",
                    (list(STUDY_TABLES),),
                ).fetchall()
            }
        assert forced == set(STUDY_TABLES)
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
