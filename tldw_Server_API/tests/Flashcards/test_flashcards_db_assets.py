import hashlib

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Flashcards.asset_refs import build_flashcard_asset_markdown


@pytest.fixture
def chacha_db(tmp_path):
    db = CharactersRAGDB(str(tmp_path / "flashcards-assets.db"), client_id="flashcard-asset-tests")
    try:
        yield db
    finally:
        db.close_connection()


def test_add_flashcard_asset_round_trips_metadata_and_content(chacha_db):
    image_bytes = b"\x89PNG\r\n\x1a\nasset-bytes"
    asset_uuid = chacha_db.flashcard_store.add_flashcard_asset(
        image_bytes=image_bytes,
        mime_type="image/png",
        original_filename="slide.png",
        width=640,
        height=480,
    )

    asset = chacha_db.flashcard_store.get_flashcard_asset(asset_uuid)

    assert asset is not None
    assert asset["uuid"] == asset_uuid
    assert asset["card_uuid"] is None
    assert asset["mime_type"] == "image/png"
    assert asset["original_filename"] == "slide.png"
    assert asset["byte_size"] == len(image_bytes)
    assert asset["width"] == 640
    assert asset["height"] == 480
    assert asset["sha256"] == hashlib.sha256(image_bytes).hexdigest()
    assert chacha_db.flashcard_store.get_flashcard_asset_content(asset_uuid) == image_bytes


def test_reconcile_flashcard_asset_refs_attaches_and_detaches_assets(chacha_db):
    deck_id = chacha_db.flashcard_store.add_deck("Histology")
    first_asset_uuid = chacha_db.flashcard_store.add_flashcard_asset(
        image_bytes=b"first-image",
        mime_type="image/png",
        original_filename="first.png",
    )
    second_asset_uuid = chacha_db.flashcard_store.add_flashcard_asset(
        image_bytes=b"second-image",
        mime_type="image/png",
        original_filename="second.png",
    )

    card_uuid = chacha_db.flashcard_store.add_flashcard(
        {
            "deck_id": deck_id,
            "front": "Question",
            "back": "Answer",
            "notes": "",
            "extra": "",
        }
    )

    chacha_db.flashcard_store.reconcile_flashcard_asset_refs(
        card_uuid,
        front=build_flashcard_asset_markdown(first_asset_uuid, "Front slide"),
        back="Back " + build_flashcard_asset_markdown(second_asset_uuid, "Back slide"),
        extra="",
        notes="",
    )

    first_asset = chacha_db.flashcard_store.get_flashcard_asset(first_asset_uuid)
    second_asset = chacha_db.flashcard_store.get_flashcard_asset(second_asset_uuid)
    assert first_asset["card_uuid"] == card_uuid
    assert second_asset["card_uuid"] == card_uuid

    chacha_db.flashcard_store.reconcile_flashcard_asset_refs(
        card_uuid,
        front="Question only",
        back="Answer only",
        extra="",
        notes="",
    )

    first_asset = chacha_db.flashcard_store.get_flashcard_asset(first_asset_uuid)
    second_asset = chacha_db.flashcard_store.get_flashcard_asset(second_asset_uuid)
    assert first_asset["card_uuid"] is None
    assert second_asset["card_uuid"] is None


def test_flashcard_search_shadow_columns_strip_asset_refs(chacha_db):
    asset_uuid = chacha_db.flashcard_store.add_flashcard_asset(
        image_bytes=b"searchable-image",
        mime_type="image/png",
        original_filename="search.png",
    )
    deck_id = chacha_db.flashcard_store.add_deck("Anatomy")
    card_uuid = chacha_db.flashcard_store.add_flashcard(
        {
            "deck_id": deck_id,
            "front": f"Start {build_flashcard_asset_markdown(asset_uuid, 'Histology slide')} end",
            "back": "Answer text",
            "notes": f"Notes {build_flashcard_asset_markdown(asset_uuid, 'Annotated diagram')}",
            "extra": f"Extra {build_flashcard_asset_markdown(asset_uuid, 'Should not affect search shadow')}",
        }
    )

    row = chacha_db.execute_query(
        "SELECT front_search, back_search, notes_search FROM flashcards WHERE uuid = ?",
        (card_uuid,),
    ).fetchone()

    assert row is not None
    assert row["front_search"] == "Start Histology slide end"
    assert row["back_search"] == "Answer text"
    assert row["notes_search"] == "Notes Annotated diagram"


def test_list_flashcards_search_matches_sanitized_alt_text(chacha_db):
    asset_uuid = chacha_db.flashcard_store.add_flashcard_asset(
        image_bytes=b"fts-image",
        mime_type="image/png",
        original_filename="fts.png",
    )
    card_uuid = chacha_db.flashcard_store.add_flashcard(
        {
            "front": build_flashcard_asset_markdown(asset_uuid, "renal cortex"),
            "back": "Kidney structure",
            "notes": "",
            "extra": "",
        }
    )

    results = chacha_db.flashcard_store.list_flashcards(q="renal")
    total = chacha_db.flashcard_store.count_flashcards(q="renal")

    assert total == 1
    assert [row["uuid"] for row in results] == [card_uuid]


def test_list_flashcards_search_accepts_hyphenated_plain_text(chacha_db):
    """Hyphenated flashcard search terms are normalized without FTS5 syntax errors."""
    card_uuid = chacha_db.flashcard_store.add_flashcard(
        {
            "front": "codex-flashcards-ux front",
            "back": "Regression coverage for FTS5 punctuation handling",
            "notes": "",
            "extra": "",
        }
    )

    results = chacha_db.flashcard_store.list_flashcards(q="codex-flashcards-ux")
    total = chacha_db.flashcard_store.count_flashcards(q="codex-flashcards-ux")

    assert total == 1
    assert [row["uuid"] for row in results] == [card_uuid]


def test_list_flashcards_search_accepts_negative_hyphenated_terms(chacha_db):
    """Negative hyphenated flashcard search terms exclude matching cards safely."""
    keep_uuid = chacha_db.flashcard_store.add_flashcard(
        {
            "front": "codex-flashcards-ux clean",
            "back": "",
            "notes": "",
            "extra": "",
        }
    )
    chacha_db.flashcard_store.add_flashcard(
        {
            "front": "codex-flashcards-ux state-of-the-art",
            "back": "",
            "notes": "",
            "extra": "",
        }
    )

    results = chacha_db.flashcard_store.list_flashcards(q="codex-flashcards-ux -state-of-the-art")

    assert [row["uuid"] for row in results] == [keep_uuid]

    scoped_results = chacha_db.flashcard_store.list_flashcards(q="codex-flashcards-ux -front:state-of-the-art")

    assert [row["uuid"] for row in scoped_results] == [keep_uuid]


def test_reference_free_bulk_create_uses_no_asset_queries(chacha_db, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.endpoints import flashcards

    store = chacha_db.flashcard_store
    for i in range(32):
        store.add_flashcard_asset(image_bytes=b"image", mime_type="image/png", original_filename=f"{i}.png")

    statements = []
    get_connection = chacha_db.get_connection

    def trace_connection():
        conn = get_connection()
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(chacha_db, "get_connection", trace_connection)
    app = FastAPI()
    app.include_router(flashcards.router, prefix="/api/v1")
    app.dependency_overrides[flashcards.get_chacha_db_for_user] = lambda: chacha_db
    with TestClient(app) as client:
        response = client.post("/api/v1/flashcards/bulk", json=[{"front": f"Q{i}", "back": "A"} for i in range(5)])
    assert response.status_code == 200, response.text
    assert response.json()["count"] == 5
    assert not [q for q in statements if "from flashcard_assets" in q.lower()]


def test_asset_lookup_uses_only_requested_or_previously_attached_rows(chacha_db):
    store = chacha_db.flashcard_store
    assets = [
        store.add_flashcard_asset(image_bytes=b"scan", mime_type="image/png", original_filename="a.png")
        for _ in range(48)
    ]
    card = store.add_flashcard({"front": "Q", "back": "A"})
    front = " ".join(build_flashcard_asset_markdown(asset, "scan") for asset in (assets[2], assets[1], assets[2]))
    statements = []
    conn = chacha_db.get_connection()
    conn.set_trace_callback(statements.append)
    try:
        assert store.reconcile_flashcard_asset_refs(card, front=front, back="", extra="", notes="") == [
            assets[2],
            assets[1],
        ]
    finally:
        conn.set_trace_callback(None)
    for sql in statements:
        if "from flashcard_assets" in sql.lower():
            predicate = sql.lower().partition("where")[2]
            assert "uuid" in predicate or "card_id" in predicate, sql
    assert store.get_flashcard_asset(assets[-1])["version"] == 1


def test_attachment_failure_rolls_back_one_card_but_keeps_its_successful_patch_sibling(chacha_db):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.endpoints import flashcards

    store = chacha_db.flashcard_store
    first = store.add_flashcard({"front": "first", "back": "A"})
    second = store.add_flashcard({"front": "second", "back": "A"})
    asset = store.add_flashcard_asset(image_bytes=b"scan", mime_type="image/png", original_filename="a.png")
    before = store.get_flashcard(second)
    with chacha_db.transaction() as conn:
        conn.execute("""
            CREATE TRIGGER reject_asset_claim BEFORE UPDATE OF card_id ON flashcard_assets
            WHEN NEW.card_id IS NOT NULL BEGIN SELECT RAISE(ABORT, 'injected write failure'); END
        """)
    app = FastAPI()
    app.include_router(flashcards.router, prefix="/api/v1")
    app.dependency_overrides[flashcards.get_chacha_db_for_user] = lambda: chacha_db
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.patch(
            "/api/v1/flashcards/bulk",
            json=[
                {"uuid": first, "back": "saved", "expected_version": 1},
                {"uuid": second, "back": build_flashcard_asset_markdown(asset, "failed"), "expected_version": 1},
            ],
        )
    assert response.status_code == 500, response.text
    assert store.get_flashcard(first)["back"] == "saved"
    after = store.get_flashcard(second)
    assert (after["back"], after["version"]) == (before["back"], before["version"])
    assert store.get_flashcard_asset(asset)["card_uuid"] is None


@pytest.mark.parametrize("operation", ["create", "bulk", "update", "reconcile"])
def test_outer_transaction_can_handle_a_failed_claim_without_committing_partial_work(chacha_db, operation):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import InputError

    store = chacha_db.flashcard_store
    asset = store.add_flashcard_asset(image_bytes=b"scan", mime_type="image/png")
    refs = " ".join(build_flashcard_asset_markdown(key, "asset") for key in [asset, "missing"])
    with chacha_db.transaction():
        sibling = store.add_flashcard({"front": "unrelated", "back": "original"})
        with pytest.raises(InputError, match="asset not found"):
            if operation == "create":
                store.add_flashcard({"front": "rejected", "back": refs})
            elif operation == "bulk":
                store.add_flashcards_bulk([{"front": "batch", "back": "first"}, {"front": "rejected", "back": refs}])
            elif operation == "update":
                store.update_flashcard(sibling, {"back": refs}, expected_version=1)
            else:
                store.reconcile_flashcard_asset_refs(sibling, front=refs, back=None, extra=None, notes=None)
    card = store.get_flashcard(sibling)
    assert store.count_flashcards() == 1
    assert (card["back"], card["version"]) == ("original", 1)
    assert store.get_flashcard_asset(asset)["card_uuid"] is None
