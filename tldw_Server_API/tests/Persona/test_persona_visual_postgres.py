"""Live PostgreSQL coverage for Persona visual-pack lifecycle lookups."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import (
    DatabaseBackendFactory,
)
from tldw_Server_API.app.core.DB_Management.chacha.persona_state_store import (
    PersonaStateStore,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Persona.visual_service import (
    PersonaVisualService,
    PersonaVisualServiceError,
)


@pytest.mark.integration
def test_postgres_candidate_acceptance_rolls_back_a_losing_decision(pg_database_config: DatabaseConfig) -> None:
    """A handled review conflict must preserve the enclosing transaction's other changes."""
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(":memory:", "visual-review-postgres", backend=backend)
    try:
        user_id = "reviewer"
        persona_id = db.create_persona_profile({"user_id": user_id, "name": "Review"})
        pack = db.create_persona_visual_pack(persona_id=persona_id, user_id=user_id, title="Draft")
        scope = {"persona_id": persona_id, "user_id": user_id, "pack_id": pack["id"]}
        candidate = db.create_persona_visual_candidate(
            **scope, job_id="job", prompt="frame", generated_asset_ids=[], proposed_manifest_patch={},
        )
        decision = {**scope, "candidate_id": candidate["id"]}
        with db.transaction():
            db.update_persona_visual_candidate_status(**decision, status="rejected", expected_statuses={"review"})
            assert db.persona_state_store.accept_persona_visual_candidate(
                **decision, expected_pack_version=pack["version"], expected_statuses={"review"}, manifest={},
            ) is None
        assert db.get_persona_visual_pack(**scope) == pack
        assert db.get_persona_visual_candidate(**decision)["status"] == "rejected"
    finally:
        db.close_connection()
        backend.get_pool().close_all()


@pytest.mark.unit
def test_pack_by_user_lookup_binds_postgres_false_values() -> None:
    calls: list[tuple[str, tuple[object, ...], bool]] = []

    def execute_query(
        query: str, params: tuple[object, ...], *, read_only: bool = False
    ) -> SimpleNamespace:
        calls.append((query, params, read_only))
        return SimpleNamespace(fetchone=lambda: {"id": "pack-1"})

    db = SimpleNamespace(
        backend_type=BackendType.POSTGRESQL,
        execute_query=execute_query,
        _persona_visual_pack_row_to_dict=lambda row: row,
    )

    result = PersonaStateStore(db).get_persona_visual_pack_for_user(
        pack_id="pack-1", user_id="user-1"
    )

    assert result is not None
    assert result["id"] == "pack-1"
    assert "p.deleted = ?" in calls[0][0]
    assert "pp.deleted = ?" in calls[0][0]
    assert calls[0][1] == ("pack-1", "user-1", False, False)
    # A standalone read must settle its own PostgreSQL transaction (a510d06256).
    assert calls[0][2] is True


@pytest.mark.integration
def test_postgres_pack_by_user_lookup_allows_review_to_reach_validation(
    pg_database_config: DatabaseConfig,
) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(
        db_path=":memory:",
        client_id="persona-visual-postgres-lookup",
        backend=backend,
    )
    try:
        persona_id = db.create_persona_profile(
            {"user_id": "user-1", "name": "PostgreSQL Visual Persona"}
        )
        pack = db.create_persona_visual_pack(
            persona_id=persona_id,
            user_id="user-1",
            title="PostgreSQL Visual Pack",
        )

        assert db.get_persona_visual_pack_for_user(
            pack_id=str(pack["id"]), user_id="user-1"
        ) == pack
        with pytest.raises(PersonaVisualServiceError) as exc_info:
            PersonaVisualService(db).review_pack(
                pack_id=str(pack["id"]),
                user_id="user-1",
                reviewer_user_id="user-1",
                expected_version=int(pack["version"]),
            )

        assert exc_info.value.code == "invalid_renderer_contract"
    finally:
        db.close_connection()
        backend.get_pool().close_all()


@pytest.mark.integration
def test_postgres_capability_page_counts_live_assets(pg_database_config: DatabaseConfig) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(db_path=":memory:", client_id="visual-capabilities", backend=backend)
    try:
        persona = db.create_persona_profile({"user_id": "1", "name": "Visual capabilities"})
        for title in ("First", "Second"):
            pack = db.create_persona_visual_pack(persona_id=persona, user_id="1", title=title)
            db.create_persona_visual_asset(
                pack_id=pack["id"], persona_id=persona, user_id="1", asset_role="frame",
                storage_key=f"{pack['id']}/frame.png", original_filename="frame.png", mime_type="image/png",
                byte_size=1, checksum_sha256="b" * 64,
            )
        pages = [
            db.persona_state_store.list_persona_visual_capability_packs(
                persona_id=persona, user_id="1", draft_limit=1, draft_offset=offset
            )
            for offset in (0, 1, 2)
        ]
        assert sorted((row["title"], row["assets_count"]) for page, _ in pages for row in page) == [
            ("First", 1), ("Second", 1),
        ]
        assert [has_more for _, has_more in pages] == [True, False, False]
        assert pages[-1][0] == []
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


@pytest.mark.integration
def test_postgres_candidate_asset_filter_is_pack_scoped(pg_database_config: DatabaseConfig) -> None:
    """One JSON array can select assets without binding a parameter for each missing ID."""
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(db_path=":memory:", client_id="candidate-asset-reads", backend=backend)
    try:
        persona = db.create_persona_profile({"user_id": "1", "name": "Candidate previews"})
        assets = []
        for title in ("current", "unrelated"):
            pack = db.create_persona_visual_pack(persona_id=persona, user_id="1", title=title)
            assets.append(
                db.create_persona_visual_asset(
                    pack_id=pack["id"],
                    persona_id=persona,
                    user_id="1",
                    asset_role="frame",
                    storage_key=f"{pack['id']}/frame.png",
                    original_filename="frame.png",
                    mime_type="image/png",
                    byte_size=1,
                    checksum_sha256="b" * 64,
                )
            )
        found = db.persona_state_store.list_persona_visual_assets(
            pack_id=assets[0]["pack_id"],
            persona_id=persona,
            user_id="1",
            asset_ids=[a["id"] for a in assets] + [f"missing-{n}" for n in range(1024)],
        )
        assert found == [assets[0]]
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


@pytest.mark.integration
def test_postgres_visual_inventory_and_scoped_ids(pg_database_config: DatabaseConfig) -> None:
    """Whole and filtered reads must preserve pack ownership and creation order across batches."""
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(":memory:", "visual-inventory", backend=backend)
    try:
        persona = db.create_persona_profile({"user_id": "1", "name": "Inventory"})
        pack = db.create_persona_visual_pack(persona_id=persona, user_id="1", title="Inventory")
        other = db.create_persona_visual_pack(persona_id=persona, user_id="1", title="Other")
        scope = {"persona_id": persona, "user_id": "1", "pack_id": pack["id"]}
        with db.transaction():
            for index in range(502):
                db.create_persona_visual_asset(
                    persona_id=persona,
                    user_id="1",
                    pack_id=pack["id"] if index else other["id"],
                    asset_id=f"asset-{501-index:03d}",
                    asset_role="frame",
                    storage_key=f"{index}.png",
                    original_filename=None,
                    mime_type="image/png",
                    byte_size=1,
                    checksum_sha256="b" * 64,
                )
        expected = db.list_persona_visual_assets(**scope, limit=502)
        assert len(expected) == 501  # nosec B101
        read = db.persona_state_store.read_persona_visual_assets
        assert read(**scope) == expected  # nosec B101
        requested = {row["id"] for row in expected} | {"asset-501", "absent"}
        assert read(**scope, asset_ids=requested) == expected  # nosec B101
        assert read(**scope, asset_ids=set()) == []  # nosec B101
        assert read(**{**scope, "user_id": "2"}, asset_ids=requested) == []  # nosec B101
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()
