"""Regression tests for Persona, VN Assets, Visuals, and Slides retro Important findings (TASK-17908)."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml

from tldw_Server_API.app.api.v1.endpoints import persona as persona_ep
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.message_store import MessageStore
from tldw_Server_API.app.core.DB_Management.chacha.persona_state_store import PersonaStateStore
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.VNAssetPacks_DB import (
    ERROR_SLOT_VARIANT_LIMIT_EXCEEDED,
    VNAssetPacksRepository,
)
from tldw_Server_API.app.core.DB_Management.VNPolicy_DB import (
    LOCAL_DEFAULT_POLICY_DEFINITION,
    VNPolicyProfileStore,
)
from tldw_Server_API.app.core.Persona import visual_jobs_worker
from tldw_Server_API.app.core.Persona.live_claims import creation_key_digest
from tldw_Server_API.app.core.Persona.visual_portability.importer import PersonaVisualPackImporter
from tldw_Server_API.app.core.Persona.visual_portability.preview import iter_target_packs
from tldw_Server_API.app.core.Persona.visuals import (
    PersonaVisualManifestError,
    validate_visual_manifest,
)
from tldw_Server_API.app.core.Slides import slides_generator
from tldw_Server_API.app.core.VN_Assets.portability.importer import VNPackImporter

pytestmark = pytest.mark.unit


# --- #5365: visual_jobs_worker DB-read guard before unlink, importer file cleanup, legacy completed recovery ---


def test_persist_generated_candidate_unlinks_asset_even_when_winner_lookup_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    orphan = tmp_path / "orphan.png"
    orphan.write_bytes(b"fake-png")

    class _FakeStateStore:
        def get_generated_candidate_for_job(self, **_kw: Any) -> Any:
            raise RuntimeError("db unavailable during cleanup")

    class _FakeDB:
        persona_state_store = _FakeStateStore()

        @contextlib.contextmanager
        def transaction(self) -> Any:
            yield self

    class _FakeVisualService:
        def __init__(self, _db: Any) -> None:
            pass

        def create_generated_asset(self, **_kw: Any) -> dict[str, Any]:
            return {"id": "asset-1", "storage_path": str(orphan)}

    worker = visual_jobs_worker.PersonaVisualGenerationWorker(db=cast(Any, _FakeDB()))
    monkeypatch.setattr(visual_jobs_worker, "PersonaVisualService", _FakeVisualService)
    monkeypatch.setattr(
        worker,
        "_insert_candidate",
        lambda **_kw: (_ for _ in ()).throw(ValueError("original_insert_failure")),
    )

    with pytest.raises(ValueError, match="original_insert_failure"):
        worker._persist_generated_candidate(
            persona_id="p1",
            user_id="u1",
            pack_id="pack-1",
            content=b"fake-png",
            mime_type="image/png",
            original_filename="a.png",
            target_state="idle",
            job_id="job-1",
            prompt="hello",
            generation_provenance={},
        )
    assert not orphan.exists()


def test_importer_cleanup_created_pack_unlinks_imported_asset_files(tmp_path: Path) -> None:
    f1 = tmp_path / "a1.png"
    f2 = tmp_path / "a2.png"
    f1.write_bytes(b"1")
    f2.write_bytes(b"2")
    soft_deleted: list[str] = []

    class _FakeDB:
        def soft_delete_persona_visual_pack_with_assets(self, *, pack_id: str, **_kw: Any) -> bool:
            soft_deleted.append(pack_id)
            return True

    importer = PersonaVisualPackImporter.__new__(PersonaVisualPackImporter)
    importer.db = cast(Any, _FakeDB())
    importer.user_id = "u1"
    importer._cleanup_created_pack(
        pack_id="pack-9",
        target_persona_id="p1",
        imported_assets=[{"id": "a1", "storage_path": str(f1)}, {"id": "a2", "storage_path": str(f2)}],
    )
    assert soft_deleted == ["pack-9"]
    assert not f1.exists()
    assert not f2.exists()


def test_portability_worker_legacy_recovery_handles_stage_completed_preview_completed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_row: dict[str, Any] = {
        "id": "pj-1",
        "job_id": "job-1",
        "owner_user_id": "u1",
        "operation": "import_commit",
        "preview_id": "prev-1",
        "persona_id": "p1",
        "status": "processing",
        "stage": "completed",
        "pack_id": None,
        "progress_json": json.dumps({"pack_id": "legacy-pack-1"}),
    }
    preview_row: dict[str, Any] = {"id": "prev-1", "status": "completed", "stage": "completed"}

    class _FakeRepo:
        def get_import_preview(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return dict(preview_row)

        def get_portability_job(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return dict(job_row)

        def get_portability_job_by_job_id(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return dict(job_row)

        def update_portability_job(self, _jid: str, fields: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            job_row.update(fields)
            return dict(job_row)

        def update_import_preview(self, _pid: str, fields: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            preview_row.update(fields)
            return dict(preview_row)

    class _FakeStateStore:
        def get_persona_visual_pack(self, *, pack_id: str, **_kw: Any) -> dict[str, Any] | None:
            return {"id": pack_id, "status": "draft"} if pack_id == "legacy-pack-1" else None

        def count_persona_visual_pack_assets(self, **_kw: Any) -> int:
            return 0

        def list_persona_visual_assets(self, **_kw: Any) -> list[dict[str, Any]]:
            return []

    class _FakeDB:
        persona_state_store = _FakeStateStore()

        @contextlib.contextmanager
        def transaction(self) -> Any:
            yield self

    worker = visual_jobs_worker.PersonaVisualPortabilityWorker.__new__(
        visual_jobs_worker.PersonaVisualPortabilityWorker
    )
    worker._db = cast(Any, _FakeDB())
    worker._repo = cast(Any, _FakeRepo())

    # If legacy recovery missed preview["status"] == "completed", importer would be invoked.
    monkeypatch.setattr(
        visual_jobs_worker,
        "PersonaVisualPackImporter",
        lambda **_kw: (_ for _ in ()).throw(AssertionError("should recover legacy pack instead of re-importing")),
    )

    out = worker._commit_import(
        {
            "user_id": "u1",
            "preview_id": "prev-1",
            "portability_job_id": "pj-1",
            "target_persona_id": "p1",
            "target_mode": "replace_draft",
            "target_pack_id": "old-pack",
        },
        {"id": "job-1"},
    )
    assert out["pack_id"] == "legacy-pack-1"
    assert out["replaced_pack_id"] == "old-pack"
    assert preview_row["status"] == "imported"
    assert job_row["status"] == "completed"


def test_portability_worker_concurrent_publish_race_cleans_losing_files_and_returns_winner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    losing_file = tmp_path / "loser_asset.png"
    losing_file.write_bytes(b"loser")
    winning_receipt = {
        "status": "imported",
        "preview_id": "prev-race",
        "pack_id": "winner-pack",
        "target_mode": "replace_draft",
        "replaced_pack_id": "old-draft",
        "id_maps": {"packs": {}, "assets": {}},
        "created_records": {"pack_id": "winner-pack", "asset_ids": [], "replaced_pack_id": "old-draft"},
    }
    job_row: dict[str, Any] = {
        "id": "pj-race",
        "job_id": "job-race",
        "owner_user_id": "u1",
        "operation": "import_commit",
        "preview_id": "prev-race",
        "persona_id": "p1",
        "status": "processing",
        "stage": "revalidating_preview",
        "pack_id": None,
        "progress_json": "{}",
    }
    preview_row: dict[str, Any] = {"id": "prev-race", "status": "completed", "stage": "completed"}
    cleaned_packs: list[str] = []

    class _RaceRepo:
        def get_import_preview(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return dict(preview_row)

        def get_portability_job(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return dict(job_row)

        def get_portability_job_by_job_id(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return dict(job_row)

        def update_portability_job(self, _jid: str, fields: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            job_row.update(fields)
            return dict(job_row)

        def update_import_preview(self, _pid: str, fields: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            preview_row.update(fields)
            return dict(preview_row)

    class _RaceStateStore:
        def get_persona_visual_pack(self, *, pack_id: str, **_kw: Any) -> dict[str, Any] | None:
            return {"id": pack_id, "status": "draft"} if pack_id == "winner-pack" else None

    class _RaceDB:
        persona_state_store = _RaceStateStore()

        @contextlib.contextmanager
        def transaction(self) -> Any:
            yield self

        def soft_delete_persona_visual_pack_with_assets(self, *, pack_id: str, **_kw: Any) -> bool:
            cleaned_packs.append(pack_id)
            return True

    class _RacingImporter:
        def __init__(self, *, db: Any, repo: Any, user_id: str, record_result: Any) -> None:
            self.db = db
            self.user_id = user_id
            self._record_result = record_result

        def import_preview(self, **_kw: Any) -> dict[str, Any]:
            # Simulate concurrent winner committing into job_row right before our record_result runs.
            job_row["pack_id"] = "winner-pack"
            job_row["stage"] = "imported"
            job_row["progress_json"] = json.dumps({"_import_receipt": winning_receipt})
            try:
                self._record_result(
                    {
                        "pack_id": "loser-pack",
                        "created_records": {"asset_ids": ["a-lose"]},
                    }
                )
            except ValueError:
                PersonaVisualPackImporter._cleanup_created_pack(
                    cast(Any, self),
                    pack_id="loser-pack",
                    target_persona_id="p1",
                    imported_assets=[{"id": "a-lose", "storage_path": str(losing_file)}],
                )
                raise
            return {}

    worker = visual_jobs_worker.PersonaVisualPortabilityWorker.__new__(
        visual_jobs_worker.PersonaVisualPortabilityWorker
    )
    worker._db = cast(Any, _RaceDB())
    worker._repo = cast(Any, _RaceRepo())
    monkeypatch.setattr(visual_jobs_worker, "PersonaVisualPackImporter", _RacingImporter)

    out = worker._commit_import(
        {
            "user_id": "u1",
            "preview_id": "prev-race",
            "portability_job_id": "pj-race",
            "target_persona_id": "p1",
            "target_mode": "replace_draft",
            "target_pack_id": "old-draft",
        },
        {"id": "job-race"},
    )
    assert out["pack_id"] == "winner-pack"
    assert cleaned_packs == ["loser-pack"]
    assert not losing_file.exists()


# --- #5341: VNPolicyProfileStore cached summaries avoid DB fan-out & RG route_map covers vn-capabilities ---


@pytest.mark.asyncio
async def test_vn_capabilities_summary_cache_avoids_repeated_db_reads_and_invalidates_on_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "authnz.db"
    pool = DatabasePool(Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{db_file}"))
    try:
        store = await VNPolicyProfileStore.for_pool(pool, initialize=False)
        first_policy, first_gen = await store.get_visible_profile_summaries_cached(ttl_seconds=30.0)
        assert first_policy and first_gen

        fetchall_calls = 0
        orig_fetchall = pool.fetchall

        async def _counting_fetchall(*args: Any, **kwargs: Any) -> Any:
            nonlocal fetchall_calls
            fetchall_calls += 1
            return await orig_fetchall(*args, **kwargs)

        monkeypatch.setattr(pool, "fetchall", _counting_fetchall)
        second_policy, second_gen = await store.get_visible_profile_summaries_cached(ttl_seconds=30.0)
        assert second_policy == first_policy
        assert second_gen == first_gen
        assert fetchall_calls == 0

        # Mutating a profile invalidates the cache immediately.
        await store.create_policy_profile(
            profile_id="custom_cached",
            display_name="Custom Cached",
            definition=LOCAL_DEFAULT_POLICY_DEFINITION,
        )
        refreshed_policy, _ = await store.get_visible_profile_summaries_cached(ttl_seconds=30.0)
        assert ("custom_cached", "Custom Cached") in refreshed_policy
        assert fetchall_calls >= 1
    finally:
        await pool.close()


def test_resource_governor_policies_include_vn_capabilities_route_map() -> None:
    cfg_path = Path(__file__).resolve().parents[2] / "Config_Files" / "resource_governor_policies.yaml"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    route_map = data["route_map"]
    assert "vn-capabilities" not in route_map["by_tag"]
    assert route_map["by_path"].get("/api/v1/vn/vn-capabilities*") == "core.default"


# --- #5323: iter_target_packs uses keyset id-ASC pagination immune to concurrent last_modified shifts ---


def test_iter_target_packs_uses_keyset_pagination_without_skipping_under_concurrent_writes(
    tmp_path: Path,
) -> None:
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="u1")
    try:
        pid = db.create_persona_profile({"user_id": "u1", "name": "P1"})
        created_ids: set[str] = set()
        for i in range(5):
            pack = db.create_persona_visual_pack(
                persona_id=pid,
                user_id="u1",
                title=f"Pack {i}",
                renderer_type="sprite_frames",
            )
            created_ids.add(str(pack["id"]))

        # Verify keyset pagination walks all packs strictly by id ASC even when last_modified mutates between pages.
        seen: list[str] = []
        after_id: str | None = None
        while True:
            page = db.persona_state_store.list_persona_visual_pack_summaries_keyset(
                persona_id=pid, user_id="u1", after_id=after_id, limit=2
            )
            if not page:
                break
            seen.extend(str(r["id"]) for r in page)
            after_id = str(page[-1]["id"])
            # Mutate last_modified on an already-visited pack; OFFSET over last_modified DESC would shift/skip rows.
            with db.transaction() as conn:
                conn.execute(
                    "UPDATE persona_visual_packs SET last_modified = '2099-01-01T00:00:00Z' WHERE id = ?",
                    (seen[0],),
                )
        assert set(seen) == created_ids
        assert seen == sorted(created_ids)

        # iter_target_packs consumes the keyset method cleanly.
        iterated = [str(row["id"]) for row in iter_target_packs(db, persona_id=pid, user_id="u1")]
        assert iterated == sorted(created_ids)
    finally:
        db.close_connection()


# --- #5214: message_store passes read_only=True & slides_generator clamps max_source_chars ---


def test_slides_source_limits_clamps_client_override_and_projection_uses_read_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(slides_generator.settings, "SLIDES_MAX_SOURCE_CHARS", 50_000)
    monkeypatch.setitem(slides_generator.settings, "SLIDES_MAX_SOURCE_TOKENS", 12_000)

    # Oversized client values are clamped to server defaults; smaller values are honored.
    assert slides_generator.source_limits(999_999, 2_000_000_000) == (12_000, 50_000)
    assert slides_generator.source_limits(4_000, 10_000) == (4_000, 10_000)

    seen_kwargs: dict[str, Any] = {}

    class _FakeCtx:
        backend_type = BackendType.SQLITE

        def owner_filter(self, _uid: str, *, table_alias: str = "") -> tuple[str, tuple[Any, ...]]:
            return "", ()

        def execute_query(self, _sql: str, _params: Any, **kwargs: Any) -> Any:
            seen_kwargs.update(kwargs)
            return SimpleNamespace(fetchall=lambda: [])

    store = MessageStore(cast(Any, _FakeCtx()))
    out = store.get_source_message_projection("conv-1", max_chars=500, owner_user_id="u1")
    assert out["conversation_exists"] is False
    assert seen_kwargs.get("read_only") is True


# --- #5202: Persona/visuals.py validates renderer_type & manifest_version before _check_animation_sequences ---


def test_visual_manifest_validates_renderer_and_version_before_sprite_animations() -> None:
    with pytest.raises(PersonaVisualManifestError, match="unsupported renderer_type"):
        validate_visual_manifest(
            {"renderer_type": "unknown_renderer", "manifest_version": 1, "animations": "bad"},
            available_asset_ids=set(),
            require_activatable=False,
        )

    with pytest.raises(PersonaVisualManifestError, match="manifest_version must be one of"):
        validate_visual_manifest(
            {"renderer_type": "sprite_frames", "manifest_version": 99, "animations": "bad"},
            available_asset_ids=set(),
            require_activatable=False,
        )

    with pytest.raises(PersonaVisualManifestError, match="states must be an object"):
        validate_visual_manifest(
            {"renderer_type": "sprite_frames", "manifest_version": 1, "states": [], "animations": "bad"},
            available_asset_ids=set(),
            require_activatable=False,
        )


# --- #5200: PG find_live_session_id skips malformed preferences_json & persona._run_persona_db_call uses quiescent op ---


@pytest.mark.asyncio
async def test_pg_find_live_session_skips_malformed_json_and_persona_db_call_is_quiescent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_digest = creation_key_digest("chat", "idem-1")
    rows = [
        {"id": "bad-json", "activity_surface": "chat", "preferences_json": "{not-valid-json"},
        {
            "id": "empty-digests-wins-over-legacy",
            "activity_surface": "chat",
            "preferences_json": json.dumps(
                {"persona_live_control": {"create_key_digests": [], "create_idempotency_key": "idem-1"}}
            ),
        },
        {
            "id": "good-match",
            "activity_surface": "chat",
            "preferences_json": json.dumps({"persona_live_control": {"create_key_digests": [expected_digest]}}),
        },
    ]

    store = PersonaStateStore.__new__(PersonaStateStore)
    store._db = cast(
        Any,
        SimpleNamespace(
            backend_type=BackendType.POSTGRESQL,
            execute_query=lambda _q, _p: SimpleNamespace(fetchall=lambda: rows),
        ),
    )
    assert (
        store.find_live_session_id(
            user_id="u1",
            persona_id="p1",
            activity_surface="chat",
            idempotency_key="idem-1",
        )
        == "good-match"
    )

    import asyncio
    import threading

    entered = threading.Event()
    release = threading.Event()
    completed = False

    def _blocking_db_work(x: int) -> int:
        nonlocal completed
        entered.set()
        release.wait(timeout=5.0)
        completed = True
        return x + 1

    task = asyncio.create_task(persona_ep._run_persona_db_call(_blocking_db_work, 41))
    assert await asyncio.to_thread(entered.wait, 5.0)
    task.cancel()
    await asyncio.sleep(0.02)
    assert completed is False
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert completed is True


# --- #5044: VN_Assets importer rejects bool/float count & VNAssetPacks_DB.create_slot validates when item_limit=None ---


def test_vn_asset_slot_rejects_bool_float_and_negative_count_without_item_limit(tmp_path: Path) -> None:
    importer = VNPackImporter.__new__(VNPackImporter)
    importer.repo = cast(Any, SimpleNamespace(create_slot=lambda **_kw: {"id": 1}))

    for bad_count in (True, False, 1.5, "1.5", "abc", "²", "٢"):
        with pytest.raises(ValueError, match="slot_variant_count_invalid"):
            importer._create_slot(
                pack_id=1,
                item_limit=None,
                slot={"asset_type": "sprite", "slot_key": "idle", "variant_count": bad_count},
            )

    chacha = CharactersRAGDB(db_path=str(tmp_path / "vn.db"), client_id="1")
    try:
        repo = VNAssetPacksRepository(chacha)
        pack = repo.create_pack(title="P", owner_user_id=1, primary_character_id=1)
        with pytest.raises(ValueError, match=ERROR_SLOT_VARIANT_LIMIT_EXCEEDED):
            repo.create_slot(
                pack_id=int(pack["id"]),
                asset_type="sprite",
                slot_key="idle",
                variant_count=-1,
                item_limit=None,
            )
    finally:
        chacha.close_connection()
