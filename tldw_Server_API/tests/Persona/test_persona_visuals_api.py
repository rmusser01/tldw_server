import json
from io import BytesIO
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, check_rate_limit, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import persona as persona_ep
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Persona.visual_library_service import PersonaVisualLibraryServiceError
from tldw_Server_API.app.core.Persona.visual_starter_fixtures import (
    DEFAULT_PERSONA_VISUAL_STARTER_PACK_ID,
    DEFAULT_PERSONA_VISUAL_STARTER_PACK_IDS,
    LEGACY_PERSONA_VISUAL_STARTER_PACK_ID,
)
from tldw_Server_API.tests.Persona import test_persona_visual_conversion

pytestmark = pytest.mark.unit
green_clip = test_persona_visual_conversion.green_clip

fastapi_app = FastAPI()
fastapi_app.include_router(persona_ep.router, prefix="/api/v1/persona")


def _png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGBA", (1, 1), (0, 255, 0, 255)).save(buffer, format="PNG")
    return buffer.getvalue()


def _valid_manifest(asset_id: str) -> dict[str, object]:
    return {
        "manifest_version": 1,
        "renderer_type": "sprite_frames",
        "states": {
            "idle": {"animation_id": "idle"},
            "listening": {"animation_id": "idle"},
            "thinking": {"animation_id": "idle"},
            "speaking": {"animation_id": "idle"},
            "error": {"animation_id": "idle"},
            "approval_needed": {"animation_id": "idle"},
            "offline": {"animation_id": "idle"},
            "tool_running": {"animation_id": "idle"},
            "wake_armed": {"animation_id": "idle"},
        },
        "animations": {
            "idle": {
                "frames": [{"asset_id": asset_id, "duration_ms": 100}],
                "frame_rate": 1,
            }
        },
    }


def _client_for_user(user_id: int, db: CharactersRAGDB) -> TestClient:
    async def override_user() -> User:
        return User(
            id=user_id,
            username=f"persona-user-{user_id}",
            email=None,
            is_active=True,
        )

    fastapi_app.dependency_overrides[get_request_user] = override_user
    fastapi_app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    fastapi_app.dependency_overrides[check_rate_limit] = lambda: None
    return TestClient(fastapi_app)


@pytest.fixture()
def persona_db(tmp_path: Path):
    db = CharactersRAGDB(tmp_path / "persona_visuals_api.sqlite", client_id="persona-visuals-api-tests")
    yield db
    db.close_connection()


@pytest.fixture(autouse=True)
def visual_storage_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "visuals"
    outputs_root = tmp_path / "outputs"

    def _fake_visuals_dir(user_id: str) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _fake_temp_outputs_dir(user_id: str) -> Path:
        path = outputs_root / str(user_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    monkeypatch.setattr(
        DatabasePaths,
        "get_user_persona_visuals_dir",
        staticmethod(_fake_visuals_dir),
    )
    monkeypatch.setattr(
        DatabasePaths,
        "get_user_temp_outputs_dir",
        staticmethod(_fake_temp_outputs_dir),
    )
    yield root
    fastapi_app.dependency_overrides.clear()


def _create_persona(client: TestClient, *, name: str) -> str:
    response = client.post("/api/v1/persona/profiles", json={"name": name})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _create_visual_pack(client: TestClient, persona_id: str, *, title: str = "Pack") -> dict:
    response = client.post(
        f"/api/v1/persona/profiles/{persona_id}/visual-packs",
        json={
            "title": title,
            "manifest": {
                "manifest_version": 1,
                "renderer_type": "sprite_frames",
                "states": {},
                "animations": {},
            },
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_list_persona_visual_renderer_capabilities(persona_db: CharactersRAGDB) -> None:
    with _client_for_user(1, persona_db) as client:
        response = client.get("/api/v1/persona/visual-renderers")

    assert response.status_code == 200
    payload = response.json()
    assert [renderer["renderer_type"] for renderer in payload["renderers"]] == [
        "sprite_frames",
        "live2d",
        "video_clips",
    ]


    sprite_frames = payload["renderers"][0]
    expected_existing_fields = {
        "renderer_type": "sprite_frames",
        "display_name": "Sprite frames",
        "manifest_versions": [1],
        "can_validate": True,
        "can_activate": True,
        "buddy_runtime_supported": True,
        "import_supported": True,
        "export_supported": True,
        "disabled_reason": None,
    }
    for key, value in expected_existing_fields.items():
        assert sprite_frames[key] == value
    assert sprite_frames["renderer_contract_versions"] == [1]
    assert "sprite_sheet" in sprite_frames["supported_asset_roles"]
    assert sprite_frames["setup_status"] == "supported"
    assert sprite_frames["setup_blockers"] == []

    live2d = payload["renderers"][1]
    assert live2d["renderer_type"] == "live2d"
    assert live2d["manifest_versions"] == [2]
    assert live2d["renderer_contract_versions"] == [1]
    assert live2d["required_role_categories"] == ["fallback_preview", "source_manifest"]
    assert live2d["role_category_map"]["source_manifest"] == ["live2d_model_manifest"]
    assert live2d["can_validate"] is False
    assert live2d["can_activate"] is False
    assert live2d["buddy_runtime_supported"] is False
    assert live2d["import_supported"] is False
    assert live2d["export_supported"] is False
    assert live2d["requires_static_fallback"] is True
    assert live2d["setup_status"] == "unsupported_renderer"
    assert "runtime_adapter_not_implemented" in live2d["setup_blockers"]
    assert live2d["disabled_reason"] == "runtime_adapter_not_implemented"

def test_video_source_upload_has_no_server_path_and_is_owner_scoped(
    persona_db: CharactersRAGDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the supported multipart source endpoint and enqueue a real owner Job."""
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.core.Persona.visual_jobs import PERSONA_VISUALS_DOMAIN, persona_visual_portability_queue

    monkeypatch.setattr(persona_ep, "visual_conversion_blockers", list)
    jobs = JobManager(db_path=tmp_path / "persona-video-jobs.sqlite")
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: jobs
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Video owner")
        base = f"/api/v1/persona/profiles/{persona_id}/visual-conversions"
        monkeypatch.setenv("PERSONA_VISUAL_PORTABILITY_WORKER_ENABLED", "0")
        disabled = client.post(f"{base}/sources", files={"file": ("source.webm", b"\x1a\x45\xdf\xa3receipt")})
        assert disabled.status_code == 503, disabled.text
        monkeypatch.setenv("PERSONA_VISUAL_PORTABILITY_WORKER_ENABLED", "1")
        assert client.post(f"{base}/sources", files={"file": ("bad.webm", b"wrong")}).status_code == 400
        upload = client.post(f"{base}/sources", files={"file": ("source.webm", b"\x1a\x45\xdf\xa3receipt")})
        assert upload.status_code == 201, upload.text
        payload = upload.json()
        assert set(payload) == {"source_id", "source_kind", "sha256", "byte_size", "expires_at"}
        assert payload["source_kind"] == "video"
        analysis = client.post(f"{base}/sources/{payload['source_id']}/analyze")
        assert analysis.status_code == 202, analysis.text
        assert analysis.json()["operation"] == "analyze"
        assert client.post(
            f"{base}/sources/{payload['source_id']}/jobs",
            json={"controls": {}, "generation": 1, "preview_job_id": 1, "title": "Pack", "confirmed": False},
        ).status_code == 409
        job = jobs.acquire_next_job(
            domain=PERSONA_VISUALS_DOMAIN, queue=persona_visual_portability_queue(),
            lease_seconds=60, worker_id="test-video",
        )
        assert jobs.fail_job(
            job["id"], expected_uuid=job["uuid"], worker_id="test-video", lease_id=job["lease_id"],
            error="invalid_decoded_video_alpha", retryable=False,
        )
        failure = client.get(f"{base}/jobs/{job['id']}").json()
        assert failure["error_code"] == "invalid_transparency"
    with _client_for_user(2, persona_db) as foreign:
        assert foreign.get(f"{base}/jobs/{analysis.json()['job_id']}").status_code == 404


@pytest.mark.parametrize("retry_publish", [False, True], ids=["first-attempt", "explicit-retry"])
def test_video_publish_http_replay_survives_default_cleanup(
    persona_db: CharactersRAGDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    retry_publish: bool,
) -> None:
    """A repeated confirmed request finds its durable Job after source consumption."""
    from tldw_Server_API.app.core.DB_Management.PersonaVisualConversion_DB import PersonaVideoStore
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.core.Persona.visual_conversion_worker import clean_video_source
    from tldw_Server_API.app.core.Persona.visual_jobs import PERSONA_VISUALS_DOMAIN, persona_visual_portability_queue

    monkeypatch.setattr(persona_ep, "visual_conversion_blockers", list)
    monkeypatch.setenv("PERSONA_VISUAL_PORTABILITY_WORKER_ENABLED", "1")
    jobs = JobManager(db_path=tmp_path / "video-replay-jobs.sqlite")
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: jobs

    def acquire(job_id: int) -> dict:
        job = jobs.acquire_next_job(
            domain=PERSONA_VISUALS_DOMAIN, queue=persona_visual_portability_queue(),
            lease_seconds=60, worker_id="test-video",
        )
        assert job["id"] == job_id
        return job

    def complete(job_id: int, result: dict) -> None:
        job = acquire(job_id)
        assert jobs.complete_job(
            job_id, result=result, worker_id="test-video", lease_id=job["lease_id"], expected_uuid=job["uuid"],
        )

    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Replay owner")
        conversion_path = f"/api/v1/persona/profiles/{persona_id}/visual-conversions"
        base = f"{conversion_path}/sources"
        upload = client.post(base, files={"file": ("source.webm", b"\x1a\x45\xdf\xa3receipt")})
        assert upload.status_code == 201
        source_id = upload.json()["source_id"]
        settings = {"controls": {}, "generation": 1}
        preview = client.post(f"{base}/{source_id}/previews", json=settings)
        assert preview.status_code == 202
        preview_id = preview.json()["job_id"]
        complete(preview_id, {"preview_key": "a" * 32})

        request = {**settings, "title": "My video", "confirmed": True, "preview_job_id": preview_id}
        submitted = client.post(f"{base}/{source_id}/jobs", json=request)
        assert submitted.status_code == 202
        job_id = submitted.json()["job_id"]
        if retry_publish:
            first = acquire(job_id)
            assert jobs.fail_job(
                job_id, expected_uuid=first["uuid"], worker_id="test-video", lease_id=first["lease_id"],
                error="video_operation_timeout", retryable=False,
            )
            retry_path = f"{conversion_path}/jobs/{job_id}/retry"
            retried = client.post(retry_path)
            assert retried.status_code == 202, retried.text
            job_id = retried.json()["job_id"]
            assert first["id"] != job_id
            assert client.post(f"{base}/{source_id}/jobs", json=request).json() == retried.json()
            assert client.post(retry_path).json() == retried.json()
        complete(job_id, {"pack_id": "published-pack"})
        store = PersonaVideoStore(persona_db)
        clean_video_source(store, store.get_source(source_id, persona_id=persona_id, user_id="1"), expired_only=False)

        monkeypatch.setenv("PERSONA_VISUAL_PORTABILITY_WORKER_ENABLED", "0")
        replay = client.post(f"{base}/{source_id}/jobs", json=request)
        assert replay.status_code == 202, replay.text
        assert replay.json() == {
            "job_id": job_id, "status": "completed", "operation": "publish",
            "result": {"pack_id": "published-pack"}, "error_code": None,
        }
        real_get_job = jobs.get_job
        monkeypatch.setattr(
            jobs, "get_job",
            lambda lookup_id, **kwargs: None if lookup_id == preview_id else real_get_job(lookup_id, **kwargs),
        )
        assert client.post(f"{base}/{source_id}/jobs", json=request).json() == replay.json()
        if retry_publish:
            assert client.post(retry_path).json() == replay.json()
        assert client.post(f"{base}/{source_id}/jobs", json={**request, "title": "Other"}).status_code == 404


@pytest.fixture()
def video_review_pack(green_clip: Path, persona_db: CharactersRAGDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Prepare an editable video revision and an isolated real Jobs lane."""
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.core.Persona.visual_media import VisualConversionControls, convert_visual_source
    from tldw_Server_API.app.core.Persona.visual_service import PersonaVisualService

    video, still = tmp_path / "verified.webm", tmp_path / "still.png"
    convert_visual_source(green_clip, video, still, VisualConversionControls())
    monkeypatch.setattr(
        persona_ep, "visual_conversion_blockers", lambda: pytest.fail("review admission probed media tools"),
    )
    monkeypatch.setenv("PERSONA_VISUAL_PORTABILITY_WORKER_ENABLED", "1")
    jobs = JobManager(db_path=tmp_path / "video-review-jobs.sqlite")
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: jobs
    persona_id = persona_db.create_persona_profile({"user_id": "1", "name": "Video reviewer"})
    pack = persona_db.create_persona_visual_pack(
        persona_id=persona_id, user_id="1", title="Imported video", renderer_type="video_clips",
    )
    scope = {"persona_id": persona_id, "user_id": "1", "pack_id": pack["id"]}
    service = PersonaVisualService(persona_db)
    clip = service.create_video_asset_from_file(**scope, source=video)
    raster = service.create_asset_from_upload(
        **scope, content=still.read_bytes(), mime_type="image/png", original_filename="still.png",
    )
    manifest = {
        "renderer_type": "video_clips", "manifest_version": 1,
        "states": {"idle": {"animation_id": "idle"}},
        "animations": {"idle": {"asset_id": clip["id"], "loop": True, "alignment": {"baseline": 0.9}}},
        "fallback_manifest": _valid_manifest(raster["id"]),
    }
    pack = persona_db.update_persona_visual_pack_manifest(**scope, manifest=manifest, expected_version=pack["version"])
    return scope, pack, jobs


def test_video_review_job_replays_and_reviews_the_exact_owned_revision(persona_db, video_review_pack) -> None:
    from tldw_Server_API.app.core.Persona.visual_conversion_worker import execute_video_job
    from tldw_Server_API.app.core.Persona.visual_jobs import PERSONA_VISUALS_DOMAIN, persona_visual_portability_queue

    scope, pack, jobs = video_review_pack
    base = f"/api/v1/persona/profiles/{scope['persona_id']}"
    review_url = f"{base}/visual-packs/{pack['id']}/video-review-jobs"
    request = {"expected_version": pack["version"]}

    def acquire(job_id):
        job = jobs.acquire_next_job(
            domain=PERSONA_VISUALS_DOMAIN, queue=persona_visual_portability_queue(),
            lease_seconds=60, worker_id="test-video-review",
        )
        assert job["id"] == job_id
        return job

    with _client_for_user(1, persona_db) as client:
        submitted = client.post(review_url, json=request)
        assert submitted.status_code == 202, submitted.text
        assert submitted.json()["operation"] == "review"
        assert client.post(review_url, json=request).json() == submitted.json()
        assert persona_db.get_persona_visual_pack_current_review(**scope) is None
        sync = client.post(f"{base}/visual-packs/{pack['id']}/reviews", json=request)
        assert sync.status_code == 409 and sync.json()["detail"]["code"] == "use_video_review_job"

        first = acquire(submitted.json()["job_id"])
        assert jobs.fail_job(
            first["id"], expected_uuid=first["uuid"], worker_id=first["worker_id"], lease_id=first["lease_id"],
            error="video_operation_timeout", retryable=False,
        )
        retry_url = f"{base}/visual-conversions/jobs/{first['id']}/retry"
        retry = client.post(retry_url)
        assert retry.status_code == 202, retry.text
        assert retry.json()["job_id"] != first["id"]
        assert client.post(retry_url).json() == retry.json()
        assert client.post(review_url, json=request).json() == retry.json()

        job = acquire(retry.json()["job_id"])
        result = execute_video_job(persona_db, jobs, job)
        assert execute_video_job(persona_db, jobs, job) == result
        review = persona_db.get_persona_visual_pack_current_review(**scope)
        assert result == {
            "pack_id": pack["id"], "review_id": review["id"],
            "fingerprint": review["fingerprint"], "version": pack["version"],
        }
        assert jobs.complete_job(
            job["id"], result=result, expected_uuid=job["uuid"], worker_id=job["worker_id"], lease_id=job["lease_id"],
        )
        job_url = f"{base}/visual-conversions/jobs/{job['id']}"
        completed = client.get(job_url)
        assert completed.json() == {
            "job_id": job["id"], "status": "completed", "operation": "review", "result": result, "error_code": None,
        }
        assert client.post(review_url, json=request).json() == completed.json()

    with _client_for_user(2, persona_db) as foreign:
        assert foreign.get(job_url).status_code == 404
        assert foreign.post(review_url, json=request).status_code == 404


@pytest.mark.parametrize("interruption", ["stale_revision", "newer_review_during_lookup", "cancel_at_write"])
def test_video_review_job_fences_stale_or_cancelled_work(
    persona_db, video_review_pack, monkeypatch: pytest.MonkeyPatch, interruption: str,
) -> None:
    from tldw_Server_API.app.core.Persona.visual_conversion_worker import execute_video_job
    from tldw_Server_API.app.core.Persona.visual_jobs import PERSONA_VISUALS_DOMAIN, persona_visual_portability_queue
    from tldw_Server_API.app.core.Persona.visual_service import PersonaVisualService

    scope, pack, jobs = video_review_pack
    base = f"/api/v1/persona/profiles/{scope['persona_id']}"
    review_url = f"{base}/visual-packs/{pack['id']}/video-review-jobs"
    request = {"expected_version": pack["version"]}
    with _client_for_user(1, persona_db) as client:
        submitted = client.post(review_url, json=request)
        assert submitted.status_code == 202, submitted.text
        job = jobs.acquire_next_job(
            domain=PERSONA_VISUALS_DOMAIN, queue=persona_visual_portability_queue(),
            lease_seconds=60, worker_id="test-video-review",
        )
        assert job["id"] == submitted.json()["job_id"]
        store = persona_db.persona_state_store
        review_lookup = store.get_persona_visual_pack_current_review
        error = "review_conflict"
        if interruption == "stale_revision":
            persona_db.update_persona_visual_pack_manifest(
                **scope, manifest=pack["manifest"], expected_version=pack["version"],
            )
            assert client.post(review_url, json=request).status_code == 409
        elif interruption == "newer_review_during_lookup":
            def review_newer_revision(**kwargs):
                newer = persona_db.update_persona_visual_pack_manifest(
                    **scope, manifest=pack["manifest"], expected_version=pack["version"],
                )
                PersonaVisualService(persona_db).review_pack(
                    pack_id=pack["id"], user_id=scope["user_id"], reviewer_user_id=scope["user_id"],
                    expected_version=newer["version"],
                )
                return review_lookup(**kwargs)

            monkeypatch.setattr(store, "get_persona_visual_pack_current_review", review_newer_revision)
        else:
            create_review = persona_db.create_persona_visual_pack_review

            def cancel_after_insert(**kwargs):
                review = create_review(**kwargs)
                assert jobs.cancel_job(job["id"], expected_uuid=job["uuid"])
                return review

            monkeypatch.setattr(persona_db, "create_persona_visual_pack_review", cancel_after_insert)
            error = "video_job_inactive"

        with pytest.raises(ValueError, match=error):
            execute_video_job(persona_db, jobs, job)
        review = review_lookup(**scope)
        if interruption == "newer_review_during_lookup":
            assert review is not None and review["pack_version"] > pack["version"]
        else:
            assert review is None


def test_persona_visual_renderer_capabilities_respect_persona_feature_flag(
    monkeypatch: pytest.MonkeyPatch,
    persona_db: CharactersRAGDB,
) -> None:
    monkeypatch.setattr("tldw_Server_API.app.core.feature_flags.is_persona_enabled", lambda: False)
    with _client_for_user(1, persona_db) as client:
        response = client.get("/api/v1/persona/visual-renderers")

    assert response.status_code == 404
    assert response.json() == {"detail": "Persona disabled"}


def test_get_persona_visual_starter_pack_detail(persona_db: CharactersRAGDB) -> None:
    with _client_for_user(1, persona_db) as client:
        response = client.get(
            f"/api/v1/persona/visual-starter-packs/{DEFAULT_PERSONA_VISUAL_STARTER_PACK_ID}"
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["id"] == DEFAULT_PERSONA_VISUAL_STARTER_PACK_ID
    assert payload["manifest"]["renderer_type"] == "sprite_frames"
    assert "catalog:art-ready" in payload["tags"]
    assert "scaffold" not in payload["description"].lower()
    assert payload["production_status"] == "art_ready"
    assert payload["complexity_tier"] == "basic"
    assert payload["neutral_anchor_required"] is True
    assert "neutral_anchor" in payload["expected_asset_groups"]
    assert payload["animation_coverage_notes"]
    assert payload["production_recipe"]["identity_brief"]
    assert "neutral" in payload["production_recipe"]["neutral_anchor"].lower()
    assert "required_state_loops" in payload["production_recipe"]["animation_outputs"]
    assert "neutral_identity_consistency" in payload["production_recipe"]["review_checks"]
    assert payload["assets"][0]["mime_type"] == "image/png"


def test_get_persona_visual_starter_pack_detail_exposes_static_sheet_source_group(
    persona_db: CharactersRAGDB,
) -> None:
    with _client_for_user(1, persona_db) as client:
        response = client.get(
            "/api/v1/persona/visual-starter-packs/study-desk-intermediate"
        )

    assert response.status_code == 200
    payload = response.json()
    assert "static_talking_sheet" in payload["expected_asset_groups"]
    assert "static_reaction_sheet" in payload["expected_asset_groups"]
    assert "static" in payload["production_recipe"]["static_sheet"].lower()
    assert "static_talking_sheet" not in payload["production_recipe"]["animation_outputs"]
    assert "static_reaction_sheet" not in payload["production_recipe"]["animation_outputs"]


def _upload_png(client: TestClient, persona_id: str, pack_id: str) -> dict:
    response = client.post(
        f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack_id}/assets",
        data={"asset_role": "frame"},
        files={"file": ("idle.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 201, response.text
    return response.json()


def _review_and_activate(client: TestClient, persona_id: str, pack: dict) -> object:
    """Activate a valid revision through the required explicit review contract."""
    review = client.post(
        f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/reviews",
        json={"expected_version": pack["version"]},
    )
    assert review.status_code == 200, review.text
    return client.post(
        f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/activate",
        json={
            "expected_version": pack["version"],
            "reviewed_fingerprint": review.json()["review"]["fingerprint"],
        },
    )


class FakeJobManager:
    def __init__(self) -> None:
        self.created: list[dict] = []
        self.jobs_by_id: dict[int, dict] = {}
        self.jobs_by_idempotency_key: dict[str, dict] = {}
        self.cancelled: list[tuple[int, str | None]] = []

    def create_job(self, **kwargs):
        idempotency_key = kwargs.get("idempotency_key")
        if idempotency_key and idempotency_key in self.jobs_by_idempotency_key:
            return self.jobs_by_idempotency_key[idempotency_key]
        job_id = 9001 + len(self.created)
        self.created.append(kwargs)
        job = {"id": job_id, "status": "queued", **kwargs}
        self.jobs_by_id[job_id] = job
        if idempotency_key:
            self.jobs_by_idempotency_key[idempotency_key] = job
        return job

    def get_job_or_archived_by_idempotency_key(self, *, idempotency_key: str, **kwargs):
        """Return the fake queue receipt when admission succeeded."""
        return self.jobs_by_idempotency_key.get(idempotency_key)

    def get_job(self, job_id: int):
        return self.jobs_by_id.get(int(job_id))

    def cancel_job(self, job_id: int, reason: str | None = None):
        job = self.jobs_by_id.get(int(job_id))
        if job is None:
            return False
        job["status"] = "cancelled"
        self.cancelled.append((int(job_id), reason))
        return True


class FakeImageRegistry:
    """Small image registry double for persona visual readiness tests."""

    def __init__(
        self,
        *,
        enabled_backends: list[str] | None = None,
        default_backend: str | None = None,
        adapter_available: bool = True,
        raise_on_resolve: bool = False,
    ) -> None:
        self.enabled_backends = enabled_backends or []
        self.default_backend = default_backend
        self.adapter_available = adapter_available
        self.raise_on_resolve = raise_on_resolve

    def list_backend_names(self, *, include_disabled: bool = False) -> list[str]:
        return list(self.enabled_backends)

    def resolve_backend(self, requested: str | None) -> str | None:
        if self.raise_on_resolve:
            raise RuntimeError("backend resolution failed")
        name = (requested or self.default_backend or "").strip()
        if not name or name not in self.enabled_backends:
            return None
        return name

    def get_adapter(self, name: str):
        if name not in self.enabled_backends or not self.adapter_available:
            return None
        return object()


def test_create_list_and_activate_visual_pack(persona_db: CharactersRAGDB) -> None:
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Visual API Persona")
        pack = _create_visual_pack(client, persona_id)
        asset = _upload_png(client, persona_id, pack["id"])

        manifest_response = client.patch(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/manifest",
            json={"manifest": _valid_manifest(asset["id"]), "expected_version": pack["version"]},
        )
        assert manifest_response.status_code == 200, manifest_response.text

        activated = _review_and_activate(client, persona_id, manifest_response.json())
        assert activated.status_code == 200, activated.text
        assert activated.json()["status"] == "active"

        listed = client.get(f"/api/v1/persona/profiles/{persona_id}/visual-packs")
        assert listed.status_code == 200, listed.text
        payload = listed.json()
        assert [item["id"] for item in payload] == [pack["id"]]
        assert payload[0]["status"] == "active"
        assert payload[0]["assets"][0]["id"] == asset["id"]


def test_duplicate_visual_pack_to_another_persona_creates_draft(persona_db: CharactersRAGDB) -> None:
    with _client_for_user(1, persona_db) as client:
        source_persona_id = _create_persona(client, name="Source Persona")
        target_persona_id = _create_persona(client, name="Target Persona")
        source_pack = _create_visual_pack(client, source_persona_id, title="Source Visuals")
        asset = _upload_png(client, source_persona_id, source_pack["id"])
        manifest_response = client.patch(
            f"/api/v1/persona/profiles/{source_persona_id}/visual-packs/{source_pack['id']}/manifest",
            json={"manifest": _valid_manifest(asset["id"]), "expected_version": source_pack["version"]},
        )
        assert manifest_response.status_code == 200, manifest_response.text

        response = client.post(
            f"/api/v1/persona/profiles/{source_persona_id}/visual-packs/{source_pack['id']}/duplicate",
            json={"target_persona_id": target_persona_id, "title": "Target Draft"},
        )

        assert response.status_code == 201, response.text
        payload = response.json()
        assert payload["title"] == "Target Draft"
        assert payload["persona_id"] == target_persona_id
        assert payload["status"] == "draft"
        assert payload["parent_pack_id"] == source_pack["id"]
        assert "asset_id_map" not in payload
        assert len(payload["assets"]) == 1
        assert payload["assets"][0]["id"] != asset["id"]


def test_duplicate_visual_pack_rejects_same_persona_target(persona_db: CharactersRAGDB) -> None:
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Source Persona")
        source_pack = _create_visual_pack(client, persona_id, title="Source Visuals")

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{source_pack['id']}/duplicate",
            json={"target_persona_id": persona_id},
        )

        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "same_persona_target_unsupported"


def test_duplicate_visual_pack_rejects_other_user_target(persona_db: CharactersRAGDB) -> None:
    with _client_for_user(2, persona_db) as other_client:
        other_persona_id = _create_persona(other_client, name="Other User Target")
    with _client_for_user(1, persona_db) as client:
        source_persona_id = _create_persona(client, name="Source Persona")
        source_pack = _create_visual_pack(client, source_persona_id, title="Source Visuals")

        response = client.post(
            f"/api/v1/persona/profiles/{source_persona_id}/visual-packs/{source_pack['id']}/duplicate",
            json={"target_persona_id": other_persona_id},
        )

    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "target_persona_not_found"


def test_list_persona_visual_starter_packs(persona_db: CharactersRAGDB) -> None:
    with _client_for_user(1, persona_db) as client:
        response = client.get("/api/v1/persona/visual-starter-packs")

    assert response.status_code == 200, response.text
    payload = response.json()
    assert [item["id"] for item in payload["starter_packs"]] == list(
        DEFAULT_PERSONA_VISUAL_STARTER_PACK_IDS
    )
    assert LEGACY_PERSONA_VISUAL_STARTER_PACK_ID not in {
        item["id"] for item in payload["starter_packs"]
    }
    starter = payload["starter_packs"][0]
    assert starter["title"] == "Search Lens Basic"
    assert starter["renderer_type"] == "sprite_frames"
    assert starter["asset_count"] == 13
    assert "catalog:art-ready" in starter["tags"]
    assert "scaffold" not in starter["description"].lower()
    assert starter["production_status"] == "art_ready"
    assert starter["complexity_tier"] == "basic"
    assert starter["neutral_anchor_required"] is True
    assert "neutral_anchor" in starter["expected_asset_groups"]
    assert starter["production_recipe"]["identity_brief"]
    assert "required_state_loops" in starter["production_recipe"]["animation_outputs"]
    static_sheet_starter = next(
        item
        for item in payload["starter_packs"]
        if item["id"] == "study-desk-intermediate"
    )
    assert "static_talking_sheet" in static_sheet_starter["expected_asset_groups"]
    assert "static_reaction_sheet" in static_sheet_starter["expected_asset_groups"]
    assert "static" in static_sheet_starter["production_recipe"]["static_sheet"].lower()
    assert (
        "static_talking_sheet"
        not in static_sheet_starter["production_recipe"]["animation_outputs"]
    )
    assert (
        "static_reaction_sheet"
        not in static_sheet_starter["production_recipe"]["animation_outputs"]
    )
    assert {"idle", "listening", "thinking", "speaking", "error"}.issubset(
        set(starter["states_offered"])
    )


def test_copy_visual_starter_pack_creates_draft_without_activation(
    persona_db: CharactersRAGDB,
) -> None:
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Starter Target")
        active_pack = _create_visual_pack(client, persona_id, title="Existing active visual")
        active_asset = _upload_png(client, persona_id, active_pack["id"])
        manifest_response = client.patch(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{active_pack['id']}/manifest",
            json={"manifest": _valid_manifest(active_asset["id"]), "expected_version": active_pack["version"]},
        )
        assert manifest_response.status_code == 200, manifest_response.text
        active_pack = manifest_response.json()
        activated = _review_and_activate(client, persona_id, active_pack)
        assert activated.status_code == 200, activated.text

        response = client.post(
            f"/api/v1/persona/visual-starter-packs/{DEFAULT_PERSONA_VISUAL_STARTER_PACK_ID}/copy",
            json={"target_persona_id": persona_id},
        )

        assert response.status_code == 201, response.text
        payload = response.json()
        assert payload["title"] == "Search Lens Basic"
        assert payload["persona_id"] == persona_id
        assert payload["status"] == "draft"
        assert payload["provenance"] == "imported"
        assert payload["parent_pack_id"] is None
        assert payload["active_at"] is None
        assert len(payload["assets"]) == 13
        assert payload["assets"][0]["provenance"] == "imported"
        assert "neutral" not in str(payload["manifest"])
        assert persona_db.get_active_persona_visual_pack(
            persona_id=persona_id,
            user_id="1",
        )["id"] == active_pack["id"]


def test_copy_visual_starter_pack_rejects_unknown_starter(
    persona_db: CharactersRAGDB,
) -> None:
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Starter Target")

        response = client.post(
            "/api/v1/persona/visual-starter-packs/missing-starter/copy",
            json={"target_persona_id": persona_id},
        )

    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "starter_pack_not_found"


def test_visual_library_save_list_update_and_delete(persona_db: CharactersRAGDB) -> None:
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Library Source Persona")
        pack = _create_visual_pack(client, persona_id, title="Library Source Pack")

        saved = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/library",
            json={
                "title": "Desk helper",
                "notes": "Good for focused research.",
                "tags": ["Research", "calm", "research"],
            },
        )
        assert saved.status_code == 201, saved.text
        item = saved.json()
        assert item["source_persona_id"] == persona_id
        assert item["source_pack_id"] == pack["id"]
        assert item["source_available"] is True
        assert item["tags"] == ["research", "calm"]
        assert "source_persona_name_snapshot" not in item
        assert "source_pack_title_snapshot" not in item

        listed = client.get("/api/v1/persona/visual-library")
        assert listed.status_code == 200, listed.text
        assert [entry["id"] for entry in listed.json()["items"]] == [item["id"]]
        assert "source_persona_name_snapshot" not in listed.json()["items"][0]
        assert "source_pack_title_snapshot" not in listed.json()["items"][0]

        updated = client.patch(
            f"/api/v1/persona/visual-library/{item['id']}",
            json={"title": "Updated helper", "notes": None, "tags": ["focus"]},
        )
        assert updated.status_code == 200, updated.text
        assert updated.json()["title"] == "Updated helper"
        assert updated.json()["notes"] is None
        assert updated.json()["tags"] == ["focus"]

        resaved = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/library",
            json={},
        )
        assert resaved.status_code == 201, resaved.text
        assert resaved.json()["id"] == item["id"]
        assert resaved.json()["title"] == "Updated helper"
        assert resaved.json()["notes"] is None
        assert resaved.json()["tags"] == ["focus"]

        deleted = client.delete(f"/api/v1/persona/visual-library/{item['id']}")
        assert deleted.status_code == 200, deleted.text
        assert deleted.json() == {"status": "deleted", "item_id": item["id"]}

        listed_after_delete = client.get("/api/v1/persona/visual-library")
        assert listed_after_delete.status_code == 200
        assert listed_after_delete.json()["items"] == []


def test_visual_library_use_creates_target_draft_without_activation(persona_db: CharactersRAGDB) -> None:
    with _client_for_user(1, persona_db) as client:
        source_persona_id = _create_persona(client, name="Library Use Source")
        target_persona_id = _create_persona(client, name="Library Use Target")
        source_pack = _create_visual_pack(client, source_persona_id, title="Source Library Pack")
        target_pack = _create_visual_pack(client, target_persona_id, title="Target Active Pack")
        asset = _upload_png(client, source_persona_id, source_pack["id"])
        target_asset = _upload_png(client, target_persona_id, target_pack["id"])
        manifest_response = client.patch(
            f"/api/v1/persona/profiles/{source_persona_id}/visual-packs/{source_pack['id']}/manifest",
            json={"manifest": _valid_manifest(asset["id"]), "expected_version": source_pack["version"]},
        )
        assert manifest_response.status_code == 200, manifest_response.text
        source_pack = manifest_response.json()
        target_manifest_response = client.patch(
            f"/api/v1/persona/profiles/{target_persona_id}/visual-packs/{target_pack['id']}/manifest",
            json={"manifest": _valid_manifest(target_asset["id"]), "expected_version": target_pack["version"]},
        )
        assert target_manifest_response.status_code == 200, target_manifest_response.text
        target_pack = target_manifest_response.json()
        source_active = _review_and_activate(client, source_persona_id, source_pack)
        assert source_active.status_code == 200, source_active.text
        target_active = _review_and_activate(client, target_persona_id, target_pack)
        assert target_active.status_code == 200, target_active.text
        saved = client.post(
            f"/api/v1/persona/profiles/{source_persona_id}/visual-packs/{source_pack['id']}/library",
            json={"title": "Reusable library pack"},
        )
        assert saved.status_code == 201, saved.text
        item_id = saved.json()["id"]

        used = client.post(
            f"/api/v1/persona/visual-library/{item_id}/use",
            json={"target_persona_id": target_persona_id, "title": "Target Draft From Library"},
        )

        assert used.status_code == 201, used.text
        payload = used.json()
        assert payload["title"] == "Target Draft From Library"
        assert payload["persona_id"] == target_persona_id
        assert payload["status"] == "draft"
        assert payload["parent_pack_id"] == source_pack["id"]
        assert len(payload["assets"]) == 1
        assert payload["assets"][0]["id"] != asset["id"]
        assert persona_db.get_active_persona_visual_pack(
            persona_id=source_persona_id,
            user_id="1",
        )["id"] == source_pack["id"]
        assert persona_db.get_active_persona_visual_pack(
            persona_id=target_persona_id,
            user_id="1",
        )["id"] == target_pack["id"]


def test_copy_persona_visual_starter_pack_rejects_other_user_target(
    persona_db: CharactersRAGDB,
) -> None:
    with _client_for_user(2, persona_db) as other_client:
        other_persona_id = _create_persona(other_client, name="Other Starter Target")

    with _client_for_user(1, persona_db) as client:
        response = client.post(
            f"/api/v1/persona/visual-starter-packs/{DEFAULT_PERSONA_VISUAL_STARTER_PACK_ID}/copy",
            json={"target_persona_id": other_persona_id},
        )

    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "target_persona_not_found"


def test_visual_library_stale_source_returns_409_but_delete_succeeds(
    persona_db: CharactersRAGDB,
) -> None:
    with _client_for_user(1, persona_db) as client:
        source_persona_id = _create_persona(client, name="Stale Library Source")
        target_persona_id = _create_persona(client, name="Stale Library Target")
        source_pack = _create_visual_pack(client, source_persona_id, title="Soon Stale Pack")
        saved = client.post(
            f"/api/v1/persona/profiles/{source_persona_id}/visual-packs/{source_pack['id']}/library",
            json={"title": "Reusable stale pack"},
        )
        assert saved.status_code == 201, saved.text
        item_id = saved.json()["id"]
        assert persona_db.soft_delete_persona_visual_pack_with_assets(
            pack_id=source_pack["id"],
            persona_id=source_persona_id,
            user_id="1",
        )

        listed = client.get("/api/v1/persona/visual-library")
        assert listed.status_code == 200, listed.text
        assert listed.json()["items"][0]["source_available"] is False

        used = client.post(
            f"/api/v1/persona/visual-library/{item_id}/use",
            json={"target_persona_id": target_persona_id},
        )
        assert used.status_code == 409
        assert used.json()["detail"]["code"] == "source_pack_unavailable"

        deleted = client.delete(f"/api/v1/persona/visual-library/{item_id}")
        assert deleted.status_code == 200, deleted.text


def test_visual_library_rejects_cross_user_item_source_and_target(persona_db: CharactersRAGDB) -> None:
    with _client_for_user(2, persona_db) as other_client:
        other_persona_id = _create_persona(other_client, name="Other Library Target")
    with _client_for_user(1, persona_db) as client:
        source_persona_id = _create_persona(client, name="Owner Library Source")
        source_pack = _create_visual_pack(client, source_persona_id, title="Owner Library Pack")
        saved = client.post(
            f"/api/v1/persona/profiles/{source_persona_id}/visual-packs/{source_pack['id']}/library",
            json={"title": "Private library item"},
        )
        assert saved.status_code == 201, saved.text
        item_id = saved.json()["id"]

        other_target = client.post(
            f"/api/v1/persona/visual-library/{item_id}/use",
            json={"target_persona_id": other_persona_id},
        )
        assert other_target.status_code == 404
        assert other_target.json()["detail"]["code"] == "target_persona_not_found"

    with _client_for_user(2, persona_db) as other_client:
        save_other_source = other_client.post(
            f"/api/v1/persona/profiles/{source_persona_id}/visual-packs/{source_pack['id']}/library",
            json={"title": "Not mine"},
        )
        assert save_other_source.status_code == 404
        assert save_other_source.json()["detail"]["code"] == "source_pack_not_found"

        listed = other_client.get("/api/v1/persona/visual-library")
        assert listed.status_code == 200
        assert listed.json()["items"] == []

        update_other_item = other_client.patch(
            f"/api/v1/persona/visual-library/{item_id}",
            json={"title": "Not mine"},
        )
        assert update_other_item.status_code == 404
        assert update_other_item.json()["detail"]["code"] == "library_item_not_found"

        use_other_item = other_client.post(
            f"/api/v1/persona/visual-library/{item_id}/use",
            json={"target_persona_id": other_persona_id},
        )
        assert use_other_item.status_code == 404
        assert use_other_item.json()["detail"]["code"] == "library_item_not_found"


def test_visual_library_error_mapper_returns_403_for_forbidden() -> None:
    exc = PersonaVisualLibraryServiceError(
        "forbidden",
        "Library item does not belong to the current user.",
        details={"item_id": "library-1"},
    )

    http_exc = persona_ep._persona_visual_library_service_error_to_http(exc)

    assert http_exc.status_code == 403
    assert http_exc.detail == {
        "code": "forbidden",
        "message": "Library item does not belong to the current user.",
        "details": {"item_id": "library-1"},
    }


def test_upload_rejects_unsupported_mime_type(persona_db: CharactersRAGDB) -> None:
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Visual Upload Persona")
        pack = _create_visual_pack(client, persona_id)

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/assets",
            files={"file": ("bad.txt", b"not an image", "text/plain")},
        )

        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "unsupported_mime_type"


def test_upload_rejects_oversized_asset_before_service_call(persona_db: CharactersRAGDB) -> None:
    from tldw_Server_API.app.core.Persona.visual_service import MAX_VISUAL_UPLOAD_BYTES

    class UnexpectedService:
        def create_asset_from_upload(self, **_kwargs):
            raise AssertionError("oversized upload reached visual service")

    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_service] = lambda: UnexpectedService()
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Oversized Visual Upload Persona")
        pack = _create_visual_pack(client, persona_id)

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/assets",
            data={"asset_role": "frame"},
            files={
                "file": (
                    "too-large.png",
                    BytesIO(b"x" * (MAX_VISUAL_UPLOAD_BYTES + 1)),
                    "image/png",
                )
            },
        )

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "upload_too_large"


def test_activation_rejects_malformed_nested_manifest_in_stored_draft(persona_db: CharactersRAGDB) -> None:
    """A saved malformed fallback is an ordinary field error and never activates the draft."""
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Invalid Fallback Persona")
        pack = _create_visual_pack(client, persona_id)
        asset = _upload_png(client, persona_id, pack["id"])
        manifest = _valid_manifest(asset["id"])
        manifest["fallbacks"] = {"idle": [[]]}
        url = f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}"
        saved = client.patch(f"{url}/manifest", json={"manifest": manifest, "expected_version": pack["version"]})
        assert saved.status_code == 200, saved.text
        response = client.post(
            f"{url}/activate",
            json={"expected_version": saved.json()["version"], "reviewed_fingerprint": "a" * 64},
        )
        assert response.status_code == 400, response.text
        assert response.json()["detail"]["code"] == "invalid_manifest"
        assert "Fallback idle" in response.json()["detail"]["message"]
        assert client.get(url).json()["status"] == "draft"


def test_activation_rejects_manifest_without_required_states(persona_db: CharactersRAGDB) -> None:
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Invalid Manifest Persona")
        pack = _create_visual_pack(client, persona_id)

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/activate",
            json={"expected_version": pack["version"], "reviewed_fingerprint": "a" * 64},
        )

        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "invalid_manifest"


def test_draft_manifest_update_accepts_future_renderer_but_activation_rejects_it(
    persona_db: CharactersRAGDB,
) -> None:
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Renderer Boundary Persona")
        pack = _create_visual_pack(client, persona_id)

        draft_response = client.patch(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/manifest",
            json={
                "manifest": {
                    "manifest_version": 1,
                    "renderer_type": "live2d",
                    "states": {},
                    "animations": {},
                },
                "expected_version": pack["version"],
            },
        )
        assert draft_response.status_code == 200, draft_response.text
        assert draft_response.json()["manifest"]["renderer_type"] == "live2d"

        activate_response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/activate",
            json={"expected_version": draft_response.json()["version"], "reviewed_fingerprint": "a" * 64},
        )

        assert activate_response.status_code == 400
        assert activate_response.json()["detail"]["code"] == "invalid_renderer_contract"


def test_other_user_cannot_access_pack(persona_db: CharactersRAGDB) -> None:
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Owner Persona")
        pack = _create_visual_pack(client, persona_id)

    with _client_for_user(2, persona_db) as other_client:
        response = other_client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}"
        )

    assert response.status_code == 404


def test_visual_asset_content_enforces_owner_and_nested_path_boundaries(
    persona_db: CharactersRAGDB,
) -> None:
    """Protected raster bytes must remain scoped to their owner and nested route."""
    expected_bytes = _png_bytes()
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Asset Owner Persona")
        other_persona_id = _create_persona(client, name="Other Path Persona")
        pack = _create_visual_pack(client, persona_id)
        other_pack = _create_visual_pack(client, persona_id)
        asset = _upload_png(client, persona_id, pack["id"])
        content_path = (
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}"
            f"/assets/{asset['id']}/content"
        )

        owned = client.get(content_path)
        wrong_persona = client.get(
            f"/api/v1/persona/profiles/{other_persona_id}/visual-packs/{pack['id']}"
            f"/assets/{asset['id']}/content"
        )
        wrong_pack = client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{other_pack['id']}"
            f"/assets/{asset['id']}/content"
        )

    with _client_for_user(2, persona_db) as other_client:
        wrong_owner = other_client.get(content_path)

    assert owned.status_code == 200, owned.text
    assert owned.content == expected_bytes
    assert owned.headers["content-type"] == "image/png"
    assert owned.headers["cache-control"] == "private, max-age=3600"
    assert wrong_persona.status_code == 404
    assert wrong_pack.status_code == 404
    assert wrong_owner.status_code == 404


def test_candidate_and_activation_beyond_first_asset_page(persona_db: CharactersRAGDB) -> None:
    """A late frame is visible through preview, acceptance, review and activation."""
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Large pack")
        pack = _create_visual_pack(client, persona_id)
        scope = {"persona_id": persona_id, "pack_id": pack["id"], "user_id": "1"}
        with persona_db.transaction():
            for index in range(500):
                persona_db.create_persona_visual_asset(
                    **scope,
                    asset_id=f"extra-{index}",
                    asset_role="frame",
                    storage_key=f"extra-{index}.png",
                    original_filename=None,
                    mime_type="image/png",
                    byte_size=1,
                    checksum_sha256="a" * 64,
                )
        frame = _upload_png(client, persona_id, pack["id"])
        candidate = persona_db.create_persona_visual_candidate(
            **scope,
            job_id="late",
            proposed_manifest_patch=_valid_manifest(frame["id"]),
            generated_asset_ids=[frame["id"]],
        )
        path = f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}"
        accepted = client.post(f"{path}/candidates/{candidate['id']}/review", json={"status": "accepted"})
        assert accepted.status_code == 200, accepted.text  # nosec B101
        assert [row["id"] for row in accepted.json()["generated_assets"]] == [frame["id"]]  # nosec B101
        detail = client.get(path).json()
        assert len(detail["assets"]) == 501  # nosec B101
        activated = _review_and_activate(client, persona_id, detail)
        assert activated.status_code == 200, activated.text  # nosec B101
        assert frame["id"] in {row["id"] for row in activated.json()["assets"]}  # nosec B101


def test_candidate_and_activation_reject_absent_asset(persona_db: CharactersRAGDB) -> None:
    """A well-formed manifest cannot refer to a nonexistent pack asset."""
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Missing frame")
        pack = _create_visual_pack(client, persona_id)
        path = f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}"
        scope = {"persona_id": persona_id, "pack_id": pack["id"], "user_id": "1"}
        manifest = _valid_manifest("absent")
        candidate = persona_db.create_persona_visual_candidate(
            **scope, job_id="missing", proposed_manifest_patch=manifest, generated_asset_ids=["absent"]
        )
        accepted = client.post(f"{path}/candidates/{candidate['id']}/review", json={"status": "accepted"})
        assert accepted.status_code == 400 and accepted.json()["detail"]["code"] == "invalid_manifest"  # nosec B101
        draft = persona_db.update_persona_visual_pack_manifest(**scope, manifest=manifest)
        activated = client.post(
            f"{path}/activate", json={"expected_version": draft["version"], "reviewed_fingerprint": "a" * 64}
        )
        assert activated.status_code == 400 and activated.json()["detail"]["code"] == "invalid_manifest"  # nosec B101


def test_accept_and_reject_generated_candidates(persona_db: CharactersRAGDB) -> None:
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Candidate Persona")
        pack = _create_visual_pack(client, persona_id)
        asset = _upload_png(client, persona_id, pack["id"])
        accepted = persona_db.create_persona_visual_candidate(
            pack_id=pack["id"],
            persona_id=persona_id,
            user_id="1",
            job_id="job-1",
            proposed_manifest_patch={
                "states": {"thinking": {"animation_id": "generated-thinking"}},
                "animations": {
                    "generated-thinking": {
                        "asset_ids": [asset["id"]],
                        "frame_rate": 1,
                        "loop": True,
                    }
                },
            },
            generated_asset_ids=[asset["id"]],
            prompt="make thinking",
        )
        rejected = persona_db.create_persona_visual_candidate(
            pack_id=pack["id"],
            persona_id=persona_id,
            user_id="1",
            job_id="job-2",
            proposed_manifest_patch={},
            generated_asset_ids=[],
            prompt="make another",
        )

        accepted_response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/candidates/{accepted['id']}/review",
            json={"status": "accepted"},
        )
        rejected_response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/candidates/{rejected['id']}/review",
            json={"status": "rejected", "failure_reason": "not useful"},
        )

        assert accepted_response.status_code == 200, accepted_response.text
        assert accepted_response.json()["status"] == "accepted"
        detail = client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}"
        )
        assert detail.status_code == 200, detail.text
        assert detail.json()["status"] == "draft"
        assert detail.json()["manifest"]["states"]["thinking"]["animation_id"] == "generated-thinking"
        assert rejected_response.status_code == 200, rejected_response.text
        assert rejected_response.json()["status"] == "rejected"
        assert rejected_response.json()["failure_reason"] == "not useful"


def test_review_generated_candidate_terminal_status_cannot_be_changed(
    persona_db: CharactersRAGDB,
) -> None:
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Candidate Terminal Persona")
        pack = _create_visual_pack(client, persona_id)
        asset = _upload_png(client, persona_id, pack["id"])
        candidate = persona_db.create_persona_visual_candidate(
            pack_id=pack["id"],
            persona_id=persona_id,
            user_id="1",
            job_id="job-terminal",
            proposed_manifest_patch={
                "states": {"thinking": {"animation_id": "generated-thinking"}},
                "animations": {
                    "generated-thinking": {
                        "asset_ids": [asset["id"]],
                        "frame_rate": 1,
                        "loop": True,
                    }
                },
            },
            generated_asset_ids=[asset["id"]],
            prompt="make thinking",
        )

        manifest_before = persona_db.get_persona_visual_pack(pack_id=pack["id"], persona_id=persona_id, user_id="1")
        accepted_response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/candidates/{candidate['id']}/review",
            json={"status": "accepted"},
        )
        replay = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/candidates/{candidate['id']}/review",
            json={"status": "accepted"},
        )
        reject_response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/candidates/{candidate['id']}/review",
            json={"status": "rejected", "failure_reason": "changed my mind"},
        )

        assert accepted_response.status_code == 200, accepted_response.text
        assert replay.status_code == 409, replay.text
        assert replay.json()["detail"]["code"] == "candidate_status_conflict"
        assert reject_response.status_code == 409, reject_response.text
        assert reject_response.json()["detail"]["code"] == "candidate_status_conflict"
        stored_candidate = persona_db.get_persona_visual_candidate(
            candidate_id=candidate["id"],
            pack_id=pack["id"],
            persona_id=persona_id,
            user_id="1",
        )
        assert stored_candidate is not None
        assert stored_candidate["status"] == "accepted"
        assert stored_candidate["version"] == candidate["version"] + 1
        assert stored_candidate["failure_reason"] is None
        detail = client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}"
        )
        assert detail.status_code == 200, detail.text
        assert detail.json()["version"] == manifest_before["version"] + 1
        assert detail.json()["manifest"]["states"]["thinking"]["animation_id"] == "generated-thinking"


def test_list_generated_candidates_returns_preview_asset_urls(persona_db: CharactersRAGDB) -> None:
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Candidate List Persona")
        pack = _create_visual_pack(client, persona_id)
        asset = _upload_png(client, persona_id, pack["id"])
        candidate = persona_db.create_persona_visual_candidate(
            pack_id=pack["id"],
            persona_id=persona_id,
            user_id="1",
            job_id="job-preview",
            proposed_manifest_patch={},
            generated_asset_ids=[asset["id"]],
            prompt="make preview",
            generation_provenance={
                "schema_version": 1,
                "generation_mode": "prompt_only",
                "request_id": "request-api-1",
                "job_id": "job-preview",
                "backend": "fake",
                "target_state": "idle",
                "recipe": {"user_prompt": "raw prompt should not be serialized"},
            },
        )

        response = client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/generated-candidates"
        )

        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["candidates"][0]["id"] == candidate["id"]
        assert payload["candidates"][0]["generation_provenance"]["request_id"] == "request-api-1"
        assert payload["candidates"][0]["generated_assets"][0]["id"] == asset["id"]
        assert payload["candidates"][0]["generated_assets"][0]["url"].endswith(
            f"/visual-packs/{pack['id']}/assets/{asset['id']}/content"
        )
        detail = client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/generated-candidates/{candidate['id']}"
        )
        assert detail.status_code == 200, detail.text
        assert detail.json()["generated_assets"][0]["id"] == asset["id"]
        assert detail.json()["generation_provenance"]["target_state"] == "idle"
        assert "raw prompt should not be serialized" not in json.dumps(
            detail.json()["generation_provenance"]
        )


def test_create_generation_job_for_visual_pack(persona_db: CharactersRAGDB) -> None:
    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Generation Job Persona")
        pack = _create_visual_pack(client, persona_id)

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/generation-jobs",
            json={
                "prompt": "make a speaking pose",
                "target_state": "speaking",
                "backend": "fake",
            },
        )

        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["job_id"] == "9001"
        assert payload["request_id"] == "9001"
        assert manager.created[0]["domain"] == "persona_visuals"
        assert "request_id" not in manager.created[0]["payload"]
        assert manager.created[0]["payload"]["target_state"] == "speaking"


def test_create_generation_job_prompt_only_replay_returns_existing_request_id(
    persona_db: CharactersRAGDB,
) -> None:
    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Replay Generation Persona")
        pack = _create_visual_pack(client, persona_id)

        first = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/generation-jobs",
            json={
                "request_id": "request-first",
                "prompt": "make a speaking pose",
                "target_state": "speaking",
            },
        )
        second = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/generation-jobs",
            json={
                "request_id": "request-second",
                "prompt": "make a speaking pose",
                "target_state": "speaking",
            },
        )

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.json()["job_id"] == second.json()["job_id"] == "9001"
    assert first.json()["request_id"] == second.json()["request_id"] == "request-first"
    assert len(manager.created) == 1


def test_generation_job_response_request_id_prefers_stable_job_id_over_fresh_fallback() -> None:
    result = persona_ep._persona_visual_generation_job_request_id(
        {"id": 1234, "payload": {}},
        fallback_request_id="request-second",
    )

    assert result == "1234"


def test_create_generation_job_with_recipe_intent_builds_traceable_payload(
    persona_db: CharactersRAGDB,
) -> None:
    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Recipe Generation Persona")
        pack = _create_visual_pack(client, persona_id)

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/generation-jobs",
            json={
                "request_id": "recipe-request-1",
                "prompt": "make the speaking loop upbeat",
                "target_state": "speaking",
                "backend": "fake",
                "starter_pack_id": DEFAULT_PERSONA_VISUAL_STARTER_PACK_ID,
                "recipe_output": "required_state_loops",
            },
        )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["job_id"] == "9001"
    assert payload["request_id"] == "recipe-request-1"
    assert manager.created[0]["request_id"] == "recipe-request-1"
    job_payload = manager.created[0]["payload"]
    assert job_payload["request_id"] == "recipe-request-1"
    assert job_payload["target_state"] == "speaking"
    assert job_payload["prompt"] != "make the speaking loop upbeat"
    assert "required_state_loops" in job_payload["prompt"]
    recipe_intent = job_payload["recipe_intent"]
    assert recipe_intent["starter_pack_id"] == DEFAULT_PERSONA_VISUAL_STARTER_PACK_ID
    assert recipe_intent["recipe_output"] == "required_state_loops"
    assert recipe_intent["correlation_id"] == "recipe-request-1"
    assert recipe_intent["user_prompt"] == "make the speaking loop upbeat"
    assert recipe_intent["identity_brief"]
    assert recipe_intent["neutral_anchor"]
    assert "neutral_identity_consistency" in recipe_intent["review_checks"]


def test_create_generation_job_recipe_replay_returns_existing_request_id(
    persona_db: CharactersRAGDB,
) -> None:
    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Recipe Replay Persona")
        pack = _create_visual_pack(client, persona_id)
        request_payload = {
            "prompt": "make the speaking loop upbeat",
            "target_state": "speaking",
            "backend": "fake",
            "starter_pack_id": DEFAULT_PERSONA_VISUAL_STARTER_PACK_ID,
            "recipe_output": "required_state_loops",
        }

        first = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/generation-jobs",
            json={"request_id": "recipe-request-first", **request_payload},
        )
        second = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/generation-jobs",
            json={"request_id": "recipe-request-second", **request_payload},
        )

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.json()["job_id"] == second.json()["job_id"] == "9001"
    assert first.json()["request_id"] == second.json()["request_id"] == "recipe-request-first"
    assert len(manager.created) == 1


@pytest.mark.parametrize(
    ("request_payload", "expected_detail"),
    [
        (
            {
                "prompt": "make a speaking pose",
                "starter_pack_id": DEFAULT_PERSONA_VISUAL_STARTER_PACK_ID,
            },
            "recipe_output_required_with_starter_pack_id",
        ),
        (
            {
                "prompt": "make a speaking pose",
                "recipe_output": "required_state_loops",
            },
            "starter_pack_id_required_with_recipe_output",
        ),
        (
            {
                "prompt": "make a speaking pose",
                "starter_pack_id": DEFAULT_PERSONA_VISUAL_STARTER_PACK_ID,
                "recipe_output": "not_a_recipe_output",
            },
            "recipe_output_not_found",
        ),
    ],
)
def test_create_generation_job_rejects_invalid_recipe_intent(
    persona_db: CharactersRAGDB,
    request_payload: dict[str, str],
    expected_detail: str,
) -> None:
    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Recipe Invalid Persona")
        pack = _create_visual_pack(client, persona_id)

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/generation-jobs",
            json=request_payload,
        )

    assert response.status_code == 400
    assert response.json()["detail"] == expected_detail
    assert manager.created == []


@pytest.mark.parametrize("request_id", ["bad/path", "line\nbreak", "token=abc"])
def test_create_generation_job_rejects_unsafe_request_id(
    persona_db: CharactersRAGDB,
    request_id: str,
) -> None:
    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Unsafe Request Persona")
        pack = _create_visual_pack(client, persona_id)

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/generation-jobs",
            json={
                "request_id": request_id,
                "prompt": "make a speaking pose",
            },
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "invalid_request_id"
    assert manager.created == []


def test_create_generation_job_rejects_overlong_recipe_prompt(
    persona_db: CharactersRAGDB,
) -> None:
    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Recipe Prompt Persona")
        pack = _create_visual_pack(client, persona_id)

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/generation-jobs",
            json={
                "prompt": "x" * 3900,
                "starter_pack_id": DEFAULT_PERSONA_VISUAL_STARTER_PACK_ID,
                "recipe_output": "required_state_loops",
            },
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "recipe_prompt_too_long"
    assert manager.created == []


def test_create_generation_job_rejects_unknown_recipe_starter(
    persona_db: CharactersRAGDB,
) -> None:
    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Unknown Recipe Starter Persona")
        pack = _create_visual_pack(client, persona_id)

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/generation-jobs",
            json={
                "prompt": "make a speaking pose",
                "starter_pack_id": "missing-starter",
                "recipe_output": "required_state_loops",
            },
        )

    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "starter_pack_not_found"
    assert manager.created == []


def test_create_generation_job_rejects_other_user_pack(persona_db: CharactersRAGDB) -> None:
    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Generation Owner Persona")
        pack = _create_visual_pack(client, persona_id)

    with _client_for_user(2, persona_db) as other_client:
        response = other_client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/generation-jobs",
            json={"prompt": "steal pack", "target_state": "idle"},
        )

    assert response.status_code == 404
    assert manager.created == []


def test_visual_generation_readiness_reports_disabled_worker(
    persona_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PERSONA_VISUAL_GENERATION_WORKER_ENABLED", raising=False)
    monkeypatch.setenv("PERSONA_VISUAL_GENERATION_JOBS_QUEUE", "persona-generation")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Image_Generation.adapter_registry.get_registry",
        lambda: FakeImageRegistry(
            enabled_backends=["openrouter"],
            default_backend="openrouter",
        ),
        raising=False,
    )

    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Readiness Worker Persona")
        pack = _create_visual_pack(client, persona_id)

        response = client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/generation-readiness"
        )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["available"] is False
    assert payload["worker_enabled"] is False
    assert payload["queue"] == "persona-generation"
    assert payload["image_backend_available"] is True
    assert payload["default_backend"] == "openrouter"
    assert payload["enabled_backends"] == ["openrouter"]
    assert payload["reasons"] == ["jobs_worker_disabled"]


def test_visual_generation_readiness_reports_missing_image_provider(
    persona_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PERSONA_VISUAL_GENERATION_WORKER_ENABLED", "1")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Image_Generation.adapter_registry.get_registry",
        lambda: FakeImageRegistry(enabled_backends=[], default_backend=None),
        raising=False,
    )

    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Readiness Provider Persona")
        pack = _create_visual_pack(client, persona_id)

        response = client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/generation-readiness"
        )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["available"] is False
    assert payload["worker_enabled"] is True
    assert payload["image_backend_available"] is False
    assert payload["default_backend"] is None
    assert payload["enabled_backends"] == []
    assert payload["reasons"] == ["image_backend_unavailable"]


def test_visual_generation_readiness_reports_available_backend(
    persona_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PERSONA_VISUAL_GENERATION_WORKER_ENABLED", "true")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Image_Generation.adapter_registry.get_registry",
        lambda: FakeImageRegistry(
            enabled_backends=["openrouter", "novita"],
            default_backend="openrouter",
        ),
        raising=False,
    )

    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Readiness Ready Persona")
        pack = _create_visual_pack(client, persona_id)

        response = client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/generation-readiness?backend=novita"
        )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["available"] is True
    assert payload["worker_enabled"] is True
    assert payload["image_backend_available"] is True
    assert payload["default_backend"] == "openrouter"
    assert payload["requested_backend"] == "novita"
    assert payload["requested_backend_available"] is True
    assert payload["enabled_backends"] == ["openrouter", "novita"]
    assert payload["reasons"] == []


def test_visual_generation_readiness_reports_adapter_unavailable(
    persona_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PERSONA_VISUAL_GENERATION_WORKER_ENABLED", "true")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Image_Generation.adapter_registry.get_registry",
        lambda: FakeImageRegistry(
            enabled_backends=["openrouter"],
            default_backend="openrouter",
            adapter_available=False,
        ),
        raising=False,
    )

    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Readiness Adapter Persona")
        pack = _create_visual_pack(client, persona_id)

        response = client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/generation-readiness"
        )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["available"] is False
    assert payload["worker_enabled"] is True
    assert payload["image_backend_available"] is False
    assert payload["default_backend"] == "openrouter"
    assert payload["enabled_backends"] == ["openrouter"]
    assert payload["reasons"] == ["image_adapter_unavailable"]


def test_visual_generation_readiness_fails_closed_when_dependency_check_errors(
    persona_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PERSONA_VISUAL_GENERATION_WORKER_ENABLED", "true")
    monkeypatch.setenv("PERSONA_VISUAL_GENERATION_JOBS_QUEUE", "persona-generation")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Image_Generation.adapter_registry.get_registry",
        lambda: FakeImageRegistry(
            enabled_backends=["openrouter"],
            default_backend="openrouter",
            raise_on_resolve=True,
        ),
        raising=False,
    )

    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Readiness Dependency Persona")
        pack = _create_visual_pack(client, persona_id)

        response = client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/generation-readiness?backend=openrouter"
        )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["available"] is False
    assert payload["worker_enabled"] is True
    assert payload["queue"] == "persona-generation"
    assert payload["image_backend_available"] is False
    assert payload["default_backend"] is None
    assert payload["requested_backend"] == "openrouter"
    assert payload["requested_backend_available"] is False
    assert payload["enabled_backends"] == []
    assert payload["reasons"] == ["dependency_check_failed"]


def test_start_visual_pack_export_creates_portability_job(persona_db: CharactersRAGDB) -> None:
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )
    from tldw_Server_API.app.core.Persona.visual_jobs import PERSONA_VISUAL_PACK_EXPORT_JOB_TYPE

    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Export API Persona")
        pack = _create_visual_pack(client, persona_id)

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/export",
            json={"request_id": "req-export", "strict": False},
        )

    assert response.status_code == 202, response.text
    payload = response.json()
    assert payload["job_id"] == "9001"
    assert payload["operation"] == "export"
    assert payload["persona_id"] == persona_id
    assert payload["pack_id"] == pack["id"]
    assert payload["status"] == "queued"
    assert payload["stage"] == "queued"
    assert manager.created[0]["job_type"] == PERSONA_VISUAL_PACK_EXPORT_JOB_TYPE
    assert manager.created[0]["payload"]["portability_job_id"] == payload["portability_job_id"]
    repo = PersonaVisualPortabilityRepository.initialized(persona_db)
    row = repo.get_portability_job_by_job_id("9001", owner_user_id="1")
    assert row is not None
    assert row["operation"] == "export"
    assert row["persona_id"] == persona_id
    assert row["pack_id"] == pack["id"]


def test_visual_pack_export_status_download_and_scope(persona_db: CharactersRAGDB) -> None:
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )
    from tldw_Server_API.app.core.Persona.visual_portability.constants import (
        PERSONA_VISUAL_PACK_EXTENSION,
    )

    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Export Download Persona")
        pack = _create_visual_pack(client, persona_id)
        started = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/export",
            json={"request_id": "req-download"},
        )
        assert started.status_code == 202, started.text
        job_id = started.json()["job_id"]

        archive_root = DatabasePaths.get_user_temp_outputs_dir("1") / "persona_visual_packs"
        archive_root.mkdir(parents=True, exist_ok=True)
        archive_path = archive_root / f"done{PERSONA_VISUAL_PACK_EXTENSION}"
        archive_path.write_bytes(b"portable visual archive")
        repo = PersonaVisualPortabilityRepository.initialized(persona_db)
        repo.update_portability_job(
            job_id,
            {
                "status": "completed",
                "stage": "completed",
                "archive_path": str(archive_path),
                "archive_sha256": "a" * 64,
                "canonical_payload_fingerprint": "b" * 64,
            },
            owner_user_id="1",
        )

        status_response = client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/exports/{job_id}"
        )
        download_response = client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/exports/{job_id}/download"
        )

    assert status_response.status_code == 200, status_response.text
    assert status_response.json()["status"] == "completed"
    assert status_response.json()["archive_sha256"] == "a" * 64
    assert download_response.status_code == 200, download_response.text
    assert download_response.content == b"portable visual archive"

    with _client_for_user(2, persona_db) as other_client:
        denied = other_client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/exports/{job_id}"
        )

    assert denied.status_code == 404


def test_cancel_visual_pack_export_updates_job_and_portability_row(
    persona_db: CharactersRAGDB,
) -> None:
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )

    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Export Cancel Persona")
        pack = _create_visual_pack(client, persona_id)
        started = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/export",
            json={"request_id": "req-cancel"},
        )
        assert started.status_code == 202, started.text
        job_id = started.json()["job_id"]

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/exports/{job_id}/cancel"
        )

    assert response.status_code == 200, response.text
    assert response.json()["status"] == "cancelled"
    assert manager.cancelled == [(int(job_id), "persona_visual_pack_export_cancel_requested")]
    repo = PersonaVisualPortabilityRepository.initialized(persona_db)
    row = repo.get_portability_job_by_job_id(job_id, owner_user_id="1")
    assert row is not None
    assert row["status"] == "cancelled"
    assert row["stage"] == "cancelled"


def test_start_visual_pack_export_rejects_other_user_pack(persona_db: CharactersRAGDB) -> None:
    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Export Owner Persona")
        pack = _create_visual_pack(client, persona_id)

    with _client_for_user(2, persona_db) as other_client:
        response = other_client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/export",
            json={"request_id": "req-denied"},
        )

    assert response.status_code == 404
    assert manager.created == []


def test_start_import_preview_creates_preview_job_without_mutating_packs(
    persona_db: CharactersRAGDB,
) -> None:
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )
    from tldw_Server_API.app.core.Persona.visual_jobs import (
        PERSONA_VISUAL_PACK_IMPORT_PREVIEW_JOB_TYPE,
    )
    from tldw_Server_API.app.core.Persona.visual_portability.constants import (
        PERSONA_VISUAL_PACK_EXTENSION,
    )

    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Import Preview Persona")
        _create_visual_pack(client, persona_id)
        packs_before = client.get(f"/api/v1/persona/profiles/{persona_id}/visual-packs").json()

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews",
            files={
                "archive": (
                    f"pack{PERSONA_VISUAL_PACK_EXTENSION}",
                    b"portable visual archive",
                    "application/zip",
                )
            },
        )
        packs_after = client.get(f"/api/v1/persona/profiles/{persona_id}/visual-packs").json()

    assert response.status_code == 202, response.text
    payload = response.json()
    assert payload["job_id"] == "9001"
    assert payload["operation"] == "import_preview"
    assert payload["target_persona_id"] == persona_id
    assert payload["status"] == "queued"
    assert manager.created[0]["job_type"] == PERSONA_VISUAL_PACK_IMPORT_PREVIEW_JOB_TYPE
    repo = PersonaVisualPortabilityRepository.initialized(persona_db)
    preview = repo.get_import_preview(payload["preview_id"], owner_user_id="1")
    assert preview is not None
    assert preview["target_persona_id"] == persona_id
    assert packs_after == packs_before


def test_start_import_preview_accepts_codex_pet_zip_without_mutating_packs(
    persona_db: CharactersRAGDB,
) -> None:
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )
    from tldw_Server_API.app.core.Persona.visual_jobs import (
        PERSONA_VISUAL_PACK_IMPORT_PREVIEW_JOB_TYPE,
    )

    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Codex Pet Import Persona")
        packs_before = client.get(f"/api/v1/persona/profiles/{persona_id}/visual-packs").json()

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews",
            files={
                "archive": (
                    "terminal-tile-codex-pet.zip",
                    b"codex pet archive",
                    "application/zip",
                )
            },
        )
        packs_after = client.get(f"/api/v1/persona/profiles/{persona_id}/visual-packs").json()

    assert response.status_code == 202, response.text
    payload = response.json()
    assert payload["operation"] == "import_preview"
    assert payload["target_persona_id"] == persona_id
    assert manager.created[0]["job_type"] == PERSONA_VISUAL_PACK_IMPORT_PREVIEW_JOB_TYPE
    repo = PersonaVisualPortabilityRepository.initialized(persona_db)
    preview = repo.get_import_preview(payload["preview_id"], owner_user_id="1")
    assert preview is not None
    assert preview["archive_path"].endswith(".zip")
    assert packs_after == packs_before


def test_import_preview_status_is_scoped(persona_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )
    from tldw_Server_API.app.core.Persona.visual_portability.constants import (
        PERSONA_VISUAL_PACK_EXTENSION,
    )

    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Import Preview Status Persona")
        started = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews",
            files={
                "archive": (
                    f"pack{PERSONA_VISUAL_PACK_EXTENSION}",
                    b"portable visual archive",
                    "application/zip",
                )
            },
        )
        assert started.status_code == 202, started.text
        payload = started.json()
        repo = PersonaVisualPortabilityRepository.initialized(persona_db)
        repo.update_import_preview(
            payload["preview_id"],
            {
                "status": "completed",
                "stage": "completed",
                "schema_version": "tldw.persona_visual_pack.v1",
                "bundle_summary": {"pack_title": "Imported Visuals"},
                "target_warnings": [],
            },
            owner_user_id="1",
        )
        repo.update_portability_job(
            payload["job_id"],
            {"status": "completed", "stage": "completed"},
            owner_user_id="1",
        )

        # The HTTP handler runs its SQLite reads on thread-local connections.
        statements: list[str] = []
        get_connection = persona_db.get_connection

        def traced_connection():
            connection = get_connection()
            connection.set_trace_callback(statements.append)
            return connection

        monkeypatch.setattr(persona_db, "get_connection", traced_connection)
        status_url = f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews/{payload['preview_id']}"
        for _ in range(3):
            status_response = client.get(status_url)
            assert status_response.status_code == 200, status_response.text
        assert any("FROM persona_visual_pack_import_previews" in sql for sql in statements)
        assert not [sql for sql in statements if sql.lstrip().upper().startswith(("CREATE ", "BEGIN IMMEDIATE"))]

    body = status_response.json()
    assert body["status"] == "completed"
    assert body["bundle_summary"] == {"pack_title": "Imported Visuals"}
    assert body["target_warnings"] == []

    with _client_for_user(2, persona_db) as other_client:
        denied = other_client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews/{payload['preview_id']}"
        )

    assert denied.status_code == 404


def test_cancel_import_preview_updates_preview_and_portability_row(
    persona_db: CharactersRAGDB,
    tmp_path: Path,
) -> None:
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )
    from tldw_Server_API.app.core.Persona.visual_portability.constants import (
        PERSONA_VISUAL_PACK_EXTENSION,
    )

    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Import Preview Cancel Persona")
        archive_path = tmp_path / f"queued{PERSONA_VISUAL_PACK_EXTENSION}"
        archive_path.write_bytes(b"portable visual archive")
        repo = PersonaVisualPortabilityRepository.initialized(persona_db)
        preview = repo.create_import_preview(
            owner_user_id="1",
            job_id="9001",
            status="queued",
            stage="queued",
            archive_path=str(archive_path),
            target_persona_id=persona_id,
        )
        repo.create_portability_job(
            owner_user_id="1",
            job_id="9001",
            operation="import_preview",
            status="queued",
            stage="queued",
            preview_id=preview["id"],
            archive_path=str(archive_path),
        )
        manager.jobs_by_id[9001] = {"id": 9001, "status": "queued"}

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews/{preview['id']}/cancel"
        )

    assert response.status_code == 200, response.text
    assert response.json()["status"] == "cancelled"
    assert response.json()["stage"] == "cancelled"
    assert manager.cancelled == [(9001, "persona_visual_pack_import_preview_cancel_requested")]
    updated_preview = repo.get_import_preview(preview["id"], owner_user_id="1")
    updated_job = repo.get_portability_job_by_job_id("9001", owner_user_id="1")
    assert updated_preview is not None
    assert updated_preview["status"] == "cancelled"
    assert updated_preview["stage"] == "cancelled"
    assert updated_job is not None
    assert updated_job["status"] == "cancelled"
    assert updated_job["stage"] == "cancelled"


def test_delete_import_preview_removes_staged_archive(
    persona_db: CharactersRAGDB,
) -> None:
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )
    from tldw_Server_API.app.core.Persona.visual_portability.constants import (
        PERSONA_VISUAL_PACK_EXTENSION,
    )

    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Import Preview Delete Persona")
        archive_root = DatabasePaths.get_user_temp_outputs_dir("1") / "persona_visual_pack_import_previews"
        archive_root.mkdir(parents=True, exist_ok=True)
        archive_path = archive_root / f"delete-me{PERSONA_VISUAL_PACK_EXTENSION}"
        archive_path.write_bytes(b"portable visual archive")
        repo = PersonaVisualPortabilityRepository.initialized(persona_db)
        preview = repo.create_import_preview(
            owner_user_id="1",
            job_id="9001",
            status="failed",
            stage="failed",
            archive_path=str(archive_path),
            target_persona_id=persona_id,
        )
        repo.create_portability_job(
            owner_user_id="1",
            job_id="9001",
            operation="import_preview",
            status="failed",
            stage="failed",
            preview_id=preview["id"],
            archive_path=str(archive_path),
        )
        manager.jobs_by_id[9001] = {"id": 9001, "status": "failed"}

        response = client.delete(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews/{preview['id']}"
        )

    assert response.status_code == 204, response.text
    assert not archive_path.exists()
    updated_preview = repo.get_import_preview(preview["id"], owner_user_id="1")
    updated_job = repo.get_portability_job_by_job_id("9001", owner_user_id="1")
    assert updated_preview is not None
    assert updated_preview["status"] == "deleted"
    assert updated_preview["stage"] == "deleted"
    assert updated_job is not None
    assert updated_job["status"] == "cancelled"
    assert updated_job["stage"] == "deleted"


def test_start_import_commit_creates_jobs_backed_portability_row(
    persona_db: CharactersRAGDB,
    tmp_path: Path,
) -> None:
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )
    from tldw_Server_API.app.core.Persona.visual_jobs import (
        PERSONA_VISUAL_PACK_IMPORT_COMMIT_JOB_TYPE,
    )

    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Import Commit Persona")
        archive_path = tmp_path / "commit.tldw-persona-vpack"
        archive_path.write_bytes(b"portable visual archive")
        repo = PersonaVisualPortabilityRepository.initialized(persona_db)
        preview = repo.create_import_preview(
            owner_user_id="1",
            job_id="preview-job-1",
            status="completed",
            stage="completed",
            archive_path=str(archive_path),
            archive_sha256="a" * 64,
            canonical_payload_fingerprint="b" * 64,
            schema_version="tldw.persona_visual_pack.v1",
            target_persona_id=persona_id,
        )

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews/{preview['id']}/commit",
            json={"trust_mode": "untrusted_import", "target_mode": "create_new"},
        )

    assert response.status_code == 202, response.text
    body = response.json()
    assert body["job_id"] == "9001"
    assert body["operation"] == "import_commit"
    assert body["preview_id"] == preview["id"]
    assert body["target_persona_id"] == persona_id
    assert body["status"] == "queued"
    assert body["stage"] == "queued"
    assert manager.created[0]["job_type"] == PERSONA_VISUAL_PACK_IMPORT_COMMIT_JOB_TYPE
    row = repo.get_portability_job_by_job_id("9001", owner_user_id="1")
    assert row is not None
    assert row["operation"] == "import_commit"
    assert row["preview_id"] == preview["id"]
    assert row["persona_id"] == persona_id


def test_start_import_commit_normalizes_completed_preview_status(
    persona_db: CharactersRAGDB,
    tmp_path: Path,
) -> None:
    """Accept completed previews even when stored status has surrounding whitespace."""
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )

    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Whitespace Status Import Persona")
        archive_path = tmp_path / "commit-status-spaces.tldw-persona-vpack"
        archive_path.write_bytes(b"portable visual archive")
        repo = PersonaVisualPortabilityRepository.initialized(persona_db)
        preview = repo.create_import_preview(
            owner_user_id="1",
            job_id="preview-job-spaced-status",
            status=" completed ",
            stage="completed",
            archive_path=str(archive_path),
            archive_sha256="a" * 64,
            canonical_payload_fingerprint="b" * 64,
            schema_version="tldw.persona_visual_pack.v1",
            target_persona_id=persona_id,
            proposed_plan={"target_mode": "create_new"},
        )

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews/{preview['id']}/commit",
            json={"trust_mode": "untrusted_import", "target_mode": "create_new"},
        )

    assert response.status_code == 202, response.text
    assert manager.created


def test_start_import_commit_rejects_commit_ineligible_preview(
    persona_db: CharactersRAGDB,
    tmp_path: Path,
) -> None:
    """Ensure stored renderer preview blockers prevent commit job enqueue."""

    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )

    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Commit Ineligible Persona")
        archive_path = tmp_path / "commit-ineligible.tldw-persona-vpack"
        archive_path.write_bytes(b"portable visual archive")
        repo = PersonaVisualPortabilityRepository.initialized(persona_db)
        preview = repo.create_import_preview(
            owner_user_id="1",
            job_id="preview-job-ineligible",
            status="completed",
            stage="completed",
            archive_path=str(archive_path),
            archive_sha256="a" * 64,
            canonical_payload_fingerprint="b" * 64,
            schema_version="tldw.persona_visual_pack.v1",
            target_persona_id=persona_id,
            proposed_plan={
                "renderer_import_preview": {"status": "unsupported_renderer"},
                "commit_eligible": False,
                "commit_blockers": ["runtime_adapter_not_implemented"],
            },
        )

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews/{preview['id']}/commit",
            json={"trust_mode": "untrusted_import", "target_mode": "create_new"},
        )

    assert response.status_code == 409, response.text
    assert response.json()["detail"] == "import_preview_not_commit_eligible"
    assert manager.created == []


def test_start_import_commit_requires_explicit_target_mode_for_conflicts(
    persona_db: CharactersRAGDB,
    tmp_path: Path,
) -> None:
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )

    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Conflicted Import Commit Persona")
        draft_pack = _create_visual_pack(client, persona_id, title="Existing Draft")
        archive_path = tmp_path / "commit-conflict.tldw-persona-vpack"
        archive_path.write_bytes(b"portable visual archive")
        repo = PersonaVisualPortabilityRepository.initialized(persona_db)
        preview = repo.create_import_preview(
            owner_user_id="1",
            job_id="preview-job-1",
            status="completed",
            stage="completed",
            archive_path=str(archive_path),
            archive_sha256="a" * 64,
            canonical_payload_fingerprint="b" * 64,
            schema_version="tldw.persona_visual_pack.v1",
            target_persona_id=persona_id,
            conflicts=[
                {
                    "conflict_id": f"target_pack_title_match:{draft_pack['id']}",
                    "type": "target_pack_title_match",
                    "pack_id": draft_pack["id"],
                    "pack_status": "draft",
                    "allowed_choices": ["create_new", "replace_draft"],
                }
            ],
        )

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews/{preview['id']}/commit",
            json={"trust_mode": "untrusted_import"},
        )

    assert response.status_code == 409, response.text
    assert response.json()["detail"] == "import_conflict_choice_required"
    assert manager.created == []


def test_start_import_commit_allows_replace_draft_choice(
    persona_db: CharactersRAGDB,
    tmp_path: Path,
) -> None:
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )
    from tldw_Server_API.app.core.Persona.visual_jobs import (
        PERSONA_VISUAL_PACK_IMPORT_COMMIT_JOB_TYPE,
    )

    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Replace Draft Import Commit Persona")
        draft_pack = _create_visual_pack(client, persona_id, title="Existing Draft")
        archive_path = tmp_path / "commit-replace-draft.tldw-persona-vpack"
        archive_path.write_bytes(b"portable visual archive")
        repo = PersonaVisualPortabilityRepository.initialized(persona_db)
        preview = repo.create_import_preview(
            owner_user_id="1",
            job_id="preview-job-1",
            status="completed",
            stage="completed",
            archive_path=str(archive_path),
            archive_sha256="a" * 64,
            canonical_payload_fingerprint="b" * 64,
            schema_version="tldw.persona_visual_pack.v1",
            target_persona_id=persona_id,
            conflicts=[
                {
                    "conflict_id": f"target_pack_title_match:{draft_pack['id']}",
                    "type": "target_pack_title_match",
                    "pack_id": draft_pack["id"],
                    "pack_status": "draft",
                    "allowed_choices": ["create_new", "replace_draft"],
                }
            ],
        )

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews/{preview['id']}/commit",
            json={
                "trust_mode": "untrusted_import",
                "target_mode": "replace_draft",
                "target_pack_id": draft_pack["id"],
                "title": "Imported Replacement",
            },
        )

    assert response.status_code == 202, response.text
    assert manager.created[0]["job_type"] == PERSONA_VISUAL_PACK_IMPORT_COMMIT_JOB_TYPE
    assert manager.created[0]["payload"]["target_mode"] == "replace_draft"
    assert manager.created[0]["payload"]["target_pack_id"] == draft_pack["id"]
    assert manager.created[0]["payload"]["title"] == "Imported Replacement"
    assert manager.created[0]["payload"]["conflict_choice_explicit"] is True
    row = repo.get_portability_job_by_job_id("9001", owner_user_id="1")
    assert row is not None
    assert row["operation"] == "import_commit"
    assert row["preview_id"] == preview["id"]
    assert row["persona_id"] == persona_id


def test_import_commit_status_is_scoped(persona_db: CharactersRAGDB, tmp_path: Path) -> None:
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )

    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Import Commit Status Persona")
        archive_path = tmp_path / "commit-status.tldw-persona-vpack"
        archive_path.write_bytes(b"portable visual archive")
        repo = PersonaVisualPortabilityRepository.initialized(persona_db)
        preview = repo.create_import_preview(
            owner_user_id="1",
            job_id="preview-job-1",
            status="completed",
            stage="completed",
            archive_path=str(archive_path),
            archive_sha256="a" * 64,
            canonical_payload_fingerprint="b" * 64,
            schema_version="tldw.persona_visual_pack.v1",
            target_persona_id=persona_id,
        )
        started = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews/{preview['id']}/commit",
            json={"trust_mode": "trusted_restore", "target_mode": "create_new"},
        )
        assert started.status_code == 202, started.text
        job_id = started.json()["job_id"]
        imported_pack = _create_visual_pack(client, persona_id, title="Imported Pack")
        repo.update_portability_job(
            job_id,
            {
                "status": "completed",
                "stage": "completed",
                "pack_id": imported_pack["id"],
                "progress": {"asset_count": 1, "_import_receipt": {"id_maps": {"assets": {"old": "new"}}}},
            },
            owner_user_id="1",
        )

        status_response = client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/imports/{job_id}"
        )

    assert status_response.status_code == 200, status_response.text
    body = status_response.json()
    assert body["status"] == "completed"
    assert body["pack_id"] == imported_pack["id"]
    assert body["progress"] == {"asset_count": 1}

    with _client_for_user(2, persona_db) as other_client:
        denied = other_client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/imports/{job_id}"
        )

    assert denied.status_code == 404


def test_start_import_commit_rejects_incomplete_preview(
    persona_db: CharactersRAGDB,
    tmp_path: Path,
) -> None:
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )

    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Incomplete Import Commit Persona")
        repo = PersonaVisualPortabilityRepository.initialized(persona_db)
        preview = repo.create_import_preview(
            owner_user_id="1",
            job_id="preview-job-1",
            status="queued",
            archive_path=str(tmp_path / "not-ready.tldw-persona-vpack"),
            target_persona_id=persona_id,
        )

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews/{preview['id']}/commit",
            json={"trust_mode": "untrusted_import", "target_mode": "create_new"},
        )

    assert response.status_code == 409
    assert manager.created == []


def test_start_import_commit_rejects_ineligible_completed_preview(
    persona_db: CharactersRAGDB,
    tmp_path: Path,
) -> None:
    """Reject completed previews whose stored plan is explicitly not commit eligible."""
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )

    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Ineligible Import Commit Persona")
        archive_path = tmp_path / "commit-ineligible.tldw-persona-vpack"
        archive_path.write_bytes(b"portable visual archive")
        repo = PersonaVisualPortabilityRepository.initialized(persona_db)
        preview = repo.create_import_preview(
            owner_user_id="1",
            job_id="preview-job-ineligible",
            status="completed",
            stage="completed",
            archive_path=str(archive_path),
            archive_sha256="a" * 64,
            canonical_payload_fingerprint="b" * 64,
            schema_version="tldw.persona_visual_pack.v1",
            target_persona_id=persona_id,
            proposed_plan={
                "target_mode": "create_new",
                "commit_eligible": False,
                "commit_blockers": ["unsupported_renderer"],
            },
        )

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews/{preview['id']}/commit",
            json={"trust_mode": "untrusted_import", "target_mode": "create_new"},
        )

    assert response.status_code == 409
    assert response.json()["detail"] == "import_preview_not_commit_eligible"
    assert manager.created == []


def test_start_import_commit_reports_blocked_preview_as_not_commit_eligible(
    persona_db: CharactersRAGDB,
    tmp_path: Path,
) -> None:
    """Return the commit-eligibility error for blocked import previews."""
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )

    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Blocked Import Commit Persona")
        archive_path = tmp_path / "commit-blocked.tldw-persona-vpack"
        archive_path.write_bytes(b"portable visual archive")
        repo = PersonaVisualPortabilityRepository.initialized(persona_db)
        preview = repo.create_import_preview(
            owner_user_id="1",
            job_id="preview-job-blocked",
            status="blocked",
            stage="completed",
            archive_path=str(archive_path),
            archive_sha256="a" * 64,
            canonical_payload_fingerprint="b" * 64,
            schema_version="tldw.persona_visual_pack.v1",
            target_persona_id=persona_id,
            proposed_plan={
                "target_mode": "create_new",
                "commit_eligible": False,
                "commit_blockers": ["unsupported_renderer"],
            },
        )

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews/{preview['id']}/commit",
            json={"trust_mode": "untrusted_import", "target_mode": "create_new"},
        )

    assert response.status_code == 409
    assert response.json()["detail"] == "import_preview_not_commit_eligible"
    assert manager.created == []


@pytest.mark.parametrize("stored_plan_json", ["{not-json", "[]"])
def test_start_import_commit_rejects_invalid_stored_preview_plan(
    persona_db: CharactersRAGDB,
    tmp_path: Path,
    stored_plan_json: str,
) -> None:
    """Reject commit requests when the persisted proposed plan is malformed."""
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )

    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Invalid Plan Import Commit Persona")
        archive_path = tmp_path / "commit-invalid-plan.tldw-persona-vpack"
        archive_path.write_bytes(b"portable visual archive")
        repo = PersonaVisualPortabilityRepository.initialized(persona_db)
        preview = repo.create_import_preview(
            owner_user_id="1",
            job_id="preview-job-invalid-plan",
            status="completed",
            stage="completed",
            archive_path=str(archive_path),
            archive_sha256="a" * 64,
            canonical_payload_fingerprint="b" * 64,
            schema_version="tldw.persona_visual_pack.v1",
            target_persona_id=persona_id,
            proposed_plan={"target_mode": "create_new"},
        )
        repo.replace_import_preview_proposed_plan_json(
            str(preview["id"]),
            stored_plan_json,
            owner_user_id="1",
        )

        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews/{preview['id']}/commit",
            json={"trust_mode": "untrusted_import", "target_mode": "create_new"},
        )

    assert response.status_code == 409
    assert response.json()["detail"] == "import_preview_not_commit_eligible"
    assert manager.created == []


def test_deactivate_visual_pack_reverts_to_derived_buddy(persona_db: CharactersRAGDB) -> None:
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Deactivate Visual API Persona")
        pack = _create_visual_pack(client, persona_id)
        asset = _upload_png(client, persona_id, pack["id"])
        updated = client.patch(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/manifest",
            json={"manifest": _valid_manifest(asset["id"]), "expected_version": pack["version"]},
        )
        assert updated.status_code == 200, updated.text
        activated = _review_and_activate(client, persona_id, updated.json())
        assert activated.status_code == 200, activated.text

        deactivated = client.post(f"/api/v1/persona/profiles/{persona_id}/visual-packs/deactivate")

        assert deactivated.status_code == 200, deactivated.text
        assert deactivated.json() == {"status": "deactivated", "persona_id": persona_id}
        assert persona_db.get_active_persona_visual_pack(persona_id=persona_id, user_id="1") is None


def test_visual_pack_companion_behavior_round_trips_without_response_mutation(
    persona_db: CharactersRAGDB,
) -> None:
    """Pack payload behavior is exposed exactly as persisted on inactive revisions."""
    behavior = {
        "schema_version": 1,
        "entries": [{"state": "ambient.look", "trigger": "ambient", "category": "idle_variant"}],
    }
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Behavior Round Trip Persona")
        created = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs",
            json={
                "title": "Behavior Pack",
                "manifest": {"manifest_version": 1, "renderer_type": "sprite_frames", "states": {}, "animations": {}},
                "companion_behavior": behavior,
            },
        )
        assert created.status_code == 201, created.text
        pack = created.json()
        assert pack["companion_behavior"] == behavior

        updated_behavior = {"schema_version": 1, "entries": []}
        updated = client.patch(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/manifest",
            json={
                "manifest": pack["manifest"],
                "companion_behavior": updated_behavior,
                "expected_version": pack["version"],
            },
        )

    assert updated.status_code == 200, updated.text
    assert updated.json()["companion_behavior"] == updated_behavior
    assert updated.json()["version"] == pack["version"] + 1


def test_visual_pack_review_then_activation_requires_current_fingerprint(
    persona_db: CharactersRAGDB,
) -> None:
    """Only the current authenticated review can activate an immutable pack revision."""
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Reviewed Activation Persona")
        pack = _create_visual_pack(client, persona_id)
        asset = _upload_png(client, persona_id, pack["id"])
        updated = client.patch(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/manifest",
            json={"manifest": _valid_manifest(asset["id"]), "expected_version": pack["version"]},
        )
        assert updated.status_code == 200, updated.text
        current = updated.json()

        review = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/reviews",
            json={"expected_version": current["version"]},
        )
        assert review.status_code == 200, review.text
        review_payload = review.json()
        fingerprint = review_payload["review"]["fingerprint"]

        activated = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/activate",
            json={"expected_version": current["version"], "reviewed_fingerprint": fingerprint},
        )

    assert activated.status_code == 200, activated.text
    assert activated.json()["status"] == "active"


def test_visual_pack_fork_creates_an_inactive_same_persona_revision(
    persona_db: CharactersRAGDB,
) -> None:
    """The nested fork route copies an immutable archived source into a new draft."""
    behavior = {"schema_version": 1, "entries": []}
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Fork Route Persona")
        pack = _create_visual_pack(client, persona_id)
        asset = _upload_png(client, persona_id, pack["id"])
        updated = client.patch(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/manifest",
            json={"manifest": _valid_manifest(asset["id"]), "expected_version": pack["version"]},
        )
        assert updated.status_code == 200, updated.text
        activated = _review_and_activate(client, persona_id, updated.json())
        assert activated.status_code == 200, activated.text
        deactivated = client.post(f"/api/v1/persona/profiles/{persona_id}/visual-packs/deactivate")
        assert deactivated.status_code == 200, deactivated.text
        source = client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}"
        ).json()

        forked = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/fork",
            json={
                "expected_version": source["version"],
                "manifest": source["manifest"],
                "companion_behavior": behavior,
            },
        )

    assert forked.status_code == 200, forked.text
    payload = forked.json()
    assert payload["persona_id"] == persona_id
    assert payload["parent_pack_id"] == pack["id"]
    assert payload["status"] == "draft"
    assert payload["companion_behavior"] == behavior
    assert len(payload["assets"]) == 1


@pytest.mark.parametrize("source_status", ["draft", "review"])
def test_visual_pack_fork_rejects_editable_source_before_service_access(
    persona_db: CharactersRAGDB,
    source_status: str,
) -> None:
    """Only immutable active sources reach revision-copy service or file access."""
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name=f"{source_status.title()} Fork Persona")
        pack = _create_visual_pack(client, persona_id)
        if source_status != "draft":
            updated = persona_db.update_persona_visual_pack_status(
                pack_id=pack["id"],
                persona_id=persona_id,
                user_id="1",
                status=source_status,
                expected_version=pack["version"],
            )
            assert updated is not None
            pack = updated

        class RecordingService:
            called = False

            def fork_pack_revision(self, **_kwargs):
                self.called = True
                return {**pack, "assets": []}

        service = RecordingService()
        fastapi_app.dependency_overrides[
            persona_ep.get_persona_visual_service
        ] = lambda: service
        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/fork",
            json={
                "expected_version": pack["version"],
                "manifest": pack["manifest"],
                "companion_behavior": None,
            },
        )

    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "fork_conflict"
    assert service.called is False


def test_visual_pack_fork_rejects_stale_source_without_creating_a_revision(
    persona_db: CharactersRAGDB,
) -> None:
    """The HTTP fork contract reports 409 before a stale source can be copied."""
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Stale Fork Route Persona")
        pack = _create_visual_pack(client, persona_id)
        asset = _upload_png(client, persona_id, pack["id"])
        updated = client.patch(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/manifest",
            json={"manifest": _valid_manifest(asset["id"]), "expected_version": pack["version"]},
        )
        assert updated.status_code == 200, updated.text
        activated = _review_and_activate(client, persona_id, updated.json())
        assert activated.status_code == 200, activated.text
        source = activated.json()
        before_count = persona_db.execute_query(
            "SELECT COUNT(*) FROM persona_visual_packs WHERE persona_id = ?",
            (persona_id,),
        ).fetchone()[0]

        stale = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/fork",
            json={
                "expected_version": source["version"] + 1,
                "manifest": source["manifest"],
                "companion_behavior": None,
            },
        )

    after_count = persona_db.execute_query(
        "SELECT COUNT(*) FROM persona_visual_packs WHERE persona_id = ?",
        (persona_id,),
    ).fetchone()[0]
    assert stale.status_code == 409, stale.text
    assert stale.json()["detail"]["code"] == "fork_conflict"
    assert after_count == before_count


def test_visual_pack_activation_rejects_stale_review_conflict(persona_db: CharactersRAGDB) -> None:
    """A review fingerprint cannot activate a payload revised after that review."""
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Stale Review Persona")
        pack = _create_visual_pack(client, persona_id)
        asset = _upload_png(client, persona_id, pack["id"])
        updated = client.patch(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/manifest",
            json={"manifest": _valid_manifest(asset["id"]), "expected_version": pack["version"]},
        )
        assert updated.status_code == 200, updated.text
        reviewed = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/reviews",
            json={"expected_version": updated.json()["version"]},
        )
        assert reviewed.status_code == 200, reviewed.text
        fingerprint = reviewed.json()["review"]["fingerprint"]

        revised = client.patch(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/manifest",
            json={"manifest": _valid_manifest(asset["id"]), "expected_version": updated.json()["version"]},
        )
        assert revised.status_code == 200, revised.text

        activated = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/activate",
            json={"expected_version": revised.json()["version"], "reviewed_fingerprint": fingerprint},
        )

    assert activated.status_code == 409, activated.text


def test_review_path_persona_mismatch_returns_404_without_creating_review(
    persona_db: CharactersRAGDB,
) -> None:
    """A nested review route must never mutate a same-user pack from another Persona."""
    with _client_for_user(1, persona_db) as client:
        path_persona_id = _create_persona(client, name="Review Path Persona")
        pack_persona_id = _create_persona(client, name="Review Pack Persona")
        pack = _create_visual_pack(client, pack_persona_id)
        asset = _upload_png(client, pack_persona_id, pack["id"])
        updated = client.patch(
            f"/api/v1/persona/profiles/{pack_persona_id}/visual-packs/{pack['id']}/manifest",
            json={"manifest": _valid_manifest(asset["id"]), "expected_version": pack["version"]},
        )
        assert updated.status_code == 200, updated.text

        response = client.post(
            f"/api/v1/persona/profiles/{path_persona_id}/visual-packs/{pack['id']}/reviews",
            json={"expected_version": updated.json()["version"]},
        )

    assert response.status_code == 404, response.text
    review_count = persona_db.execute_query(
        "SELECT COUNT(*) FROM persona_visual_pack_reviews WHERE pack_id = ?",
        (pack["id"],),
    ).fetchone()[0]
    assert review_count == 0


def test_review_hydrates_get_list_and_activation_responses_but_not_revised_payload(
    persona_db: CharactersRAGDB,
) -> None:
    """Responses expose only the review that authorizes their current persisted payload."""
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Hydrated Review Persona")
        pack = _create_visual_pack(client, persona_id)
        asset = _upload_png(client, persona_id, pack["id"])
        updated = client.patch(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/manifest",
            json={"manifest": _valid_manifest(asset["id"]), "expected_version": pack["version"]},
        )
        assert updated.status_code == 200, updated.text
        review = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/reviews",
            json={"expected_version": updated.json()["version"]},
        )
        assert review.status_code == 200, review.text
        fingerprint = review.json()["review"]["fingerprint"]

        fetched = client.get(f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}")
        listed = client.get(f"/api/v1/persona/profiles/{persona_id}/visual-packs")
        activated = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/activate",
            json={"expected_version": updated.json()["version"], "reviewed_fingerprint": fingerprint},
        )
        active_fetched = client.get(f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}")
        active_listed = client.get(f"/api/v1/persona/profiles/{persona_id}/visual-packs")

        assert fetched.status_code == 200, fetched.text
        assert fetched.json()["review"]["fingerprint"] == fingerprint
        assert listed.status_code == 200, listed.text
        assert listed.json()[0]["review"]["fingerprint"] == fingerprint
        assert activated.status_code == 200, activated.text
        assert activated.json()["review"]["fingerprint"] == fingerprint
        assert active_fetched.status_code == 200, active_fetched.text
        assert active_fetched.json()["review"]["fingerprint"] == fingerprint
        assert active_listed.status_code == 200, active_listed.text
        assert active_listed.json()[0]["review"]["fingerprint"] == fingerprint

        deactivated = client.post(f"/api/v1/persona/profiles/{persona_id}/visual-packs/deactivate")
        assert deactivated.status_code == 200, deactivated.text
        sealed = client.get(f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}")
        assert sealed.status_code == 200, sealed.text
        assert sealed.json()["review"]["fingerprint"] == fingerprint
        revised = client.patch(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/manifest",
            json={"manifest": _valid_manifest(asset["id"]), "expected_version": sealed.json()["version"]},
        )

    assert revised.status_code == 400, revised.text
    assert revised.json()["detail"] == "archived visual pack payload is immutable"


def test_review_and_activation_reject_explicit_null_movement_without_rewriting_raw_payload(
    persona_db: CharactersRAGDB,
) -> None:
    """Review and activation share the presence-aware behavior boundary."""
    behavior = {
        "schema_version": 1,
        "entries": [{
            "state": "idle",
            "trigger": "ambient",
            "category": "idle_variant",
            "movement": None,
        }],
    }
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Null Movement Persona")
        pack = _create_visual_pack(client, persona_id)
        asset = _upload_png(client, persona_id, pack["id"])
        updated = client.patch(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/manifest",
            json={
                "manifest": _valid_manifest(asset["id"]),
                "companion_behavior": behavior,
                "expected_version": pack["version"],
            },
        )
        assert updated.status_code == 200, updated.text
        review = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/reviews",
            json={"expected_version": updated.json()["version"]},
        )
        activation = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/activate",
            json={
                "expected_version": updated.json()["version"],
                "reviewed_fingerprint": "a" * 64,
            },
        )
        persisted = client.get(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}"
        )

    assert review.status_code == 400, review.text
    assert activation.status_code == 400, activation.text
    assert review.json()["detail"]["code"] == "invalid_companion_behavior"
    assert activation.json()["detail"]["code"] == "invalid_companion_behavior"
    assert persisted.json()["companion_behavior"] == behavior


def test_valid_move_behavior_round_trips_through_review_fingerprint_and_activation(
    persona_db: CharactersRAGDB,
) -> None:
    """Stored movement and the reviewed fingerprint describe the same valid behavior."""
    behavior = {
        "schema_version": 1,
        "entries": [{
            "state": "idle",
            "trigger": "ambient",
            "category": "move",
            "movement": {
                "direction": "horizontal",
                "motion_start_ratio": 0.25,
                "motion_end_ratio": 0.75,
            },
        }],
    }
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Valid Movement Persona")
        pack = _create_visual_pack(client, persona_id)
        asset = _upload_png(client, persona_id, pack["id"])
        updated = client.patch(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/manifest",
            json={
                "manifest": _valid_manifest(asset["id"]),
                "companion_behavior": behavior,
                "expected_version": pack["version"],
            },
        )
        review = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/reviews",
            json={"expected_version": updated.json()["version"]},
        )
        activated = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/activate",
            json={
                "expected_version": updated.json()["version"],
                "reviewed_fingerprint": review.json()["review"]["fingerprint"],
            },
        )

    assert updated.status_code == 200, updated.text
    assert updated.json()["companion_behavior"] == behavior
    assert review.status_code == 200, review.text
    assert activated.status_code == 200, activated.text
    assert activated.json()["companion_behavior"] == behavior


@pytest.mark.parametrize("invalid_version", [True, 1.0, "1"])
def test_visual_expected_versions_reject_non_integer_json_values(
    persona_db: CharactersRAGDB,
    invalid_version: object,
) -> None:
    """Review and activation version fields keep a strict JSON-integer boundary."""
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Strict Visual Version Persona")
        pack = _create_visual_pack(client, persona_id)
        review = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/reviews",
            json={"expected_version": invalid_version},
        )
        activation = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/activate",
            json={"expected_version": invalid_version, "reviewed_fingerprint": "a" * 64},
        )

    assert review.status_code == 422, review.text
    assert activation.status_code == 422, activation.text


@pytest.mark.parametrize(
    "version_payload",
    [
        {"expected_version": True},
        {"expected_version": 1.0},
        {"expected_version": "1"},
        {"expected_version": None},
        pytest.param({}, id="omitted"),
    ],
)
def test_manifest_update_requires_an_explicit_strict_version_before_mutation(
    persona_db: CharactersRAGDB,
    version_payload: dict[str, object],
) -> None:
    """Inactive payload updates reject coercion and omission before touching the pack."""
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Strict Manifest Version Persona")
        pack = _create_visual_pack(client, persona_id)
        payload: dict[str, object] = {"manifest": pack["manifest"], **version_payload}
        response = client.patch(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/manifest",
            json=payload,
        )
        persisted = client.get(f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}")

    assert response.status_code == 422, response.text
    assert persisted.status_code == 200, persisted.text
    assert persisted.json()["version"] == pack["version"]


def test_immediate_portability_worker_can_finish_before_enqueue_returns(
    persona_db: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The producer and consumer use distinct SQLite connections for all three dispatches."""
    import asyncio

    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import PersonaVisualPortabilityRepository
    from tldw_Server_API.app.core.Persona.visual_jobs_worker import PersonaVisualPortabilityWorker
    from tldw_Server_API.tests.Persona.test_persona_visual_portability_worker import _create_pack_with_asset

    persona_id, pack, _ = _create_pack_with_asset(
        persona_db, visuals_root=tmp_path / "visuals", monkeypatch=monkeypatch, user_id="1"
    )
    repo = PersonaVisualPortabilityRepository.initialized(persona_db)

    class ImmediateManager(FakeJobManager):
        def create_job(self, **kwargs):
            job = super().create_job(**kwargs)
            worker_db = CharactersRAGDB(tmp_path / "persona_visuals_api.sqlite", client_id="worker")
            try:
                worker = PersonaVisualPortabilityWorker(db=worker_db, export_staging_root=tmp_path / "exports")
                asyncio.run(worker.handle_job_async(job))
            finally:
                worker_db.close_all_connections()
            return job

    manager = ImmediateManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    base = f"/api/v1/persona/profiles/{persona_id}/visual-packs"
    with _client_for_user(1, persona_db) as client:
        export = client.post(f"{base}/{pack['id']}/export", json={"request_id": "synchronous"})
        assert export.status_code == 202, export.text
        exported = repo.get_portability_job_by_job_id(export.json()["job_id"], owner_user_id="1")
        assert exported["status"] == "completed"
        path = Path(exported["archive_path"])
        preview = client.post(f"{base}/import-previews", files={"archive": (path.name, path.read_bytes())})
        assert preview.status_code == 202, preview.text
        saved = repo.get_import_preview(preview.json()["preview_id"], owner_user_id="1")
        assert saved["job_id"] == preview.json()["job_id"] and saved["status"] == "completed"
        assert repo.get_portability_job_by_job_id(saved["job_id"])["status"] == "completed"
        committed = client.post(f"{base}/import-previews/{saved['id']}/commit", json={"target_mode": "create_new"})
        assert committed.status_code == 202, committed.text
        imported = repo.get_portability_job_by_job_id(committed.json()["job_id"])
        assert imported["status"] == "completed" and imported["pack_id"] != pack["id"]


@pytest.mark.parametrize("phase", ["insert", "enqueue"])
def test_rejected_preview_cleans_archive_and_pending_records(
    persona_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import PersonaVisualPortabilityRepository

    rejected = {}

    def reject(*args, **kwargs):
        rejected.update(kwargs.get("payload", kwargs))
        raise ValueError("admission_rejected")

    manager = FakeJobManager()
    if phase == "insert":
        monkeypatch.setattr(PersonaVisualPortabilityRepository, "create_import_preview", reject)
    else:
        monkeypatch.setattr(manager, "create_job", reject)
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Rejected preview")
        response = client.post(
            f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews",
            files={"archive": ("upload.zip", b"private")},
        )
    assert response.status_code == 400
    root = DatabasePaths.get_user_temp_outputs_dir("1") / "persona_visual_pack_import_previews"
    assert not list(root.glob("*.zip"))
    repo = PersonaVisualPortabilityRepository.initialized(persona_db)
    assert repo.get_import_preview(rejected["preview_id"], owner_user_id="1") is None
    if phase == "enqueue":
        assert repo.get_portability_job(rejected["portability_job_id"], owner_user_id="1") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["cancel", "close"])
async def test_interrupted_preview_upload_removes_partial_archive(tmp_path: Path, phase: str) -> None:
    import asyncio

    class Interrupted:
        first = True

        async def read(self, size: int) -> bytes:
            if self.first:
                self.first = False
                return b"private"
            if phase == "cancel":
                raise asyncio.CancelledError
            return b""

        async def close(self) -> None:
            if phase == "close":
                raise OSError("close failed")

    path = tmp_path / "upload.zip"
    with pytest.raises(asyncio.CancelledError if phase == "cancel" else OSError):
        await persona_ep._save_persona_visual_import_preview_archive(Interrupted(), path)
    assert not path.exists()


def test_preview_worker_recovers_when_publisher_stops_before_binding(
    persona_db: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once accepted by Jobs the upload must survive a failure to store its numeric ID."""
    import asyncio

    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import PersonaVisualPortabilityRepository
    from tldw_Server_API.app.core.Persona.visual_jobs_worker import PersonaVisualPortabilityWorker
    from tldw_Server_API.app.core.Persona.visual_portability.exporter import PersonaVisualPackExporter
    from tldw_Server_API.app.core.Persona.visual_portability.models import PersonaVisualPackExportOptions
    from tldw_Server_API.tests.Persona.test_persona_visual_portability_worker import _create_pack_with_asset

    persona_id, pack, _ = _create_pack_with_asset(
        persona_db, visuals_root=tmp_path / "visuals", monkeypatch=monkeypatch, user_id="1"
    )
    source = PersonaVisualPackExporter(db=persona_db, user_id="1", staging_root=tmp_path / "exports").export_pack(
        persona_id=persona_id,
        pack_id=pack["id"],
        options=PersonaVisualPackExportOptions(strict=False),
    )
    manager = FakeJobManager()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    base = f"/api/v1/persona/profiles/{persona_id}/visual-packs/import-previews"

    def stop(*args, **kwargs):
        raise RuntimeError("publisher stopped")

    with _client_for_user(1, persona_db) as client:
        with monkeypatch.context() as interrupted:
            interrupted.setattr(PersonaVisualPortabilityRepository, "bind_portability_job", stop)
            with pytest.raises(RuntimeError, match="publisher stopped"):
                client.post(base, files={"archive": ("upload.zip", Path(source.archive_path).read_bytes())})
        job = manager.get_job(9001)
        staged = Path(job["payload"]["archive_path"])
        assert staged.is_file()
        asyncio.run(PersonaVisualPortabilityWorker(db=persona_db).handle_job_async(job))
        preview_id = job["payload"]["preview_id"]
        status = client.get(f"{base}/{preview_id}")
        assert status.json()["job_id"] == "9001" and status.json()["status"] == "completed"
        assert client.delete(f"{base}/{preview_id}").status_code == 204
        assert not staged.exists()


def test_retry_export_after_rejection_reuses_reservation(persona_db: CharactersRAGDB) -> None:
    """A failed publication is distinguishable from a runnable queue entry."""
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import PersonaVisualPortabilityRepository

    class RejectFirst(FakeJobManager):
        rejected = None

        def create_job(self, **kwargs):
            if self.rejected is None:
                self.rejected = kwargs["payload"]["portability_job_id"]
                raise ValueError("not admitted")
            return super().create_job(**kwargs)

    manager = RejectFirst()
    fastapi_app.dependency_overrides[persona_ep.get_persona_visual_job_manager] = lambda: manager
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Retry export")
        pack = _create_visual_pack(client, persona_id)
        route = f"/api/v1/persona/profiles/{persona_id}/visual-packs/{pack['id']}/export"
        assert client.post(route, json={"request_id": "retry"}).status_code == 400
        repo = PersonaVisualPortabilityRepository.initialized(persona_db)
        assert repo.get_portability_job(manager.rejected, owner_user_id="1")["stage"] == "publishing"
        retry = client.post(route, json={"request_id": "retry"})
        assert retry.json()["portability_job_id"] == manager.rejected
        assert retry.json()["stage"] == "queued"
