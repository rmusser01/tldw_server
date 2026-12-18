import json
from types import SimpleNamespace

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.endpoints.audio import audiobooks as audiobook_endpoints
from tldw_Server_API.app.api.v1.endpoints.audio.audiobooks import router as audiobooks_router
from tldw_Server_API.app.api.v1.router_groups.content import iter_content_router_specs
from tldw_Server_API.app.api.v1.router_registry import register_router_specs
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.TTS.gateway_config import normalize_gateway_specs

pytestmark = pytest.mark.integration


@pytest.fixture()
def client_audiobooks_jobs(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("ROUTES_ENABLE", "audiobooks")

    app = FastAPI()
    register_router_specs(app, (spec for spec in iter_content_router_specs() if spec.route_key == "audiobooks"))

    async def override_user():
        return User(id=1, username="tester", email="t@e.com", is_active=True, is_admin=True)

    app.dependency_overrides[get_request_user] = override_user
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


@pytest.fixture()
def job_payload():
    return {
        "project_title": "Example Book",
        "source": {"input_type": "txt", "raw_text": "Hello world."},
        "chapters": [
            {"chapter_id": "ch_001", "include": True, "voice": "af_heart", "speed": 1.0}
        ],
        "output": {"merge": True, "per_chapter": True, "formats": ["mp3"]},
        "subtitles": {"formats": ["srt"], "mode": "sentence", "variant": "wide"},
        "queue": {"priority": 3, "batch_group": "batch_01"},
    }


@pytest.fixture(params=["sqlite", "postgres"])
def job_artifact_store(request, client_audiobooks_jobs, tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    if request.param == "postgres":
        config = request.getfixturevalue("pg_database_config")
    else:
        config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "collections.db"))
    backend = DatabaseBackendFactory.create_backend(config)

    def owner_store(user: User = Depends(get_request_user)):
        return CollectionsDatabase.from_backend(user_id=user.id, backend=backend)

    client_audiobooks_jobs.app.dependency_overrides[get_collections_db_for_user] = owner_store
    try:
        yield CollectionsDatabase.from_backend(user_id="1", backend=backend)
    finally:
        backend.get_pool().close_all()


def _seed_job_outputs(db, job_id, count):
    """Store ordinary chapter outputs with tied timestamps, including one through the public writer."""
    created_at = "2026-05-01T00:00:00+00:00"
    first = db.create_output_artifact(
        job_id=job_id,
        type_="audiobook_audio",
        title="Chapter 0",
        format_="mp3",
        storage_path="chapter-0.mp3",
        metadata_json=json.dumps({"scope": "chapter", "chapter_id": "chapter-0"}),
    )
    db.backend.execute("UPDATE outputs SET created_at = ? WHERE id = ?", (created_at, first.id))
    db.backend.execute_many(
        "INSERT INTO outputs (user_id, job_id, type, title, format, storage_path, metadata_json, created_at) "
        "VALUES (?, ?, 'audiobook_audio', ?, 'mp3', ?, ?, ?)",
        [
            (
                "1",
                job_id,
                f"Chapter {i}",
                f"chapter-{i}.mp3",
                json.dumps({"scope": "chapter", "chapter_id": f"chapter-{i}"}),
                created_at,
            )
            for i in range(1, count)
        ],
    )
    return [
        row["id"]
        for row in db.backend.execute(
            "SELECT id FROM outputs WHERE user_id = ? AND job_id = ? ORDER BY id DESC", ("1", job_id)
        )
    ]


def test_persisted_job_artifacts_follow_owned_disjoint_pages(client_audiobooks_jobs, job_payload, job_artifact_store):
    client, db = client_audiobooks_jobs, job_artifact_store
    response = client.post("/api/v1/audiobooks/jobs", json=job_payload)
    assert response.status_code == 200  # nosec B101
    job = response.json()
    job_id = job["job_id"]
    path = f"/api/v1/audiobooks/jobs/{job_id}/artifacts"
    empty = client.get(path).json()
    assert empty["artifacts"] == [] and empty["pagination"]["total"] == 0  # nosec B101
    assert not empty["has_more"] and empty["next_offset"] is None  # nosec B101
    ids = _seed_job_outputs(db, job_id, 201)
    foreign = CollectionsDatabase.from_backend(user_id="2", backend=db.backend)
    foreign.create_output_artifact(
        job_id=job_id, type_="audiobook_audio", title="Foreign", format_="mp3", storage_path="foreign.mp3"
    )
    db.create_output_artifact(
        job_id=job_id + 1, type_="audiobook_audio", title="Other job", format_="mp3", storage_path="other.mp3"
    )
    deleted = db.create_output_artifact(
        job_id=job_id, type_="audiobook_audio", title="Removed", format_="mp3", storage_path="removed.mp3"
    )
    db.delete_output_artifact(deleted.id)

    first = client.get(path).json()
    assert first["project_id"] == job["project_id"]  # nosec B101
    assert (first["limit"], first["offset"], first["has_more"], first["next_offset"]) == (200, 0, True, 200)  # nosec B101
    assert first["pagination"] == {
        "mode": "offset",
        "limit": 200,
        "offset": 0,
        "has_more": True,
        "next_offset": 200,
        "total": 201,
    }  # nosec B101
    final = client.get(path, params={"offset": first["next_offset"]}).json()
    assert [item["output_id"] for item in first["artifacts"] + final["artifacts"]] == ids  # nosec B101
    assert final["pagination"] == {
        "mode": "offset",
        "limit": 200,
        "offset": 200,
        "has_more": False,
        "next_offset": None,
        "total": 201,
    }  # nosec B101
    assert final["artifacts"][0] == {
        "artifact_type": "audio",
        "format": "mp3",
        "scope": "chapter",
        "chapter_id": "chapter-0",
        "output_id": ids[-1],
        "download_url": f"/api/v1/outputs/{ids[-1]}/download",
    }  # nosec B101
    assert not final["has_more"] and final["next_offset"] is None  # nosec B101
    for offset in (201, 250):
        beyond = client.get(path, params={"limit": 17, "offset": offset}).json()
        assert (beyond["artifacts"], beyond["limit"], beyond["offset"], beyond["next_offset"]) == ([], 17, offset, None)  # nosec B101
        assert not beyond["has_more"] and beyond["pagination"]["total"] == 201  # nosec B101
    client.app.dependency_overrides[get_request_user] = lambda: User(id=2, username="other", is_active=True)
    assert client.get(path, params={"offset": 200}).status_code == 404  # nosec B101


@pytest.mark.parametrize("suffix", ["", "/artifacts"])
@pytest.mark.parametrize(
    "domain, job_type, owner",
    [
        ("tts", "audiobook_generate", "1"),
        ("audiobooks", "speech", "1"),
        ("tts", "speech", "1"),
        ("audiobooks", "audiobook_generate", "2"),
    ],
)
def test_job_lookup_matches_missing_for_unrelated_jobs(
    client_audiobooks_jobs, job_artifact_store, domain, job_type, owner, suffix,
):
    """A matching owner or a plausible payload alone does not make a job an audiobook."""
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    job = JobManager().create_job(
        domain=domain, job_type=job_type, queue="default", owner_user_id=owner,
        payload={"project_id": "abk_example"},
    )
    job_id = job["id"]
    job_artifact_store.create_output_artifact(
        job_id=job_id, type_="speech", title="Other", format_="mp3", storage_path="other.mp3",
    )
    path = "/api/v1/audiobooks/jobs"
    missing = client_audiobooks_jobs.get(f"{path}/{job_id + 1}{suffix}")
    unrelated = client_audiobooks_jobs.get(f"{path}/{job_id}{suffix}")
    assert unrelated.status_code == missing.status_code == 404
    assert unrelated.json() == missing.json() == {"detail": "job_not_found"}


@pytest.mark.parametrize("terminal, public", [("cancelled", "canceled"), ("quarantined", "failed")])
def test_owned_audiobook_terminal_status_and_artifacts(
    client_audiobooks_jobs, job_payload, job_artifact_store, monkeypatch, terminal, public,
):
    """A terminal job still exposes its original project and saved chapter outputs."""
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    monkeypatch.setenv("JOBS_QUARANTINE_THRESHOLD", "1")
    path = "/api/v1/audiobooks/jobs"
    created = client_audiobooks_jobs.post(path, json=job_payload).json()
    job_id = created["job_id"]
    manager = JobManager()
    if terminal == "cancelled":
        assert manager.cancel_job(job_id)
    else:
        worker = manager.acquire_next_job(
            domain="audiobooks", queue="default", job_type="audiobook_generate",
            worker_id="narrator", lease_seconds=30,
        )
        assert worker["id"] == job_id
        assert manager.fail_job(
            job_id, error="generation failed", error_code="render_failed", retryable=True,
            worker_id="narrator", lease_id=worker["lease_id"], enforce=True,
        )
    assert manager.get_job(job_id)["status"] == terminal
    output = job_artifact_store.create_output_artifact(
        job_id=job_id, type_="audiobook_audio", title="Chapter", format_="mp3", storage_path="chapter.mp3",
    )
    status = client_audiobooks_jobs.get(f"{path}/{job_id}").json()
    artifacts = client_audiobooks_jobs.get(f"{path}/{job_id}/artifacts").json()
    assert status["status"] == public
    assert status["project_id"] == artifacts["project_id"] == created["project_id"]
    assert [(item["output_id"], item["artifact_type"]) for item in artifacts["artifacts"]] == [(output.id, "audio")]


def test_job_artifact_limits_match_project_artifacts(client_audiobooks_jobs, job_payload, job_artifact_store):
    client, db = client_audiobooks_jobs, job_artifact_store
    job = client.post("/api/v1/audiobooks/jobs", json=job_payload).json()
    job_id = job["job_id"]
    path = f"/api/v1/audiobooks/jobs/{job_id}/artifacts"
    project = db.create_audiobook_project(
        project_id=job["project_id"], title="Example Book", source_ref=None, status="completed", settings_json=None
    )
    project_path = f"/api/v1/audiobooks/projects/{project.id}/artifacts"
    for params in ({"limit": 0}, {"limit": -1}, {"limit": 2001}, {"limit": "none"}, {"offset": -1}):
        assert client.get(path, params=params).status_code == 422  # nosec B101
        assert client.get(project_path, params=params).status_code == 422  # nosec B101
    ids = _seed_job_outputs(db, job_id, 2001)
    db.backend.execute(
        "INSERT INTO audiobook_artifacts (project_id, artifact_type, format, output_id) "
        "SELECT ?, 'audio', format, id FROM outputs WHERE user_id = ? AND job_id = ?",
        (project.id, db.user_id, job_id),
    )
    project_max = client.get(project_path, params={"limit": 2000}).json()
    assert len(project_max["artifacts"]) == 2000 and project_max["next_offset"] == 2000  # nosec B101
    first = client.get(path, params={"limit": 2000}).json()
    assert [item["output_id"] for item in first["artifacts"]] == ids[:2000]  # nosec B101
    assert first["pagination"]["total"] == 2001 and first["next_offset"] == 2000  # nosec B101
    final = client.get(path, params={"limit": 1, "offset": first["next_offset"]}).json()
    assert [item["output_id"] for item in final["artifacts"]] == ids[-1:]  # nosec B101
    assert final["pagination"] == {
        "mode": "offset",
        "limit": 1,
        "offset": 2000,
        "has_more": False,
        "next_offset": None,
        "total": 2001,
    }  # nosec B101


def test_output_store_pages_keep_newest_timestamp_then_id(job_artifact_store):
    """The shared output reader must keep its existing order across distinct dates and break ties."""
    db = job_artifact_store
    ids = _seed_job_outputs(db, 814, 201)
    db.backend.execute("UPDATE outputs SET created_at = ? WHERE id = ?", ("2026-06-01T00:00:00+00:00", ids[-1]))
    first, total = db.list_output_artifacts(job_id=814, limit=171)
    last, _ = db.list_output_artifacts(job_id=814, limit=30, offset=171)
    assert total == len(ids) and [row.id for row in first + last] == [ids[-1], *ids[:-1]]  # nosec B101


class _FakeAudiobookCollectionsDB:
    def __init__(self):
        self.user_id = "1"
        self.project = SimpleNamespace(
            id=10,
            project_id="abk_test",
            settings_json=json.dumps({"project_id": "abk_test"}),
        )
        self.chapter_calls: list[tuple[int, int]] = []
        self.artifact_calls: list[tuple[int, int]] = []

    def get_audiobook_project(self, project_id: int):
        if project_id == self.project.id:
            return self.project
        raise KeyError("audiobook_project_not_found")

    def get_audiobook_project_by_project_id(self, project_id: str):
        if project_id == self.project.project_id:
            return self.project
        raise KeyError("audiobook_project_not_found")

    def list_audiobook_chapters(self, *, project_id: int, limit: int, offset: int):
        self.chapter_calls.append((limit, offset))
        rows = [
            SimpleNamespace(
                id=101 + index,
                project_id=project_id,
                chapter_index=index,
                title=f"Chapter {index + 1}",
                start_offset=index * 100,
                end_offset=(index + 1) * 100,
                voice_profile_id=None,
                speed=None,
                metadata_json=json.dumps({"chapter_id": f"ch_{index + 1:03d}"}),
            )
            for index in range(3)
        ]
        return rows[offset : offset + limit]

    def list_audiobook_artifacts(self, *, project_id: int, limit: int, offset: int):
        self.artifact_calls.append((limit, offset))
        rows = [
            SimpleNamespace(
                id=201 + index,
                project_id=project_id,
                artifact_type="audio" if index % 2 == 0 else "subtitle",
                format="mp3" if index % 2 == 0 else "srt",
                output_id=301 + index,
                metadata_json=json.dumps({"scope": "chapter", "chapter_id": f"ch_{index + 1:03d}"}),
            )
            for index in range(3)
        ]
        return rows[offset : offset + limit]


@pytest.fixture()
def client_audiobook_project_lists():
    app = FastAPI()
    app.include_router(audiobooks_router, prefix="/api/v1")
    fake_db = _FakeAudiobookCollectionsDB()

    async def override_user():
        return User(id=1, username="tester", email="t@e.com", is_active=True, is_admin=True)

    async def override_collections_db():
        return fake_db

    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_collections_db_for_user] = override_collections_db
    app.state.fake_collections_db = fake_db
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_create_job_status_and_artifacts(client_audiobooks_jobs, job_payload):
    create_resp = client_audiobooks_jobs.post("/api/v1/audiobooks/jobs", json=job_payload)
    assert create_resp.status_code == 200
    data = create_resp.json()
    assert data["status"] == "queued"
    assert isinstance(data["job_id"], int)
    assert data["project_id"].startswith("abk_")

    from tldw_Server_API.app.core.Jobs.manager import JobManager

    jm = JobManager()
    job = jm.get_job(int(data["job_id"]))
    assert job is not None
    assert job.get("batch_group") == "batch_01"
    progress_payload = {
        "stage": "audiobook_tts",
        "chapter_index": 1,
        "chapters_total": 3,
        "item_index": 0,
        "items_total": 1,
    }
    jm.update_job_progress(
        int(data["job_id"]),
        progress_percent=33,
        progress_message=json.dumps(progress_payload),
    )

    status_resp = client_audiobooks_jobs.get(f"/api/v1/audiobooks/jobs/{data['job_id']}")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["job_id"] == data["job_id"]
    assert status_data["project_id"] == data["project_id"]
    assert status_data["status"] in {"queued", "processing", "completed", "failed", "canceled"}
    progress = status_data.get("progress") or {}
    assert progress.get("chapter_index") == 1
    assert progress.get("chapters_total") == 3
    assert progress.get("item_index") == 0
    assert progress.get("items_total") == 1

    artifacts_resp = client_audiobooks_jobs.get(f"/api/v1/audiobooks/jobs/{data['job_id']}/artifacts")
    assert artifacts_resp.status_code == 200
    artifacts = artifacts_resp.json()
    assert artifacts["project_id"] == data["project_id"]
    assert isinstance(artifacts["artifacts"], list)


def test_job_access_denied_for_other_user(client_audiobooks_jobs, job_payload):
    create_resp = client_audiobooks_jobs.post("/api/v1/audiobooks/jobs", json=job_payload)
    assert create_resp.status_code == 200
    data = create_resp.json()

    async def override_other_user():
        return User(id=2, username="other", email="o@e.com", is_active=True, is_admin=False)

    client_audiobooks_jobs.app.dependency_overrides[get_request_user] = override_other_user

    status_resp = client_audiobooks_jobs.get(f"/api/v1/audiobooks/jobs/{data['job_id']}")
    assert status_resp.status_code == 404

    artifacts_resp = client_audiobooks_jobs.get(f"/api/v1/audiobooks/jobs/{data['job_id']}/artifacts")
    assert artifacts_resp.status_code == 404


def test_gateway_audiobook_job_persists_only_preflighted_route_identity(
    client_audiobooks_jobs,
    monkeypatch,
):
    specs = normalize_gateway_specs(
        {},
        {
            "company": {
                "enabled": True,
                "allow_user_api_key": True,
                "base_url": "https://speech.example.test/v1",
                "speech_path": "audio/speech",
                "default_model": "Vendor/Exact-TTS",
                "default_voice": "narrator",
                "allowed_models": ["Vendor/Exact-TTS"],
                "capability_defaults": {
                    "formats": ["mp3"],
                    "supports_speed": True,
                },
            }
        },
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.tts_config.get_tts_config_manager",
        lambda: type("Manager", (), {"get_gateway_specs": lambda self: specs})(),
    )
    payload = {
        "project_title": "Gateway Book",
        "source": {"input_type": "txt", "raw_text": "Hello world."},
        "tts_backend": "company",
        "tts_allow_fallback": True,
        "tts_model": "Vendor/Exact-TTS",
        "chapters": [
            {"chapter_id": "ch_001", "include": True, "speed": 1.0},
        ],
        "output": {"merge": False, "per_chapter": True, "formats": ["mp3"]},
    }

    response = client_audiobooks_jobs.post("/api/v1/audiobooks/jobs", json=payload)

    assert response.status_code == 200
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    job = JobManager().get_job(response.json()["job_id"])
    assert job is not None
    stored = job["payload"]
    assert stored["tts_backend"] == "gateway:company"
    assert stored["tts_model"] == "Vendor/Exact-TTS"
    assert stored["tts_voice"] == "narrator"
    assert stored["tts_allow_fallback"] is False
    assert stored["chapters"][0]["voice"] == "narrator"
    serialized = json.dumps(stored).casefold()
    for forbidden in (
        "api_key",
        "authorization",
        "base_url",
        "speech_path",
        "headers",
        "credential_scope",
        "credential_source",
        "credential_revision",
    ):
        assert forbidden not in serialized


def test_gateway_audiobook_job_rejects_authority_metadata(
    client_audiobooks_jobs,
    monkeypatch,
):
    specs = normalize_gateway_specs(
        {},
        {
            "company": {
                "enabled": True,
                "allow_user_api_key": True,
                "base_url": "https://speech.example.test/v1",
                "speech_path": "audio/speech",
                "default_model": "Vendor/Exact-TTS",
                "default_voice": "narrator",
                "allowed_models": ["Vendor/Exact-TTS"],
                "capability_defaults": {"formats": ["mp3"]},
            }
        },
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.tts_config.get_tts_config_manager",
        lambda: type("Manager", (), {"get_gateway_specs": lambda self: specs})(),
    )
    payload = {
        "project_title": "Unsafe Gateway Book",
        "source": {"input_type": "txt", "raw_text": "Hello world."},
        "tts_backend": "company",
        "tts_model": "Vendor/Exact-TTS",
        "chapters": [{"chapter_id": "ch_001", "include": True}],
        "output": {"merge": False, "per_chapter": True, "formats": ["mp3"]},
        "metadata": {"base_url": "https://attacker.invalid/v1"},
    }

    response = client_audiobooks_jobs.post("/api/v1/audiobooks/jobs", json=payload)

    assert response.status_code == 422


def test_chapter_gateway_override_resolves_its_own_voice_and_fallback_policy(
    client_audiobooks_jobs,
    monkeypatch,
):
    def gateway(default_voice, fallback=None):
        return {
            "enabled": True,
            "allow_user_api_key": True,
            "base_url": "https://speech.example.test/v1",
            "speech_path": "audio/speech",
            "default_model": "Vendor/Exact-TTS",
            "default_voice": default_voice,
            "allowed_models": ["Vendor/Exact-TTS"],
            "capability_defaults": {"formats": ["mp3"]},
            "fallback": fallback or {},
        }

    specs = normalize_gateway_specs(
        {},
        {
            "primary": gateway("voice-a"),
            "chapter": gateway(
                "voice-b",
                {
                    "on": ["timeout"],
                    "max_attempts": 2,
                    "targets": [
                        {
                            "backend": "gateway:primary",
                            "model": "Vendor/Exact-TTS",
                        }
                    ],
                },
            ),
        },
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.tts_config.get_tts_config_manager",
        lambda: type("Manager", (), {"get_gateway_specs": lambda self: specs})(),
    )
    payload = {
        "project_title": "Cross-gateway Book",
        "source": {"input_type": "txt", "raw_text": "Hello world."},
        "tts_backend": "primary",
        "tts_allow_fallback": True,
        "tts_model": "Vendor/Exact-TTS",
        "chapters": [
            {
                "chapter_id": "ch_001",
                "include": True,
                "tts_backend": "chapter",
            }
        ],
        "output": {"merge": False, "per_chapter": True, "formats": ["mp3"]},
    }

    response = client_audiobooks_jobs.post("/api/v1/audiobooks/jobs", json=payload)

    assert response.status_code == 200
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    stored = JobManager().get_job(response.json()["job_id"])["payload"]
    assert stored["tts_voice"] == "voice-a"
    assert stored["tts_allow_fallback"] is False
    assert stored["chapters"][0]["tts_backend"] == "gateway:chapter"
    assert stored["chapters"][0]["voice"] == "voice-b"
    assert stored["chapters"][0]["tts_allow_fallback"] is True


def test_project_chapters_include_canonical_offset_pagination(client_audiobook_project_lists) -> None:
    """Project chapter lists expose canonical metadata while preserving chapters."""
    response = client_audiobook_project_lists.get(
        "/api/v1/audiobooks/projects/abk_test/chapters",
        params={"limit": 1, "offset": 0},
    )

    assert response.status_code == 200
    payload = response.json()
    assert [chapter["title"] for chapter in payload["chapters"]] == ["Chapter 1"]
    assert payload["project_id"] == "abk_test"
    assert payload["limit"] == 1
    assert payload["offset"] == 0
    assert payload["has_more"] is True
    assert payload["next_offset"] == 1
    assert payload["pagination"] == {
        "mode": "offset",
        "total": None,
        "limit": 1,
        "offset": 0,
        "has_more": True,
        "next_offset": 1,
    }
    assert client_audiobook_project_lists.app.state.fake_collections_db.chapter_calls == [(2, 0)]


def test_project_artifacts_include_canonical_offset_pagination(client_audiobook_project_lists) -> None:
    """Project artifact lists expose canonical metadata while preserving artifacts."""
    response = client_audiobook_project_lists.get(
        "/api/v1/audiobooks/projects/abk_test/artifacts",
        params={"limit": 1, "offset": 1},
    )

    assert response.status_code == 200
    payload = response.json()
    assert [artifact["output_id"] for artifact in payload["artifacts"]] == [302]
    assert payload["project_id"] == "abk_test"
    assert payload["limit"] == 1
    assert payload["offset"] == 1
    assert payload["has_more"] is True
    assert payload["next_offset"] == 2
    assert payload["pagination"] == {
        "mode": "offset",
        "total": None,
        "limit": 1,
        "offset": 1,
        "has_more": True,
        "next_offset": 2,
    }
    assert client_audiobook_project_lists.app.state.fake_collections_db.artifact_calls == [(2, 1)]
