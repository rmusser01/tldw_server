"""Retry the same Persona request against both Jobs backends and SQLite ChaCha."""

import asyncio
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.api.v1.endpoints import persona
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import PersonaVisualPortabilityRepository
from tldw_Server_API.app.core.Jobs.manager import JobManager

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
USE_SHARED_JOBS_POSTGRES = True


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
async def test_commit_submission_reuses_the_same_operation_and_job(
    request, tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if backend == "postgres":
        jobs = JobManager(backend="postgres", db_url=request.getfixturevalue("jobs_pg_dsn"))
    else:
        monkeypatch.delenv("JOBS_DB_URL", raising=False)
        jobs = JobManager(db_path=tmp_path / "jobs.db", backend="sqlite")
    db = CharactersRAGDB(tmp_path / "domain.db", client_id="1")
    try:
        persona_id = db.create_persona_profile({"user_id": "1", "name": "Commit submitter"})
        repo = PersonaVisualPortabilityRepository.initialized(db)
        preview = repo.create_import_preview(
            owner_user_id="1",
            job_id="preview",
            status="completed",
            target_persona_id=persona_id,
            archive_path=str(tmp_path / "pack.zip"),
        )

        async def submit(request_id: str | None = "repeat"):
            return await persona.start_persona_visual_pack_import_commit(
                persona_id,
                preview["id"],
                persona.PersonaVisualImportCommitRequest(request_id=request_id),
                SimpleNamespace(id=1),
                db,
                jobs,
            )

        # An interrupted publisher can lose the Jobs response, or stop after
        # recovering that receipt and before binding it to the domain record.
        original_create = jobs.create_job
        submitted = []

        def lost_response(**kwargs):
            accepted = original_create(**kwargs)
            submitted.append(str(accepted["id"]))
            raise ConnectionError("response lost")

        def stop_before_binding(*args, **kwargs):
            raise RuntimeError("interrupted before binding")

        with monkeypatch.context() as interrupted:
            interrupted.setattr(jobs, "create_job", lost_response)
            interrupted.setattr(PersonaVisualPortabilityRepository, "bind_portability_job", stop_before_binding)
            with pytest.raises(RuntimeError, match="interrupted before binding"):
                await submit()
        first = await submit()
        assert submitted == [first.job_id]
        second = await submit()
        assert second.job_id == first.job_id and second.portability_job_id == first.portability_job_id
        row = repo.get_portability_job(first.portability_job_id, owner_user_id="1")
        assert row["job_id"] == first.job_id
        assert jobs.get_job(int(first.job_id), owner_user_id="1")["payload"]["portability_job_id"] == row["id"]
        # Pause both producers after reservation. Independent queue admissions
        # for the same implicit request must converge on the same Jobs ID.
        both_ready = Barrier(2)

        def paused_create(**kwargs):
            both_ready.wait(timeout=10)
            return original_create(**kwargs)

        with monkeypatch.context() as concurrent:
            concurrent.setattr(jobs, "create_job", paused_create)
            left, right = await asyncio.gather(submit(None), submit(None))
        assert left.portability_job_id == right.portability_job_id != first.portability_job_id
        assert left.job_id == right.job_id != first.job_id
    finally:
        db.close_all_connections()


def test_accepted_preview_survives_lost_response_and_unavailable_lookup(tmp_path: Path) -> None:
    """A temporary receipt outage must leave the accepted worker's inputs recoverable."""
    from tldw_Server_API.app.core.Persona.visual_jobs import create_visual_pack_import_preview_job

    archive = tmp_path / "pack.zip"
    archive.write_bytes(b"accepted upload")
    jobs = JobManager(db_path=tmp_path / "jobs.db", backend="sqlite")
    accepted = {}

    def lose_response(**submission):
        accepted.update(jobs.create_job(**submission))
        raise ConnectionError("response lost")

    def unavailable(**kwargs):
        raise ConnectionError("lookup unavailable")

    publisher = SimpleNamespace(create_job=lose_response, get_job_or_archived_by_idempotency_key=unavailable)
    db = CharactersRAGDB(tmp_path / "domain.db", client_id="1")
    try:
        repo = PersonaVisualPortabilityRepository.initialized(db)
        with pytest.raises(ConnectionError, match="lookup unavailable"):
            create_visual_pack_import_preview_job(
                publisher, repo=repo, user_id="1", preview_id="preview", archive_path=str(archive), request_id="retry"
            )
        payload = jobs.get_job(int(accepted["id"]), owner_user_id="1")["payload"]
        assert archive.read_bytes() == b"accepted upload"
        bound = repo.bind_portability_job(payload["portability_job_id"], str(accepted["id"]), owner_user_id="1")
        assert bound["preview_id"] == "preview"
        assert repo.get_import_preview("preview", owner_user_id="1")["job_id"] == str(accepted["id"])
    finally:
        db.close_all_connections()


def test_lazy_repository_rollback_does_not_poison_schema_initialized(tmp_path: Path) -> None:
    """Rolling back an outer transaction on a fresh lazy repo must leave schema intact."""
    db = CharactersRAGDB(tmp_path / "lazy.db", client_id="1")
    try:
        repo = PersonaVisualPortabilityRepository(db)
        with pytest.raises(ValueError, match="persona_visual_portability_job_mismatch"):
            repo.bind_portability_job("missing-op", "42", owner_user_id="1")
        reserved = repo.reserve_portability_job(
            "op-after-rollback",
            owner_user_id="1",
            operation="import_preview",
            preview_id="pv-after-rollback",
            persona_id=None,
            archive_path=str(tmp_path / "lazy.zip"),
        )
        assert reserved["id"] == "op-after-rollback"
        assert reserved["stage"] == "publishing"
        repo.update_portability_job(
            reserved["job_id"],
            {"status": "processing", "stage": "collecting_metadata"},
            owner_user_id="1",
        )
        bound = repo.bind_portability_job("op-after-rollback", "99", owner_user_id="1")
        assert bound["job_id"] == "99"
        assert bound["stage"] == "collecting_metadata"
    finally:
        db.close_all_connections()


def test_retry_reserve_failure_preserves_admitted_preview_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A transient reservation failure on retry must not unlink an already-reserved archive."""
    from tldw_Server_API.app.core.Persona.visual_jobs import create_visual_pack_import_preview_job

    archive = tmp_path / "retry-pack.zip"
    archive.write_bytes(b"still-needed")
    db = CharactersRAGDB(tmp_path / "retry.db", client_id="1")
    try:
        repo = PersonaVisualPortabilityRepository.initialized(db)
        jobs = JobManager(db_path=tmp_path / "retry-jobs.db", backend="sqlite")
        create_visual_pack_import_preview_job(
            jobs, repo=repo, user_id="1", preview_id="preview-1", archive_path=str(archive), request_id="same-req"
        )
        monkeypatch.setattr(repo, "reserve_portability_job", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("locked")))
        with pytest.raises(RuntimeError, match="locked"):
            create_visual_pack_import_preview_job(
                jobs, repo=repo, user_id="1", preview_id="preview-1", archive_path=str(archive), request_id="same-req"
            )
        assert archive.read_bytes() == b"still-needed"
    finally:
        db.close_all_connections()
