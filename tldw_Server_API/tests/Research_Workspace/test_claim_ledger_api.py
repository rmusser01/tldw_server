"""Full owner routes with an isolated native library and actual Jobs leases and completions."""

import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import auth_deps, jobs_deps
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints import workspaces
from tldw_Server_API.app.core.Claims_Extraction import artifact_verification as verifier
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Research_Workspace import claim_evidence
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import (
    migrated_runtime,  # noqa: F401 -- pytest fixture
)
from tldw_Server_API.tests.Research_Workspace.test_claim_review_store import CARD, VERSION, _create, _scope

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]

ROOT = "/api/v1/workspaces/real/artifacts/table/ledger"
QUERY = {"artifact_version_id": VERSION}
JOB_TYPE = "research_workspace.claim_recheck"


class Media:
    """Only authenticated non-trash Media reads are available."""

    def __init__(self):
        self.row = {"id": 7, "uuid": str(uuid4()), "version": 1, "content": "Observed output was 13% today."}

    def get_media_by_id(self, media_id, *, include_deleted, include_trash):
        assert media_id == 7 and not include_deleted and not include_trash
        return self.row


@pytest.fixture
def env(request, tmp_path, monkeypatch):
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)  # As in production: one operation for each request.
    app.include_router(workspaces.router, prefix="/api/v1/workspaces")
    jobs = JobManager(tmp_path / "jobs.db", backend="sqlite", enforce_leases=True)
    actor = SimpleNamespace(id=101, user_id=101, roles=[], permissions=["media.read"])
    calls = []
    media = Media()

    async def verify(**kwargs):
        assert kwargs["artifact_type"] == "data_table"
        (doc,) = kwargs["source_documents"]
        assert doc.id == f"media:{media.row['id']}" and doc.content == media.row["content"]
        calls.append([unit.unit_id for unit in kwargs["units"]])
        start = doc.content.find("13%")
        rows, results = [], []
        for unit in kwargs["units"]:
            uid = unit.unit_id + ":c1"
            rows.append(
                {
                    "claim_id": uid,
                    "claim_text": unit.text,
                    "status": "verified",
                    "rationale": "private model explanation",
                    "evidence": [{"doc_id": doc.id, "snippet": "13%"}],
                    "citations": [{"doc_id": doc.id, "start": start, "end": start + 3}],
                }
            )
            results.append(verifier.ArtifactUnitResult(unit.unit_id, "grounded", [uid], ["verified"]))
        return verifier.ArtifactVerificationResult("grounded", {"claims": rows}, results, {})

    monkeypatch.setattr(verifier, "verify_generated_artifact_against_sources", verify)
    with _scope():
        backend = (
            request.getfixturevalue("migrated_runtime").backend
            if getattr(request, "param", None) == "postgres"
            else None
        )
        db = CharactersRAGDB(tmp_path / "lib.db", "101", backend=backend)
        try:
            _create(db)
            app.dependency_overrides.update(
                {
                    auth_deps.get_auth_principal: lambda: actor,
                    workspaces.get_request_user: lambda: actor,
                    workspaces.get_chacha_db_for_user: lambda: db,
                    workspaces.WORKSPACES_READ_RATE_LIMIT: lambda: None,
                    workspaces.WORKSPACES_WRITE_RATE_LIMIT: lambda: None,
                    get_media_db_for_user: lambda: media,
                    jobs_deps.get_job_manager: lambda: jobs,
                }
            )
            with TestClient(app) as client:
                yield SimpleNamespace(client=client, db=db, jobs=jobs, user=actor, media=media, calls=calls)
        finally:
            db.close_all_connections()


def _post(env, path, body, expected=200):
    response = env.client.post(ROOT + path, json=body)
    assert response.status_code == expected, response.text
    if expected < 300:
        assert "no-store" in response.headers["cache-control"]
    return response.json()


def _snapshot(env):
    response = env.client.get(ROOT, params=QUERY)
    assert response.status_code == 200, response.text
    assert "no-store" in response.headers["cache-control"]
    return response.json()


def _command(view):
    return dict(
        QUERY,
        ledger_id=view["ledger_id"],
        expected_ledger_revision=view["revision"],
        run_id=view["run_id"],
        operation_id=str(uuid4()),
    )


def _admit(env):
    base = _post(env, "", QUERY)
    body = dict(_command(base), scope="full")
    ref = _post(env, "/rechecks", body, 202)
    assert _post(env, "/rechecks", body, 202)["job_uuid"] == ref["job_uuid"]
    return body, ref


def _acquire(env):
    row = env.jobs.acquire_next_job(
        domain="research_workspace", queue="default", job_type=JOB_TYPE, worker_id="worker", lease_seconds=180
    )
    assert row
    assert "real" not in str(row["payload"]) and "13%" not in str(row["payload"])
    return row


def _stage(env, row):
    from tldw_Server_API.app.core.Research_Workspace.claim_recheck_jobs import execute

    result = asyncio.run(execute(row, env.jobs, env.db, env.media))
    assert "13%" not in str(result) and "private" not in str(result)
    return result


def _complete(env, row, result):
    assert env.jobs.complete_job(
        row["id"],
        result=result,
        worker_id="worker",
        lease_id=row["lease_id"],
        expected_uuid=row["uuid"],
        completion_token=row["lease_id"],
        enforce=True,
    )


def _status(env, body):
    result = env.client.get(ROOT + "/rechecks/" + body["operation_id"], params={"ledger_id": body["ledger_id"]})
    assert result.status_code == 200, result.text
    return result.json()


def test_ledger_requires_authentication_matching_owner_and_media_access(env):
    assert _snapshot(env)["state"] == "uninitialized"
    assert env.db.workspace_store.claim_reviews.head("real", "table") is None
    assert env.client.get(ROOT, params=QUERY, headers={"X-TLDW-Expected-User-ID": "202"}).status_code == 412
    env.user.id = 202
    _post(env, "", QUERY, 403)
    env.user.id = 101
    env.user.permissions.clear()
    assert env.client.get(ROOT, params=QUERY).status_code == 403

    def unauthorized():
        raise HTTPException(status_code=401)

    env.client.app.dependency_overrides[auth_deps.get_auth_principal] = unauthorized
    assert env.client.get(ROOT, params=QUERY).status_code == 401
    assert not env.calls


def test_completed_exact_attempt_recovery_owner_decisions_and_evidence_drift(env):
    body, ref = _admit(env)
    _post(env, "/rechecks", dict(body, expected_ledger_revision=99), 409)
    row = _acquire(env)
    assert row["uuid"] == ref["job_uuid"]
    result = _stage(env, row)
    assert not _snapshot(env)["run_id"]
    _complete(env, row, result)
    # A retry of the same request can repair a lost callback without another verifier call.
    _post(env, "/rechecks", body, 202)
    assert _status(env, body)["state"] == "installed"
    view = _snapshot(env)
    first, second = view["occurrences"]
    assert first["evidence"][0]["snippet"] == "13%"
    assert first["evidence"][0]["source_id"] == "s"
    assert "private model" not in str(view)
    assert first["occurrence_id"] != second["occurrence_id"]
    path = "/" + first["occurrence_id"]
    command = dict(_command(view), action="approve", expected_review_version=0)
    _post(env, path + "/decisions", dict(command, actor="202"), 422)
    event = _post(env, path + "/decisions", command)
    assert event["event_id"] == _post(env, path + "/decisions", command)["event_id"]
    _post(env, path + "/decisions", dict(command, operation_id=str(uuid4())), 409)
    params = dict(QUERY, run_id=view["run_id"], ledger_id=view["ledger_id"])
    history = env.client.get(ROOT + path + "/history", params=params)
    assert history.status_code == 200 and history.json()["events"][0]["actor"] == "101"
    assert _snapshot(env)["occurrences"][0]["action"] == "approve"
    env.media.row["content"] = "New version with 31%."
    stale = _snapshot(env)
    assert stale["state"] == "stale" and "13%" not in str(stale)
    _post(env, path + "/decisions", command, 409)
    env.media.row = None
    assert env.client.get(ROOT + path + "/history", params=params).status_code == 422
    assert len(env.calls) == 1


def _installed(env):
    from tldw_Server_API.app.core.Research_Workspace.claim_recheck_jobs import reconcile

    _admit(env)
    row = _acquire(env)
    _complete(env, row, _stage(env, row))
    assert reconcile(row, env.jobs, env.db, env.media)
    return _snapshot(env)


def test_the_switch_stops_the_whole_ledger_and_keeps_what_was_saved(env, monkeypatch):
    """An operator can return Studio to the plain table without a new release. Nothing runs or installs meanwhile."""
    from tldw_Server_API.app.core.Research_Workspace.claim_ledger import ReviewUnavailable
    from tldw_Server_API.app.core.Research_Workspace.claim_recheck_jobs import SWITCH, execute, reconcile

    view = _installed(env)
    _post(env, "/rechecks", dict(_command(view), scope="full"), 202)
    row = _acquire(env)
    result = _stage(env, row)
    calls = len(env.calls)
    with monkeypatch.context() as off:
        off.setenv(SWITCH, "false")
        assert env.client.get(ROOT, params=QUERY).status_code == 404
        _post(env, "", QUERY, 404)
        _post(env, "/rechecks", dict(_command(view), scope="full"), 404)
        with pytest.raises(ReviewUnavailable):
            asyncio.run(execute(row, env.jobs, env.db, env.media))
        _complete(env, row, result)
        with pytest.raises(ReviewUnavailable):
            reconcile(row, env.jobs, env.db, env.media)
        assert len(env.calls) == calls
    assert _snapshot(env)["run_id"] == view["run_id"]
    assert reconcile(row, env.jobs, env.db, env.media)


def _add_source(env, key, media_id=7):
    env.db.workspace_store.add_workspace_source("real", {"id": key, "media_id": media_id, "selected": True})


def _table(env, *rows):
    """The saved table becomes one that the verifier cannot take."""
    content = "\n".join(["| Output |", "| --- |", *(f"| {row} |" for row in rows)])
    native = env.db.workspace_store
    native.delete_workspace_artifact("real", "table")
    return {"artifact_version_id": native.add_workspace_artifact("real", {**CARD, "content": content, "version_metadata": {}})["artifact_version_id"]}


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (lambda env: env.db.workspace_store.delete_workspace_source("real", "s"), "no_sources"),
        (lambda env: [_add_source(env, f"s{i}", 100 + i) for i in range(120)], "too_many_sources"),
        (lambda env: _add_source(env, "copy"), "duplicate_document"),
        (lambda env: _add_source(env, "none", 0), "source_unavailable"),
        (lambda env: env.media.row.update(is_trash=True), "source_unavailable"),
        (lambda env: env.media.row.update(owner_user_id=999), "source_unavailable"),
        (lambda env: env.media.row.update(content="  "), "empty_source"),
        (lambda env: env.media.row.update(content="x" * (8 * 1024 * 1024 + 1)), "sources_too_large"),
    ],
)
def test_a_selection_that_cannot_be_checked_says_why(env, change, code):
    """The owner can fix each of these, so a bare 'unavailable' would leave them stuck."""
    _installed(env)
    before = _snapshot(env)
    change(env)
    snapshot = _snapshot(env)
    assert (snapshot["state"], snapshot["reason"], snapshot["occurrences"]) == ("stale", code, [])
    answer = _post(env, "/rechecks", dict(_command(before), scope="full"), 422)
    assert answer["code"] == code and "13%" not in str(answer)


@pytest.mark.parametrize(
    ("rows", "code"), [(["13%"] * 121, "too_many_rows"), (["13%" + "x" * 20_000], "row_too_long")]
)
def test_a_table_that_cannot_be_checked_says_why(env, rows, code):
    query = _table(env, *rows)
    base = _post(env, "", query)
    answer = _post(env, "/rechecks", dict(_command(base), **query, scope="full"), 422)
    assert answer["code"] == code and not env.calls


def test_a_finished_run_ends_when_its_sources_can_no_longer_be_checked(env):
    """Recovery would otherwise try the same job for two days."""
    from tldw_Server_API.app.core.Research_Workspace.claim_recheck_jobs import reconcile

    body, _ = _admit(env)
    row = _acquire(env)
    _complete(env, row, _stage(env, row))
    _add_source(env, "copy")
    assert reconcile(row, env.jobs, env.db, env.media) is None
    assert _status(env, body)["state"] == "superseded"


def test_a_server_without_leases_is_unavailable_rather_than_out_of_date(env, monkeypatch):
    base = _post(env, "", QUERY)
    monkeypatch.setattr(env.jobs, "should_enforce_leases", lambda: False)
    _post(env, "/rechecks", dict(_command(base), scope="full"), 503)


def test_trashing_real_selected_media_hides_the_installed_passage(env, tmp_path):
    from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
    from tldw_Server_API.app.core.Research_Workspace.claim_recheck_jobs import reconcile

    with managed_media_database(client_id="101", db_path=str(tmp_path / "Media_DB_v2.db")) as library:
        mid, _, _ = library.add_media_with_keywords(
            title="Output",
            media_type="text",
            content=env.media.row["content"],
            keywords=None,
            owner_user_id=101,
            visibility="personal",
        )
        env.media.row["id"] = mid
        env.client.app.dependency_overrides[get_media_db_for_user] = lambda: library
        env.media = library
        env.db.workspace_store.delete_workspace_source("real", "s")
        env.db.workspace_store.add_workspace_source("real", {"id": "live", "media_id": mid, "selected": True})
        _admit(env)
        job = _acquire(env)
        _complete(env, job, _stage(env, job))
        assert reconcile(job, env.jobs, env.db, library)
        passage = _snapshot(env)["occurrences"][0]["evidence"][0]
        assert passage["source_id"] == "live" and passage["snippet"] == "13%"
        assert library.mark_as_trash(mid)
        snapshot = _snapshot(env)
        assert snapshot["state"] == "stale" and not snapshot["occurrences"]


def test_cancel_and_stale_completion_never_publish(env):
    from tldw_Server_API.app.core.Research_Workspace.claim_recheck_jobs import reconcile

    body, _ = _admit(env)
    row = _acquire(env)
    _stage(env, row)
    env.jobs.cancel_job(row["id"])
    assert reconcile(row, env.jobs, env.db, env.media) is None
    assert not _snapshot(env)["run_id"]
    body["operation_id"] = str(uuid4())
    _post(env, "/rechecks", body, 202)
    row = _acquire(env)
    result = _stage(env, row)
    _complete(env, row, result)
    env.media.row["version"] += 1
    assert reconcile(row, env.jobs, env.db, env.media) is None
    assert _status(env, body)["state"] == "superseded"
    assert not _snapshot(env)["run_id"]


def test_duplicate_snippet_is_document_only_and_cannot_be_approved(env):
    from tldw_Server_API.app.core.Research_Workspace.claim_recheck_jobs import reconcile

    # Studio stores the individual Media type, not a generic resource category.
    env.db.workspace_store.delete_workspace_source("real", "s")
    env.db.workspace_store.add_workspace_source(
        "real", {"id": "s", "media_id": 7, "selected": True, "source_type": "pdf"}
    )
    env.media.row["content"] = "13% repeated 13%"
    _admit(env)
    row = _acquire(env)
    _complete(env, row, _stage(env, row))
    assert reconcile(row, env.jobs, env.db, env.media)
    view = _snapshot(env)
    first = view["occurrences"][0]
    assert not first["evidence"]
    _post(
        env,
        "/" + first["occurrence_id"] + "/decisions",
        dict(_command(view), expected_review_version=0, action="approve"),
        422,
    )


@pytest.mark.parametrize("env", ["sqlite", "postgres"], indirect=True)
def test_targeted_recheck_keeps_only_untouched_decisions_and_rejects_another_attempt(env, worksheet_access):
    from tldw_Server_API.app.core.Research_Workspace.claim_recheck_jobs import reconcile

    _admit(env)
    row = _acquire(env)
    _complete(env, row, _stage(env, row))
    run_id = reconcile(row, env.jobs, env.db, env.media)
    first, second = _snapshot(env)["occurrences"]
    for item in (first, second):
        _post(
            env,
            "/" + item["occurrence_id"] + "/decisions",
            dict(_command(_snapshot(env)), action="approve", expected_review_version=0),
        )
    command = dict(_command(_snapshot(env)), scope="targeted", occurrence_ids=[second["occurrence_id"]])
    _post(env, "/rechecks", command, 202)
    row = _acquire(env)
    result = _stage(env, row)
    _complete(env, row, result)
    assert reconcile(row, env.jobs, env.db, env.media)
    view = _snapshot(env)
    assert env.calls[-1] == ["data_table:row:2"]
    kept, reset = view["occurrences"]
    assert kept["origin_run_id"] == run_id and kept["action"] == "approve"
    assert reset["action"] == "pending"
    assert kept["review_version"] == 0
    sheet = env.client.get(ROOT + "/worksheet", params=_worksheet(view)).json()
    carried, pending = sheet["occurrences"]
    assert carried["origin_run_id"] == run_id and carried["origin_occurrence_id"] == first["occurrence_id"]
    assert carried["action"] == "approve" and pending["action"] == "pending"
    assert sheet["worksheet_status"] == "draft"
    _post(env, "/rechecks", dict(_command(view), scope="full"), 202)
    row = _acquire(env)
    result = _stage(env, row)
    _complete(env, row, dict(result, attempt_id=str(uuid4())))
    assert reconcile(row, env.jobs, env.db, env.media) is None
    assert _snapshot(env)["run_id"] == view["run_id"]


def test_verifier_cap_prevents_install_even_with_matching_claims(env, monkeypatch):
    from tldw_Server_API.app.core.Research_Workspace.claim_ledger import InvalidReview

    verify = verifier.verify_generated_artifact_against_sources

    async def capped(**kwargs):
        result = await verify(**kwargs)
        result.metadata["cap_hit"] = ["claims"]
        return result

    monkeypatch.setattr(verifier, "verify_generated_artifact_against_sources", capped)
    _admit(env)
    with pytest.raises(InvalidReview):
        _stage(env, _acquire(env))
    assert _snapshot(env)["state"] == "pending"


@pytest.mark.parametrize("locked,permitted", [(True, True), (False, False)])
def test_worker_blocks_locked_or_revoked_owner_before_loading_private_inputs(monkeypatch, locked, permitted):
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.exceptions import ResearchWorkspaceOutputJobError
    from tldw_Server_API.app.services import workspace_claim_recheck_worker as worker

    user = {"id": 101, "is_active": True, "security_locked_at": "2026-12-17" if locked else None}
    repo = SimpleNamespace(get_user_by_id=AsyncMock(return_value=user))
    monkeypatch.setattr(claim_evidence.AuthnzUsersRepo, "from_pool", AsyncMock(return_value=repo))
    monkeypatch.setattr(claim_evidence, "user_has_permission", lambda uid, perm: permitted)
    load = AsyncMock()
    monkeypatch.setattr(worker, "get_chacha_db_for_user_id", load)
    with pytest.raises(ResearchWorkspaceOutputJobError):
        asyncio.run(worker.run_attempt({"owner_user_id": "101", "job_type": JOB_TYPE}, None, completed=True))
    load.assert_not_awaited()


def test_a_failed_attempt_logs_its_job_and_error_type_only(monkeypatch):
    """Jobs keeps one fixed code, so without this line nobody could tell a full disk from a revoked account."""
    from unittest.mock import AsyncMock

    from loguru import logger

    from tldw_Server_API.app.core.exceptions import ResearchWorkspaceOutputJobError
    from tldw_Server_API.app.services import workspace_claim_recheck_worker as worker

    monkeypatch.setattr(worker, "_authorize", AsyncMock(side_effect=OSError("private 13% passage")))
    lines = []
    sink = logger.add(lambda line: lines.append(str(line)), level="WARNING")
    try:
        with pytest.raises(ResearchWorkspaceOutputJobError):
            asyncio.run(worker.run_attempt({"owner_user_id": "101", "job_type": JOB_TYPE, "uuid": "job-1"}, None))
    finally:
        logger.remove(sink)
    (line,) = lines
    assert "job-1" in line and "OSError" in line and "private" not in line and "101" not in line


def test_worker_revalidates_owner_and_installs_from_persisted_completion(env, monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.exceptions import ResearchWorkspaceOutputJobError
    from tldw_Server_API.app.services import workspace_claim_recheck_worker as worker

    repo = SimpleNamespace(get_user_by_id=AsyncMock(return_value={"id": 101, "is_active": True}))
    monkeypatch.setattr(claim_evidence.AuthnzUsersRepo, "from_pool", AsyncMock(return_value=repo))
    monkeypatch.setattr(worker, "get_chacha_db_for_user_id", AsyncMock(return_value=env.db))
    monkeypatch.setattr(worker, "managed_media_db_for_owner", lambda uid: nullcontext(env.media))
    monkeypatch.setattr(claim_evidence, "user_has_permission", lambda uid, perm: uid == 101 and perm == "media.read")
    body, _ = _admit(env)
    row = _acquire(env)
    result = asyncio.run(worker.run_attempt(row, env.jobs))
    _complete(env, row, result)
    repo.get_user_by_id.return_value = {"is_active": False}
    with pytest.raises(ResearchWorkspaceOutputJobError):
        asyncio.run(worker.run_attempt(row, env.jobs, completed=True))
    assert _status(env, body)["state"] == "awaiting_installation"
    repo.get_user_by_id.return_value = {"is_active": True}
    asyncio.run(worker.run_attempt(row, env.jobs, completed=True))
    assert _status(env, body)["state"] == "installed"
    assert _snapshot(env)["state"] == "current"
    assert len(env.calls) == 1


def test_quota_failure_and_admission_binding_crash_are_retry_safe(env, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha.workspace_claim_rechecks import RecheckStore

    body = dict(_command(_post(env, "", QUERY)), scope="full")
    with monkeypatch.context() as m:

        def reject(command):
            raise ValueError("quota: internal details")

        m.setattr(env.jobs, "admit_idempotent_operation", reject)
        assert "internal details" not in str(_post(env, "/rechecks", body, 429))
    with monkeypatch.context() as m:

        def crash(*args):
            raise RuntimeError("lost binding")

        m.setattr(RecheckStore, "bind", crash)
        with pytest.raises(RuntimeError, match="lost binding"):
            env.client.post(ROOT + "/rechecks", json=body)
    row = _acquire(env)
    result = _stage(env, row)
    _complete(env, row, result)
    retry = _post(env, "/rechecks", body, 202)
    assert retry["job_uuid"] == row["uuid"] and retry["state"] == "installed"
    assert len(env.calls) == 1


def test_retry_cannot_admit_an_obsolete_reservation(env, monkeypatch):
    """An admission failure followed by a winning recheck must not queue obsolete work."""
    from tldw_Server_API.app.core.Research_Workspace.claim_recheck_jobs import reconcile

    abandoned = dict(_command(_post(env, "", QUERY)), scope="full")
    with monkeypatch.context() as patch:

        def unavailable(command):
            raise OSError("Jobs unavailable")

        patch.setattr(env.jobs, "admit_idempotent_operation", unavailable)
        _post(env, "/rechecks", abandoned, 503)

    _admit(env)
    job = _acquire(env)
    _complete(env, job, _stage(env, job))
    assert reconcile(job, env.jobs, env.db, env.media)
    _post(env, "/rechecks", abandoned, 409)
    assert len(env.jobs.list_jobs(domain="research_workspace", job_type=JOB_TYPE)) == 1


def test_real_verifier_report_and_long_excerpt_mapping(monkeypatch):
    """Exercise the actual report and unit adapter while stubbing only the claims judge."""
    from tldw_Server_API.app.core.Claims_Extraction import claims_engine as engine
    from tldw_Server_API.app.core.RAG.rag_service.types import Document, VerificationStatus
    from tldw_Server_API.app.core.Research_Workspace.artifact_generation import _table_units
    from tldw_Server_API.tests.Research_Workspace.test_claim_review_store import CARD, _inputs

    doc = Document(id="media:7", content="Output 13% " + "z" * 800, metadata={})
    evidence = claim_evidence.Evidence(_inputs(), {"s": doc}, "test", None)

    async def verified(self, *, claims, documents, doc_only_mode, **kwargs):
        assert doc_only_mode and documents == [doc]
        snippets = engine._evidence_snippets(documents)
        return engine.VerificationResult(
            verifications=[
                engine.ClaimVerification(
                    claim=claim,
                    status=VerificationStatus.VERIFIED,
                    confidence=1.0,
                    rationale="test",
                    evidence=snippets,
                    citations=[{"doc_id": doc.id, "start": 0, "end": 480}],
                )
                for claim in claims
            ],
            summary={"total": len(claims)},
        )

    monkeypatch.setattr(engine.ClaimsEngine, "verify_claims_only", verified)
    results = asyncio.run(claim_evidence.check(_table_units(CARD["content"]), evidence))
    assert results[0].evidence[0].end == 480
    assert not evidence.passages([{"doc_id": "media:7", "snippet": "missing"}])
    assert not evidence.passages([{"doc_id": "media:7", "snippet": "13%", "start_offset": 0, "end_offset": 3}])
    assert evidence.passages([{"doc_id": "media:7", "snippet": "13%", "start_offset": 7, "end_offset": 10}])


@pytest.mark.parametrize("env", ["sqlite", "postgres"], indirect=True)
def test_the_worker_saves_and_installs_a_recheck(env, monkeypatch):
    """The worker owns its database connection and gives it back before the model runs."""
    from contextlib import nullcontext
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.services import workspace_claim_recheck_worker as worker

    monkeypatch.setattr(worker, "_authorize", AsyncMock())
    monkeypatch.setattr(worker, "get_chacha_db_for_user_id", AsyncMock(return_value=env.db))
    monkeypatch.setattr(worker, "managed_media_db_for_owner", lambda uid: nullcontext(env.media))
    body, _ = _admit(env)
    job = _acquire(env)
    _complete(env, job, asyncio.run(worker.run_attempt(job, env.jobs)))
    asyncio.run(worker.run_attempt(job, env.jobs, completed=True))
    assert _status(env, body)["state"] == "installed" and len(env.calls) == 1


def test_recovery_pass_uses_existing_jobs_and_never_calls_verifier_twice(env, monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.services import workspace_claim_recheck_worker as worker

    monkeypatch.setattr(worker, "_authorize", AsyncMock())
    monkeypatch.setattr(worker, "get_chacha_db_for_user_id", AsyncMock(return_value=env.db))
    monkeypatch.setattr(worker, "managed_media_db_for_owner", lambda uid: nullcontext(env.media))
    body, _ = _admit(env)
    job = _acquire(env)
    _complete(env, job, _stage(env, job))
    assert _status(env, body)["state"] == "awaiting_installation"
    asyncio.run(worker.recover_page(env.jobs, "default"))
    assert _status(env, body)["state"] == "installed"
    assert len(env.calls) == 1


@pytest.fixture
def worksheet_access(env, monkeypatch):
    """Keep the durable permission independent of request claims, as with a cached token."""
    from unittest.mock import AsyncMock

    env.allowed = True
    repo = SimpleNamespace(get_user_by_id=AsyncMock(return_value={"id": 101, "is_active": True}))
    monkeypatch.setattr(claim_evidence.AuthnzUsersRepo, "from_pool", AsyncMock(return_value=repo))
    monkeypatch.setattr(
        claim_evidence, "user_has_permission", lambda uid, perm: uid == 101 and perm == "media.read" and env.allowed
    )


@pytest.fixture
def checked_table(env, worksheet_access):
    """Use a real installed recheck, including the recovery path."""
    body, _ = _admit(env)
    job = _acquire(env)
    _complete(env, job, _stage(env, job))
    _post(env, "/rechecks", body, 202)
    return _snapshot(env)


def _worksheet(view, fmt="json"):
    params = _command(view)
    del params["operation_id"]
    return dict(params, format=fmt)


@pytest.mark.parametrize("env", ["sqlite", "postgres"], indirect=True)
def test_worksheet_private_projection_all_formats_and_unchanged_publication_gate(env, checked_table):
    import csv
    import io

    from tldw_Server_API.app.core.Workspaces.workspace_artifact_exports import (
        WorkspaceArtifactExportStateError,
        export_workspace_artifact_version,
    )

    view = checked_table
    first, second = view["occurrences"]
    _post(
        env,
        "/" + first["occurrence_id"] + "/decisions",
        dict(_command(view), action="flag", expected_review_version=0, reason="private deliberation"),
    )
    latest = _snapshot(env)
    card = env.db.workspace_store.get_workspace_artifact("real", "table")
    expected_ranges = [{"source_id": "s", "start": 20, "end": 23}]
    for fmt, mime in (("json", "application/json"), ("csv", "text/csv"), ("md", "text/markdown")):
        response = env.client.get(ROOT + "/worksheet", params=_worksheet(latest, fmt))
        assert response.status_code == 200, response.text
        assert response.headers["content-type"].split(";")[0] == mime
        assert response.headers["content-disposition"] == f'attachment; filename="claim-worksheet.{fmt}"'
        assert response.headers["cache-control"] == "private, no-store"
        assert response.headers["x-content-type-options"] == "nosniff"
        for private in (
            "private deliberation",
            "private model",
            "snippet",
            "actor",
            "reason",
            "provider",
            "policy_digest",
            "sources_json",
            "Observed output",
            env.media.row["uuid"],
        ):
            assert private not in response.text
        for value in (
            "draft",
            "current",
            "verified",
            "flag",
            "pending",
            first["occurrence_id"],
            second["occurrence_id"],
        ):
            assert value in response.text.lower()
        if fmt == "json":
            sheet = response.json()
            assert sheet["ledger_id"] == latest["ledger_id"] and sheet["run_id"] == latest["run_id"]
            assert sheet["artifact_version_id"] == VERSION and sheet["revision"] == latest["revision"]
            assert sheet["checked_units"] == sheet["expected_units"] == 2
            assert sheet["reviewed_units"] == 1 and sheet["worksheet_status"] == "draft"
            assert sheet["verdict"] == "grounded"
            one, two = sheet["occurrences"]
            assert one["unit_key"] == first["unit_key"] and one["unit_ordinal"] == 1
            assert one["claim_id"] == "data_table:row:1:c1" and one["claim_text"] == "Output: 13%"
            assert one["action"] == "flag" and one["machine_status"] == "verified"
            assert one["evidence"] == expected_ranges
            assert two["action"] == "pending" and two["unit_ordinal"] == 2
        elif fmt == "csv":
            records = list(csv.DictReader(io.StringIO(response.text)))
            assert [r["occurrence_id"] for r in records] == [first["occurrence_id"], second["occurrence_id"]]
            assert json.loads(records[0]["evidence"]) == expected_ranges
            assert all(r["worksheet_status"] == "draft" and r["run_id"] == latest["run_id"] for r in records)
        else:
            assert "Output: 13%" in response.text and VERSION in response.text
    assert latest == _snapshot(env) and len(env.calls) == 1
    assert env.db.workspace_store.get_workspace_artifact("real", "table") == card
    publication = env.client.post(ROOT.removesuffix("/ledger") + "/exports", json={"format": "json"})
    assert publication.status_code == 409 and publication.json()["detail"] == "workspace_artifact_not_accepted"
    with pytest.raises(WorkspaceArtifactExportStateError):
        export_workspace_artifact_version(dict(card, review_state="rejected"), export_format="json")


def test_worksheet_cannot_bootstrap_or_export_a_pending_run(env, worksheet_access):
    query = dict(QUERY, format="md", ledger_id=str(uuid4()), run_id=str(uuid4()), expected_ledger_revision=0)
    assert env.client.get(ROOT + "/worksheet", params=query).status_code == 404
    assert _snapshot(env)["state"] == "uninitialized"
    pending = _post(env, "", QUERY)
    query.update(ledger_id=pending["ledger_id"], expected_ledger_revision=pending["revision"])
    assert env.client.get(ROOT + "/worksheet", params=query).status_code == 409
    assert _snapshot(env)["state"] == "pending" and not env.calls


def test_worksheet_pins_head_and_requires_explicit_format(env, checked_table):
    view = checked_table
    params = _worksheet(view)
    for key in params:
        incomplete = params.copy()
        del incomplete[key]
        assert env.client.get(ROOT + "/worksheet", params=incomplete).status_code == 422
    for change in (
        {"include_reasons": "true"},
        {"format": "html"},
        {"expected_ledger_revision": -1},
        {"run_id": "invalid"},
    ):
        assert env.client.get(ROOT + "/worksheet", params=params | change).status_code == 422
    for change in ({"ledger_id": str(uuid4())}, {"run_id": str(uuid4())}, {"artifact_version_id": "other:v2"}):
        assert env.client.get(ROOT + "/worksheet", params=params | change).status_code == 409
    for row in view["occurrences"]:
        _post(
            env,
            "/" + row["occurrence_id"] + "/decisions",
            dict(_command(_snapshot(env)), action="approve", expected_review_version=0),
        )
    assert env.client.get(ROOT + "/worksheet", params=params).status_code == 409
    sheet = env.client.get(ROOT + "/worksheet", params=_worksheet(_snapshot(env))).json()
    assert sheet["worksheet_status"] == "reviewed" and sheet["reviewed_units"] == 2


def test_worksheet_refuses_wrong_owner_lost_access_and_stale_evidence(env, checked_table):
    params = _worksheet(checked_table)

    def denied(code, **kwargs):
        response = env.client.get(ROOT + "/worksheet", params=params, **kwargs)
        assert response.status_code == code, response.text
        assert "content-disposition" not in response.headers
        assert "13%" not in response.text and params["run_id"] not in response.text

    denied(412, headers={"X-TLDW-Expected-User-ID": "202"})
    env.user.id = 202
    denied(403)
    env.user.id = 101
    env.user.permissions.clear()
    denied(403)
    env.user.permissions.append("media.read")
    env.media.row["content"] += " corrected"
    denied(409)
    env.media.row["owner_user_id"] = 202
    denied(422)
    env.media.row = None
    denied(422)


@pytest.mark.parametrize(("change", "code"), [("drift", 409), ("lost", 422), ("decision", 409), ("permission", 403)])
def test_worksheet_revalidates_after_rendering_before_sending(env, checked_table, monkeypatch, change, code):
    from tldw_Server_API.app.core.Workspaces import claim_worksheet

    view = checked_table
    render = claim_worksheet.render

    def raced(*args, **kwargs):
        result = render(*args, **kwargs)
        if change == "lost":
            env.media.row = None
        elif change == "drift":
            env.media.row["version"] += 1
        elif change == "permission":
            env.allowed = False
        else:
            _post(
                env,
                "/" + view["occurrences"][0]["occurrence_id"] + "/decisions",
                dict(_command(view), action="approve", expected_review_version=0),
            )
        return result

    monkeypatch.setattr(claim_worksheet, "render", raced)
    response = env.client.get(ROOT + "/worksheet", params=_worksheet(view, "csv"))
    assert response.status_code == code
    assert "content-disposition" not in response.headers and "13%" not in response.text


@pytest.mark.parametrize("quotes", [True, False])
def test_a_verified_row_needs_a_passage_the_judge_quoted(monkeypatch, quotes):
    """Run the real engine on a finding far into the document. Only the model's reply is replaced."""
    from tldw_Server_API.app.core.RAG.rag_service.types import Document
    from tldw_Server_API.app.core.Research_Workspace.artifact_generation import _table_units
    from tldw_Server_API.tests.Research_Workspace.test_claim_review_store import _inputs

    filler = " ".join(f"Room {i} has a canteen." for i in range(60))
    doc = Document(id="media:7", content=f"{filler} Output rose a lot.", metadata={})
    shown = []

    def judge(endpoint, data, prompt, *args, **kwargs):
        excerpt = prompt.split("EVIDENCE:\n", 1)[1]
        shown.append(excerpt)
        cited = [{"doc_id": doc.id, "snippet": "Output rose a lot."}] if quotes else []
        return json.dumps({"label": "supported", "confidence": 0.95, "rationale": "x", "evidence": cited})

    monkeypatch.setattr(verifier, "_default_analyze_fn", judge)
    units = _table_units("| Finding |\n| --- |\n| Output rose a lot |")
    (finding,) = asyncio.run(
        claim_evidence.check(units, claim_evidence.Evidence(_inputs(), {"s": doc}, "test", None))
    )
    assert "Output rose a lot." in shown[0]
    assert finding.status == "verified"
    assert [doc.content[ref.start : ref.end] for ref in finding.evidence] == (["Output rose a lot."] if quotes else [])
