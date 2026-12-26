"""Owner routes for private comparisons, with a native library, real Jobs leases and a stubbed model (ADR-360)."""

import asyncio
import json
import re
import shutil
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
from tldw_Server_API.app.core.Research_Workspace import comparison_evidence as evidence
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import (
    migrated_runtime,  # noqa: F401 -- pytest fixture
)
from tldw_Server_API.tests.Research_Workspace.test_claim_review_store import _scope
from tldw_Server_API.tests.Research_Workspace.test_comparison_evidence import SCOPE, STATED, _item, _reply, _verdict

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]

ROOT = "/api/v1/workspaces/real/comparisons"
JOB_TYPE = "research_workspace.comparison"
IDS = ["left", "right"]
QUESTION = "How did output change?"
SECRET = "SECRET-PASSAGE"
RATIONALE = "SECRET-RATIONALE"


class Media:
    """Live documents the owner may read. Any other lookup would fail the test."""

    def __init__(self):
        words = {1: "increase", 2: "decrease", 3: "decrease"}
        self.rows = {
            n: {"id": n, "uuid": str(uuid4()), "version": 1, "content": f"Output {word}. {SECRET}-{n}.{STATED}"}
            for n, word in words.items()
        }

    def get_media_by_id(self, media_id, *, include_deleted, include_trash):
        assert not include_deleted and not include_trash
        return self.rows.get(media_id)


class Model:
    """Finds one position in each document, then supports every check by quoting the whole excerpt."""

    def __init__(self):
        self.calls = 0

    def __call__(self, endpoint, data, prompt, key, system, *args, **kwargs):
        self.calls += 1
        if system == evidence._SYSTEM:
            text = json.loads(prompt)["excerpt"]
            return _reply(_item("increase" if "increase" in text else "decrease"))
        parts = re.split(r"(?:^|\n\n)\[doc:([^]]+)\] ", prompt.split("EVIDENCE:\n", 1)[1])[1:]
        cited = [
            {"doc_id": key, "snippet": text.removesuffix("...")}
            for key, text in zip(parts[::2], parts[1::2], strict=True)
        ]
        return json.dumps({**_verdict("supported", *cited), "rationale": RATIONALE})


@pytest.fixture(scope="session")
def empty_library(tmp_path_factory):
    """Building the schema takes longer than most of these tests, so build it once and copy the file."""
    path = tmp_path_factory.mktemp("library") / "lib.db"
    with _scope():
        CharactersRAGDB(path, "101").close_all_connections()
    return path


@pytest.fixture
def env(request, tmp_path, monkeypatch, empty_library):
    monkeypatch.setenv("RESEARCH_WORKSPACE_COMPARISONS_ENABLED", "true")
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)  # As in production: one operation for each request.
    app.include_router(workspaces.router, prefix="/api/v1/workspaces")
    jobs = JobManager(tmp_path / "jobs.db", backend="sqlite", enforce_leases=True)
    actor = SimpleNamespace(id=101, user_id=101, roles=[], permissions=["media.read"])
    media, model = Media(), Model()
    monkeypatch.setattr(verifier, "_default_analyze_fn", model)
    with _scope():
        postgres = getattr(request, "param", None) == "postgres"
        backend = request.getfixturevalue("migrated_runtime").backend if postgres else None
        db = CharactersRAGDB(shutil.copy(empty_library, tmp_path / "lib.db"), "101", backend=backend)
        try:
            native = db.workspace_store
            native.upsert_workspace("real", "Research")
            for number, key in enumerate([*IDS, "third"], 1):
                native.add_workspace_source("real", {"id": key, "media_id": number, "selected": key in IDS})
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
                yield SimpleNamespace(
                    client=client, db=db, jobs=jobs, user=actor, media=media, model=model, native=native
                )
        finally:
            db.close_all_connections()


def call(env, method, path="", expected=200, **options):
    response = env.client.request(method, ROOT + path, **options)
    assert response.status_code == expected, response.text
    body = response.json()
    # FastAPI answers a malformed request itself, and browsers do not cache that answer.
    assert isinstance(body.get("detail"), list) or response.headers["cache-control"] == "private, no-store"
    return body


def command(env, ids=IDS, **changes):
    preview = call(env, "POST", "/preflight", json={"source_ids": ids})
    fields = {
        "source_ids": ids,
        "question": QUESTION,
        "scope": dict(vars(SCOPE)),
        "operation_id": str(uuid4()),
        "selection_fingerprint": preview["selection_fingerprint"],
    }
    return {**fields, **changes}


def target(view):
    return {"comparison_id": view["comparison_id"], "expected_revision": view["revision"]}


def acquire(env):
    return env.jobs.acquire_next_job(
        domain="research_workspace", queue="default", job_type=JOB_TYPE, worker_id="worker", lease_seconds=180
    )


def execute(env, job):
    from tldw_Server_API.app.core.Research_Workspace.comparison_jobs import execute

    return asyncio.run(execute(job, env.jobs, env.db, env.media))


def complete(env, job, result):
    assert env.jobs.complete_job(
        job["id"],
        result=result,
        worker_id="worker",
        lease_id=job["lease_id"],
        expected_uuid=job["uuid"],
        completion_token=job["lease_id"],
        enforce=True,
    )


def reconcile(env, job):
    from tldw_Server_API.app.core.Research_Workspace.comparison_jobs import reconcile

    return reconcile(job, env.jobs, env.db, env.media)


def run(env, **changes):
    """Request, execute and install one comparison, then open it."""
    asked = call(env, "POST", expected=202, json=command(env, **changes))
    job = acquire(env)
    complete(env, job, execute(env, job))
    assert reconcile(env, job)
    return opened(env, asked)


def opened(env, view):
    return call(env, "GET", "/" + view["comparison_id"])


def state(env, operation_id):
    return call(env, "GET", "/operations/" + operation_id)["state"]


def edit(env, view, expected=200, **fields):
    body = {"operation_id": str(uuid4()), "reason": "Checked by hand.", **fields}
    path = f"/{view['comparison_id']}/edits"
    return call(env, "POST", path, expected, json={"expected_revision": view["revision"], "edit": body})


def queued(env):
    return env.jobs.list_jobs(domain="research_workspace", job_type=JOB_TYPE)


# Access


def test_only_the_signed_in_owner_with_media_access_gets_in(env):
    routes = [("GET", "", {}), ("POST", "/preflight", {"json": {"source_ids": IDS}}), ("GET", f"/{uuid4()}", {})]

    def refused(code, **options):
        for method, path, extra in routes:
            response = env.client.request(method, ROOT + path, **extra, **options)
            assert response.status_code == code, (method, path, response.text)

    refused(412, headers={"X-TLDW-Expected-User-ID": "202"})
    env.user.id = 202
    refused(403)
    env.user.id = 101
    env.user.permissions.clear()
    refused(403)

    def unauthorized():
        raise HTTPException(status_code=401)

    env.client.app.dependency_overrides[auth_deps.get_auth_principal] = unauthorized
    refused(401)
    assert not env.model.calls and not queued(env)


def test_the_service_is_off_unless_it_is_switched_on(env, monkeypatch):
    body = command(env)
    monkeypatch.delenv("RESEARCH_WORKSPACE_COMPARISONS_ENABLED")
    for method, path, extra in (("GET", "", {}), ("POST", "", {"json": body}), ("GET", f"/{uuid4()}", {})):
        call(env, method, path, 404, **extra)
    assert not queued(env)


def test_missing_and_foreign_comparisons_look_the_same(env):
    unknown = str(uuid4())
    env.native.upsert_workspace("other", "Other")
    view = run(env)
    elsewhere = env.client.get(f"/api/v1/workspaces/other/comparisons/{view['comparison_id']}")
    missing = env.client.get(f"{ROOT}/{unknown}")
    assert (elsewhere.status_code, elsewhere.json()) == (missing.status_code, missing.json())
    assert missing.status_code == 404
    call(env, "GET", f"/operations/{unknown}", 404)
    call(env, "GET", "/not-an-id", 422)


# Preview


def test_a_preview_explains_the_selection_without_a_model(env, monkeypatch):
    env.media.rows[2]["content"] = " "
    preview = call(env, "POST", "/preflight", json={"source_ids": IDS})
    assert preview["coverage"] == [
        {"source_id": "left", "state": "usable", "truncated": False},
        {"source_id": "right", "state": "empty", "truncated": False},
    ]
    assert preview["can_run"] is False
    env.media.rows[2]["content"] = "Output decrease." + STATED
    monkeypatch.setattr(evidence, "WINDOW", 40)
    monkeypatch.setattr(evidence, "OVERLAP", 10)
    monkeypatch.setattr(evidence, "MAX_WINDOWS", 2)
    preview = call(env, "POST", "/preflight", json={"source_ids": IDS})
    assert preview["can_run"] and [c["truncated"] for c in preview["coverage"]] == [True, True]
    # 120 findings with a check of each and of its nine details, then at most 500 pairs.
    assert preview["model_calls"] == {"reading": 4, "checking_at_most": 120 * 10 + 500}
    assert SECRET not in json.dumps(preview) and not env.model.calls and not queued(env)


@pytest.mark.parametrize("ids", [["left", "third"], ["left", "unknown"]])
def test_unselected_and_unknown_sources_are_refused_alike(env, ids):
    assert call(env, "POST", "/preflight", 404, json={"source_ids": ids}) == {"detail": "Comparison unavailable"}


@pytest.mark.parametrize(
    "body", [{"source_ids": []}, {"source_ids": ["left", "left"]}, {"source_ids": IDS, "owner": "202"}, {}]
)
def test_malformed_previews_are_refused(env, body):
    call(env, "POST", "/preflight", 422, json=body)


# Admission


def test_exact_comparison_admission(env):
    body = command(env)
    first = call(env, "POST", expected=202, json=body)
    assert first["state"] == "queued"
    assert call(env, "POST", expected=202, json=body) == first
    call(env, "POST", expected=409, json=body | {"question": "Different?"})
    (job,) = queued(env)
    assert job["uuid"] == first["job_uuid"]
    assert job["payload"] == {"comparison_id": first["comparison_id"], "operation_id": body["operation_id"]}
    assert state(env, body["operation_id"]) == "queued"
    acquire(env)
    assert state(env, body["operation_id"]) == "running"


@pytest.mark.parametrize(
    "changes",
    [
        {"question": " "},
        {"question": "x" * 1001},
        {"scope": {"color": "red"}},
        {"scope": {"population": "x" * 201}},
        {"operation_id": "1"},
        {"model": "other"},
        {"positions": []},
    ],
)
def test_malformed_requests_are_refused(env, changes):
    call(env, "POST", expected=422, json=command(env, **changes))
    assert not queued(env) and call(env, "GET")["comparisons"] == []


def test_a_changed_or_insufficient_selection_is_refused(env):
    body = command(env)
    env.media.rows[2]["content"] += " Revised."
    call(env, "POST", expected=409, json=body)
    env.media.rows[2]["content"] = env.media.rows[1]["content"]
    call(env, "POST", expected=422, json=command(env))
    assert not queued(env) and call(env, "GET")["comparisons"] == []


def test_a_request_that_was_not_admitted_can_be_retried(env, monkeypatch):
    body = command(env)
    for error, code in ((ValueError("quota: internal details"), 429), (OSError("private path"), 503)):
        with monkeypatch.context() as patch:

            def reject(asked, error=error):
                raise error

            patch.setattr(env.jobs, "admit_idempotent_operation", reject)
            refused = call(env, "POST", expected=code, json=body)
            assert "internal" not in str(refused) and "private" not in str(refused)
    assert call(env, "GET")["comparisons"] == []
    assert call(env, "POST", expected=202, json=body)["state"] == "queued"
    assert len(call(env, "GET")["comparisons"]) == 1


def test_nothing_is_queued_when_jobs_cannot_prove_an_attempt(env, monkeypatch):
    monkeypatch.setattr(env.jobs, "should_enforce_leases", lambda: False)
    refused = env.client.post(ROOT, json=command(env))
    assert refused.status_code == 503 and not queued(env)


def test_a_lost_response_never_admits_a_second_job(env, monkeypatch):
    body, store = command(env), type(env.native.comparisons)
    with monkeypatch.context() as patch:

        def crash(*args):
            raise RuntimeError("lost binding")

        patch.setattr(store, "bind", crash)
        with pytest.raises(RuntimeError, match="lost binding"):
            env.client.post(ROOT, json=body)
    job = acquire(env)
    complete(env, job, execute(env, job))
    retried = call(env, "POST", expected=202, json=body)
    assert (retried["job_uuid"], retried["state"]) == (job["uuid"], "installed")
    assert len(queued(env)) == 1


def test_an_unadmitted_request_cannot_start_after_the_version_moved(env, monkeypatch):
    view = run(env)
    body = command(env, target=target(view))
    with monkeypatch.context() as patch:

        def unavailable(asked):
            raise OSError("Jobs unavailable")

        patch.setattr(env.jobs, "admit_idempotent_operation", unavailable)
        call(env, "POST", expected=503, json=body)
    edit(env, view, kind="dismiss", group_id=view["groups"][0]["id"])
    call(env, "POST", expected=409, json=body)
    assert len(queued(env)) == 1


# Reading


@pytest.mark.parametrize("env", ["sqlite", "postgres"], indirect=True)
def test_an_installed_comparison_shows_both_positions_with_live_quotes(env):
    view = run(env)
    assert (view["state"], view["revision"], view["question"], view["source_ids"]) == ("current", 1, QUESTION, IDS)
    assert [p["source_id"] for p in view["positions"]] == IDS
    left = view["positions"][0]
    assert left["direction"] == "increase" and left["status"] == "verified"
    assert SECRET + "-1" in left["passages"][0]["snippet"]
    assert left["scope"]["setting"] == {"value": SCOPE.setting, "unknown_because": None, "passages": []}
    population = left["scope"]["population"]
    assert population["value"] == SCOPE.population and SCOPE.population in population["passages"][0]["snippet"]
    (relation,) = view["relations"]
    assert (relation["label"], relation["machine_label"]) == ("direct_conflict", "direct_conflict")
    assert [s["state"] for s in view["searches"]] == ["found", "found"]
    assert view["groups"][0]["position_ids"] == [p["id"] for p in view["positions"]]
    for private in (RATIONALE, "provider", "policy_digest", "content_digest", env.media.rows[1]["uuid"]):
        assert private not in json.dumps(view)
    calls = env.model.calls
    assert opened(env, view) == view and env.model.calls == calls and len(queued(env)) == 1


@pytest.mark.parametrize("change", ["content", "version", "revoked", "trashed", "unselected"])
def test_a_changed_source_hides_everything_taken_from_it(env, change):
    view = run(env)
    if change == "content":
        env.media.rows[2]["content"] += " Revised."
    elif change == "version":
        env.media.rows[2]["version"] = 2
    elif change == "revoked":
        env.media.rows[2]["owner_user_id"] = 202
    elif change == "trashed":
        env.media.rows.pop(2)
    else:
        env.native.update_workspace_source_selection("real", selected_ids=["left"])
    stale = opened(env, view)
    assert stale["state"] == "stale" and stale["question"] == QUESTION and stale["source_ids"] == IDS
    assert set(stale) == {"comparison_id", "revision", "state", "question", "scope", "source_ids"}
    code = 404 if change == "unselected" else 409
    assert SECRET not in env.client.get(f"{ROOT}/{view['comparison_id']}/history").text
    call(env, "GET", f"/{view['comparison_id']}/history", code)
    edit(env, view, code, kind="dismiss", group_id=view["groups"][0]["id"])


def test_a_new_policy_keeps_the_comparison_and_marks_it(env, monkeypatch):
    view = run(env)
    monkeypatch.setattr(evidence, "_claims_local_nli_enabled", lambda: True)
    later = opened(env, view)
    assert later["state"] == "outdated" and later["positions"] == view["positions"]


def test_the_list_pages_over_what_the_owner_asked(env):
    views = [run(env, question=f"Question {n}?") for n in range(3)]
    listed = call(env, "GET", params={"limit": 2})
    assert [c["question"] for c in listed["comparisons"]] == ["Question 2?", "Question 1?"] and listed["has_more"]
    rest = call(env, "GET", params={"limit": 2, "offset": 2})
    assert [c["comparison_id"] for c in rest["comparisons"]] == [views[0]["comparison_id"]] and not rest["has_more"]
    assert rest["comparisons"][0]["source_count"] == 2 and rest["comparisons"][0]["state"] == "ready"
    assert SECRET not in json.dumps([listed, rest]) and "increase" not in json.dumps([listed, rest])
    call(env, "GET", expected=422, params={"limit": 1000})


# Corrections


@pytest.mark.parametrize("env", ["sqlite", "postgres"], indirect=True)
def test_corrections_stay_beside_the_machine_result_and_can_be_undone(env):
    view = run(env)
    pair = view["relations"][0]["position_ids"]
    change = {"kind": "relabel", "position_ids": pair, "label": "context_difference", "operation_id": str(uuid4())}
    receipt = edit(env, view, **change)
    assert receipt["revision"] == 2 and edit(env, view, **change) == receipt
    edit(env, view, 409, **{**change, "operation_id": str(uuid4())})
    now = opened(env, view)
    assert (now["relations"][0]["label"], now["relations"][0]["machine_label"]) == (
        "context_difference",
        "direct_conflict",
    )
    edit(env, now, kind="split", group_id=now["groups"][0]["id"], parts=[[pair[0]], [pair[1]]])
    now = opened(env, view)
    assert len(now["groups"]) == 2
    edit(env, now, kind="undo", event_id=now["undo_event_id"])
    call(
        env,
        "POST",
        f"/{view['comparison_id']}/edits",
        json={
            "expected_revision": 4,
            "edit": {"kind": "settlement_note", "text": "A larger trial.", "operation_id": str(uuid4())},
        },
    )
    now = opened(env, view)
    assert len(now["groups"]) == 1 and now["note"] == {"text": "A larger trial.", "actor": "101"}
    events = call(env, "GET", f"/{view['comparison_id']}/history")["events"]
    assert [e["kind"] for e in events] == ["install", "relabel", "split", "undo", "settlement_note"]
    page = call(env, "GET", f"/{view['comparison_id']}/history", params={"after": 3})["events"]
    assert [e["revision"] for e in page] == [4, 5]


@pytest.mark.parametrize(
    "fields",
    [
        {"kind": "approve"},
        {"kind": "dismiss", "group_id": "missing"},
        {"kind": "relabel", "position_ids": ["a", "b"], "label": "proven"},
        {"kind": "dismiss", "group_id": "missing", "actor": "202"},
        {"kind": "dismiss", "group_id": "missing", "reason": " "},
    ],
)
def test_invalid_corrections_change_nothing(env, fields):
    view = run(env)
    edit(env, view, 422, **fields)
    assert opened(env, view) == view


# Running again, canceling and deleting


def test_the_earlier_version_stays_readable_while_a_new_run_is_pending(env):
    view = run(env)
    body = command(env, target=target(view))
    call(env, "POST", expected=202, json=body)
    assert opened(env, view) == view
    call(env, "POST", expected=409, json=command(env, target={**target(view), "expected_revision": 9}))
    assert call(env, "DELETE", "/operations/" + body["operation_id"])["state"] == "canceled"
    assert call(env, "DELETE", "/operations/" + body["operation_id"])["state"] == "canceled"
    assert acquire(env) is None and opened(env, view) == view
    call(env, "DELETE", f"/operations/{uuid4()}", 404)


def test_an_installed_run_can_no_longer_be_canceled(env):
    body = command(env)
    call(env, "POST", expected=202, json=body)
    job = acquire(env)
    complete(env, job, execute(env, job))
    assert reconcile(env, job)
    assert call(env, "DELETE", "/operations/" + body["operation_id"])["state"] == "installed"


@pytest.mark.parametrize("env", ["sqlite", "postgres"], indirect=True)
def test_deleting_removes_everything_private_and_stops_the_pending_run(env):
    view = run(env)
    first = command(env, target=target(view))
    call(env, "POST", expected=202, json=first)
    path, operation = f"/{view['comparison_id']}", str(uuid4())
    call(env, "DELETE", path, 409, params={"expected_revision": 9, "operation_id": operation})
    where = {"expected_revision": view["revision"], "operation_id": operation}
    gone = call(env, "DELETE", path, params=where)
    assert gone == {"comparison_id": view["comparison_id"], "state": "deleted"}
    assert call(env, "DELETE", path, params=where) == gone
    call(env, "DELETE", path, 404, params={**where, "operation_id": str(uuid4())})
    call(env, "GET", path, 404)
    call(env, "GET", "/operations/" + first["operation_id"], 404)
    call(env, "POST", expected=404, json=first)
    assert call(env, "GET")["comparisons"] == [] and acquire(env) is None
    with env.db.transaction() as conn:
        rows = [
            dict(row)
            for name in ("heads", "operations", "runs", "versions", "candidates")
            for row in conn.execute(f"SELECT * FROM workspace_comparison_{name}").fetchall()  # nosec B608 -- constant.
        ]
    assert len(rows) == 4 and QUESTION not in str(rows) and "increase" not in str(rows)


def test_what_remains_of_a_deleted_comparison_goes_after_a_day(env):
    view = run(env)
    where = {"expected_revision": view["revision"], "operation_id": str(uuid4())}
    call(env, "DELETE", "/" + view["comparison_id"], params=where)
    with env.db.transaction() as conn:
        conn.execute("UPDATE workspace_comparison_heads SET deleted_at='2026-01-01T00:00:00+00:00'")
    fresh = run(env)
    with env.db.transaction() as conn:
        heads = conn.execute("SELECT comparison_id FROM workspace_comparison_heads").fetchall()
    assert [head["comparison_id"] for head in heads] == [fresh["comparison_id"]]


def test_a_comparison_closed_by_a_restore_can_be_run_again_with_its_note(env):
    view = run(env)
    note = {"kind": "settlement_note", "text": "A larger trial.", "operation_id": str(uuid4())}
    call(env, "POST", f"/{view['comparison_id']}/edits", json={"expected_revision": 1, "edit": note})
    with env.db.transaction() as conn:
        conn.execute("UPDATE workspace_comparison_heads SET run_id=NULL, revision=1000")
    closed = opened(env, view)
    assert (closed["state"], closed["revision"], closed["question"]) == ("closed", 1000, QUESTION)
    assert "positions" not in closed and "note" not in closed
    again = run(env, target=target(closed))
    assert (again["state"], again["revision"], again["comparison_id"]) == ("current", 1001, view["comparison_id"])
    assert again["note"]["text"] == "A larger trial."
