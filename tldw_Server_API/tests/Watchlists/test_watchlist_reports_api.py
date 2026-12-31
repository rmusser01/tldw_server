from __future__ import annotations

import json
from importlib import import_module

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.services.outputs_service import _resolve_output_path_for_user


pytestmark = pytest.mark.unit


@pytest.fixture()
def client_with_user(monkeypatch, tmp_path):
    async def override_user():
        return User(id=888, username="watchlist-reports", email=None, is_active=True)

    base_dir = tmp_path / "watchlist_reports_user_dbs"
    base_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")
    monkeypatch.setenv("TEST_MODE", "1")

    mod = import_module("tldw_Server_API.app.main")
    app = getattr(mod, "app")
    app.dependency_overrides[get_request_user] = override_user
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


@pytest.fixture()
def client_with_mutable_user(monkeypatch, tmp_path):
    user_state = {"id": 888}

    async def override_user():
        user_id = int(user_state["id"])
        return User(id=user_id, username=f"watchlist-reports-{user_id}", email=None, is_active=True)

    base_dir = tmp_path / "watchlist_reports_mutable_user_dbs"
    base_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")
    monkeypatch.setenv("TEST_MODE", "1")

    mod = import_module("tldw_Server_API.app.main")
    app = getattr(mod, "app")
    app.dependency_overrides[get_request_user] = override_user
    with TestClient(app) as client:
        yield client, user_state
    app.dependency_overrides.clear()


def _create_watchlist(client: TestClient, *, domain: str = "cti_osint") -> dict:
    response = client.post(
        "/api/v1/watchlists",
        json={
            "name": f"Stage 5B {domain}",
            "description": "Stage 5B report evidence test",
            "objective": "Track defensible report evidence",
            "domain": domain,
            "priority": "critical",
            "tags": ["stage5b"],
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def _create_source(client: TestClient, *, label: str, watchlist_id: int) -> dict:
    response = client.post(
        "/api/v1/watchlists/sources",
        json={
            "name": f"{label} feed",
            "url": f"https://{label}.example/rss.xml",
            "source_type": "rss",
            "watchlist_id": watchlist_id,
            "tags": ["cti", label],
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def _create_job(client: TestClient, *, watchlist_id: int, source_ids: list[int]) -> dict:
    response = client.post(
        "/api/v1/watchlists/jobs",
        json={
            "name": "Stage 5B monitor",
            "description": "Report evidence monitor",
            "scope": {"sources": source_ids},
            "active": True,
            "watchlist_id": watchlist_id,
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def _seed_report_case(client: TestClient) -> dict:
    watchlist = _create_watchlist(client)
    source_a = _create_source(client, label="vendor", watchlist_id=int(watchlist["id"]))
    source_b = _create_source(client, label="local-news", watchlist_id=int(watchlist["id"]))
    job = _create_job(
        client,
        watchlist_id=int(watchlist["id"]),
        source_ids=[int(source_a["id"]), int(source_b["id"])],
    )

    db = WatchlistsDatabase.for_user(888)
    run = db.create_run(int(job["id"]), status="finished")
    item_a = db.record_scraped_item(
        run_id=int(run.id),
        job_id=int(job["id"]),
        source_id=int(source_a["id"]),
        media_id=None,
        media_uuid=None,
        url="https://vendor.example/cve-2026-1234",
        title="Vendor advisory for CVE-2026-1234",
        summary="Active exploitation observed against hospitals.",
        content="Active exploitation details and mitigation guidance.",
        published_at="2026-05-15T10:00:00+00:00",
        tags=["cve", "ransomware"],
        status="ingested",
    )
    item_b = db.record_scraped_item(
        run_id=int(run.id),
        job_id=int(job["id"]),
        source_id=int(source_b["id"]),
        media_id=None,
        media_uuid=None,
        url="https://local-news.example/hospital-ransomware",
        title="Local hospital ransomware disruption",
        summary="Regional reporting confirms operational disruption.",
        content="Local reporting with incident timeline.",
        published_at="2026-05-15T11:00:00+00:00",
        tags=["healthcare"],
        status="ingested",
    )
    item_excluded = db.record_scraped_item(
        run_id=int(run.id),
        job_id=int(job["id"]),
        source_id=int(source_a["id"]),
        media_id=None,
        media_uuid=None,
        url="https://vendor.example/background",
        title="Background item",
        summary="Background item not queued for this report.",
        content="Background content.",
        published_at="2026-05-14T10:00:00+00:00",
        tags=["background"],
        status="ingested",
    )
    db.update_item_flags(int(item_a.id), reviewed=True, queued_for_briefing=True)
    db.update_item_flags(int(item_b.id), reviewed=True, queued_for_briefing=True)
    db.update_item_flags(int(item_excluded.id), reviewed=False, queued_for_briefing=False)

    rule = db.create_content_alert_rule(
        watchlist_id=int(watchlist["id"]),
        name="Active exploitation",
        rule_kind="descriptor",
        match_mode="contains",
        pattern="active exploitation",
        severity="critical",
    )
    alert = db.create_content_alert(
        watchlist_id=int(watchlist["id"]),
        rule_id=int(rule.id),
        item_id=int(item_a.id),
        run_id=int(run.id),
        job_id=int(job["id"]),
        source_id=int(source_a["id"]),
        severity="critical",
        title="Active exploitation observed",
        snippet="Active exploitation observed against hospitals.",
        matched_text="active exploitation",
        evidence={"url": "https://vendor.example/cve-2026-1234"},
        dedupe_key=f"stage5b:{item_a.id}",
    )

    return {
        "watchlist": watchlist,
        "job": job,
        "run_id": int(run.id),
        "included_item_ids": [int(item_a.id), int(item_b.id)],
        "excluded_item_id": int(item_excluded.id),
        "alert_id": int(alert.id),
    }


@pytest.mark.parametrize("failure", ["sidecar-write", "metadata-registration"])
def test_same_second_report_sidecars_keep_their_own_evidence(client_with_user, monkeypatch, failure):
    from datetime import datetime
    from types import SimpleNamespace
    from unittest.mock import Mock

    from tldw_Server_API.app.api.v1.endpoints import watchlists
    from tldw_Server_API.app.services import outputs_service

    client = client_with_user
    seeded = _seed_report_case(client)
    clock = Mock(wraps=datetime)
    clock.utcnow.return_value = datetime(2026, 5, 4, 12, 34, 56)
    monkeypatch.setattr(watchlists, "datetime", clock)
    output_ids = []
    paths = []
    evidence = []
    media_metadata = []

    def ingest(**kwargs):
        media_metadata.append(json.loads(kwargs["safe_metadata"]))
        return len(media_metadata), "media-item", "ok"

    monkeypatch.setattr(
        outputs_service, "get_media_repository", lambda db: SimpleNamespace(add_media_with_keywords=ingest)
    )
    for item_id in seeded["included_item_ids"]:
        response = client.post(
            "/api/v1/watchlists/outputs",
            json={
                "run_id": seeded["run_id"],
                "item_ids": [item_id],
                "title": "Field evidence",
                "format": "md",
                "report_preset": "general_research",
                "retention_seconds": 0,
                "ingest_to_media_db": True,
            },
        )
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["storage_path"] == media_metadata[-1]["storage_path"]
        output_ids.append(data["id"])
        paths.append(data["metadata"]["report_snapshot_path"])
        report = client.get(f"/api/v1/watchlists/outputs/{data['id']}/evidence")
        assert report.status_code == 200
        evidence.append(report.json())
    assert paths[0] != paths[1]
    downloads = [client.get(f"/api/v1/watchlists/outputs/{oid}/download").content for oid in output_ids]
    assert downloads[0] != downloads[1]
    assert [batch["snapshot"]["included_items"][0]["id"] for batch in evidence] == seeded["included_item_ids"]
    directory = _resolve_output_path_for_user(888, paths[0]).parent
    before = {file.name: file.read_bytes() for file in directory.iterdir()}

    async def interrupt_snapshot(user_id, filename, snapshot):
        _resolve_output_path_for_user(user_id, filename).write_bytes(b"partial evidence")
        raise OSError("interrupted report snapshot")

    def reject_metadata(*args, **kwargs):
        from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError

        raise DatabaseError("simulated database failure")

    if failure == "sidecar-write":
        monkeypatch.setattr(watchlists, "_write_report_snapshot_for_user", interrupt_snapshot)
    else:
        monkeypatch.setattr(CollectionsDatabase, "update_output_artifact_metadata", reject_metadata)
    failed = client.post(
        "/api/v1/watchlists/outputs",
        json={
            "run_id": seeded["run_id"],
            "item_ids": seeded["included_item_ids"],
            "title": "Field evidence",
            "format": "md",
        },
    )
    assert failed.status_code == 500
    assert CollectionsDatabase.for_user(888).list_output_artifacts()[1] == len(output_ids)
    assert {file.name: file.read_bytes() for file in directory.iterdir()} == before
    for output_id, snapshot in zip(output_ids, evidence, strict=True):
        assert client.get(f"/api/v1/watchlists/outputs/{output_id}/evidence").json() == snapshot


def test_overlapping_output_requests_for_one_run_get_distinct_versions(client_with_user, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from tldw_Server_API.app.api.v1.endpoints import watchlists

    seed = _seed_report_case(client_with_user)
    # Initialize the dependency databases and verify rejected input consumes no number.
    invalid = client_with_user.post(
        "/api/v1/watchlists/outputs", json={"run_id": seed["run_id"], "template_version": 1}
    )
    assert invalid.status_code == 400
    render = watchlists._render_default_markdown
    both_rendering = Barrier(2)

    def overlapping_render(*args, **kwargs):
        both_rendering.wait(timeout=10)
        return render(*args, **kwargs)

    def publish(_):
        # Each connection owns an event loop; the fixture runs the single app lifespan.
        client = TestClient(client_with_user.app)
        try:
            result = client.post("/api/v1/watchlists/outputs", json={"run_id": seed["run_id"], "format": "md"})
            assert result.status_code == 200, result.text
            return result.json()
        finally:
            client.close()

    monkeypatch.setattr(watchlists, "_render_default_markdown", overlapping_render)
    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(publish, range(2)))
    assert sorted(o["metadata"]["version"] for o in outputs) == [1, 2]
    assert all(o["title"].endswith(f"-Output-{o['metadata']['version']}") for o in outputs)
    assert len({o["id"] for o in outputs}) == 2


def test_create_output_persists_immutable_report_evidence_and_readiness_endpoints(client_with_user):
    client = client_with_user
    seeded = _seed_report_case(client)

    created = client.post(
        "/api/v1/watchlists/outputs",
        json={
            "run_id": seeded["run_id"],
            "item_ids": seeded["included_item_ids"],
            "title": "CTI evidence report",
            "format": "md",
            "report_preset": "cti_osint",
            "retention_seconds": 0,
        },
    )
    assert created.status_code == 200, created.text
    output = created.json()
    output_id = int(output["id"])
    metadata = output["metadata"]

    assert metadata["report_preset"] == "cti_osint"
    assert metadata["report_schema_version"] == 1
    assert metadata["report_snapshot_path"].endswith(".json")
    assert metadata["report_readiness"]["state"] == "ready"
    assert metadata["included_item_count"] == 2
    assert metadata["excluded_item_count"] == 1
    assert metadata["source_count"] == 2
    assert metadata["alert_count"] == 1
    assert metadata["weak_evidence_warning_count"] == 0

    evidence = client.get(f"/api/v1/watchlists/outputs/{output_id}/evidence")
    assert evidence.status_code == 200, evidence.text
    payload = evidence.json()
    assert payload["immutable_snapshot"] is True
    assert payload["output_id"] == output_id
    assert payload["snapshot"]["output_id"] == output_id
    assert payload["snapshot"]["included_count"] == 2
    assert payload["snapshot"]["excluded_count"] == 1
    assert payload["snapshot"]["alert_count"] == 1
    assert payload["snapshot"]["included_items"][0]["alerts"][0]["id"] == seeded["alert_id"]
    assert payload["snapshot"]["excluded_items"][0]["id"] == seeded["excluded_item_id"]
    assert payload["snapshot"]["excluded_items"][0]["reason"] == "not_queued_for_report"

    readiness = client.get(f"/api/v1/watchlists/outputs/{output_id}/readiness")
    assert readiness.status_code == 200, readiness.text
    assert readiness.json()["state"] == "ready"

    downloaded = client.get(f"/api/v1/watchlists/outputs/{output_id}/download")
    assert downloaded.status_code == 200, downloaded.text
    assert "CTI evidence report" in downloaded.text
    snapshot = payload["snapshot"]
    citations = [item["url"] for item in snapshot["included_items"]]
    assert set(citations) == {"https://vendor.example/cve-2026-1234", "https://local-news.example/hospital-ransomware"}
    for url in citations:
        assert f"]({url})" in downloaded.text
    assert snapshot["excluded_items"][0]["url"] not in downloaded.text


def test_reusing_evidence_preserves_membership_but_captures_new_review_state(client_with_user):
    """A fresh revision cannot change the original snapshot, export, or included links."""
    client = client_with_user
    seeded = _seed_report_case(client)
    path = "/api/v1/watchlists/outputs"
    body = {"run_id": seeded["run_id"], "item_ids": seeded["included_item_ids"], "format": "md"}
    first = client.post(path, json=body)
    assert first.status_code == 200, first.text
    original = f"{path}/{first.json()['id']}"
    snapshot = client.get(f"{original}/evidence").json()["snapshot"]
    export = client.get(f"{original}/download").content
    ids = [item["id"] for item in snapshot["included_items"]]
    assert snapshot["included_items"][0]["reviewed"] is True
    db = WatchlistsDatabase.for_user(888)
    db.update_item_flags(ids[0], reviewed=False, queued_for_briefing=False)
    db.update_item_flags(seeded["excluded_item_id"], queued_for_briefing=True)
    second = client.post(path, json={**body, "item_ids": ids})
    assert second.status_code == 200, second.text
    assert second.json()["version"] > first.json()["version"]
    revision = f"{path}/{second.json()['id']}"
    latest = client.get(f"{revision}/evidence").json()["snapshot"]
    assert [item["id"] for item in latest["included_items"]] == ids
    assert latest["included_items"][0]["reviewed"] is False
    second_text = client.get(f"{revision}/download").text
    assert all(item["url"] in second_text for item in snapshot["included_items"])
    assert "https://vendor.example/background" not in second_text
    assert client.get(f"{original}/evidence").json()["snapshot"] == snapshot
    assert client.get(f"{original}/download").content == export


def test_create_output_defaults_report_preset_for_existing_clients(client_with_user):
    client = client_with_user
    seeded = _seed_report_case(client)

    created = client.post(
        "/api/v1/watchlists/outputs",
        json={
            "run_id": seeded["run_id"],
            "title": "Default report contract",
            "retention_seconds": 0,
        },
    )
    assert created.status_code == 200, created.text
    metadata = created.json()["metadata"]

    assert metadata["report_preset"] == "cti_osint"
    assert metadata["report_snapshot_path"].endswith(".json")
    assert "report_readiness" in metadata


def test_legacy_output_returns_live_only_readiness(client_with_user):
    client = client_with_user
    seeded = _seed_report_case(client)
    row = CollectionsDatabase.for_user(888).create_output_artifact(
        type_="briefing_markdown",
        title="Legacy report",
        format_="md",
        storage_path="legacy-report.md",
        metadata_json=json.dumps({"origin": "watchlists", "version": 1}),
        job_id=int(seeded["job"]["id"]),
        run_id=seeded["run_id"],
    )

    evidence = client.get(f"/api/v1/watchlists/outputs/{int(row.id)}/evidence")
    assert evidence.status_code == 200, evidence.text
    payload = evidence.json()
    assert payload["immutable_snapshot"] is False
    assert payload["snapshot"] is None
    assert payload["readiness"]["state"] == "legacy_live_only"

    readiness = client.get(f"/api/v1/watchlists/outputs/{int(row.id)}/readiness")
    assert readiness.status_code == 200, readiness.text
    assert readiness.json()["state"] == "legacy_live_only"


def test_output_evidence_reports_missing_sidecar(client_with_user):
    client = client_with_user
    seeded = _seed_report_case(client)
    created = client.post(
        "/api/v1/watchlists/outputs",
        json={
            "run_id": seeded["run_id"],
            "item_ids": seeded["included_item_ids"],
            "title": "Missing sidecar report",
            "retention_seconds": 0,
        },
    )
    assert created.status_code == 200, created.text
    output = created.json()
    sidecar_path = _resolve_output_path_for_user(888, output["metadata"]["report_snapshot_path"])
    sidecar_path.unlink()

    evidence = client.get(f"/api/v1/watchlists/outputs/{int(output['id'])}/evidence")
    assert evidence.status_code == 404, evidence.text
    assert evidence.json()["detail"] == "report_snapshot_missing"


def test_output_evidence_rejects_non_watchlists_and_cross_user_artifacts(client_with_mutable_user):
    client, user_state = client_with_mutable_user
    cdb = CollectionsDatabase.for_user(888)
    non_watchlists = cdb.create_output_artifact(
        type_="briefing_markdown",
        title="Plain output",
        format_="md",
        storage_path="plain-output.md",
        metadata_json=json.dumps({"origin": "outputs"}),
        job_id=1,
        run_id=1,
    )
    non_watchlists_response = client.get(f"/api/v1/watchlists/outputs/{int(non_watchlists.id)}/evidence")
    assert non_watchlists_response.status_code == 404, non_watchlists_response.text
    assert non_watchlists_response.json()["detail"] == "output_not_found"

    user_state["id"] = 889
    foreign = CollectionsDatabase.for_user(889).create_output_artifact(
        type_="briefing_markdown",
        title="Foreign report",
        format_="md",
        storage_path="foreign-report.md",
        metadata_json=json.dumps({"origin": "watchlists", "version": 1}),
        job_id=1,
        run_id=1,
    )

    user_state["id"] = 888
    cross_user_response = client.get(f"/api/v1/watchlists/outputs/{int(foreign.id)}/evidence")
    assert cross_user_response.status_code == 404, cross_user_response.text


@pytest.mark.parametrize("empty", [True, False])
def test_explicit_selection_never_falls_back_or_drops_missing_items(
    client_with_user: TestClient, empty: bool
) -> None:
    """An empty or partially unavailable selection cannot produce a different report."""
    seeded = _seed_report_case(client_with_user)
    response = client_with_user.post(
        "/api/v1/watchlists/outputs",
        json={
            "run_id": seeded["run_id"],
            "item_ids": [] if empty else [*seeded["included_item_ids"], 987654321],
        },
    )
    assert response.status_code == 400, response.text
    assert response.json()["detail"] == "items_not_found"


def test_combined_report_preserves_order_scope_and_private_evidence(
    client_with_user: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit multi-run selection cannot inherit a monitor's delivery or enrichment."""
    from unittest.mock import AsyncMock, Mock

    from tldw_Server_API.app.api.v1.endpoints import watchlists
    from tldw_Server_API.app.core.Watchlists import audio_briefing_workflow

    client = client_with_user
    seeded = _seed_report_case(client)
    scope = seeded["watchlist"]["id"]
    db = WatchlistsDatabase.for_user(888)
    source = _create_source(client, label="third", watchlist_id=scope)
    job = _create_job(client, watchlist_id=scope, source_ids=[source["id"]])
    run = db.create_run(job["id"], status="finished")
    extra = db.record_scraped_item(
        run_id=run.id, job_id=job["id"], source_id=source["id"], media_id=None, media_uuid=None,
        url="https://third.example/story", title="Third story", summary="Another article",
        content="Article body", published_at=None, tags=[], status="ingested",
    )
    notify = Mock()
    audio = AsyncMock()
    monkeypatch.setattr(watchlists, "NotificationsService", notify)
    monkeypatch.setattr(audio_briefing_workflow, "trigger_audio_briefing", audio)
    db.update_job(seeded["job"]["id"], {"output_prefs_json": json.dumps({
        "generate_audio": True, "tts_brief": {"enabled": True},
        "deliveries": {"email": {"enabled": True}, "chatbook": {"enabled": True}},
        "template_name": "unavailable-template",
    })})
    ids = [extra.id, seeded["included_item_ids"][0]]
    path = "/api/v1/watchlists/outputs"
    legacy = {"run_id": seeded["run_id"], "item_ids": ids}
    assert client.post(path, json=legacy).json()["detail"] == "items_must_belong_to_run"
    request = {**legacy, "selection_watchlist_id": scope}
    created = client.post(path, json=request)
    assert created.status_code == 200, created.text
    output = created.json()
    assert output["title"] == f"Combined report {output['version']}"
    assert output["metadata"]["item_ids"] == ids
    assert "delivery_plan" not in output["metadata"]
    notify.return_value.deliver_email.assert_not_called()
    notify.return_value.deliver_chatbook.assert_not_called()
    audio.assert_not_called()
    snapshot = client.get(f"{path}/{output['id']}/evidence").json()["snapshot"]
    assert snapshot["excluded_items"] == []
    assert [(item["id"], item["run_id"], item["job_id"]) for item in snapshot["included_items"]] == [
        (extra.id, run.id, job["id"]),
        (ids[1], seeded["run_id"], seeded["job"]["id"]),
    ]
    assert snapshot["included_items"][0]["source_name"] == "third feed"
    for patch in (
        {"item_ids": None}, {"item_ids": [extra.id]}, {"item_ids": ids * 2},
        {"generate_audio": True}, {"summarize": True}, {"deliveries": {"email": {"enabled": True}}},
    ):
        assert client.post(path, json={**request, **patch}).status_code in {400, 422}
    other = _create_watchlist(client, domain="news")
    db.update_job(job["id"], {"watchlist_id": other["id"]})
    assert client.post(path, json=request).status_code == 400


@pytest.mark.parametrize("explicit", [False, True])
def test_exclusions_count_the_whole_run_and_limit_only_the_preview(client_with_user, monkeypatch, explicit):
    client = client_with_user
    seeded = _seed_report_case(client)
    db = WatchlistsDatabase.for_user(888)
    source_id = db.get_item(seeded["excluded_item_id"]).source_id
    run_id = seeded["run_id"]
    job_id = seeded["job"]["id"]
    # In default mode every excluded item is older than the first thousand ingested items.
    statuses = ["filtered"] * 4 + ["ingested"] * 1005
    with db.backend.transaction() as conn:
        db.backend.execute_many(
            "INSERT INTO scraped_items (run_id, job_id, source_id, title, status, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            [
                (run_id, job_id, source_id, f"Item {i}", status, "2024-01-01T00:00:00+00:00")
                for i, status in enumerate(statuses)
            ],
            connection=conn,
        )
    monkeypatch.setattr("tldw_Server_API.app.api.v1.endpoints.watchlists.REPORT_EXCLUDED_ITEMS_MAX", 2)
    payload = {"run_id": run_id, "title": "Whole run", "format": "md", "retention_seconds": 0}
    if explicit:
        payload["item_ids"] = seeded["included_item_ids"]
    response = client.post("/api/v1/watchlists/outputs", json=payload)
    assert response.status_code == 200, response.text  # nosec B101
    output = response.json()
    evidence = client.get(f"/api/v1/watchlists/outputs/{output['id']}/evidence").json()["snapshot"]
    expected = 1010 if explicit else 4
    assert output["metadata"]["excluded_item_total_count"] == expected  # nosec B101
    assert evidence["excluded_total_count"] == expected  # nosec B101
    assert evidence["excluded_items_truncated"] is True  # nosec B101
    assert evidence["excluded_count"] == 2  # nosec B101
    assert [item["title"] for item in evidence["excluded_items"]] == (  # nosec B101
        ["Background item", "Item 1008"] if explicit else ["Item 3", "Item 2"]
    )


def test_disabled_exclusions_skip_all_exclusion_reads(client_with_user, monkeypatch):
    client = client_with_user
    seeded = _seed_report_case(client)

    def unexpected_read(*args, **kwargs):
        pytest.fail("explicit selection with exclusions disabled must not list candidates")

    monkeypatch.setattr(WatchlistsDatabase, "list_items", unexpected_read)
    monkeypatch.setattr(WatchlistsDatabase, "report_exclusions", unexpected_read)
    response = client.post(
        "/api/v1/watchlists/outputs",
        json={
            "run_id": seeded["run_id"],
            "item_ids": seeded["included_item_ids"],
            "include_excluded_items": False,
            "title": "Selected",
            "format": "md",
        },
    )
    assert response.status_code == 200, response.text  # nosec B101
    metadata = response.json()["metadata"]
    assert metadata["excluded_item_count"] == metadata["excluded_item_total_count"] == 0  # nosec B101
    assert not metadata["excluded_items_truncated"]  # nosec B101


@pytest.mark.parametrize("postgres", [False, pytest.param(True, marks=pytest.mark.postgres)])
def test_exclusion_projection_scopes_selection_and_handles_zero_preview(postgres, request, tmp_path):
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    config = (
        request.getfixturevalue("pg_database_config")
        if postgres
        else DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "reports.db"))
    )
    backend = DatabaseBackendFactory.create_backend(config)
    try:
        db = WatchlistsDatabase("7", backend=backend)
        with backend.transaction() as conn:
            backend.execute(
                "INSERT INTO scrape_jobs (id, user_id, name, created_at, updated_at) "
                "VALUES (1, '7', 'Owned', '2025', '2025'), (2, '8', 'Other', '2025', '2025')",
                connection=conn,
            )
            backend.execute_many(
                "INSERT INTO scraped_items (id, run_id, job_id, source_id, status, created_at) "
                "VALUES (?, ?, ?, 1, ?, '2025')",
                [
                    (1, 11, 1, "filtered"),
                    (2, 11, 1, "ingested"),
                    (3, 11, 1, "error"),
                    (4, 12, 1, "error"),
                    (5, 11, 2, "error"),
                ],
                connection=conn,
            )
        default = db.report_exclusions(run_id=11, included_ids=[2], explicit=False, limit=0)
        assert default == ([], 2)  # nosec B101
        rows, count = db.report_exclusions(run_id=11, included_ids=[1], explicit=True, limit=2)
        assert count == 2  # nosec B101
        assert [row["id"] for row in rows] == [3, 2]  # nosec B101
        assert all(set(row) == {"id", "title", "url", "status", "queued_for_briefing"} for row in rows)  # nosec B101
        assert db.report_exclusions(run_id=11, included_ids=list(range(1, 2001)), explicit=True, limit=2) == ([], 0)  # nosec B101
    finally:
        backend.get_pool().close_all()
