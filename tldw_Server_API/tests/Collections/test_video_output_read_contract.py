"""Public Outputs reads for stored presentation videos, text and audio."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import outputs, outputs_templates
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

FORMATS = {
    "md": "text/markdown; charset=utf-8",
    "html": "text/html; charset=utf-8",
    "mp3": "audio/mpeg",
    "mp4": "video/mp4",
    "webm": "video/webm",
}
BASE = "/api/v1/outputs"


@pytest.fixture(params=["sqlite", "postgres"])
def library(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, dict[str, int]]]:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    config = (
        request.getfixturevalue("pg_database_config")
        if request.param == "postgres"
        else DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "collections.db"))
    )
    backend = DatabaseBackendFactory.create_backend(config)
    owner = User(id=23, username="video-outputs")
    db = CollectionsDatabase.from_backend(owner.id, backend)
    app = FastAPI()
    app.include_router(outputs_templates.router, prefix="/api/v1")
    app.include_router(outputs.router, prefix="/api/v1")
    app.dependency_overrides[outputs.get_request_user] = lambda: owner
    app.dependency_overrides[outputs.get_collections_db_for_user] = lambda: db
    app.dependency_overrides[outputs.get_media_db_for_user] = lambda: None
    try:
        directory = DatabasePaths.get_user_outputs_dir(owner.id)
        directory.mkdir(parents=True, exist_ok=True)
        ids = {}
        for format_, media_type in FORMATS.items():
            path = directory / f"sample.{format_}"
            path.write_bytes(format_.encode())
            row = db.create_output_artifact(
                title="Sample",
                type_="presentation_render" if media_type.startswith("video/") else "briefing",
                format_=format_,
                storage_path=path.name,
                workspace_tag="workspace:example",
            )
            ids[format_] = row.id
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client, ids
    finally:
        db.close()
        backend.get_pool().close_all()


@pytest.mark.integration
def test_mixed_output_list_and_detail_round_trip(library) -> None:
    client, ids = library
    response = client.get(BASE)
    assert response.status_code == 200, response.text  # nosec B101
    listing = response.json()
    assert listing["total"] == len(FORMATS)  # nosec B101
    assert {row["format"]: row["id"] for row in listing["items"]} == ids  # nosec B101
    for row in listing["items"]:
        detail = client.get(f"{BASE}/{row['id']}")
        assert detail.status_code == 200, detail.text  # nosec B101
        assert detail.json() == row  # nosec B101
        assert row["workspace_tag"] == "workspace:example"  # nosec B101
        assert row["storage_path"] == f"sample.{row['format']}"  # nosec B101
        if row["format"] in ("mp4", "webm"):
            assert row["type"] == "presentation_render"  # nosec B101


@pytest.mark.integration
@pytest.mark.parametrize("format_", FORMATS)
def test_download_content_type_by_id_by_name_and_head(library, format_: str) -> None:
    client, ids = library
    url = f"{BASE}/{ids[format_]}/download"
    expected = format_.encode()
    by_id = client.get(url)
    by_name = client.get(f"{BASE}/download/by-name", params={"title": "Sample", "format": format_})
    head = client.head(url)
    for response in (by_id, by_name, head):
        assert response.status_code == 200  # nosec B101
        assert response.headers["content-type"] == FORMATS[format_]  # nosec B101
        assert int(response.headers["content-length"]) == len(expected)  # nosec B101
    assert by_id.content == by_name.content == expected  # nosec B101
    assert by_id.headers["content-disposition"] == by_name.headers["content-disposition"]  # nosec B101
    assert head.content == b""  # nosec B101


@pytest.mark.integration
def test_manual_templates_and_reencoding_remain_text_only_for_video(library) -> None:
    client, ids = library
    template = {"name": "Manual summary", "type": "briefing_markdown", "body": "{{ title }}"}
    for format_ in ("mp4", "webm"):
        assert client.post(f"{BASE}/templates", json={**template, "format": format_}).status_code == 422  # nosec B101
        assert client.patch(f"{BASE}/{ids['md']}", json={"format": format_}).status_code == 422  # nosec B101
        refused = client.patch(f"{BASE}/{ids[format_]}", json={"format": "html"})
        assert (refused.status_code, refused.json()["detail"]) == (422, "unsupported_format_change")  # nosec B101
        assert client.get(f"{BASE}/{ids[format_]}/download").content == format_.encode()  # nosec B101

    template_response = client.post(f"{BASE}/templates", json={**template, "format": "md"})
    assert template_response.status_code == 200, template_response.text  # nosec B101
    created = client.post(BASE, json={"template_id": template_response.json()["id"], "data": {"title": "Manual"}})
    assert created.status_code == 200, created.text  # nosec B101
    assert created.json()["format"] == "md"  # nosec B101
    converted = client.patch(f"{BASE}/{created.json()['id']}", json={"format": "html"})
    assert converted.status_code == 200, converted.text  # nosec B101
    assert converted.json()["format"] == "html"  # nosec B101


def test_published_output_schema_describes_video_reads_and_downloads() -> None:
    app = FastAPI()
    app.include_router(outputs.router, prefix="/api/v1")
    contract = app.openapi()
    artifact = contract["components"]["schemas"]["OutputArtifact"]
    assert set(artifact["properties"]["format"]["enum"]) == set(FORMATS)  # nosec B101
    for route in (f"{BASE}/{{output_id}}/download", f"{BASE}/download/by-name"):
        content = contract["paths"][route]["get"]["responses"]["200"]["content"]
        assert set(content) == set(FORMATS.values()) | {"application/octet-stream"}  # nosec B101
