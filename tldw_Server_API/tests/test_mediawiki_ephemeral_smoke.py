"""
Smoke test for the MediaWiki ephemeral processing endpoint.

Starts a minimal FastAPI app with only the media router, sends a tiny gzipped
MediaWiki dump via multipart/form-data, and asserts NDJSON lines shape.
"""

import gzip
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints.media import process_mediawiki
from tldw_Server_API.app.api.v1.endpoints.media import router as media_router
from tldw_Server_API.app.core.AuthNZ.permissions import MEDIA_CREATE
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user


class _LoggerStub:
    def __init__(self):
        self.errors = []
        self.error_args = []
        self.error_kwargs = []
        self.warnings = []
        self.warning_args = []
        self.warning_kwargs = []

    def error(self, message, *args, **kwargs):
        self.errors.append(message)
        self.error_args.append(args)
        self.error_kwargs.append(kwargs)

    def warning(self, message, *args, **kwargs):
        self.warnings.append(message)
        self.warning_args.append(args)
        self.warning_kwargs.append(kwargs)

    def info(self, *args, **kwargs):
        pass


class _FailingAiofilesOpen:
    async def __aenter__(self):
        raise OSError("mediawiki backend exploded")

    async def __aexit__(self, exc_type, exc, tb):
        return False


def _build_mediawiki_client(
    monkeypatch,
    tmp_path: Path,
    *,
    user_id: int = 1,
    media_db=None,
) -> TestClient:
    # Force temp dirs outside CWD so allowed_dir enforcement is required
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SINGLE_USER_API_KEY", "test-api-key-12345")

    app = FastAPI()
    app.include_router(media_router, prefix="/api/v1/media")

    async def _override_user() -> User:
        return User(
            id=user_id,
            username="tester",
            email=None,
            is_active=True,
            is_admin=True,
        )

    async def _override_principal(request: Request) -> AuthPrincipal:
        principal = AuthPrincipal(
            kind="user",
            user_id=user_id,
            roles=["user"],
            permissions=[MEDIA_CREATE],
            is_admin=False,
        )
        request.state.auth = AuthContext(principal=principal)
        return principal

    app.dependency_overrides[get_request_user] = _override_user
    app.dependency_overrides[auth_deps.get_auth_principal] = _override_principal
    if media_db is not None:
        app.dependency_overrides[get_media_db_for_user] = lambda: media_db
    return TestClient(app, headers={"X-API-KEY": "test-api-key-12345"})


def _mini_mediawiki_xml() -> str:


    return (
        """
<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.10/" version="0.10" xml:lang="en">
  <siteinfo>
    <sitename>TestWiki</sitename>
    <dbname>testwiki</dbname>
    <base>http://example.org/wiki/Main_Page</base>
    <generator>MediaWiki 1.42</generator>
    <case>first-letter</case>
  </siteinfo>
  <page>
    <title>Alan Turing</title>
    <ns>0</ns>
    <id>1</id>
    <revision>
      <id>11</id>
      <timestamp>2024-10-08T12:34:56Z</timestamp>
      <contributor><username>Tester</username><id>100</id></contributor>
      <comment>init</comment>
      <model>wikitext</model>
      <format>text/x-wiki</format>
      <text xml:space="preserve">Alan '''Mathison''' Turing was a mathematician.</text>
      <sha1>dummy</sha1>
    </revision>
  </page>
</mediawiki>
        """.strip()
    )


def _gz_bytes(data: str) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        gz.write(data.encode("utf-8"))
    return buf.getvalue()


@pytest.mark.integration
def test_mediawiki_process_dump_ephemeral_stream(monkeypatch, tmp_path: Path):
    client = _build_mediawiki_client(monkeypatch, tmp_path)
    gz = _gz_bytes(_mini_mediawiki_xml())

    files = {
        "dump_file": ("mini.xml.gz", gz, "application/gzip"),
    }
    data = {
        "wiki_name": "TestWiki",
        "namespaces_str": "0",
        "skip_redirects": "true",
        "chunk_max_size": "500",
        # form dep expects keys but they will be ignored by endpoint storage path
        "api_name_vector_db": "",
    }

    progress_seen = False
    page_seen = False
    summary_seen = False

    with client.stream("POST", "/api/v1/media/mediawiki/process-dump", files=files, data=data) as resp:
        assert resp.status_code == 200
        for raw in resp.iter_lines():
            if not raw:
                continue
            obj = json.loads(raw)
            # Typed events
            if isinstance(obj, dict) and obj.get("type") == "progress_total":
                # A streaming import does not know its page count up front (TASK-15181).
                assert obj["total_pages"] is None
                progress_seen = True
                continue
            if isinstance(obj, dict) and obj.get("type") == "summary":
                assert isinstance(obj.get("total_pages"), int)
                assert obj["total_pages"] >= 1
                assert "Processed" in obj.get("message", "")
                summary_seen = True
                continue
            if isinstance(obj, dict) and obj.get("type") == "error":
                pytest.fail(f"Endpoint returned error: {obj}")

            # Validated page objects (no 'type' key)
            assert isinstance(obj, dict)
            assert "title" in obj and "content" in obj
            assert obj["title"] == "Alan Turing"
            assert isinstance(obj["content"], str) and len(obj["content"]) > 0
            page_seen = True

    assert progress_seen, "Did not see progress_total"
    assert page_seen, "Did not see validated page object"
    assert summary_seen, "Did not see summary"


@pytest.mark.integration
def test_mediawiki_process_dump_save_failure_log_is_sanitized(monkeypatch, tmp_path: Path):
    logger_stub = _LoggerStub()
    monkeypatch.setattr(process_mediawiki, "logger", logger_stub)
    monkeypatch.setattr(
        process_mediawiki.aiofiles,
        "open",
        lambda *args, **kwargs: _FailingAiofilesOpen(),
    )
    client = _build_mediawiki_client(monkeypatch, tmp_path)

    response = client.post(
        "/api/v1/media/mediawiki/process-dump",
        files={"dump_file": ("mini.xml.gz", _gz_bytes(_mini_mediawiki_xml()), "application/gzip")},
        data={
            "wiki_name": "TestWiki",
            "namespaces_str": "0",
            "skip_redirects": "true",
            "chunk_max_size": "500",
            "api_name_vector_db": "",
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to save uploaded file"
    assert logger_stub.errors == ["Failed to save uploaded MediaWiki dump"]
    assert logger_stub.error_args == [()]
    assert logger_stub.error_kwargs == [{}]


@pytest.mark.integration
def test_mediawiki_process_dump_cleanup_failure_log_is_sanitized(monkeypatch, tmp_path: Path):
    logger_stub = _LoggerStub()
    monkeypatch.setattr(process_mediawiki, "logger", logger_stub)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.MediaWiki.Media_Wiki.import_mediawiki_dump",
        lambda **kwargs: iter([{"type": "summary", "message": "Processed 1 page"}]),
    )

    def _failing_rmtree(*args, **kwargs):
        raise OSError("cleanup path exploded")

    monkeypatch.setattr(process_mediawiki.shutil, "rmtree", _failing_rmtree)
    client = _build_mediawiki_client(monkeypatch, tmp_path)

    response = client.post(
        "/api/v1/media/mediawiki/process-dump",
        files={"dump_file": ("mini.xml.gz", _gz_bytes(_mini_mediawiki_xml()), "application/gzip")},
        data={
            "wiki_name": "TestWiki",
            "namespaces_str": "0",
            "skip_redirects": "true",
            "chunk_max_size": "500",
            "api_name_vector_db": "",
        },
    )

    assert response.status_code == 200
    assert json.loads(response.text)["type"] == "summary"
    assert logger_stub.warnings == ["Failed to cleanup temporary directory"]
    assert logger_stub.warning_args == [()]
    assert logger_stub.warning_kwargs == [{}]


@pytest.mark.integration
def test_mediawiki_ingest_passes_request_writer_and_checkpoint_scope(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Pass the request writer, vector user, and tenant checkpoint scope."""
    fake_media_db = SimpleNamespace(org_id=7, team_id=9)
    fake_repo = object()
    captured_kwargs = {}

    def _fake_core_import(**kwargs):
        captured_kwargs.update(kwargs)
        return iter([{"type": "summary", "message": "Processed 1 page"}])

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.MediaWiki.Media_Wiki.import_mediawiki_dump",
        _fake_core_import,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.media_db.api.get_media_repository",
        lambda db: fake_repo if db is fake_media_db else None,
        raising=False,
    )
    client = _build_mediawiki_client(
        monkeypatch,
        tmp_path,
        user_id=42,
        media_db=fake_media_db,
    )

    response = client.post(
        "/api/v1/media/mediawiki/ingest-dump",
        files={
            "dump_file": (
                "mini.xml.gz",
                _gz_bytes(_mini_mediawiki_xml()),
                "application/gzip",
            )
        },
        data={
            "wiki_name": "TestWiki",
            "namespaces_str": "0",
            "skip_redirects": "true",
            "chunk_max_size": "500",
            "api_name_vector_db": "",
        },
    )

    assert response.status_code == 200
    assert json.loads(response.text)["type"] == "summary"
    assert captured_kwargs["media_writer"] is fake_repo
    assert captured_kwargs["vector_user_id"] == "42"
    assert captured_kwargs["checkpoint_identity_scope"] == '{"org_id":7,"team_id":9,"user_id":"42"}'


@pytest.mark.integration
def test_mediawiki_stream_preserves_plain_page_and_chunk_labels(monkeypatch, tmp_path: Path):
    """Nested headings should label each body once without changing the NDJSON page."""
    markup = "Preface\n== [[Harbor|Past]] ==\n1234567890\n=== Present ===\nToday"
    xml = _mini_mediawiki_xml().replace("Alan '''Mathison''' Turing was a mathematician.", markup)
    with _build_mediawiki_client(monkeypatch, tmp_path) as client:
        response = client.post(
            "/api/v1/media/mediawiki/process-dump",
            files={"dump_file": ("sections.xml.gz", _gz_bytes(xml), "application/gzip")},
            data={"wiki_name": "TestWiki", "chunk_max_size": "7"},
        )
    assert response.status_code == 200
    events = [json.loads(line) for line in response.iter_lines() if line]
    page, = [event for event in events if "type" not in event]
    assert set(page) == {
        "title", "content", "namespace", "page_id", "revision_id", "timestamp", "chunks",
        "media_id", "message", "status", "error_message",
    }
    assert page["title"] == "Alan Turing"
    assert page["content"] == "Preface\n Past \n1234567890\n Present \nToday"
    assert [(chunk["metadata"]["section"], chunk["text"]) for chunk in page["chunks"]] == [
        ("Introduction", "Preface"), ("Past", "1234567"), ("Past", "890"), ("Present", "Today"),
    ]
