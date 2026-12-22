"""Exercise real document upload validation, storage and authenticated file delivery."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.core import Storage
from tldw_Server_API.app.core.Embeddings import media_embeddings
from tldw_Server_API.app.core.Ingestion_Media_Processing import persistence
from tldw_Server_API.app.core.Ingestion_Media_Processing.Plaintext import Plaintext_Files as docs
from tldw_Server_API.app.core.Storage.filesystem_storage import FileSystemStorage
from tldw_Server_API.app.services import storage_quota_service

pytestmark = pytest.mark.integration

HTML = b"<!doctype html>\r\n<html><body><!-- omitted --><p>Cedar grove.</p></body></html>\r\n"
XML = b'<?xml version="1.0"?>\r\n<root><!-- omitted --><note>Cedar grove.</note></root>\r\n'


@pytest.fixture
def ingest(test_client, auth_headers, media_database, monkeypatch, tmp_path):
    """Keep real validation and DB writes, isolating files, model calls and quota accounting."""
    storage = FileSystemStorage(tmp_path / "originals")
    monkeypatch.setitem(test_client.app.dependency_overrides, get_media_db_for_user, lambda: media_database)
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: storage)
    monkeypatch.setenv("MEDIA_ADD_EMBEDDINGS_MODE", "background")
    checks = []
    recorded = []
    indexed = []
    parsed = []
    directories = []

    class Quota:
        async def initialize(self):
            return None

        async def check_quota(self, user_id, new_bytes, raise_on_exceed=False):
            checks.append(new_bytes)
            return True, {}

    async def record(_user_id, total_uploaded_bytes, **_):
        recorded.append(total_uploaded_bytes)

    async def embed(*, media_content, **kwargs):
        indexed.append(media_content["content"]["content"])
        return {"status": "success", "embedding_count": 1, "chunks_processed": 1}

    convert = docs.convert_document_to_text

    def observe(file_path, base_dir=None):
        directories.append(Path(base_dir))
        parsed.append(Path(file_path).read_bytes())
        return convert(file_path, base_dir)

    monkeypatch.setattr(storage_quota_service, "StorageQuotaService", Quota)
    monkeypatch.setattr(storage_quota_service, "get_storage_quota_service", Quota)
    monkeypatch.setattr(persistence, "_enforce_and_record_media_bytes", record)
    monkeypatch.setattr(media_embeddings, "generate_embeddings_for_media", embed)
    monkeypatch.setattr(docs, "convert_document_to_text", observe)

    def submit(filename, body, mime, *, retain=True):
        return test_client.post(
            "/api/v1/media/add",
            data={
                "media_type": "document",
                "perform_analysis": "false",
                "generate_embeddings": "true",
                "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                "embedding_provider": "huggingface",
                "keep_original_file": str(retain).lower(),
            },
            files={"files": (filename, body, mime)},
            headers=auth_headers,
        )

    return submit, checks, recorded, indexed, parsed, directories, storage


@pytest.mark.parametrize(
    ("filename", "body", "mime"), [("notes.html", HTML, "text/html"), ("notes.xml", XML, "application/xml")]
)
def test_original_download_matches_upload_but_parsing_uses_derivative(
    ingest, filename, body, mime, test_client, auth_headers, media_database
):
    submit, checks, recorded, indexed, parsed, directories, _ = ingest
    response = submit(filename, body, mime)
    assert response.status_code == 200, response.text
    item = response.json()["results"][0]
    assert item["status"] == "Success", item
    media_id = item["db_id"]
    path = f"/api/v1/media/{media_id}/file"
    download = test_client.get(path, headers=auth_headers)
    assert download.status_code == 200, download.text
    assert download.content == body
    assert test_client.get(path, headers={"X-API-KEY": "invalid-credential"}).status_code in (401, 403)
    digest = hashlib.sha256(body).hexdigest()
    assert download.headers["etag"] == f'"{digest}"'
    assert download.headers["content-type"] == "application/octet-stream"
    assert download.headers["content-disposition"].startswith("attachment;")
    assert filename in download.headers["content-disposition"]
    assert download.headers["x-content-type-options"] == "nosniff"
    assert test_client.get(path, headers={**auth_headers, "Range": "bytes=2-12"}).content == body[2:13]
    assert test_client.get(path, headers={**auth_headers, "If-None-Match": f'"{digest}"'}).status_code == 304
    row = media_database.get_media_file(media_id, "original")
    assert row["checksum"] == digest
    assert row["file_size"] == len(body)
    assert checks == [len(body), len(body)]
    assert recorded == [len(body)]
    assert len(parsed) == 1 and b"omitted" not in parsed[0]
    assert indexed == ["Cedar grove."]
    assert directories and not any(path.exists() for path in directories)


def test_retention_disabled_keeps_only_processed_content(ingest, media_database):
    submit, _, _, indexed, parsed, directories, storage = ingest
    response = submit("notes.html", HTML, "text/html", retain=False)
    assert response.status_code == 200, response.text
    media_id = response.json()["results"][0]["db_id"]
    assert not media_database.get_media_file(media_id, "original")
    assert not list(storage.base_path.rglob("original-*"))
    assert len(parsed) == 1 and b"omitted" not in parsed[0]
    assert indexed == ["Cedar grove."]
    assert directories and not any(path.exists() for path in directories)


def test_failed_original_registration_removes_staged_files_and_blob(ingest, monkeypatch, media_database):
    submit, _, _, _, parsed, directories, storage = ingest
    registrations = []

    def reject(**kwargs):
        registrations.append(kwargs["checksum"])
        raise RuntimeError("registration failed")

    monkeypatch.setattr(media_database, "insert_media_file", reject)
    response = submit("notes.html", HTML, "text/html")
    assert response.status_code in (200, 207), response.text
    assert registrations == [hashlib.sha256(HTML).hexdigest()]
    assert parsed and b"omitted" not in parsed[0]
    assert not list(storage.base_path.rglob("original-*"))
    assert directories and not any(path.exists() for path in directories)
