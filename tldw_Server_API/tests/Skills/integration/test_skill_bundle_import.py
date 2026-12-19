"""Exercise uploaded skill bundles through the real router and a per-user registry."""

from __future__ import annotations

import threading
import zipfile
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import check_rate_limit
from tldw_Server_API.app.api.v1.endpoints.skills import get_skills_service, router
from tldw_Server_API.app.core.Context_Integrity.inventory import inventory_user_skills
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Skills import skills_service
from tldw_Server_API.app.core.Skills.exceptions import SkillValidationError
from tldw_Server_API.app.core.Skills.skill_parser import SkillParser
from tldw_Server_API.app.core.Skills.skills_service import SkillsService

pytestmark = pytest.mark.integration


@pytest.fixture
def service(tmp_path: Path) -> Iterator[SkillsService]:
    db = CharactersRAGDB(db_path=tmp_path / "ChaChaNotes.db", client_id="bundles")
    try:
        yield SkillsService(user_id=1, base_path=tmp_path, db=db)
    finally:
        db.close_connection()


@pytest.fixture
def client(service: SkillsService) -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[check_rate_limit] = lambda: None
    app.dependency_overrides[get_skills_service] = lambda: service
    with TestClient(app) as session:
        yield session


def _zip(content: str | bytes = "Body", **files: str | bytes) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("review/SKILL.md", content)
        for filename, value in files.items():
            archive.writestr(f"review/{filename}", value)
    return buf.getvalue()


def _upload(client: TestClient, payload: bytes, filename: str = "review.data", *, error: int | None = None):
    previews = []
    for route, success in (("/import/file/preview", 200), ("/import/file", 201)):
        result = client.post(route, files={"file": (filename, payload, "application/octet-stream")})
        assert result.status_code == (error or success), result.text[:300]
        body = result.json()
        if error:
            assert body["detail"]
        else:
            assert body["name"] == "review"
        previews.append(body)
    return previews


def _assert_absent(service: SkillsService) -> None:
    assert not (service.skills_dir / "review").exists()
    assert service._get_db().get_skill_registry("review", include_deleted=True) is None


@pytest.mark.parametrize("zipped", [False, True])
def test_markdown_character_limit_and_misleading_extension(client, service, zipped):
    def upload(text, **options):
        if zipped:
            return _upload(client, _zip(text), "review.md", **options)
        return _upload(client, text.encode(), "review.zip", **options)

    text = "🌿" * 500_000
    upload(text + "x", error=400)
    _assert_absent(service)
    preview, result = upload(text)
    assert preview["valid"] and result["raw_content"] == text


def test_upload_size_and_empty_text(client, service):
    preview = client.post("/import/file/preview", files={"file": ("review.md", b"")})
    assert preview.status_code == 200 and not preview.json()["valid"]
    assert client.post("/import/file", files={"file": ("review.md", b"")}).status_code == 400
    maximum = 6 * 1024**2
    _upload(client, b"x" * (maximum + 1), error=413)
    _assert_absent(service)
    # A stored, ignored nested member fills out an otherwise valid ZIP.
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("review/SKILL.md", "Body")
        archive.writestr("review/other/padding", b"x" * (maximum - 1024))
    with zipfile.ZipFile(buf, "a") as archive:
        archive.comment = b"x" * (maximum - len(buf.getvalue()))
    assert len(buf.getvalue()) == maximum
    _upload(client, buf.getvalue())


@pytest.mark.parametrize("boundary", ["count", "single", "aggregate", "entries"])
def test_supporting_file_boundaries(client, service, boundary):
    def bundle(extra):
        if boundary == "count":
            files = {f"guide{i}": "" for i in range(20 + extra)}
        elif boundary == "single":
            files = {"guide": "é" * 250_000 + "x" * extra}
        elif boundary == "entries":
            files = {f"nested/{i}": "" for i in range(99 + extra)}
        else:
            files = {f"part{i}": "x" * 500_000 for i in range(10)}
            files["last"] = "x" * (5 * 1024**2 - 5_000_000 + extra)
        return _zip(**files)

    _upload(client, bundle(1), error=400)
    _assert_absent(service)
    preview, result = _upload(client, bundle(0))
    assert preview["valid"]
    assert preview["supporting_file_count"] == len(result["supporting_files"] or {})


@pytest.mark.parametrize("filename", ["guide.csv", "README", "guide.md"])
def test_non_utf8_is_explicit_and_cannot_replace_a_bundle(client, service, filename):
    data = _zip(**{filename: b"\xff"})
    errors = _upload(client, data, error=400)
    assert all("UTF-8" in value["detail"] for value in errors)
    _assert_absent(service)
    old = client.post("/", json={"name": "review", "content": "Original"}).json()
    result = client.post("/import/file?overwrite=true", files={"file": ("x.zip", data)})
    assert result.status_code == 400
    assert client.get("/review").json() == old


def test_flat_assets_survive_all_bundle_operations(client, service):
    files = {"guide.md": "café", "guide.csv": "a,b\r\n🌿,2\r\n", "README": "文", "empty": ""}
    created = client.post("/", json={"name": "review", "content": "Body", "supporting_files": files})
    assert created.status_code == 201
    assert created.json()["supporting_files"] == files
    files["extra.tsv"] = "1\t2"
    updated = client.put("/review", json={"supporting_files": {"extra.tsv": "1\t2"}})
    assert updated.json()["supporting_files"] == files
    assert client.get("/review").json()["supporting_files"] == files
    assert SkillParser().parse_directory(service.skills_dir / "review").supporting_files == files
    exported = client.get("/review/export")
    with zipfile.ZipFile(BytesIO(exported.content)) as archive:
        for name, text in files.items():
            assert archive.read("review/" + name) == text.encode()
    assert client.delete("/review").status_code == 204
    assert client.post("/review/restore").json()["supporting_files"] == files
    assert client.delete("/review").status_code == 204
    assert client.delete("/review/purge").status_code == 204
    preview, restored = _upload(client, exported.content)
    assert preview["supporting_file_count"] == len(files)
    assert restored["supporting_files"] == files


def test_update_cannot_make_export_unimportable(client):
    files = {f"guide{i}": "" for i in range(20)}
    original = client.post("/", json={"name": "review", "content": "Body", "supporting_files": files})
    result = client.put("/review", json={"content": "New", "supporting_files": {"extra": "x"}})
    assert result.status_code == 400
    assert client.get("/review").json() == original.json()
    replaced = client.put("/review", json={"supporting_files": {"guide1": None, "extra": "x"}})
    assert len(replaced.json()["supporting_files"]) == 20


@pytest.mark.parametrize("portable", [False, True])
def test_stored_text_assets_invalidate_integrity_decisions(client, service, monkeypatch, portable):
    if portable:
        monkeypatch.setattr(skills_service, "_fd_relative_walk_supported", lambda: False)
    assert client.post("/", json={"name": "review", "content": "Body"}).status_code == 201
    folder = service.skills_dir / "review"
    before = inventory_user_skills(1, service.skills_dir)[0].digest
    fingerprint = service._skill_file_fingerprint(folder)
    (folder / "guide.csv").write_bytes("é".encode())
    assert client.get("/review").json()["supporting_files"] == {"guide.csv": "é"}
    assert service._skill_file_fingerprint(folder) != fingerprint
    after = inventory_user_skills(1, service.skills_dir)[0].digest
    assert before != after == service._skill_digest("review", service._read_skill_file_map(folder))


@pytest.mark.asyncio
async def test_archive_reads_and_parsing_are_bounded_and_off_loop(monkeypatch, service):
    loop_thread = threading.get_ident()
    reads = []
    parses = []
    read = zipfile.ZipExtFile.read
    parse = SkillParser.parse_content

    def observe_read(member, size=-1):
        reads.append((threading.get_ident(), size, member.name))
        return read(member, size)

    def observe_parse(parser, *args, **kwargs):
        parses.append(threading.get_ident())
        return parse(parser, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipExtFile, "read", observe_read)
    monkeypatch.setattr(SkillParser, "parse_content", observe_parse)
    with pytest.raises(SkillValidationError):
        await service.import_from_zip(_zip(guide="x" * 500_001))
    assert not reads
    data = _zip(guide="x" * 500_000)
    assert (await service.preview_import_from_zip(data))["valid"]
    await service.import_from_zip(data)
    assert reads and parses
    assert loop_thread not in parses
    for thread, size, member in reads:
        assert thread != loop_thread
        assert 0 < size <= (2_000_001 if member.endswith("SKILL.md") else 500_001)


def test_duplicate_members_cannot_bypass_preflight(client, service):
    buf = BytesIO(_zip())
    with zipfile.ZipFile(buf, "a") as archive, pytest.warns(UserWarning, match="Duplicate name"):
        archive.writestr("review/SKILL.md", "x" * 2_000_001)
    _upload(client, buf.getvalue(), error=400)
    _assert_absent(service)


def test_stored_invalid_encoding_is_explicit_and_preserves_files(client, service):
    assert client.post("/", json={"name": "review", "content": "Body"}).status_code == 201
    asset = service.skills_dir / "review" / "notes.csv"
    asset.write_bytes(b"\xff")
    for path in ("/review", "/review/export"):
        response = client.get(path)
        assert response.status_code == 400
        assert "UTF-8" in response.json()["detail"]
    assert asset.read_bytes() == b"\xff"
    asset.write_bytes(b"fixed")
    assert client.get("/review").json()["supporting_files"] == {"notes.csv": "fixed"}


@pytest.mark.asyncio
async def test_service_enforces_compressed_bound_before_parsing(service):
    data = _zip() + b"x" * (6 * 1024**2)
    for method in (service.preview_import_from_zip, service.import_from_zip):
        with pytest.raises(SkillValidationError, match="6MB"):
            await method(data)
    _assert_absent(service)


def test_non_string_key_has_validation_response(client, service):
    files = {"file": ("review.md", b"---\n1: value\n---\nBody")}
    preview = client.post("/import/file/preview", files=files)
    assert preview.status_code == 200 and not preview.json()["valid"]
    assert client.post("/import/file", files=files).status_code == 400
    _assert_absent(service)


def test_markdown_without_name_at_limit_round_trips(client):
    text = "---\ndescription: preserved\n---\n".ljust(500_000, "x")
    preview, result = _upload(client, _zip(text))
    assert preview["valid"] and result["raw_content"] == text


def test_repair_stored_invalid_utf8_preserves_rollback_bytes(client, service, monkeypatch):
    files = {"guide.csv": "A,B\r\n1,2\r\n", "other": ""}
    assert client.post("/", json={"name": "review", "content": "Body", "supporting_files": files}).status_code == 201
    folder = service.skills_dir / "review"
    asset = folder / "other"
    asset.write_bytes(b"\xff")

    def fail(*args, **kwargs):
        raise RuntimeError("storage unavailable")

    patch = {"supporting_files": {"guide.csv": "new", "other": "fixed"}}
    with monkeypatch.context() as scope:
        scope.setattr(service._get_db(), "update_skill_registry", fail)
        assert client.put("/review", json=patch).status_code == 500
    assert (folder / "guide.csv").read_bytes() == files["guide.csv"].encode()
    assert asset.read_bytes() == b"\xff"
    assert client.put("/review", json=patch).json()["supporting_files"] == patch["supporting_files"]


@pytest.mark.parametrize("method", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_malformed_compression_returns_validation_error(client, service, method):
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", method) as archive:
        archive.writestr("review/SKILL.md", "Body")
        archive.writestr("review/notes", "guide")
        entry = archive.getinfo("review/notes")
    payload = bytearray(buf.getvalue())
    start = entry.header_offset + len(entry.FileHeader())
    if method == zipfile.ZIP_LZMA:
        start += 4  # Skip the ZIP LZMA version and property length.
    payload[start] = 255
    _upload(client, bytes(payload), error=400)
    _assert_absent(service)
