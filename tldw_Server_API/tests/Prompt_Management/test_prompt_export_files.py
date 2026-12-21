"""Exercise real prompt export producers and their HTTP file ownership boundary."""

import asyncio
import base64
import csv
import datetime
import io
import os
import stat
import tempfile
import unicodedata
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PureWindowsPath
from threading import Barrier, Event

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.endpoints import prompts
from tldw_Server_API.app.core.DB_Management.prompt_export_files import markdown_member_names
from tldw_Server_API.app.core.DB_Management.Prompts_DB import (
    PromptsDatabase,
    export_prompt_keywords_to_csv,
    export_prompts_formatted,
)
from tldw_Server_API.app.core.Prompt_Management import Prompts_Interop


@pytest.fixture
def export_folder(tmp_path, monkeypatch):
    folder = tmp_path / "downloads"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


@pytest.fixture
def database(tmp_path):
    stores = []

    def create(owner):
        db = PromptsDatabase(db_path=tmp_path / f"{owner}.sqlite", client_id=owner)
        stores.append(db)
        return db

    yield create
    for db in stores:
        db.close()


def _add(db, title, body):
    _, identity, _ = db.add_prompt(
        title, db.client_id, f"details-{body}", f"system-{body}", body, keywords=[f"tag-{db.client_id}"]
    )
    return identity


def _app(stores):
    app = FastAPI()
    app.include_router(prompts.router, prefix="/prompts")

    async def owner_store(request: Request):
        db = stores[request.headers["x-fixture-owner"]]
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[prompts.get_prompts_db_for_user] = owner_store
    app.dependency_overrides[prompts.verify_prompts_user] = lambda: True
    app.dependency_overrides[prompts.require_expected_user_if_present] = lambda: None
    return app


def _url(kind):
    return "/prompts/keywords/export-csv" if kind == "keywords" else f"/prompts/export?export_format={kind}"


@given(st.lists(st.text(alphabet="aAéÉe\u0301ßS界012-_.?", min_size=1, max_size=16), max_size=6))
def test_member_names_stay_distinct_when_a_title_already_has_a_suffix(stems):
    titles = [stem + suffix for stem in stems for suffix in ("/", "?", "_-2")]
    names = list(markdown_member_names(titles))
    assert len({unicodedata.normalize("NFKC", name).casefold() for name in names}) == len(titles)
    for name in names:
        assert name == PureWindowsPath(name).name and name.endswith(".md")
        assert len(unicodedata.normalize("NFD", name).encode()) <= 255


@pytest.mark.parametrize("kind", ["keywords", "csv", "markdown"])
@pytest.mark.parametrize("fail_first", [False, True])
def test_overlapping_downloads_have_private_files_and_only_their_owners_bytes(
    database, export_folder, monkeypatch, kind, fail_first
):
    owners = ("first-owner", "second-owner")
    stores = {owner: database(owner) for owner in owners}
    for owner, db in stores.items():
        _add(db, f"title-{owner}", f"body-{owner}")

    class FrozenTime(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 2, 3, 4, 5, tzinfo=tz)

    monkeypatch.setattr(datetime, "datetime", FrozenTime)
    method = "db_export_prompt_keywords_to_csv" if kind == "keywords" else "db_export_prompts_formatted"
    producer = getattr(Prompts_Interop, method)
    ready = Barrier(len(owners))
    files = {}
    first_finished = Event()

    def hold_completed_file(*, db_instance, **options):
        result = producer(db_instance=db_instance, **options)
        path = Path(result[1])
        files[db_instance.client_id] = path, stat.S_IMODE(path.stat().st_mode)
        ready.wait(timeout=15)
        if fail_first and db_instance.client_id == owners[1]:
            assert first_finished.wait(timeout=15)
        return result

    monkeypatch.setattr(Prompts_Interop, method, hold_completed_file)
    app = _app(stores)

    def read_owned_file(path, mode):
        if fail_first and Path(path) == files[owners[0]][0]:
            raise OSError("interrupted first download")
        return open(path, mode)

    monkeypatch.setattr(prompts, "open", read_owned_file, raising=False)

    def download(owner):
        try:
            with TestClient(app) as client:
                return client.get(_url(kind), headers={"x-fixture-owner": owner})
        finally:
            if owner == owners[0]:
                first_finished.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(download, owners))
    assert len({path for path, _ in files.values()}) == 2
    if os.name == "posix":
        assert all(mode == 0o600 for _, mode in files.values())
    for owner, response in zip(owners, responses, strict=True):
        if fail_first and owner == owners[0]:
            assert response.status_code == 500
            continue
        assert response.status_code == 200, response.text
        data = base64.b64decode(response.json()["file_content_b64"], validate=True)
        if kind == "markdown":
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                assert archive.namelist() == [f"title-{owner}.md"]
                contents = archive.read(archive.namelist()[0]).decode()
        else:
            contents = data.decode()
            assert len(list(csv.reader(io.StringIO(contents)))) == 2
        assert owner in contents
        assert next(other for other in owners if other != owner) not in contents
    assert list(export_folder.iterdir()) == []


@pytest.mark.parametrize("template", ["Basic Template", "Detailed Template", "unknown"])
def test_markdown_extracts_one_complete_readable_member_per_prompt(tmp_path, database, export_folder, template):
    db = database("writer")
    titles = [
        "Readable title",
        ".profile",
        "Release notes.",
        "A/B",
        "A?B",
        "A_B-2",
        "Straße",
        "STRASSE",
        "Café",
        "Cafe\u0301",
        "界" * 120 + "A",
        "界" * 120 + "B",
        "é" * 140,
        "L" * 255,
        "L" * 252 + "XYZ",
        "CON",
        "...",
    ]
    identities = {title: _add(db, title, f"body-{index}") for index, title in enumerate(titles)}
    status, path = export_prompts_formatted(db, "markdown", markdown_template_name=template)
    assert path != "None", status
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        assert len({unicodedata.normalize("NFKC", name).casefold() for name in names}) == len(titles)
        assert all(len(unicodedata.normalize("NFD", name).encode()) <= 255 for name in names)
        assert all(name.endswith(".md") and "/" not in name and "\\" not in name for name in names)
        assert all(name.partition(".")[0].upper() != "CON" for name in names)
        assert "Readable title.md" in names
        assert ".profile.md" in names and "Release notes..md" in names
        assert "A_B-2.md" in names
        destination = tmp_path / "unpacked"
        for member in names:
            archive.extract(member, destination)
    contents = [member.read_text() for member in destination.iterdir()]
    assert len(contents) == len(titles)
    for index, (title, identity) in enumerate(identities.items()):
        matching = [body for body in contents if identity in body]
        assert len(matching) == 1
        assert title in matching[0] and f"body-{index}" in matching[0]
        assert ("## Description" in matching[0]) == (template == "Detailed Template")
    assert identities["A_B-2"] in (destination / "A_B-2.md").read_text()
    assert list(export_folder.iterdir()) == [Path(path)]


@pytest.mark.parametrize("kind", ["keywords", "csv", "markdown"])
@pytest.mark.parametrize("error", [OSError, asyncio.CancelledError])
def test_interrupted_producer_removes_only_its_own_partial_file(database, export_folder, monkeypatch, kind, error):
    db = database("writer")
    _add(db, "a", "first body")
    _add(db, "b", "second body")
    other = export_folder / "another-export"
    other.write_bytes(b"other export")
    calls = 0

    def interrupt_second(write):
        def run(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise error("interrupted write")
            return write(*args, **kwargs)

        return run

    if kind == "markdown":
        monkeypatch.setattr(zipfile.ZipFile, "open", interrupt_second(zipfile.ZipFile.open))
    else:
        real_writer = csv.writer

        class InterruptedWriter:
            def __init__(self, stream):
                self.writerow = interrupt_second(real_writer(stream).writerow)

        monkeypatch.setattr(csv, "writer", InterruptedWriter)

    def export():
        if kind == "keywords":
            return export_prompt_keywords_to_csv(db)
        return export_prompts_formatted(db, kind)

    if error is OSError:
        assert export()[1] == "None"
    else:
        with pytest.raises(asyncio.CancelledError):
            export()
    assert calls == 2
    assert list(export_folder.iterdir()) == [other]
    assert other.read_bytes() == b"other export"


@pytest.mark.parametrize("kind", ["keywords", "csv", "markdown"])
@pytest.mark.parametrize("error", [OSError, asyncio.CancelledError])
@pytest.mark.parametrize("stage", ["read", "encode"])
def test_response_failure_releases_its_completed_file(database, export_folder, monkeypatch, kind, error, stage):
    db = database("writer")
    _add(db, "a", "body")
    other = export_folder / "another-export"
    other.touch()

    def interrupted(*_args):
        raise error("interrupted response")

    if stage == "read":
        monkeypatch.setattr(prompts, "open", interrupted, raising=False)
    else:
        monkeypatch.setattr(base64, "b64encode", interrupted)
    route = (
        prompts.export_keywords_api(db=db)
        if kind == "keywords"
        else prompts.export_prompts_api(kind, None, True, True, True, True, True, "Basic Template", db)
    )
    # The session-scoped sync Playwright fixture may own this thread's event loop.
    with ThreadPoolExecutor(max_workers=1) as executor:
        response = executor.submit(asyncio.run, route)
    if error is OSError:
        with pytest.raises(prompts.HTTPException) as caught:
            response.result()
        assert caught.value.status_code == 500
    else:
        with pytest.raises(asyncio.CancelledError):
            response.result()
    assert list(export_folder.iterdir()) == [other]


def test_empty_real_exports_preserve_api_contract(database, export_folder):
    db = database("empty")
    with TestClient(_app({"empty": db}), headers={"x-fixture-owner": "empty"}) as client:
        for kind in ("csv", "markdown"):
            assert client.get(_url(kind)).json() == {
                "message": "No prompts found matching the criteria for export.",
                "file_content_b64": None,
                "file_path": None,
            }
        keywords = client.get(_url("keywords")).json()
        assert (
            base64.b64decode(keywords["file_content_b64"])
            == b"Keyword,Associated Prompts,Number of Prompts,Authors\r\n"
        )
    assert list(export_folder.iterdir()) == []


def test_markdown_formatting_failure_cleans_archive_and_creates_no_plaintext(database, export_folder, monkeypatch):
    db = database("writer")
    _add(db, "a", "first body")
    _add(db, "b", "second body")
    monkeypatch.setattr(db, "fetch_keywords_for_prompts", lambda ids: {ids[0]: ["tag"], ids[1]: [None]})
    result, path = export_prompts_formatted(db, "markdown")
    assert path == "None", result
    assert list(export_folder.iterdir()) == []


@pytest.mark.parametrize("template", ["Basic Template", "Detailed Template"])
def test_markdown_field_selection_keeps_identity_and_omits_excluded_fields(database, export_folder, template):
    db = database("writer")
    identity = _add(db, "Readable", "private-body")
    status, path = export_prompts_formatted(db, "markdown", None, False, False, False, False, False, template)
    assert path != "None", status
    with zipfile.ZipFile(path) as archive:
        content = archive.read("Readable.md").decode()
    assert "Readable" in content and identity in content
    assert "private-body" not in content and "writer" not in content


@pytest.mark.parametrize("populated", [False, True])
def test_unsupported_export_format_is_independent_of_database_contents(database, export_folder, populated):
    db = database("owner")
    if populated:
        _add(db, "sample", "content")
    with TestClient(_app({"owner": db}), headers={"x-fixture-owner": "owner"}) as client:
        response = client.get(_url("xml"))
        assert response.status_code == 422
        assert response.json()["detail"][0]["loc"] == ["query", "export_format"]
    assert not list(export_folder.iterdir())
