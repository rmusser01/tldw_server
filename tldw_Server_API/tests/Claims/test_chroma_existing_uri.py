"""Strict URI construction without starting a Chroma runtime (TASK-13260.278.18.83.153)."""

import sqlite3
import sys
from contextlib import closing
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from urllib.parse import unquote

import pytest

from tldw_Server_API.app.core.Embeddings.chroma_storage import ExistingClient


def captured_factory_url(monkeypatch, directory):
    """Capture the real factory ABI arguments without constructing the native SDK."""

    class Config:
        def __init__(self, *, hash_type, migration_mode, url):
            self.hash_type = hash_type
            self.migration_mode = migration_mode
            self.url = url

    class Bindings:
        def __init__(self, allow_reset, sqlite_db_config, hnsw_cache_size, persist_path):
            self.allow_reset = allow_reset
            self.config = sqlite_db_config
            self.hnsw_cache_size = hnsw_cache_size
            self.persist_path = persist_path

    fake = SimpleNamespace(
        Bindings=Bindings,
        SqliteDBConfig=Config,
        MigrationHash=SimpleNamespace(MD5=object()),
        MigrationMode=SimpleNamespace(Validate=object()),
    )
    monkeypatch.setitem(sys.modules, "chromadb_rust_bindings", fake)
    return ExistingClient._factory(SimpleNamespace(session=SimpleNamespace(path=directory)))


@pytest.mark.parametrize(
    "directory,pathname",
    [
        (Path("/owned/space % # λ"), "/owned/space % # λ/chroma.sqlite3"),
        (PureWindowsPath("C:/owned/space % # λ"), "/C:/owned/space % # λ/chroma.sqlite3"),
        (PureWindowsPath("//server/share/owned"), "//server/share/owned/chroma.sqlite3"),
    ],
)
def test_existing_factory_uri_has_no_sdk_parent_directory(monkeypatch, directory, pathname):
    native = captured_factory_url(monkeypatch, directory)
    url = native.config.url
    assert url.startswith("file:") and url.endswith("?mode=rw")
    encoded = url[len("file:") : -len("?mode=rw")]
    assert "/" not in encoded and "\\" not in encoded
    assert PureWindowsPath(url).parent == PureWindowsPath(".")
    assert Path(url).parent == Path(".")
    assert unquote(encoded) == pathname
    assert native.allow_reset is False and native.hnsw_cache_size == 5
    assert native.persist_path == str(directory)


def test_existing_factory_uri_opens_the_same_real_sqlite_database(monkeypatch, tmp_path):
    directory = tmp_path / "space % # λ"
    directory.mkdir()
    path = directory / "chroma.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE evidence(value TEXT)")
        db.execute("INSERT INTO evidence VALUES('owned')")
        db.commit()
    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    native = captured_factory_url(monkeypatch, directory)
    with closing(sqlite3.connect(native.config.url, uri=True)) as db:
        assert db.execute("SELECT value FROM evidence").fetchone() == ("owned",)
    assert {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == [
        directory.relative_to(tmp_path),
        path.relative_to(tmp_path),
    ]


@pytest.mark.parametrize("parent_exists", [False, True])
def test_existing_factory_uri_never_creates_an_absent_database(monkeypatch, tmp_path, parent_exists):
    directory = tmp_path / "missing % # λ"
    if parent_exists:
        directory.mkdir()
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    native = captured_factory_url(monkeypatch, directory)
    with pytest.raises(sqlite3.OperationalError):
        with closing(sqlite3.connect(native.config.url, uri=True)):
            pytest.fail("Missing existing-only database was opened")
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == before
