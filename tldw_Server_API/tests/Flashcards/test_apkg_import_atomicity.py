"""Exercise APKG write boundaries through the real HTTP route and ChaCha stores."""

from __future__ import annotations

import io
from contextlib import contextmanager
import json
import zipfile
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints.flashcards import router
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    KeywordPublicationCommittedCleanupError,
)
from tldw_Server_API.app.core.Flashcards.apkg_exporter import export_apkg_from_rows
from tldw_Server_API.app.core.Flashcards.asset_refs import extract_flashcard_asset_uuids

pytestmark = pytest.mark.integration
_URL = "/api/v1/flashcards/import/apkg"


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[CharactersRAGDB]:
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    database = CharactersRAGDB(str(tmp_path / "cards.db"), client_id="1", backend=backend)
    try:
        database.flashcard_store.add_deck("Original")
        yield database
    finally:
        database.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


@pytest.fixture
def client(db: CharactersRAGDB) -> Iterator[TestClient]:
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(router, prefix="/api/v1")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_auth_principal] = lambda: SimpleNamespace(user_id=1, roles=["admin"], permissions=[])
    with TestClient(app) as session:
        yield session


def _image() -> bytes:
    out = io.BytesIO()
    Image.new("RGBA", (2, 2), "green").save(out, format="PNG")
    return out.getvalue()


def _package(*, invalid_media: bool = False, invalid_note: bool = False, shared: bool = False) -> bytes:
    def load(identifier: str) -> dict[str, Any]:
        content = b"invalid image" if invalid_media and identifier == "two" else _image()
        return {"content": content, "mime_type": "image/png", "original_filename": f"{identifier}.png"}

    rows = []
    for index, identifier in enumerate(("one", "one" if shared else "two")):
        ref = f"![figure](flashcard-asset://{identifier})"
        rows.append(
            {
                "front": f"question {index} {ref}",
                "back": "x" * 500 if invalid_note and index == 1 else ref,
                "deck_name": "Imported",
                "tags_json": json.dumps([f"topic{index}"]),
            }
        )
    return export_apkg_from_rows(rows, asset_loader=load)


def _counts(db: CharactersRAGDB) -> dict[str, int]:
    keywords = db.keyword_store.count_keywords()
    with db.transaction() as conn:
        return {
            "decks": conn.execute("SELECT COUNT(*) AS n FROM decks").fetchone()["n"],
            "cards": conn.execute("SELECT COUNT(*) AS n FROM flashcards").fetchone()["n"],
            "images": conn.execute("SELECT COUNT(*) AS n FROM flashcard_assets").fetchone()["n"],
            "unattached": conn.execute("SELECT COUNT(*) AS n FROM flashcard_assets WHERE card_id IS NULL").fetchone()[
                "n"
            ],
            "links": conn.execute("SELECT COUNT(*) AS n FROM flashcard_keywords").fetchone()["n"],
            "keywords": keywords,
        }


def _upload(package: bytes) -> dict[str, tuple[str, bytes, str]]:
    return {"file": ("images.apkg", package, "application/apkg")}


@pytest.mark.parametrize(
    "boundary", ["add_flashcard_asset", "_reconcile_flashcard_assets_locked", "_replace_flashcard_keyword_links"]
)
def test_failed_final_write_rolls_back_the_archive_and_retry_is_clean(
    db: CharactersRAGDB, client: TestClient, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    package = _package(shared=True)
    before = _counts(db)
    original = getattr(db.flashcard_store, boundary)
    attempts = 0

    def fail_second(*args: Any, **kwargs: Any) -> Any:
        nonlocal attempts
        result = original(*args, **kwargs)
        attempts += 1
        if attempts == 2:
            raise CharactersRAGDBError("private backend detail")
        return result

    with monkeypatch.context() as fault:
        fault.setattr(db.flashcard_store, boundary, fail_second)
        failure = client.post(_URL, files=_upload(package))
    assert attempts == 2  # nosec B101
    assert (failure.status_code, failure.json()["detail"]) == (500, "Failed to import flashcards")  # nosec B101
    assert _counts(db) == before  # nosec B101
    retry = client.post(_URL, files=_upload(package))
    assert retry.status_code == 200, retry.text  # nosec B101
    assert retry.json()["imported"] == 2 and not retry.json()["errors"]  # nosec B101
    saved = _counts(db)
    assert saved["images"] == saved["cards"] == saved["links"] == 2  # nosec B101
    assert saved["unattached"] == 0  # nosec B101
    image_ids = set()
    for item in retry.json()["items"]:
        card = db.flashcard_store.get_flashcard(item["uuid"])
        [asset_id] = extract_flashcard_asset_uuids(card["front"])
        assert extract_flashcard_asset_uuids(card["back"]) == [asset_id]  # nosec B101
        assert db.flashcard_store.get_flashcard_asset(asset_id)["card_uuid"] == item["uuid"]  # nosec B101
        assert db.flashcard_store.get_flashcard_asset_content(asset_id) == _image()  # nosec B101
        image_ids.add(asset_id)
    assert len(image_ids) == 2  # nosec B101


def test_invalid_late_image_creates_no_blobs(
    db: CharactersRAGDB, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _counts(db)
    writes = []
    original = db.flashcard_store.add_flashcard_asset

    def record_write(**kwargs: Any) -> str:
        writes.append(kwargs["original_filename"])
        return original(**kwargs)

    monkeypatch.setattr(db.flashcard_store, "add_flashcard_asset", record_write)
    response = client.post(_URL, files=_upload(_package(invalid_media=True)))
    assert response.status_code == 400, response.text  # nosec B101
    assert not writes  # nosec B101
    assert _counts(db) == before  # nosec B101


def test_stored_image_cap_counts_each_accepted_card_once(
    db: CharactersRAGDB, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _counts(db)
    monkeypatch.setenv("FLASHCARDS_APKG_MAX_MEDIA_BYTES", str(len(_image())))
    rejected = client.post(_URL, files=_upload(_package(shared=True)))
    assert rejected.status_code == 400  # nosec B101
    assert "APKG media exceeds max total size" in rejected.json()["detail"]  # nosec B101
    assert _counts(db) == before  # nosec B101
    mixed = client.post(_URL, files=_upload(_package(shared=True, invalid_note=True)), params={"max_field_length": 128})
    assert mixed.status_code == 200, mixed.text  # nosec B101
    assert mixed.json()["imported"] == 1 and len(mixed.json()["errors"]) == 1  # nosec B101
    saved = _counts(db)
    assert saved["images"] == saved["cards"] == 1 and saved["unattached"] == 0  # nosec B101


def test_committed_archive_cleanup_error_does_not_invite_duplicate_import(
    db: CharactersRAGDB, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    publication = db._keyword_publication

    @contextmanager
    def cleanup_failure(*args: Any, **kwargs: Any) -> Iterator[Any]:
        with publication(*args, **kwargs) as conn:
            yield conn
        raise KeywordPublicationCommittedCleanupError("committed")

    monkeypatch.setattr(db, "_keyword_publication", cleanup_failure)
    response = client.post(_URL, files=_upload(_package(shared=True)))
    assert _counts(db)["cards"] == 2, response.text  # nosec B101
    assert response.status_code == 200, response.text  # nosec B101
    assert response.json()["imported"] == 2  # nosec B101


def test_all_invalid_notes_leave_no_decks_or_assets(db: CharactersRAGDB, client: TestClient) -> None:
    before = _counts(db)
    response = client.post(_URL, files=_upload(_package()), params={"max_field_length": 10})
    assert response.status_code == 200, response.text  # nosec B101
    result = response.json()
    assert result["imported"] == 0 and result["items"] == []  # nosec B101
    assert [error["index"] for error in result["errors"]] == [1, 2]  # nosec B101
    assert _counts(db) == before  # nosec B101


def test_bad_zip_checksum_on_last_image_returns_archive_error(db: CharactersRAGDB, client: TestClient) -> None:
    before = _counts(db)
    stored = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(_package())) as archive, zipfile.ZipFile(stored, "w") as output:
        for name in archive.namelist():
            output.writestr(name, archive.read(name))
    corrupted = bytearray(stored.getvalue())
    corrupted[corrupted.rindex(_image())] ^= 1
    response = client.post(_URL, files=_upload(bytes(corrupted)))
    assert (response.status_code, response.json()["detail"]) == (400, "Invalid APKG archive")  # nosec B101
    assert _counts(db) == before  # nosec B101
