"""Character interchange through the mounted API, real stores, and portable card parsers."""

import base64
import io
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from tldw_Server_API.app.api.v1.endpoints import characters_endpoint as endpoint
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Character_Chat.ccv3_parser import validate_v3_card
from tldw_Server_API.app.core.Character_Chat.world_book_manager import WorldBookService
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration
PREFIX = "/api/v1/characters"


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def database(request, tmp_path):
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(tmp_path / "cards.db", client_id="21", owner_user_id="21", backend=backend)
    try:
        yield db
    finally:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


def _client(db):
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(endpoint.router, prefix=PREFIX)
    app.dependency_overrides[endpoint.get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[endpoint.get_request_user] = lambda: User(id=21, username="interchange")
    return TestClient(app, raise_server_exceptions=False)


def _image(format="PNG"):
    buffer = io.BytesIO()
    with Image.new("RGB", (3, 2), (24, 72, 162)) as image:
        image.save(buffer, format=format)
    return buffer.getvalue()


def _create(client, **payload):
    response = client.post(PREFIX + "/", json=payload)
    assert response.status_code == 201, response.text  # nosec B101 - pytest assertion
    return response.json()["id"]


def _import(client, content, filename="card.json", mime="application/json"):
    response = client.post(PREFIX + "/import", files={"character_file": (filename, content, mime)})
    assert response.status_code == 201, response.text  # nosec B101 - pytest assertion
    return response.json()["character"]["id"]


def _embedded(content):
    with Image.open(io.BytesIO(content)) as image:
        image.load()
        return json.loads(base64.b64decode(image.info["chara"]))


@pytest.mark.parametrize("rich", [False, True])
@pytest.mark.parametrize("native_is_source", [False, True])
def test_default_v3_round_trip_through_fresh_store(database, tmp_path, rich, native_is_source):
    other = CharactersRAGDB(tmp_path / "fresh.db", client_id="21", owner_user_id="21")
    source, target = (database, other) if native_is_source else (other, database)
    png = _image()
    fields = {"name": "An ordinary card"}
    if rich:
        fields.update(
            description="A patient guide",
            first_message="Hello",
            alternate_greetings=["Hi"],
            tags=["guide"],
            extensions={"test": {"active": False}},
            image_base64="data:image/png;base64," + base64.b64encode(png).decode(),
        )
    try:
        with _client(source) as before, _client(target) as after:
            cid = _create(before, **fields)
            exported = before.get(f"{PREFIX}/{cid}/export")
            assert exported.status_code == 200, exported.text  # nosec B101 - pytest assertion
            card = exported.json()
            assert validate_v3_card(card) == (True, [])  # nosec B101 - pytest assertion
            new_id = _import(after, exported.content)
            restored = after.get(f"{PREFIX}/{new_id}")
            assert restored.status_code == 200, restored.text  # nosec B101 - pytest assertion
            row = restored.json()
            assert row["name"] == fields["name"]  # nosec B101 - pytest assertion
            assert (row.get("description") or "") == fields.get("description", "")  # nosec B101 - pytest assertion
            assert (row.get("first_message") or "") == fields.get("first_message", "")  # nosec B101 - pytest assertion
            if rich:
                assert row["alternate_greetings"] == fields["alternate_greetings"]  # nosec B101 - pytest assertion
                assert row["tags"] == fields["tags"] and row["extensions"] == fields["extensions"]  # nosec B101 - pytest assertion
                saved = before.get(f"{PREFIX}/{cid}").json()["image_base64"]
                assert card["character_image"] == card["data"]["char_image"] == saved  # nosec B101 - pytest assertion
                # Public image ingestion may normalize the upload to WebP. Compare
                # decoded images through both ordinary storage boundaries.
                with Image.open(io.BytesIO(base64.b64decode(row["image_base64"]))) as restored_image:
                    with Image.open(io.BytesIO(base64.b64decode(saved))) as stored_image:
                        assert restored_image.size == stored_image.size == (3, 2)  # nosec B101 - pytest assertion
                        assert restored_image.convert("RGB").tobytes() == stored_image.convert("RGB").tobytes()  # nosec B101 - pytest assertion
            else:
                assert "character_image" not in card  # nosec B101 - pytest assertion
                assert row.get("image_base64") is None  # nosec B101 - pytest assertion
    finally:
        other.close_all_connections()


@pytest.mark.parametrize("key", ["char_image", "image", "character_image"])
def test_v3_legacy_avatar_aliases_are_readable(database, key):
    png = _image()
    image = "data:image/png;base64," + base64.b64encode(png).decode()
    card = {
        "spec": "chara_card_v3",
        "spec_version": "3.0",
        "data": {"name": "Older card", "description": "", "first_mes": ""},
    }
    (card if key == "character_image" else card["data"])[key] = image
    with _client(database) as client:
        baseline = _create(client, name="Same avatar", image_base64=image)
        cid = _import(client, json.dumps(card).encode())
        restored = client.get(f"{PREFIX}/{cid}").json()
        assert base64.b64decode(restored["image_base64"]) == base64.b64decode(  # nosec B101 - pytest assertion
            client.get(f"{PREFIX}/{baseline}").json()["image_base64"]
        )


@pytest.mark.parametrize("kind", ["PNG", "WEBP", None])
def test_raw_json_export_has_one_decodable_avatar_and_preserves_columns(database, kind):
    image = _image(kind) if kind else None
    record = {"name": "Raw card", "creator": "Someone", "extensions": {"zero": 0}}
    if image:
        record["image"] = image
    cid = database.add_character_card(record)
    with _client(database) as client:
        response = client.get(f"{PREFIX}/{cid}/export", params={"format": "json"})
    assert response.status_code == 200, response.text  # nosec B101 - pytest assertion
    raw = response.json()
    assert (raw["name"], raw["creator"], raw["extensions"]) == ("Raw card", "Someone", {"zero": 0})  # nosec B101 - pytest assertion
    if image:
        assert base64.b64decode(raw["character_image"]) == image  # nosec B101 - pytest assertion
        assert raw.get("image") is None  # nosec B101 - pytest assertion
    else:
        assert "character_image" not in raw and raw.get("image") is None  # nosec B101 - pytest assertion


@pytest.mark.parametrize("format", ["v2", "v3", "png", "json"])
def test_attached_world_books_opt_in_and_linkage(database, format):
    cid = database.add_character_card({"name": "Book reader", "extensions": {"keep": {"value": 0}}})
    other = database.add_character_card({"name": "Unrelated reader"})
    svc = WorldBookService(database)
    bid = svc.create_world_book("Atlas", description="An old map")
    entry = svc.add_entry(bid, ["coast"], "Amber coast")
    off = svc.create_world_book("Disabled link")
    private = svc.create_world_book("Different character")
    svc.attach_to_character(bid, cid)
    svc.attach_to_character(off, cid, enabled=False)
    svc.attach_to_character(private, other)
    with _client(database) as client:

        def export(include):
            res = client.get(f"{PREFIX}/{cid}/export", params={"format": format, "include_world_books": include})
            assert res.status_code == 200, res.text  # nosec B101 - pytest assertion
            return _embedded(res.content) if format == "png" else res.json()

        slim = export(False)
        full = export(True)
        assert "world_books" not in slim  # nosec B101 - pytest assertion
        assert [b["id"] for b in full["world_books"]] == [bid]  # nosec B101 - pytest assertion
        book = full["world_books"][0]
        assert (book["name"], book["description"]) == ("Atlas", "An old map")  # nosec B101 - pytest assertion
        assert [(e["id"], e["content"]) for e in book["entries"]] == [(entry, "Amber coast")]  # nosec B101 - pytest assertion
        if format in {"v2", "png"}:
            assert slim["data"]["extensions"] == {"keep": {"value": 0}, "world_book_links": [bid]}  # nosec B101 - pytest assertion
            assert full["data"]["extensions"] == slim["data"]["extensions"]  # nosec B101 - pytest assertion
        no_books = database.add_character_card({"name": "No books"})
        empty = client.get(f"{PREFIX}/{no_books}/export", params={"format": format, "include_world_books": True})
        value = _embedded(empty.content) if format == "png" else empty.json()
        assert "world_books" not in value  # nosec B101 - pytest assertion


def test_png_metadata_equals_v2_without_encoding_unused_avatar(database, monkeypatch):
    png = _image()
    cid = database.add_character_card({"name": "PNG carrier", "image": png, "tags": ["portable"]})
    svc = WorldBookService(database)
    bid = svc.create_world_book("Included")
    svc.attach_to_character(bid, cid)
    with _client(database) as client:
        response = client.get(f"{PREFIX}/{cid}/export", params={"format": "v2", "include_world_books": True})
        assert response.status_code == 200, response.text  # nosec B101 - pytest assertion
        card = response.json()
        card.pop("character_image")
        card["data"].pop("char_image")
        encode = base64.b64encode

        def observe(data, *args, **kwargs):
            if data == png:
                pytest.fail("PNG export encoded a duplicate copy of its carrier image")
            return encode(data, *args, **kwargs)

        monkeypatch.setattr(base64, "b64encode", observe)
        response = client.get(f"{PREFIX}/{cid}/export", params={"format": "png", "include_world_books": True})
    assert response.status_code == 200, response.text  # nosec B101 - pytest assertion
    assert _embedded(response.content) == card  # nosec B101 - pytest assertion
    with Image.open(io.BytesIO(response.content)) as image:
        assert image.size == (3, 2) and image.getpixel((0, 0)) == (24, 72, 162)  # nosec B101 - pytest assertion


def test_legacy_nulls_and_original_png_survive_v3_export(database):
    png = _image()
    cid = database.add_character_card({"name": "Legacy", "image": png})
    with _client(database) as client:
        response = client.get(f"{PREFIX}/{cid}/export")
    assert response.status_code == 200, response.text  # nosec B101 - pytest assertion
    card = response.json()
    assert validate_v3_card(card) == (True, [])  # nosec B101 - pytest assertion
    assert card["data"]["extensions"] == {} and card["data"]["alternate_greetings"] == [] and card["data"]["tags"] == []  # nosec B101 - pytest assertion
    assert base64.b64decode(card["data"]["char_image"]) == png  # nosec B101 - pytest assertion


def test_png_export_preserves_normal_uploaded_carrier_and_is_importable(database, tmp_path):
    other = CharactersRAGDB(tmp_path / "png-fresh.db", client_id="21", owner_user_id="21")
    try:
        with _client(database) as before, _client(other) as after:
            cid = _create(
                before, name="Painted", image_base64="data:image/png;base64," + base64.b64encode(_image()).decode()
            )
            stored = base64.b64decode(before.get(f"{PREFIX}/{cid}").json()["image_base64"])
            response = before.get(f"{PREFIX}/{cid}/export", params={"format": "png"})
            assert response.status_code == 200, response.text  # nosec B101 - pytest assertion
            with Image.open(io.BytesIO(stored)) as src, Image.open(io.BytesIO(response.content)) as exported:
                assert exported.size == src.size == (3, 2)  # nosec B101 - pytest assertion
                assert exported.convert("RGB").tobytes() == src.convert("RGB").tobytes()  # nosec B101 - pytest assertion
            imported = _import(after, response.content, "card.png", "image/png")
            assert after.get(f"{PREFIX}/{imported}").json()["name"] == "Painted"  # nosec B101 - pytest assertion
    finally:
        other.close_all_connections()


@pytest.mark.parametrize("prior_key", ["chara", "character"])
def test_reexported_png_import_reads_the_current_card(database, tmp_path, prior_key):
    from PIL.PngImagePlugin import PngInfo

    previous = {
        "spec": "chara_card_v2",
        "spec_version": "2.0",
        "data": {"name": "Previous", "description": "Old", "first_mes": "Before"},
    }
    previous_b64 = base64.b64encode(json.dumps(previous).encode()).decode()
    metadata = PngInfo()
    metadata.add_text(prior_key, previous_b64)
    metadata.add_itxt("CCV3", previous_b64)
    metadata.add_text("Attribution", "Artist")
    buf = io.BytesIO()
    with Image.new("RGB", (3, 2), (24, 72, 162)) as image:
        image.save(buf, format="PNG", pnginfo=metadata)
    cid = database.add_character_card({"name": "Current", "description": "Edited", "image": buf.getvalue()})
    other = CharactersRAGDB(tmp_path / "updated-fresh.db", client_id="21", owner_user_id="21")
    try:
        with _client(database) as old, _client(other) as fresh:
            response = old.get(f"{PREFIX}/{cid}/export", params={"format": "png"})
            assert response.status_code == 200, response.text  # nosec B101 - pytest assertion
            assert previous_b64.encode("ascii") not in response.content  # nosec B101 - pytest assertion
            assert _embedded(response.content)["data"]["name"] == "Current"  # nosec B101 - pytest assertion
            new_id = _import(fresh, response.content, "edited.png", "image/png")
            assert fresh.get(f"{PREFIX}/{new_id}").json()["name"] == "Current"  # nosec B101 - pytest assertion
            with Image.open(io.BytesIO(response.content)) as image:
                assert image.info["Attribution"] == "Artist"  # nosec B101 - pytest assertion
                assert "character" not in image.info and "CCV3" not in image.info  # nosec B101 - pytest assertion
    finally:
        other.close_all_connections()


def test_png_encoder_strips_card_text_chunks_and_falls_back_on_malformed_png():
    import struct

    from PIL.PngImagePlugin import PngInfo

    stale = base64.b64encode(json.dumps({"data": {"name": "StaleSecret"}}).encode()).decode()
    metadata = PngInfo()
    metadata.add_text("Chara", stale)
    metadata.add_text("Character", stale, zip=True)
    metadata.add_itxt("ccv3", stale)
    metadata.add_text("Attribution", "Artist")
    buf = io.BytesIO()
    with Image.new("RGB", (3, 2), (24, 72, 162)) as image:
        image.save(buf, format="PNG", pnginfo=metadata)

    card_json = json.dumps({"spec": "chara_card_v2", "spec_version": "2.0", "data": {"name": "Fresh"}})
    reencoded = endpoint._encode_png_with_chara_metadata(buf.getvalue(), card_json)
    assert stale.encode("ascii") not in reencoded  # nosec B101 - pytest assertion

    # Walk PNG chunks to verify only one card text chunk remains and non-card text is kept.
    text_keywords = []
    pos = 8
    while pos + 8 <= len(reencoded):
        length = struct.unpack(">I", reencoded[pos : pos + 4])[0]
        ctype = reencoded[pos + 4 : pos + 8]
        cdata = reencoded[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype in {b"tEXt", b"zTXt", b"iTXt"}:
            text_keywords.append(cdata.partition(b"\x00")[0].decode("latin-1"))
    assert text_keywords == ["Attribution", "chara"]  # nosec B101 - pytest assertion
    assert _embedded(reencoded)["data"]["name"] == "Fresh"  # nosec B101 - pytest assertion

    # Truncated PNG (missing IEND) falls back to a valid 1x1 PNG carrier.
    truncated = buf.getvalue()[:-12]
    fallback = endpoint._encode_png_with_chara_metadata(truncated, card_json)
    assert _embedded(fallback)["data"]["name"] == "Fresh"  # nosec B101 - pytest assertion
    with Image.open(io.BytesIO(fallback)) as image:
        assert image.size == (1, 1)  # nosec B101 - pytest assertion


def test_imported_link_hints_do_not_override_scoped_live_attachments(database, tmp_path):
    cid = database.add_character_card(
        {"name": "Linked card", "extensions": {"world_book_links": [987654], "other": False}}
    )
    service = WorldBookService(database)
    actual = service.create_world_book("Archived map")
    disabled = service.add_entry(actual, ["old"], "Disabled text", enabled=False)
    foreign_backend = database.backend if database.backend_type == BackendType.POSTGRESQL else None
    foreign = CharactersRAGDB(tmp_path / "foreign.db", client_id="45", owner_user_id="45", backend=foreign_backend)
    try:
        other_service = WorldBookService(foreign)
        other_service.create_world_book("Distinct ID in the other SQLite file")
        wrong = other_service.create_world_book("Another user's book")
        with _client(database) as client:
            # A legacy reference can round-trip as opaque metadata without hydrating any book.
            offline = client.get(f"{PREFIX}/{cid}/export", params={"format": "v2", "include_world_books": True}).json()
            assert offline["data"]["extensions"]["world_book_links"] == [987654]  # nosec B101 - pytest assertion
            assert "world_books" not in offline  # nosec B101 - pytest assertion
            for invalid in [wrong, 987654]:
                denied = client.post(f"{PREFIX}/{cid}/world-books", json={"world_book_id": invalid})
                assert denied.status_code == 404, denied.text  # nosec B101 - pytest assertion
            attached = client.post(f"{PREFIX}/{cid}/world-books", json={"world_book_id": actual})
            assert attached.status_code == 200, attached.text  # nosec B101 - pytest assertion
            for format in ["v2", "png"]:
                response = client.get(f"{PREFIX}/{cid}/export", params={"format": format, "include_world_books": True})
                assert response.status_code == 200, response.text  # nosec B101 - pytest assertion
                card = _embedded(response.content) if format == "png" else response.json()
                assert card["data"]["extensions"] == {"world_book_links": [actual], "other": False}  # nosec B101 - pytest assertion
                assert [book["id"] for book in card["world_books"]] == [actual]  # nosec B101 - pytest assertion
                assert [entry["id"] for entry in card["world_books"][0]["entries"]] == [disabled]  # nosec B101 - pytest assertion
            missing = client.get(f"{PREFIX}/999999/export", params={"format": "v2", "include_world_books": True})
            assert missing.status_code == 404  # nosec B101 - pytest assertion
    finally:
        foreign.close_all_connections()


def test_export_reads_and_converts_avatar_off_the_request_loop(database, monkeypatch):
    import asyncio

    cid = database.add_character_card({"name": "Slow export", "image": _image("WEBP")})
    read = WorldBookService.get_character_world_books
    observations = []

    def checked_read(self, *args, **kwargs):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            observations.append("worker")
        else:
            observations.append("request-loop")
        return read(self, *args, **kwargs)

    monkeypatch.setattr(WorldBookService, "get_character_world_books", checked_read)
    with _client(database) as client:
        response = client.get(f"{PREFIX}/{cid}/export", params={"format": "png", "include_world_books": True})
    assert response.status_code == 200, response.text  # nosec B101 - pytest assertion
    assert observations == ["worker"]  # nosec B101 - pytest assertion


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [False, True])
async def test_direct_export_keeps_caller_transaction_visibility(database, scoped):
    from contextlib import nullcontext

    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation

    with chacha_operation() if scoped else nullcontext(), database.transaction():
        card_id = database.add_character_card({"name": "Uncommitted card"})
        card = await endpoint.export_character(card_id, "v3", False, database)
        assert card["data"]["name"] == "Uncommitted card"  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_direct_export_keeps_connection_local_sqlite_memory():
    database = CharactersRAGDB(":memory:", client_id="21")
    try:
        card_id = database.add_character_card({"name": "Memory card"})
        card = await endpoint.export_character(card_id, "v3", False, database)
        assert card["data"]["name"] == "Memory card"  # nosec B101 - pytest assertion
    finally:
        database.close_all_connections()
