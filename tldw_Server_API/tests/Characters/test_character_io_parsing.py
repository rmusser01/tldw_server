"""Character import diagnostics and PNG fallback compatibility."""

import io
import json
from unittest.mock import Mock

import pytest
from loguru import logger
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from tldw_Server_API.app.core.Character_Chat.modules import character_io
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


@pytest.fixture
def diagnostics():
    """Capture formatted parser diagnostics, including debug messages."""
    messages = []
    sink = logger.add(messages.append, format="{level} {message}", level="DEBUG")
    try:
        yield messages
    finally:
        logger.remove(sink)


@pytest.mark.unit
@pytest.mark.parametrize("source", ["private-notes-76351", "---\nname: [private-notes-76351\n---"])
def test_text_import_keeps_source_out_of_json_and_yaml_diagnostics(source, diagnostics):
    card = character_io.load_character_card_from_string_content(source)
    assert card["description"] == source
    assert "private-notes-76351" not in "".join(diagnostics)


@pytest.mark.unit
def test_json_diagnostic_identifies_position_without_source(diagnostics):
    parsed, errors = character_io.import_character_card_from_json_string(
        '\u00a0\n{"name":"private-card-25732",\n"data": }', include_validation_errors=True
    )
    assert parsed is None and errors
    output = "".join(diagnostics)
    assert "private-card-25732" not in output
    assert "line 3 column 9" in output


@pytest.mark.unit
def test_valid_and_invalid_card_diagnostics_keep_names_and_specs_out_of_logs(diagnostics):
    valid_card = {
        "name": "private-card-name-4821",
        "description": "d",
        "personality": "p",
        "scenario": "s",
        "first_mes": "hi",
        "mes_example": "ex",
    }
    parsed, errors = character_io.import_character_card_from_json_string(
        json.dumps(valid_card), include_validation_errors=True
    )
    assert parsed and parsed["name"] == "private-card-name-4821" and not errors

    invalid_v2 = {
        "spec": "chara_card_v2",
        "spec_version": "private-ver-4821",
        "data": {"name": "private-name-4821"},
    }
    bad_parsed, bad_errors = character_io.import_character_card_from_json_string(
        json.dumps(invalid_v2), include_validation_errors=True
    )
    assert bad_parsed is None and bad_errors
    output = "".join(diagnostics)
    assert all(
        marker not in output for marker in ("private-card-name-4821", "private-ver-4821", "private-name-4821")
    )


@pytest.mark.integration
def test_skipped_message_diagnostics_include_only_index_and_shape(diagnostics):
    db = CharactersRAGDB(":memory:", client_id="test")
    try:
        char_id = db.add_character_card({"name": "Reader", "description": "Test character"})
        entries = [
            {"role": "user", "content": "accepted"},
            {"role": "tool", "content": " ", "name": "private-tool-374", "metadata": {"body": "private-meta-243"}},
            "private-transcript-873",
        ]
        conversation, _ = character_io.load_chat_history_from_file_and_save_to_db(
            db, char_id, file_content=json.dumps({"messages": entries})
        )
        assert [msg["content"] for msg in db.get_messages_for_conversation(conversation)] == ["accepted"]
        output = "".join(diagnostics)
        assert all(
            marker not in output for marker in ("private-tool-374", "private-meta-243", "private-transcript-873")
        )
        assert any("index 1" in message and "dict" in message for message in diagnostics)
        assert any("index 2" in message and "str" in message for message in diagnostics)

        diagnostics.clear()
        pair_conversation, _ = character_io.load_chat_history_from_file_and_save_to_db(
            db, char_id, file_content=json.dumps({"history": {"internal": ["private-pair-4821", ["accepted", "reply"]]}})
        )
        assert [msg["content"] for msg in db.get_messages_for_conversation(pair_conversation)] == ["accepted", "reply"]
        assert "private-pair-4821" not in "".join(diagnostics)
        assert any("index 0" in message and "str" in message for message in diagnostics)
    finally:
        db.close_connection()


@pytest.fixture
def png_fallback(monkeypatch):
    """Make Pillow fail so extraction takes the manual PNG chunk path."""
    monkeypatch.setattr(character_io.Image, "open", Mock(side_effect=OSError("force PNG fallback")))


def _png(info: PngInfo) -> bytes:
    """Create an independent 1×1 PNG with Pillow-generated chunks and CRCs."""
    output = io.BytesIO()
    Image.new("RGB", (1, 1)).save(output, format="PNG", pnginfo=info)
    return output.getvalue()


@pytest.mark.unit
@pytest.mark.parametrize("international", [True, False])
@pytest.mark.parametrize("compressed", [True, False])
def test_png_fallback_matches_pillow_for_plain_and_compressed_text(monkeypatch, international, compressed):
    info = PngInfo()
    expected = json.dumps({"name": "月の猫", "description": "Málaga 🌙"}, ensure_ascii=not international)
    if international:
        info.add_itxt("chara", expected, lang="ja", tkey="登場人物", zip=compressed)
    else:
        info.add_text("chara", expected, zip=compressed)
    png = _png(info)
    assert character_io.extract_json_from_image_file(png) == expected
    monkeypatch.setattr(character_io.Image, "open", Mock(side_effect=OSError("force PNG fallback")))
    assert character_io.extract_json_from_image_file(png) == expected


@pytest.mark.unit
@pytest.mark.parametrize("compressed", [True, False])
def test_international_text_fallback_enforces_decoded_bytes_and_crc(monkeypatch, png_fallback, compressed):
    info = PngInfo()
    expected = json.dumps({"name": "猫" * 40}, ensure_ascii=False)
    info.add_itxt("chara", expected, zip=compressed)
    png = _png(info)
    size = len(expected.encode("utf-8"))
    monkeypatch.setattr(character_io, "MAX_PNG_METADATA_BYTES", size)
    assert character_io.extract_json_from_image_file(png) == expected
    broken = bytearray(png)
    chunk = png.index(b"iTXt")
    crc = chunk + 4 + int.from_bytes(png[chunk - 4 : chunk], "big")
    broken[crc] ^= 1
    assert character_io.extract_json_from_image_file(bytes(broken)) is None
    monkeypatch.setattr(character_io, "MAX_PNG_METADATA_BYTES", size - 1)
    assert character_io.extract_json_from_image_file(png) is None


@pytest.mark.unit
@pytest.mark.parametrize("raw_chunk", [b"chara", b"chara\0\x02\0\0\0", b"chara\0\x01\x01\0\0", b"chara\0\x01", b"chara\0\0\0ja\0"])
def test_international_text_skips_invalid_or_incomplete_headers(png_fallback, raw_chunk):
    info = PngInfo()
    info.add(b"iTXt", raw_chunk + (b"" if raw_chunk == b"chara" else b'{"name":"invalid"}'))
    assert character_io.extract_json_from_image_file(_png(info)) is None


@pytest.mark.unit
def test_uncompressed_international_text_ignores_the_method_byte_like_pillow(png_fallback):
    info = PngInfo()
    info.add(b"iTXt", b"chara\0\0\x01\0\0" + b'{"name":"kept"}')
    assert character_io.extract_json_from_image_file(_png(info)) == '{"name":"kept"}'
    empty_kw = PngInfo()
    empty_kw.add(b"iTXt", b"\0\0\0\0\0" + b'{"name":"kept"}')
    assert character_io.extract_json_from_image_file(_png(empty_kw)) == '{"name":"kept"}'


@pytest.mark.unit
@pytest.mark.parametrize("padding", ["\u00a0", "\u3000", "\x0c"])
def test_json_card_with_non_json_whitespace_still_imports(padding):
    card = {"name": "Padded", "description": "d", "personality": "p", "scenario": "s",
            "first_mes": "hi", "mes_example": "ex"}
    raw = padding + json.dumps(card) + padding
    parsed = character_io.import_character_card_from_json_string(raw)
    assert parsed and parsed["name"] == "Padded"
    loaded = character_io.load_character_card_from_string_content(raw)
    assert loaded and loaded["name"] == "Padded"
