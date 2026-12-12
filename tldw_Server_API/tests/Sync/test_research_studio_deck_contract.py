"""Linked Studio decks preserve only verified, in-document slide media."""

import base64
import hashlib
import json

import pytest

from tldw_Server_API.app.core.Sync_Contracts.research_studio_files import describe_file

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/a5kAAAAASUVORK5CYII=")
WAV = b"RIFF" + (36).to_bytes(4, "little") + b"WAVEfmt " + bytes(28)
IMAGE = "sha256:" + hashlib.sha256(PNG).hexdigest()
AUDIO = "sha256:" + hashlib.sha256(WAV).hexdigest()


def fixture_deck():
    return {
        "title": "Field trip",
        "slides": [
            {
                "content": "Map",
                "metadata": {
                    "images": [{"asset_ref": IMAGE, "width": 1, "alt": "Route"}],
                    "studio": {
                        "transition": "fade",
                        "timing_mode": "manual",
                        "manual_duration_ms": 700,
                        "audio": {"asset_ref": AUDIO, "duration_ms": 510},
                    },
                },
            },
            {"content": "Return", "metadata": {"images": [{"asset_ref": IMAGE, "alt": "Route back"}]}},
        ],
        "assets": {
            IMAGE: {"mime": "image/png", "data_b64": base64.b64encode(PNG).decode("ascii")},
            AUDIO: {"mime": "audio/wav", "data_b64": base64.b64encode(WAV).decode("ascii")},
        },
    }


def test_complete_linked_presentation_is_one_verified_studio_original():
    data = json.dumps(fixture_deck()).encode()
    descriptor = describe_file("slides", "field.json", data)
    assert descriptor["size_bytes"] == len(data)
    assert descriptor["sha256"] == hashlib.sha256(data).hexdigest()
    assert descriptor["mime_type"] == "application/json"


def test_repeated_media_encodes_once_and_validates_slide_relationships():
    from tldw_Server_API.app.core.Sync_Contracts.research_studio_deck import DeckAssets, read_deck

    assets = DeckAssets()
    assert not assets
    assert assets.add("image/png", PNG) == IMAGE
    assert assets.add("audio/x-wav", WAV) == AUDIO
    assert assets.add("image/png", PNG) == IMAGE
    assert assets
    deck = fixture_deck()
    del deck["assets"]
    encoded = assets.encode(deck)
    assert read_deck(encoded) == fixture_deck()
    assert encoded.count(base64.b64encode(PNG)) == 1
    assert "assets" not in deck


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["assets"].pop(IMAGE),
        lambda d: d["assets"][IMAGE].update(data_b64="aW52YWxpZA=="),
        lambda d: d["assets"][IMAGE].update(mime="image/jpeg"),
        lambda d: d["assets"][IMAGE].update(storage_path="private"),
        lambda d: d["assets"][AUDIO].update(data_b64="a!"),
        lambda d: d["assets"][AUDIO].update(mime=[]),
        lambda d: d["slides"][0]["metadata"]["studio"].pop("audio"),
        lambda d: d["slides"][0]["metadata"]["studio"]["audio"].update(asset_ref="output:1"),
        lambda d: d["slides"][0]["metadata"]["studio"]["audio"].update(asset_ref=IMAGE),
        lambda d: d["slides"][0]["metadata"]["studio"]["audio"].update(duration_ms=True),
        lambda d: d["slides"][0]["metadata"]["studio"].update(manual_duration_ms=300001),
        lambda d: d["slides"][0]["metadata"]["images"][0].update(asset_ref=AUDIO),
        lambda d: d["slides"][0]["metadata"]["images"][0].update(asset_ref="https://example.org"),
        lambda d: d["slides"][0]["metadata"]["images"][0].update(width=-1),
        lambda d: d["slides"][0]["metadata"].update(images=[{"asset_ref": IMAGE}] * 11),
        lambda d: d["slides"][0]["metadata"].update(relative_path="file"),
        lambda d: d["slides"][1].update(metadata=None),
    ],
)
def test_invalid_links_cannot_be_published(change):
    deck = fixture_deck()
    change(deck)
    with pytest.raises(ValueError):
        describe_file("slides", "field.json", json.dumps(deck).encode())


def test_duplicate_keys_and_oversized_media_or_text_are_rejected():
    from tldw_Server_API.app.core.Sync_Contracts.research_studio_deck import DeckAssets

    with pytest.raises(ValueError):
        describe_file("slides", "dup.json", b'{"title":"a","slides":[{"content":"a","content":"b"}]}')
    with pytest.raises(ValueError):
        DeckAssets().add("image/png", PNG + bytes(5 * 1024 * 1024))
    with pytest.raises(ValueError):
        DeckAssets().add("image/png", WAV)
    deck = fixture_deck()
    deck["title"] = "x" * (4 * 1024 * 1024)
    with pytest.raises(ValueError):
        describe_file("slides", "large.json", json.dumps(deck).encode())


def test_large_media_remains_separate_from_the_plain_deck_text_limit():
    from tldw_Server_API.app.core.Sync_Contracts.research_studio_deck import DeckAssets

    assets = DeckAssets()
    audio = WAV + bytes(4 * 1024 * 1024)
    ref = assets.add("audio/wav", audio)
    deck = {
        "title": "Audio",
        "slides": [{"content": "Recording", "metadata": {"studio": {"audio": {"asset_ref": ref}}}}],
    }
    original = assets.encode(deck)
    assert describe_file("slides", "large.json", original)["size_bytes"] == len(original) > 4 * 1024 * 1024


def test_history_requires_the_exact_prior_only_asset_set():
    prior = fixture_deck()
    assets = prior.pop("assets")
    current = {"title": "Closing", "slides": [prior["slides"][1]], "assets": {IMAGE: assets[IMAGE]}}
    history = {"versions": [prior], "assets": {AUDIO: assets[AUDIO]}}

    def describe(value):
        return describe_file("slides", "field.json", json.dumps(dict(current, history=value)).encode())

    assert describe(history)["mime_type"] == "application/json"
    for bad in (
        {"versions": [prior]},
        {**history, "assets": assets},
        {**history, "assets": {AUDIO: {**assets[AUDIO], "data_b64": base64.b64encode(WAV + b"tampered").decode()}}},
        {**history, "versions": [prior, prior]},
        {**history, "versions": [prior, {"title": current["title"], "slides": current["slides"]}]},
        {**history, "versions": [{"title": "No media", "slides": [{"content": "Earlier"}]}]},
    ):
        with pytest.raises(ValueError):
            describe(bad)
