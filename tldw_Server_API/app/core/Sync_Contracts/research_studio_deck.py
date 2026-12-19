"""Portable, self-contained Studio slide snapshots with verified linked media."""

from __future__ import annotations

import base64
import hashlib
import json
import re

from .research_studio_files import _FORMATS, MAX_FILE_BYTES, _matches

MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_AUDIO_BYTES = 50 * 1024 * 1024
MAX_IMAGES_PER_SLIDE = 10
_MAX_STRUCTURE = 4 * 1024 * 1024
_MAX_DURATION_MS = 300_000
_DATA = re.compile(rb'"data_b64"\s*:\s*"([a-zA-Z0-9+/=]+)"')
_MEDIA = {**_FORMATS["audio_overview"], **_FORMATS["infographic"], "gif": "image/gif"}
_EXTENSIONS = {mime: ext for ext, mime in _MEDIA.items()}
_ALIASES = {"audio/x-wav": "audio/wav", "image/jpg": "image/jpeg", "audio/mp3": "audio/mpeg"}


def _require(ok: object) -> None:
    if not ok:
        raise ValueError("Invalid or incomplete Studio presentation")


def canonical_mime(mime: str) -> str:
    """Normalize known output library aliases before creating a portable asset."""
    _require(isinstance(mime, str))
    mime = mime.lower().strip()
    mime = _ALIASES.get(mime, mime)
    _require(mime in _EXTENSIONS)
    return mime


def media_mime(name: str) -> str:
    """Return the portable type for an explicitly selected image or narration."""
    _require(isinstance(name, str))
    stem, _, ext = name.lower().rpartition(".")
    _require(stem and ext in _MEDIA)
    return _MEDIA[ext]


def media_extension(mime: str) -> str:
    """Return a safe extension for export without trusting a remote filename."""
    return _EXTENSIONS[canonical_mime(mime)]


def _limit(mime: str) -> int:
    return MAX_IMAGE_BYTES if mime.startswith("image/") else MAX_AUDIO_BYTES


def _reference(mime: str, data: bytes) -> str:
    _require(isinstance(data, bytes) and 0 < len(data) <= _limit(mime))
    if mime == "image/gif":
        _require(data.startswith((b"GIF87a", b"GIF89a")))
    else:
        _require(_matches(_EXTENSIONS[mime], data))
    return "sha256:" + hashlib.sha256(data).hexdigest()


def asset_bytes(ref: str, asset: dict) -> bytes:
    """Check an asset before serving it to a media reader."""
    _require(isinstance(asset, dict) and asset.keys() == {"mime", "data_b64"})
    mime, encoded = asset["mime"], asset["data_b64"]
    _require(mime == canonical_mime(mime))
    _require(isinstance(encoded, str) and 0 < len(encoded) <= 4 * ((_limit(mime) + 2) // 3))
    data = base64.b64decode(encoded, validate=True)
    _require(_reference(mime, data) == ref)
    return data


def _check_metadata(meta: dict, assets: dict, used: set[str]) -> None:
    def link(item: dict, kind: str) -> None:
        ref = item.get("asset_ref")
        if not isinstance(ref, str):
            raise ValueError("Invalid or incomplete Studio presentation")
        _require(ref in assets and assets[ref]["mime"].startswith(kind + "/"))
        used.add(ref)

    def duration(ms: object) -> None:
        _require(ms is None or (isinstance(ms, (int, float)) and type(ms) in (int, float) and 1 <= ms <= _MAX_DURATION_MS))

    _require(isinstance(meta, dict) and meta.keys() <= {"images", "studio"})
    images = meta.get("images", [])
    _require(isinstance(images, list) and len(images) <= MAX_IMAGES_PER_SLIDE)
    for image in images:
        _require(isinstance(image, dict) and image.keys() <= {"asset_ref", "alt", "width", "height"})
        link(image, "image")
        _require(image.get("alt") is None or isinstance(image["alt"], str))
        for key in ("width", "height"):
            size = image.get(key)
            _require(size is None or (type(size) is int and 0 < size <= 2**31 - 1))
    studio = meta.get("studio", {})
    _require(isinstance(studio, dict) and studio.keys() <= {"transition", "timing_mode", "manual_duration_ms", "audio"})
    _require(studio.get("transition", "fade") in ("cut", "fade", "wipe", "zoom"))
    _require(studio.get("timing_mode", "auto") in ("auto", "manual"))
    duration(studio.get("manual_duration_ms"))
    if "audio" in studio:
        audio = studio["audio"]
        _require(isinstance(audio, dict) and audio.keys() <= {"asset_ref", "duration_ms"})
        link(audio, "audio")
        duration(audio.get("duration_ms"))


def _unique(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    _require(len(result) == len(pairs))
    return result


def read_deck(data: bytes) -> dict:
    """Validate every relationship. Unused assets and unresolved links both fail."""
    _require(isinstance(data, bytes) and 0 < len(data) <= MAX_FILE_BYTES)
    # Limit JSON structure before allocating the decoded object graph. Only
    # inline media may exceed the existing plain deck budget.
    if len(data) > _MAX_STRUCTURE:
        inline = sum(m.end(1) - m.start(1) for m in _DATA.finditer(data))
        _require(len(data) - inline <= _MAX_STRUCTURE)
    try:
        deck = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    except RecursionError:
        raise ValueError("Invalid Studio presentation") from None
    if not isinstance(deck, dict):
        raise ValueError("Invalid or incomplete Studio presentation")
    assets = _verified_assets(deck)
    current = _structure(deck)
    _require(_check_version(current, assets) == assets.keys())
    if "history" in deck:
        history = deck["history"]
        _require(isinstance(history, dict) and history.keys() <= {"versions", "assets"})
        versions = history.get("versions")
        _require(isinstance(versions, list) and versions)
        retired = _verified_assets(history)
        _require(not assets.keys() & retired.keys())
        available = {**assets, **retired}
        used: set[str] = set()
        previous = None
        for version in versions:
            used.update(_check_version(version, available))
            _require(previous != version)
            previous = version
        _require(previous != current and retired.keys() <= used)
    return deck


def _verified_assets(container: dict) -> dict:
    assets = container.get("assets", {})
    if not isinstance(assets, dict) or ("assets" in container and not assets):
        raise ValueError("Invalid or incomplete Studio presentation")
    for ref, asset in assets.items():
        asset_bytes(ref, asset)
    return assets


def _structure(deck: dict) -> dict:
    return {key: value for key, value in deck.items() if key not in ("history", "assets")}


def _check_version(deck: dict, assets: dict) -> set[str]:
    _require(isinstance(deck, dict) and deck.keys() <= {"title", "description", "theme", "slides"})
    _require(isinstance(deck.get("title"), str))
    _require(all(deck.get(k) is None or isinstance(deck[k], str) for k in ("description", "theme")))
    slides = deck.get("slides")
    if not isinstance(slides, list) or not slides:
        raise ValueError("Invalid or incomplete Studio presentation")
    used: set[str] = set()
    for slide in slides:
        _require(
            isinstance(slide, dict)
            and slide.keys() <= {"order", "layout", "title", "content", "speaker_notes", "metadata"}
        )
        _require(isinstance(slide.get("content"), str) and type(slide.get("order", 0)) is int)
        _require(all(slide.get(k) is None or isinstance(slide[k], str) for k in ("layout", "title", "speaker_notes")))
        _check_metadata(slide.get("metadata", {}), assets, used)
    return used


def _encode(deck: dict) -> bytes:
    return json.dumps(deck, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")


def revise_deck(previous: bytes, submitted: bytes) -> bytes:
    """Extend a verified owner revision with a verified save, never a sync replay.

    Accept a plain deck, an edit retaining its loaded history, or the exact
    extension assembled by the web editor. Preserve the latter's byte receipt.
    Both inputs have already passed file verification in the owner transaction.
    """
    old = json.loads(previous)
    new = json.loads(submitted)
    prior = old.get("history", {})
    versions = prior.get("versions", [])
    snapshot = _structure(old)
    if snapshot != _structure(new):
        versions = [*versions, snapshot]
    retired = {**prior.get("assets", {}), **old.get("assets", {})}
    for ref, asset in new.get("assets", {}).items():
        if ref in retired:
            _require(retired.pop(ref) == asset)
    expected = {"versions": versions} if versions else {}
    if retired:
        expected["assets"] = retired
    if new.get("history", {}) == expected:
        return submitted
    _require("history" not in new or new["history"] == prior)
    new["history"] = expected
    result = _encode(new)
    # The union can exceed either limit even when its inputs fit separately.
    read_deck(result)
    return result


class DeckAssets:
    """Collect verified originals once per digest for a single saved deck."""

    def __init__(self, *, existing: dict[str, dict[str, str]] | None = None) -> None:
        self._items = dict(existing or {})
        self._size = sum(len(item["data_b64"]) for item in self._items.values())

    def __bool__(self) -> bool:
        return bool(self._items)

    def add(self, mime: str, data: bytes) -> str:
        """Return the local link, rejecting inconsistent media and oversized sets."""
        mime = canonical_mime(mime)
        ref = _reference(mime, data)
        if ref in self._items:
            _require(self._items[ref]["mime"] == mime)
            return ref
        size = 4 * ((len(data) + 2) // 3)
        _require(self._size + size <= MAX_FILE_BYTES)
        self._items[ref] = {"mime": mime, "data_b64": base64.b64encode(data).decode("ascii")}
        self._size += size
        return ref

    def encode(self, deck: dict) -> bytes:
        """Pack one deterministic snapshot without modifying the source deck."""
        _require("assets" not in deck)
        result = {**deck, "assets": self._items} if self._items else deck
        data = json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("ascii")
        read_deck(data)
        return data
