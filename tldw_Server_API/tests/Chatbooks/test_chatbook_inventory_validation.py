"""Read-only Chatbook inventory, preview and import agreement."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Chatbooks import chatbook_format_v1_1 as checks

pytestmark = pytest.mark.unit


def _manifest(**fields: object) -> SimpleNamespace:
    return SimpleNamespace(version="1.1.0", **fields)


def _entry(path: Path) -> dict:
    return {"path": path.name, "integrity": {"value": checks.sha256_file(path)}}


def test_required_payload_and_reject_policy_match_import(tmp_path: Path) -> None:
    manifest = _manifest(
        content_items=[{"id": "1", "type": "note"}] * 2,
        features_used=["unknown"],
        compatibility={"unsupported_feature_behavior": "reject_import"},
    )
    report = checks.build_preview_report(manifest, tmp_path)
    allowed, warnings, errors = checks.validate_v1_1_before_import(manifest, tmp_path)
    assert not allowed
    assert len(errors) == 2
    assert "unknown" in errors[0]
    assert "missing inventory entry" in errors[1]
    assert (report["warnings"], report["errors"]) == (warnings, errors)
    assert not list(tmp_path.iterdir())


def test_missing_images_are_reported_once_in_first_seen_order(tmp_path: Path) -> None:
    path = tmp_path / "chat.json"
    attachments = [{"type": "image", "file_path": p} for p in ["b.png", "a.png", "b.png"]]
    path.write_text(json.dumps({"messages": [{"attachments": attachments}]}))
    manifest = _manifest(
        file_inventory=[_entry(path)],
        content_items=[{"id": "1", "type": "conversation", "file_path": path.name}] * 2,
    )
    report = checks.build_preview_report(manifest, tmp_path)
    allowed, _, errors = checks.validate_v1_1_before_import(manifest, tmp_path)
    assert not allowed
    assert (
        report["errors"]
        == errors
        == [f"File inventory validation failed for {name}: missing inventory entry" for name in ("b.png", "a.png")]
    )


@pytest.mark.parametrize("conflict", [False, True])
def test_duplicate_inventory_reads_once_per_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, conflict: bool
) -> None:
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("a")
    b.write_text("b")
    alias = tmp_path / "alias.txt"
    alias.symlink_to(a)
    first = _entry(a)
    second = _entry(b)
    repeated = {**first, "path": alias.name}
    if conflict:
        repeated["integrity"] = second["integrity"]
    manifest = _manifest(file_inventory=[first, second, first, repeated])
    hasher = Mock(wraps=checks.sha256_file)
    monkeypatch.setattr(checks, "sha256_file", hasher)
    report = checks.build_preview_report(manifest, tmp_path)
    assert [c.args[0].name for c in hasher.call_args_list] == ["a.txt", "b.txt"]
    assert report["integrity"]["verified_files"] == (1 if conflict else 2)
    allowed, _, errors = checks.validate_v1_1_before_import(manifest, tmp_path)
    assert allowed is not conflict
    assert report["errors"] == errors
    if conflict:
        assert any("conflicting digests" in message for message in errors)


def test_legacy_preview_omits_v11_requirements_and_warning_mode_remains_allowed(tmp_path: Path) -> None:
    manifest = _manifest(features_used=["unknown"])
    assert checks.validate_v1_1_before_import(manifest, tmp_path)[0]
    manifest.version = "1.0.0"
    manifest.content_items = [{"type": "note", "id": "old"}]
    assert checks.build_preview_report(manifest, tmp_path)["errors"] == []


@pytest.mark.parametrize("kind", ["payload", "image"])
def test_path_membership_work_scales_linearly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    class CountedPath(str):
        comparisons = 0
        __hash__ = str.__hash__

        def __eq__(self, other: object) -> bool:
            CountedPath.comparisons += 1
            return super().__eq__(other)

    names = [f"item-{i}" for i in range(256)]
    if kind == "payload":
        items = [{"id": name, "type": "note", "file_path": CountedPath(name)} for name in names * 2]
        paths = checks._required_import_payload_paths(items)
    else:
        path = tmp_path / "chat.json"
        attachments = [{"type": "image", "file_path": name} for name in names * 2]
        path.write_text(json.dumps({"messages": [{"attachments": attachments}]}))
        normalize = checks._normalize_archive_relative_path
        monkeypatch.setattr(checks, "_normalize_archive_relative_path", lambda value: CountedPath(normalize(value)))
        refs = checks._conversation_attachment_inventory_requirements(
            [{"id": "1", "type": "conversation", "file_path": path.name}], tmp_path, {path.name}, set()
        )
        paths = [p for p, _ in refs]
    assert paths == names
    assert CountedPath.comparisons <= 6 * len(names)
