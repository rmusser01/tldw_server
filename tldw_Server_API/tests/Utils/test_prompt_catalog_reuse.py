"""Verified catalog lookup behavior and invalidation across prompt sources."""

import os
from unittest.mock import Mock

import pytest
import yaml

from tldw_Server_API.app.core.Context_Integrity import prompt_loader
from tldw_Server_API.app.core.Context_Integrity.models import ContextIntegrityBootState
from tldw_Server_API.app.core.Context_Integrity.resolver import ContextIntegrityResolver

pytestmark = pytest.mark.unit


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    root = tmp_path / "Prompts"
    root.mkdir()
    monkeypatch.setenv("TLDW_CONFIG_DIR", str(tmp_path))
    return root / "reuse.prompts.yaml"


def test_one_yaml_parse_per_version_across_keys_and_replacement(catalog, monkeypatch):
    contents = "First Key: first\ntemplates:\n  Second Key:\n    template: next\n"
    catalog.write_text(contents, encoding="utf-8")
    parse = Mock(wraps=yaml.safe_load)
    monkeypatch.setattr(yaml, "safe_load", parse)
    for _ in range(5):
        assert prompt_loader.load_prompt("reuse", "first-key") == "first"
        assert prompt_loader.load_prompt("reuse", "SECOND_KEY") == "next"
    assert parse.call_count == 1

    original = catalog.stat()
    catalog.write_text(contents.replace("first", "other"), encoding="utf-8")
    os.utime(catalog, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert prompt_loader.load_prompt("reuse", "first key") == "other"
    replacement = catalog.with_name("replacement")
    replacement.write_text(contents.replace("next", "last"), encoding="utf-8")
    replacement.replace(catalog)
    assert prompt_loader.load_prompt("reuse", "second key") == "last"
    assert parse.call_count == 3


def test_catalog_fallbacks_preserve_first_supported_entry(catalog):
    catalog.write_text(
        "Test key: first\nTest-Key: second\ntemplates:\n  test_key:\n    template: third\n", encoding="utf-8"
    )
    catalog.with_suffix(".yml").write_text("Alternate: yml\n", encoding="utf-8")
    catalog.with_suffix(".json").write_text('{"Third":{"template":"json"}}', encoding="utf-8")
    catalog.with_suffix(".md").write_text("# Fourth\n```\nmarkdown\n```\n", encoding="utf-8")
    for key, expected in [("test_key", "first"), ("Alternate", "yml"), ("Third", "json"), ("Fourth", "markdown")]:
        assert prompt_loader.load_prompt("reuse", key) == expected


def test_live_config_root_and_env_override_take_precedence(catalog, monkeypatch, tmp_path):
    catalog.write_text("Example: original", encoding="utf-8")
    assert prompt_loader.load_prompt("reuse", "example") == "original"
    other = tmp_path / "other"
    (other / "Prompts").mkdir(parents=True)
    (other / "Prompts" / catalog.name).write_text("Example: changed", encoding="utf-8")
    monkeypatch.setenv("TLDW_CONFIG_DIR", str(other))
    assert prompt_loader.load_prompt("reuse", "example") == "changed"
    override = tmp_path / "override"
    override.write_text("override", encoding="utf-8")
    monkeypatch.setenv("TLDW_PROMPT_FILE_REUSE__EXAMPLE", str(override))
    assert prompt_loader.load_prompt("reuse", "example") == "override"
    monkeypatch.delenv("TLDW_PROMPT_FILE_REUSE__EXAMPLE")
    assert prompt_loader.load_prompt("reuse", "example") == "changed"


def test_warm_catalog_still_uses_the_current_integrity_resolver(catalog):
    catalog.write_text("Example: candidate", encoding="utf-8")
    assert prompt_loader.load_prompt("reuse", "example", integrity_resolver=None) == "candidate"
    resolver = ContextIntegrityResolver(
        ContextIntegrityBootState(
            mode="enforce",
            degraded=False,
            manifest_sequence=1,
            manifest_digest="sha256:manifest",
            approved_digests_by_asset_id={"prompt_file:reuse.prompts.yaml": "sha256:different"},
        )
    )
    assert prompt_loader.load_prompt("reuse", "example", integrity_resolver=resolver) is None


def test_large_catalog_remains_readable_without_retention(catalog, monkeypatch):
    monkeypatch.setattr(prompt_loader, "_MAX_CACHED_CATALOG_CHARS", 5)
    catalog.write_text("Example: larger than five characters", encoding="utf-8")
    parse = Mock(wraps=yaml.safe_load)
    monkeypatch.setattr(yaml, "safe_load", parse)
    for _ in range(2):
        assert prompt_loader.load_prompt("reuse", "example") == "larger than five characters"
    assert parse.call_count == 2


def test_malformed_catalog_can_be_repaired_after_json_fallback(catalog):
    catalog.write_text("Example: [", encoding="utf-8")
    catalog.with_suffix(".json").write_text('{"Example":"backup"}', encoding="utf-8")
    assert prompt_loader.load_prompt("reuse", "example") == "backup"
    catalog.write_text("Example: fixed", encoding="utf-8")
    assert prompt_loader.load_prompt("reuse", "example") == "fixed"
