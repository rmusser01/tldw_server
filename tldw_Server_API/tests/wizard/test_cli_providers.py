from __future__ import annotations

from pathlib import Path

from tldw_Server_API.cli.wizard.cli import app
from tldw_Server_API.cli.wizard.utils import env as env_utils
from tldw_Server_API.tests.wizard.cli_runner import CliRunner
from tldw_Server_API.tests.wizard.helpers import assert_action_field, assert_wizard_json

runner = CliRunner()


def test_providers_dry_run_does_not_write_env():
    with runner.isolated_filesystem():
        value = "sk-test-1234"
        result = runner.invoke(app, ["providers", "--json", "--dry-run"], env={"OPENAI_API_KEY": value})
        assert result.exit_code == 0, result.output
        payload = assert_wizard_json(result.output, command="providers", status="ok")
        assert payload.get("dry_run") is True
        actions = payload.get("actions") or []
        assert_action_field(actions, "set_env", "OPENAI_API_KEY", env_utils.mask_value(value))
        assert not Path(".env").exists()


def test_providers_write_config_txt():
    with runner.isolated_filesystem() as tmp_dir:
        value = "sk-test-5678"
        result = runner.invoke(
            app,
            ["providers", "--json", "--write-config"],
            env={"OPENAI_API_KEY": value, "TLDW_CONFIG_DIR": str(tmp_dir)},
        )
        assert result.exit_code == 0, result.output
        payload = assert_wizard_json(result.output, command="providers", status="ok")
        actions = payload.get("actions") or []
        assert_action_field(actions, "set_env", "OPENAI_API_KEY", env_utils.mask_value(value))
        config_path = Path(tmp_dir) / "config.txt"
        assert config_path.exists()
        content = config_path.read_text(encoding="utf-8")
        assert "openai_api_key" in content


def test_provider_update_preserves_unrelated_config_and_backup(tmp_path, monkeypatch):
    from tldw_Server_API.app.core import config
    from tldw_Server_API.cli.wizard.cli import _PROVIDER_SOURCES

    monkeypatch.chdir(tmp_path)
    for provider in _PROVIDER_SOURCES:
        for key in provider["env_keys"]:
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TLDW_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "example-replacement")
    monkeypatch.setattr(config, "_CONFIG_PARSER_CACHE", None)
    path = tmp_path / "config.txt"
    original = (
        b"[API]\r\n# keep defaults\r\nAnthropic_Model = example-model\r\n"
        b"anthropic_api_key = example-existing\r\n\r\n"
        b"OpenAI_API_KEY: example-old\r\nbase_url=https://example.invalid/path?a=b\r\n"
        b"[Other]\r\nopenai_api_key = unrelated"
    )
    path.write_bytes(original)
    result = runner.invoke(app, ["providers", "--json", "--write-config"])
    assert result.exit_code == 0, result.output
    assert path.read_bytes() == original.replace(b"example-old", b"example-replacement")
    backup = next(tmp_path.glob("config.txt.*.bak"))
    assert backup.read_bytes() == original
    assert not (path.stat().st_mode | backup.stat().st_mode) & 0o077
    section = config.get_config_section("API")
    assert section["anthropic_model"] == "example-model"
    assert section["anthropic_api_key"] == "example-existing"
    assert section["openai_api_key"] == "example-replacement"


def test_only_last_requested_assignment_survives_across_repeated_sections():
    import configparser

    from tldw_Server_API.cli.wizard.cli import _update_ini_section

    content = (
        "[API]\nkey = earlier\nx = one\nx = two\n[Other]\nkey = unrelated\n"
        "[API]  # final\n; note\nKEY=newer   # explanation\n"
    )
    updated, changed, changed_keys = _update_ini_section(content, "API", {"key": "updated", "extra": "added"})
    assert changed
    assert changed_keys == ["key", "extra"]
    assert updated == (
        "[API]\nx = one\nx = two\n[Other]\nkey = unrelated\n"
        "[API]  # final\n; note\n# explanation\nKEY=updated\nextra = added\n"
    )
    parser = configparser.ConfigParser(strict=False)
    parser.read_string(updated)
    assert parser.get("API", "key") == "updated"
    assert parser.get("API", "extra") == "added"
    assert _update_ini_section(updated, "API", {"key": "updated", "extra": "added"}) == (updated, False, [])


def test_missing_api_section_is_appended_without_rewriting_other_sections():
    from tldw_Server_API.cli.wizard.cli import _update_ini_section

    original = "[api]\r\nkey=unchanged\r\n"
    updated, changed, _ = _update_ini_section(original, "API", {"key": "value"})
    assert changed
    assert updated == original + "\r\n[API]\r\nkey = value\r\n"


def test_provider_preview_only_describes_requested_changes(tmp_path, monkeypatch):
    from tldw_Server_API.cli.wizard.cli import _PROVIDER_SOURCES

    monkeypatch.chdir(tmp_path)
    for provider in _PROVIDER_SOURCES:
        for key in provider["env_keys"]:
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TLDW_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "new-example-marker")
    path = tmp_path / "config.txt"
    original = "[API]\nopenai_api_key = old-example-marker\ngroq_api_key = adjacent-example-marker\n"
    path.write_text(original, encoding="utf-8")
    for extra in ([], ["--json"]):
        result = runner.invoke(app, ["providers", "--write-config", "--dry-run", *extra])
        assert result.exit_code == 0, result.output
        assert "openai_api_key" in result.output
        assert all(f"{name}-example-marker" not in result.output for name in ("new", "old", "adjacent"))
        assert path.read_text(encoding="utf-8") == original
        assert not (tmp_path / ".env").exists()


def test_multiline_values_are_owned_by_their_option():
    from tldw_Server_API.cli.wizard.cli import _update_ini_section

    original = "[API]\nkey = old\n    obsolete continuation\nother = keep\n    key = example\n"
    updated, _, _ = _update_ini_section(original, "API", {"key": "new"})
    assert updated == "[API]\nkey = new\nother = keep\n    key = example\n"
