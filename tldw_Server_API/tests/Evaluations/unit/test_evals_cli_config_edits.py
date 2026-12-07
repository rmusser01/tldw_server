"""Configuration edits through the evaluation CLI's public commands."""

from __future__ import annotations

import configparser
import json
import os
import stat
import subprocess  # nosec B404 - launch the installed interpreter for the fresh CLI read
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest
import yaml
from click.testing import CliRunner

from tldw_Server_API.app.core import config as server_config
from tldw_Server_API.cli.evals_cli import main
from tldw_Server_API.cli.utils import config as cli_config


@pytest.fixture
def configs(tmp_path, monkeypatch):
    selected = tmp_path / "evaluations.yaml"
    selected.write_text(
        "monitoring:\n  logging:\n    level: INFO\n    keep: yes-please\nlocal: original\n", encoding="utf-8"
    )
    selected.chmod(0o640)
    other = tmp_path / "other.yaml"
    other.write_text("monitoring:\n  logging:\n    level: ERROR\n", encoding="utf-8")
    monkeypatch.setenv("TLDW_EVALS_CONFIG", str(other))
    main_file = tmp_path / "config.txt"
    main_file.write_text("[provider]\napi_key = test-placeholder\n", encoding="utf-8")
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(main_file))
    inherited = configparser.ConfigParser()
    inherited.read(main_file)
    monkeypatch.setattr(server_config, "load_comprehensive_config", lambda: inherited)
    return selected, other


@pytest.mark.parametrize("operation", ["set", "import"])
def test_edit_changes_only_the_selected_document(configs, tmp_path, operation):
    selected, other = configs
    other_bytes = other.read_bytes()
    alias = selected
    if os.name != "nt":
        alias = tmp_path / "selected.yaml"
        alias.symlink_to(selected)
    imported = tmp_path / "import.json"
    imported.write_text(json.dumps({"monitoring": {"logging": {"level": "WARNING"}}}), encoding="utf-8")
    args = (
        ["config", "set", "monitoring.logging.level", "WARNING"]
        if operation == "set"
        else ["export", "import", "--type", "config", str(imported)]
    )
    opts = ["--quiet", "--config", str(alias), "--db-path", str(tmp_path / "override.db")]
    result = CliRunner().invoke(main, [*opts, *args])
    assert result.exit_code == 0, result.exception  # nosec B101
    assert other.read_bytes() == other_bytes  # nosec B101
    assert yaml.safe_load(selected.read_text(encoding="utf-8")) == {  # nosec B101
        "monitoring": {"logging": {"level": "WARNING", "keep": "yes-please"}},
        "local": "original",
    }
    if os.name != "nt":
        assert alias.is_symlink()  # nosec B101
        assert stat.S_IMODE(selected.stat().st_mode) == 0o640  # nosec B101

    # Re-open through an independent CLI process. Select one section for display.
    child = subprocess.run(  # nosec B603 - fixed module and test-owned arguments
        [
            sys.executable,
            "-m",
            "tldw_Server_API.cli.evals_cli",
            *opts,
            "config",
            "show",
            "--section",
            "monitoring",
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=45,
    )
    assert "WARNING" in child.stdout and "yes-please" in child.stdout  # nosec B101


def test_environment_selected_file_remains_an_overlay(configs):
    selected, other = configs
    before = selected.read_bytes()
    result = CliRunner().invoke(main, ["--quiet", "config", "set", "local.flag", "true", "--type", "bool"])
    assert result.exit_code == 0, result.exception  # nosec B101
    assert yaml.safe_load(other.read_text(encoding="utf-8")) == {  # nosec B101
        "monitoring": {"logging": {"level": "ERROR"}},
        "local": {"flag": True},
    }
    assert selected.read_bytes() == before  # nosec B101


def test_replace_failure_preserves_original_config(configs, monkeypatch):
    selected, other = configs
    before = selected.read_bytes(), other.read_bytes()

    def interrupted(source, target):
        if Path(target) == selected:
            raise OSError("interrupted publishing test configuration")
        return original_replace(source, target)

    original_replace = os.replace
    monkeypatch.setattr(os, "replace", interrupted)
    result = CliRunner().invoke(main, ["--quiet", "--config", str(selected), "config", "set", "local", "changed"])
    assert result.exit_code != 0  # nosec B101
    assert (selected.read_bytes(), other.read_bytes()) == before  # nosec B101
    assert set(selected.parent.glob(selected.name + ".*")) <= {selected.with_name(selected.name + ".lock")}  # nosec B101


def test_concurrent_edits_preserve_both_values(configs):
    selected, _ = configs
    started = Event()

    def second_edit():
        started.set()
        with cli_config.edit_cli_config(str(selected)) as document:
            document["second"] = 2

    with ThreadPoolExecutor(max_workers=1) as pool:
        with cli_config.edit_cli_config(str(selected)) as document:
            future = pool.submit(second_edit)
            assert started.wait(5)  # nosec B101
            document["first"] = 1
        future.result(timeout=10)
    persisted = yaml.safe_load(selected.read_text(encoding="utf-8"))
    assert (persisted["first"], persisted["second"]) == (1, 2)  # nosec B101


def test_new_document_uses_fallback_path_without_materializing_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cli_config, "_find_evaluations_config", lambda explicit=None: Path(explicit) if explicit else None
    )
    result = CliRunner().invoke(main, ["--quiet", "config", "set", "limit", "4", "--type", "int"])
    assert result.exit_code == 0, result.exception  # nosec B101
    assert yaml.safe_load((tmp_path / "evaluations_config.yaml").read_text(encoding="utf-8")) == {"limit": 4}  # nosec B101


@pytest.mark.parametrize("operation", ["set", "import"])
def test_editing_an_aliased_setting_preserves_other_profiles(configs, tmp_path, operation):
    selected, _ = configs
    selected.write_text("profiles:\n  base: &profile {runner: {limit: 5}}\n  batch: *profile\n", encoding="utf-8")
    incoming = tmp_path / "profile.json"
    incoming.write_text('{"profiles": {"batch": {"runner": {"limit": 8}}}}', encoding="utf-8")
    if operation == "set":
        args = ["config", "set", "profiles.batch.runner.limit", "8", "--type", "int"]
    else:
        args = ["export", "import", "--type", "config", str(incoming)]
    result = CliRunner().invoke(main, ["--quiet", "--config", str(selected), *args])
    assert result.exit_code == 0, result.exception  # nosec B101
    profiles = yaml.safe_load(selected.read_text(encoding="utf-8"))["profiles"]
    assert (profiles["base"]["runner"]["limit"], profiles["batch"]["runner"]["limit"]) == (5, 8)  # nosec B101


@pytest.mark.parametrize("invalid", [False, True])
def test_import_dry_run_or_invalid_document_preserves_config(configs, tmp_path, invalid):
    selected, other = configs
    before = selected.read_bytes(), other.read_bytes()
    incoming = tmp_path / "incoming.json"
    incoming.write_text("[]" if invalid else '{"added": 2}', encoding="utf-8")
    args = ["--quiet", "--config", str(selected), "export", "import", "--type", "config", str(incoming)]
    result = CliRunner().invoke(main, args if invalid else [*args, "--dry-run"])
    assert (result.exit_code != 0) == invalid  # nosec B101
    assert (selected.read_bytes(), other.read_bytes()) == before  # nosec B101


def test_import_config_dry_run_rejects_non_object_json(configs, tmp_path):
    selected, other = configs
    before = selected.read_bytes(), other.read_bytes()
    incoming = tmp_path / "array.json"
    incoming.write_text("[]", encoding="utf-8")
    result = CliRunner().invoke(
        main,
        ["--quiet", "--config", str(selected), "export", "import", "--type", "config", "--dry-run", str(incoming)],
    )
    assert result.exit_code == 1  # nosec B101
    assert "A configuration import must contain a JSON object" in " ".join(result.output.split())  # nosec B101
    assert (selected.read_bytes(), other.read_bytes()) == before  # nosec B101
