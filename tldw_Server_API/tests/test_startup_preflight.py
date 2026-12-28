"""Tests for the startup preflight validation module."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from tldw_Server_API.app.core.startup_preflight import (
    PreflightResult,
    check_database_directories,
    check_disk_space,
    check_ffmpeg_available,
    check_python_dependencies,
    run_preflight_checks,
)


# ---------------------------------------------------------------------------
# PreflightResult
# ---------------------------------------------------------------------------

class TestPreflightResult:
    def test_all_passed_when_all_ok(self):
        result = PreflightResult(checks=[
            {"name": "a", "status": "ok"},
            {"name": "b", "status": "ok"},
        ])
        assert result.all_passed is True

    def test_all_passed_false_when_any_fail(self):
        result = PreflightResult(checks=[
            {"name": "a", "status": "ok"},
            {"name": "b", "status": "fail", "message": "bad"},
        ])
        assert result.all_passed is False

    def test_all_passed_true_with_warnings_only(self):
        result = PreflightResult(checks=[
            {"name": "a", "status": "ok"},
            {"name": "b", "status": "warn", "message": "low"},
        ])
        assert result.all_passed is True

    def test_failures_returns_failure_strings(self):
        result = PreflightResult(checks=[
            {"name": "a", "status": "ok"},
            {"name": "b", "status": "fail", "message": "missing"},
            {"name": "c", "status": "fail", "message": "broken"},
        ])
        failures = result.failures
        assert len(failures) == 2
        assert "b: missing" in failures
        assert "c: broken" in failures

    def test_warnings_returns_warning_strings(self):
        result = PreflightResult(checks=[
            {"name": "a", "status": "warn", "message": "low disk"},
            {"name": "b", "status": "ok"},
        ])
        assert result.warnings == ["a: low disk"]

    def test_empty_checks(self):
        result = PreflightResult()
        assert result.all_passed is True
        assert result.failures == []
        assert result.warnings == []


# ---------------------------------------------------------------------------
# check_ffmpeg_available
# ---------------------------------------------------------------------------

class TestCheckFfmpeg:
    def test_returns_dict_with_name_and_status(self):
        result = check_ffmpeg_available()
        assert "name" in result
        assert "status" in result
        assert result["name"] == "ffmpeg_available"
        assert result["status"] in ("ok", "fail")

    def test_fail_when_ffmpeg_not_found(self):
        with patch("tldw_Server_API.app.core.startup_preflight.shutil.which", return_value=None):
            result = check_ffmpeg_available()
        assert result["status"] == "fail"
        assert "not found" in result["message"]

    def test_ok_when_ffmpeg_found(self):
        with patch("tldw_Server_API.app.core.startup_preflight.shutil.which", return_value="/usr/bin/ffmpeg"):
            result = check_ffmpeg_available()
        assert result["status"] == "ok"


# ---------------------------------------------------------------------------
# check_disk_space
# ---------------------------------------------------------------------------

class TestCheckDiskSpace:
    def test_ok_with_very_low_threshold(self):
        result = check_disk_space(min_mb=1)
        assert result["status"] == "ok"

    def test_warn_with_impossibly_high_threshold(self):
        result = check_disk_space(min_mb=999_999_999)
        assert result["status"] == "warn"


# ---------------------------------------------------------------------------
# check_database_directories
# ---------------------------------------------------------------------------

class TestCheckDatabaseDirectories:
    def test_ok_with_tmp_path(self, tmp_path):
        result = check_database_directories(base_dir=tmp_path)
        assert result["status"] == "ok"

    def test_creates_directory_if_missing(self, tmp_path):
        new_dir = tmp_path / "sub" / "databases"
        result = check_database_directories(base_dir=new_dir)
        assert result["status"] == "ok"
        assert new_dir.exists()


# ---------------------------------------------------------------------------
# check_python_dependencies
# ---------------------------------------------------------------------------

class TestCheckPythonDependencies:
    def test_ok_when_all_importable(self):
        result = check_python_dependencies()
        assert result["status"] == "ok"


# ---------------------------------------------------------------------------
# run_preflight_checks
# ---------------------------------------------------------------------------

class TestRunPreflightChecks:
    def test_returns_preflight_result_with_checks(self):
        result = run_preflight_checks()
        assert isinstance(result, PreflightResult)
        assert len(result.checks) >= 4

    def test_strict_mode_raises_on_failure(self):
        with patch("tldw_Server_API.app.core.startup_preflight.check_ffmpeg_available",
                    return_value={"name": "ffmpeg_available", "status": "fail", "message": "missing"}):
            with patch.dict("os.environ", {"TLDW_PREFLIGHT_STRICT": "true"}):
                with pytest.raises(RuntimeError, match="Preflight checks failed"):
                    run_preflight_checks()


@pytest.fixture
def storage_config(tmp_path, monkeypatch):
    """Isolate the application mount and select independent storage backends."""
    from types import SimpleNamespace

    from tldw_Server_API.app.core import startup_preflight
    from tldw_Server_API.app.core.AuthNZ import settings

    package = tmp_path / "install"
    package.mkdir()
    monkeypatch.setattr(startup_preflight, "__file__", str(package / "app/core/startup_preflight.py"))
    # The application log sink independently creates Databases/system_logs.jsonl in CWD.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "content"))
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.delenv("CONTENT_DB_MODE", raising=False)
    auth = SimpleNamespace(DATABASE_URL="sqlite:///:memory:", AUTH_MODE="multi_user")
    monkeypatch.setattr(settings, "get_settings", lambda: auth)
    for name in ("check_database_connectivity", "check_python_dependencies", "check_ffmpeg_available"):
        monkeypatch.setattr(startup_preflight, name, lambda: {"name": "other", "status": "ok"})
    return auth


def test_free_space_on_relocated_data_mount(tmp_path, storage_config, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    content = tmp_path / "content"
    seen = []

    def space(path):
        seen.append(Path(path))
        return SimpleNamespace(free=0 if Path(path) == content else 2**32)

    monkeypatch.setattr("shutil.disk_usage", space)
    result = run_preflight_checks()
    assert result.all_passed
    assert content.is_dir()
    assert seen == [content]
    assert any(str(content) in warning for warning in result.warnings)
    assert not (tmp_path / "install/Databases").exists()


def test_strict_preflight_fails_on_unavailable_content_volume(tmp_path, storage_config, monkeypatch):
    (tmp_path / "content").touch()
    monkeypatch.setenv("TLDW_PREFLIGHT_STRICT", "true")
    with pytest.raises(RuntimeError, match="content"):
        run_preflight_checks()


def test_postgres_content_and_sqlite_auth_use_only_auth_parent(tmp_path, storage_config, monkeypatch):
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    auth_root = tmp_path / "auth"
    storage_config.DATABASE_URL = f"sqlite:///{auth_root}/users.db?cache=shared"
    assert check_database_directories()["status"] == "ok"
    assert auth_root.is_dir()
    assert not (tmp_path / "content").exists()


def test_remote_databases_skip_local_probes(storage_config, monkeypatch):
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    storage_config.DATABASE_URL = "postgresql://example.invalid/db"
    with patch("shutil.disk_usage") as usage:
        result = run_preflight_checks()
    assert result.all_passed
    usage.assert_not_called()


def test_content_and_auth_directories_checked_independently(tmp_path, storage_config):
    storage_config.DATABASE_URL = f"sqlite:///{tmp_path}/auth/users.db?cache=shared"
    (tmp_path / "auth").touch()
    result = check_database_directories()
    assert result["status"] == "fail"
    assert str(tmp_path / "auth") in result["message"]
    assert "cache=shared" not in result["message"]


def test_unwritable_volume_reports_path_and_cleans_up(tmp_path, storage_config):
    with patch("tempfile.NamedTemporaryFile", side_effect=PermissionError):
        result = check_database_directories()
    assert result["status"] == "fail"
    assert str(tmp_path / "content") in result["message"]
    assert not list((tmp_path / "content").iterdir())


def test_explicit_free_space_override(tmp_path):
    with patch("shutil.disk_usage") as usage:
        usage.return_value.free = 1024 * 1024
        assert check_disk_space(1, path=str(tmp_path))["status"] == "ok"
    usage.assert_called_once_with(tmp_path)
