"""Verify the real setup and admin writers share a configuration transaction."""

from __future__ import annotations

import asyncio
import multiprocessing
import os
import stat
from datetime import datetime
from pathlib import Path

import pytest

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Infrastructure import distributed_lock
from tldw_Server_API.app.core.Setup import setup_manager
from tldw_Server_API.app.services import admin_config_profiles_service as admin

ORIGINAL = (
    b"# heading\r\n[Main]\r\nName\t:  before\r\n; keep this\r\n"
    b"other = old\r\n[Setup]\r\nallow_remote_setup_access = false"
)


@pytest.fixture
def ini(tmp_path, monkeypatch):
    """Run both writers against a single isolated configuration."""
    path = tmp_path / "config.txt"
    path.write_bytes(ORIGINAL)
    monkeypatch.setenv("TLDW_CONFIG_FILE", str(path))
    monkeypatch.setattr(admin, "_PROFILES_FILE", str(tmp_path / "profiles.json"))
    config.clear_config_cache()
    yield path
    config.clear_config_cache()


def test_same_second_backups_preserve_each_exact_predecessor(ini, monkeypatch):
    class FixedTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 2, tzinfo=tz)

        @classmethod
        def utcnow(cls):
            return cls.now()

    monkeypatch.setattr(setup_manager, "datetime", FixedTime)
    first = setup_manager.update_config({"Main": {"other": "second"}})
    second = setup_manager.update_config({"Main": {"other": "third"}})

    assert first != second
    assert first.read_bytes() == ORIGINAL
    assert second.read_bytes() == ORIGINAL.replace(b"old", b"second")
    assert ini.read_bytes() == ORIGINAL.replace(b"old", b"third")


@pytest.mark.parametrize("writer", ["setup", "admin", "import"])
def test_edit_preserves_layout_and_refreshes_readers(ini, writer):
    store = admin.ConfigProfileStore()
    assert config.get_config_value("Main", "name") == "before"
    mode = stat.S_IMODE(ini.stat().st_mode)
    if writer == "setup":
        setup_manager.update_config({"Main": {"Name": "after"}})
    elif writer == "admin":
        asyncio.run(store.update_config_section("Main", {"name": "after"}))
    else:
        asyncio.run(store.import_config({"Main": {"name": "after"}}))
    assert config.get_config_value("Main", "name") == "after"
    assert asyncio.run(store.export_config())["sections"]["Main"]["name"] == "after"
    assert ini.read_bytes() == ORIGINAL.replace(b"before", b"after")
    assert stat.S_IMODE(ini.stat().st_mode) == mode


def test_multiline_edit_preserves_unrelated_lines_and_appends_with_original_newlines(ini):
    ini.write_bytes(b"[Main]\r\nkey = first\r\n    stale\r\n# note\r\nlast = untouched")
    store = admin.ConfigProfileStore()
    asyncio.run(store.import_config({"Main": {"key": "new\nnext", "extra": "added"}}))
    assert asyncio.run(store.export_config())["sections"]["Main"] == {
        "key": "new\nnext",
        "last": "untouched",
        "extra": "added",
    }
    assert b"# note\r\nlast = untouched\r\nextra = added" in ini.read_bytes()
    assert b"\n" not in ini.read_bytes().replace(b"\r\n", b"")


@pytest.mark.parametrize("failure", ["write", "fsync", "replace"])
def test_failed_setup_commit_keeps_live_file_and_skips_hook(ini, monkeypatch, failure):
    before_mode = stat.S_IMODE(ini.stat().st_mode)
    calls = []
    monkeypatch.setattr(setup_manager, "_remote_access_hook", calls.append)

    def fail(*args, **kwargs):
        raise OSError("simulated failure")

    if failure == "write":
        create = setup_manager.tempfile.NamedTemporaryFile

        def fail_write(*args, **kwargs):
            stream = create(*args, **kwargs)
            stream.write = fail
            return stream

        monkeypatch.setattr(setup_manager.tempfile, "NamedTemporaryFile", fail_write)
    else:
        monkeypatch.setattr(os, failure, fail)
    with pytest.raises(OSError, match="simulated failure"):
        setup_manager.update_config({"Setup": {"allow_remote_setup_access": True}}, create_backup=False)
    assert ini.read_bytes() == ORIGINAL
    assert stat.S_IMODE(ini.stat().st_mode) == before_mode
    assert not list(ini.parent.glob("*.tmp"))
    assert not calls


def test_remote_hook_observes_new_runtime_value(ini, monkeypatch):
    seen = []
    assert config.get_config_value("Setup", "allow_remote_setup_access") == "false"

    def hook(enabled):
        seen.append((enabled, config.get_config_value("Setup", "allow_remote_setup_access")))

    monkeypatch.setattr(setup_manager, "_remote_access_hook", hook)
    setup_manager.update_config({"Setup": {"allow_remote_setup_access": True}})
    assert seen == [(True, "true")]


def _setup_worker(path: Path, ready, start, attempted) -> None:
    """Report native lock contention or completion so the race needs no sleeps."""
    os.environ["TLDW_CONFIG_FILE"] = str(path)
    acquire = distributed_lock._acquire_platform_file_lock

    def observe(fd):
        try:
            acquire(fd)
        except OSError:
            attempted.set()
            raise

    distributed_lock._acquire_platform_file_lock = observe
    ready.set()
    if not start.wait(20):
        raise TimeoutError("admin writer never reached its snapshot")
    setup_manager.update_config({"Main": {"other": "setup"}})
    attempted.set()


def test_admin_and_setup_workers_keep_both_edits_and_ordered_snapshots(ini, monkeypatch):
    ctx = multiprocessing.get_context("spawn")
    ready, start, attempted = ctx.Event(), ctx.Event(), ctx.Event()
    worker = ctx.Process(target=_setup_worker, args=(ini, ready, start, attempted))
    save = admin._save_profiles

    def race_after_read(path, profiles):
        start.set()
        if not attempted.wait(15):
            raise TimeoutError("setup worker never tried to save")
        save(path, profiles)

    monkeypatch.setattr(admin, "_save_profiles", race_after_read)
    store = admin.ConfigProfileStore()
    worker.start()
    try:
        assert ready.wait(30)
        asyncio.run(store.update_config_section("Main", {"name": "admin"}))
    finally:
        start.set()
        worker.join(30)
    assert worker.exitcode == 0
    assert asyncio.run(store.export_config())["sections"]["Main"] == {"name": "admin", "other": "setup"}
    assert asyncio.run(store.get_profile("pre_edit_Main"))["sections"]["Main"]["name"] == "before"
    (backup,) = ini.parent.glob("config.txt.pre-setup-*.bak")
    assert backup.read_bytes() == ORIGINAL.replace(b"before", b"admin")


def test_warm_settings_and_parser_observe_both_writers(ini, monkeypatch):
    ini.write_text("[Claims]\nCLAIMS_MAX_PER_CHUNK = 7\n", encoding="utf-8")
    monkeypatch.delenv("CLAIMS_MAX_PER_CHUNK", raising=False)
    monkeypatch.setattr(config, "_candidate_env_paths", lambda *_args: [])
    assert config.settings["CLAIMS_MAX_PER_CHUNK"] == 7
    setup_manager.update_config({"Claims": {"CLAIMS_MAX_PER_CHUNK": 8}})
    assert config.settings["CLAIMS_MAX_PER_CHUNK"] == 8
    store = admin.ConfigProfileStore()
    asyncio.run(store.update_config_section("Claims", {"claims_max_per_chunk": "9"}))
    assert config.settings["CLAIMS_MAX_PER_CHUNK"] == 9
    assert config.get_config_value("Claims", "CLAIMS_MAX_PER_CHUNK") == "9"


def test_admin_updates_and_restore_notify_remote_hook_after_publication(ini, monkeypatch):
    observed = []
    store = admin.ConfigProfileStore()

    def observe(value):
        observed.append((value, config.get_config_value("Setup", "allow_remote_setup_access")))

    monkeypatch.setattr(setup_manager, "_remote_access_hook", observe)
    asyncio.run(store.update_config_section("Setup", {"allow_remote_setup_access": "true"}))
    assert ini.read_bytes() == ORIGINAL.replace(b"false", b"true")
    asyncio.run(store.restore_profile("pre_edit_Setup"))
    assert config.get_config_value("Setup", "allow_remote_setup_access") == "false"
    assert observed == [(True, "true"), (False, "false")]


def test_comment_and_fragment_handling(ini):
    ini.write_bytes(b"[Main]\nName = old # annotation\nother = path#fragment\n")
    setup_manager.update_config({"Main": {"Name": "after", "other": "new#id"}})
    assert ini.read_bytes() == b"[Main]\n# annotation\nName = after\nother = new#id\n"
    assert config.get_config_section("Main") == {"name": "after", "other": "new#id"}


def test_admin_appends_sections_in_request_order(ini):
    store = admin.ConfigProfileStore()
    sections = {f"New{n}": {"key": str(n)} for n in range(7)}
    asyncio.run(store.import_config(sections))
    assert list(asyncio.run(store.export_config())["sections"]) == ["Main", "Setup", *sections]


def test_failed_backup_never_publishes_or_leaves_a_partial_snapshot(ini, monkeypatch):
    def fail(fd):
        raise OSError("backup failure")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="backup failure"):
        setup_manager.update_config({"Main": {"other": "replacement"}})
    assert ini.read_bytes() == ORIGINAL
    assert not list(ini.parent.glob("*.bak"))


def test_admin_failure_keeps_remote_state_and_configuration(ini, monkeypatch):
    seen = []
    monkeypatch.setattr(setup_manager, "_remote_access_hook", seen.append)
    replace = os.replace

    def fail_ini(source, target):
        if Path(target) == ini:
            raise OSError("simulated failure")
        replace(source, target)

    monkeypatch.setattr(os, "replace", fail_ini)
    with pytest.raises(admin.ConfigProfileError):
        asyncio.run(admin.ConfigProfileStore().import_config({"Setup": {"allow_remote_setup_access": "true"}}))
    assert not seen
    assert ini.read_bytes() == ORIGINAL
    assert config.get_config_value("Setup", "allow_remote_setup_access") == "false"


def test_lock_timeout_leaves_file_and_both_snapshot_stores_untouched(ini, monkeypatch):
    monkeypatch.setattr(setup_manager, "_CONFIG_LOCK_TIMEOUT_SECONDS", 0)
    with setup_manager.locked_config_path(ini):
        with pytest.raises(setup_manager.SetupLockTimeoutError):
            setup_manager.update_config({"Main": {"other": "setup"}})
        with pytest.raises(admin.ConfigProfileError):
            asyncio.run(admin.ConfigProfileStore().update_config_section("Main", {"other": "admin"}))
    assert ini.read_bytes() == ORIGINAL
    assert not list(ini.parent.glob("*.bak"))
    assert not Path(admin._PROFILES_FILE).exists()


@pytest.mark.skipif(os.name == "nt", reason="Requires Windows symlink privilege")
def test_writes_via_symlink_preserve_target_and_mode(ini, monkeypatch):
    alias = ini.with_name("linked.txt")
    alias.symlink_to(ini)
    ini.chmod(0o640)
    monkeypatch.setenv("TLDW_CONFIG_FILE", str(alias))
    setup_manager.update_config({"Main": {"other": "setup"}})
    asyncio.run(admin.ConfigProfileStore().update_config_section("Main", {"name": "admin"}))
    assert alias.is_symlink()
    assert stat.S_IMODE(ini.stat().st_mode) == 0o640
    assert ini.read_bytes() == ORIGINAL.replace(b"old", b"setup").replace(b"before", b"admin")


@pytest.mark.parametrize("operation", ["edit", "import", "restore"])
def test_successive_admin_commits_keep_each_previous_configuration(ini, operation):
    store = admin.ConfigProfileStore()
    if operation == "edit":
        alias = "pre_edit_Main"
        asyncio.run(store.update_config_section("Main", {"name": "middle"}))
        asyncio.run(store.update_config_section("Main", {"name": "end"}))
    elif operation == "import":
        alias = "pre_import"
        asyncio.run(store.import_config({"Main": {"name": "middle"}}))
        asyncio.run(store.import_config({"Main": {"name": "end"}}))
    else:
        alias = "pre_restore_saved"
        asyncio.run(store.save_profile("saved", {"Main": {"name": "end"}}))
        asyncio.run(store.restore_profile("saved"))
        setup_manager.update_config({"Main": {"name": "middle"}})
        asyncio.run(store.restore_profile("saved"))

    assert config.get_config_value("Main", "name") == "end"
    latest = asyncio.run(store.get_profile(alias))
    assert latest["sections"]["Main"]["name"] == "middle"
    profiles = asyncio.run(store.list_profiles())
    (earlier,) = [p["name"] for p in profiles if p["name"] not in (alias, "saved")]
    assert asyncio.run(store.get_profile(earlier))["name"] == earlier
    asyncio.run(store.restore_profile(earlier))
    assert config.get_config_value("Main", "name") == "before"


def test_crlf_multiline_roundtrips_and_bare_cr_injection_is_rejected(ini):
    ini.write_bytes(b"[Main]\r\nname = before\r\n[Setup]\r\nallow_remote_setup_access = false\r\n")
    store = admin.ConfigProfileStore()
    asyncio.run(store.update_config_section("Main", {"name": "line1\r\nline2"}))
    raw = ini.read_bytes()
    assert b"\r\r\n" not in raw
    assert config.get_config_value("Main", "name") == "line1\nline2"
    with pytest.raises(admin.ConfigProfileInputError):
        asyncio.run(
            store.update_config_section(
                "Main",
                {"name": "val\r[Setup]\rallow_remote_setup_access = true"},
            )
        )
    assert config.get_config_value("Setup", "allow_remote_setup_access") == "false"


@pytest.mark.parametrize("writer", ["edit", "import"])
@pytest.mark.parametrize("value", ["start\n# dropped\nend", "start\r\n; dropped", "start\n  indented", "start\n"])
def test_lossy_multiline_write_preserves_config_and_snapshots(ini, writer, value):
    """A rejected write must not rotate an existing rollback profile."""
    store = admin.ConfigProfileStore()

    def write(text):
        if writer == "edit":
            return store.update_config_section("Main", {"name": text})
        return store.import_config({"Main": {"name": text}})

    asyncio.run(write("saved"))
    profiles = Path(admin._PROFILES_FILE)
    before = ini.read_bytes(), profiles.read_bytes()
    with pytest.raises(admin.ConfigProfileInputError):
        asyncio.run(write(value))
    assert (ini.read_bytes(), profiles.read_bytes()) == before


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_raw_multiline_interpolation_survives_import(ini, newline):
    """Check the raw template as well as the value seen by readers."""
    store = admin.ConfigProfileStore()
    value = f"first{newline}%(other)s 100%%"
    asyncio.run(store.import_config({"Main": {"name": value}}))
    assert b"%(other)s 100%%" in ini.read_bytes()
    assert config.get_config_value("Main", "name") == "first\nold 100%"
