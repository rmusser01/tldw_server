"""Durability and restoration at the administrative configuration boundary."""

from __future__ import annotations

import asyncio
import configparser
import json
import multiprocessing
import os
import stat
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import config_admin
from tldw_Server_API.app.core import config
from tldw_Server_API.app.services import admin_config_profiles_service as service

BASE = "/admin/config"
INI = """[DEFAULT]
shared = common
[Main]
api_key = fixture-credential
literal = 50%%
path = %(shared)s/path
multiline = one
    two
"""


def _profile_worker(path, other_worker, barrier, turn):
    """Warm independent worker state before either worker mutates the store."""
    service._PROFILES_FILE = str(path)
    store = service.ConfigProfileStore()

    async def work():
        await store.list_profiles()
        barrier.wait(timeout=30)
        if other_worker:
            if not turn.wait(timeout=30):
                raise TimeoutError("first worker did not finish")
            await store.save_profile("second", {})
        else:
            await store.delete_profile("removed")
            await store.save_profile("first", {})
            turn.set()

    asyncio.run(work())


def test_profile_updates_from_independent_workers_survive_restart(tmp_path, monkeypatch):
    profile_path = tmp_path / "profiles.json"
    monkeypatch.setattr(service, "_PROFILES_FILE", str(profile_path))
    asyncio.run(service.ConfigProfileStore().save_profile("removed", {}))
    ctx = multiprocessing.get_context("spawn")
    barrier, turn = ctx.Barrier(2), ctx.Event()
    workers = [
        ctx.Process(target=_profile_worker, args=(profile_path, other, barrier, turn)) for other in (False, True)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(45)
        assert worker.exitcode == 0  # nosec B101
    result = asyncio.run(service.ConfigProfileStore().list_profiles())
    assert [row["name"] for row in result] == ["second", "first"]  # nosec B101


@pytest.fixture
def admin(tmp_path, monkeypatch):
    ini = tmp_path / "config.txt"
    ini.write_text(INI, encoding="utf-8")
    profiles = tmp_path / "profiles.json"
    monkeypatch.setenv("TLDW_CONFIG_FILE", str(ini))
    monkeypatch.setattr(service, "_PROFILES_FILE", str(profiles))
    config.clear_config_cache()
    app = FastAPI()
    app.include_router(config_admin.router)
    for dependency in config_admin.router.dependencies:
        app.dependency_overrides[dependency.dependency] = lambda: None
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, ini, profiles
    config.clear_config_cache()


def test_exact_restore_preserves_ini_and_additive_import_and_rollback(admin, monkeypatch):
    client, ini, _ = admin
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-env")
    assert client.post(BASE + "/profiles/snapshot", json={"name": "original"}).status_code == 200  # nosec B101
    assert "fixture-credential" not in client.get(BASE + "/profiles").text  # nosec B101
    assert "fixture-credential" not in client.get(BASE + "/effective?sections=config_txt").text  # nosec B101
    imported = client.post(BASE + "/import", json={"sections": {"Main": {"later": "value"}, "Later": {"x": "y"}}})
    assert imported.status_code == 200  # nosec B101
    assert config.get_config_value("Main", "later") == "value"  # nosec B101
    assert client.put(BASE + "/sections/Main", json={"values": {"shared": "local"}}).status_code == 200  # nosec B101
    assert client.post(BASE + "/profiles/pre_edit_Main/restore").status_code == 200  # nosec B101
    assert config.get_config_value("Main", "later") == "value"  # nosec B101
    assert config.get_config_value("Main", "shared") == "common"  # nosec B101
    assert client.post(BASE + "/profiles/original/restore").status_code == 200  # nosec B101
    parsed = configparser.ConfigParser()
    parsed.read(ini)
    assert parsed.sections() == ["Main"]  # nosec B101
    assert parsed.defaults() == {"shared": "common"}  # nosec B101
    assert not parsed.has_option("Main", "later")  # nosec B101
    assert parsed.get("Main", "path", raw=True) == "%(shared)s/path"  # nosec B101
    assert parsed.get("Main", "literal", raw=True) == "50%%"  # nosec B101
    assert parsed.get("Main", "multiline") == "one\ntwo"  # nosec B101
    assert parsed.get("Main", "api_key") == "fixture-credential"  # nosec B101
    parsed["DEFAULT"]["shared"] = "new default"
    assert parsed.get("Main", "path") == "new default/path"  # nosec B101
    assert os.environ["OPENAI_API_KEY"] == "fixture-env"  # nosec B101
    assert config.get_config_value("Main", "later") is None  # nosec B101


@pytest.mark.parametrize(
    ("method", "endpoint", "body"),
    [
        ("PUT", "/sections/Main", {"values": {"api_key": "new"}}),
        ("POST", "/import", {"sections": {"Later": {"key": "new"}}}),
        ("POST", "/profiles/old/restore", None),
    ],
)
@pytest.mark.parametrize("failure", ["malformed", "publish"])
def test_automatic_snapshot_failures_leave_old_configuration(admin, monkeypatch, method, endpoint, body, failure):
    client, ini, profiles = admin
    assert client.post(BASE + "/profiles/snapshot", json={"name": "old"}).status_code == 200  # nosec B101
    ini.write_text("[Main]\nvalue = before-edit\n", encoding="utf-8")
    before = ini.read_bytes()
    if failure == "malformed":
        profiles.write_text("[broken profile store", encoding="utf-8")
    else:
        real_replace = os.replace

        def fail_publication(source, dest):
            if Path(dest) == profiles:
                raise OSError("fixture-credential")
            real_replace(source, dest)

        monkeypatch.setattr(os, "replace", fail_publication)
    committed = profiles.read_bytes()
    response = client.request(method, BASE + endpoint, json=body)
    assert 500 <= response.status_code <= 599  # nosec B101
    assert "fixture-credential" not in response.text  # nosec B101
    assert ini.read_bytes() == before and profiles.read_bytes() == committed  # nosec B101
    assert not list(profiles.parent.glob(".profiles.json.*"))  # nosec B101


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_profile_permissions_before_publication_and_legacy_restore(admin, monkeypatch):
    client, ini, profiles = admin
    legacy = {"name": "old", "created_at": "2024-02-01", "description": "", "sections": {"Old": {"api_key": "old%key"}}}
    profiles.write_text(json.dumps({"old": legacy}), encoding="utf-8")
    profiles.chmod(0o644)
    assert client.get(BASE + "/profiles").json()["profiles"][0]["name"] == "old"  # nosec B101
    assert stat.S_IMODE(profiles.stat().st_mode) == 0o600  # nosec B101
    modes = []
    original_replace = os.replace

    def check_mode(source, dest):
        if Path(dest) == profiles:
            modes.append(stat.S_IMODE(Path(source).stat().st_mode))
        original_replace(source, dest)

    monkeypatch.setattr(os, "replace", check_mode)
    assert client.post(BASE + "/profiles/old/restore").status_code == 200  # nosec B101
    assert modes == [0o600]  # nosec B101
    assert client.get(BASE + "/profiles/old").json()["sections"]["Old"]["api_key"] == "old%key"  # nosec B101
    assert config.get_config_value("Old", "api_key") == "old%key"  # nosec B101
    assert not config.get_config_section("Main")  # nosec B101


def test_edit_response_keeps_legacy_secret_for_explicit_admin_access(admin):
    client, _, _ = admin
    edited = client.put(BASE + "/sections/Main", json={"values": {"title": "changed"}})
    assert edited.status_code == 200 and "fixture-credential" not in edited.text  # nosec B101
    assert client.get(BASE + "/profiles/pre_edit_Main").json()["sections"]["Main"]["api_key"] == "fixture-credential"  # nosec B101
    assert client.get(BASE + "/export").json()["sections"]["Main"]["api_key"] == "fixture-credential"  # nosec B101


def test_credentials_are_hidden_in_edit_and_effective_views_only(admin, monkeypatch):
    client, ini, _ = admin
    dsn = "postgresql://fixture-user:fixture-value@db.example/store"
    settings = {"database_url": dsn, "redis_url": "redis://host/0?password=fixture-value", "max_tokens": "1200"}
    edited = client.put(BASE + "/sections/AuthNZ", json={"values": settings})
    assert edited.status_code == 200
    assert "fixture-value" not in edited.text
    assert edited.json()["values"]["database_url"] == "<redacted>"
    assert dsn in ini.read_text(encoding="utf-8")
    assert client.get(BASE + "/export").json()["sections"]["AuthNZ"]["database_url"] == dsn

    monkeypatch.setattr(config_admin, "get_evaluations_snapshot", lambda: {
        "config": {"clients": [{"address": "redis://fixture-value@localhost/0"}]},
        "sources": {"clients": "env"},
    })
    response = client.get(BASE + "/effective", params={"sections": ["config_txt", "evaluations"]})
    assert response.status_code == 200
    assert "fixture-value" not in response.text
    values = response.json()["values"]
    for key in ("database_url", "redis_url"):
        assert values["config_txt"]["AuthNZ." + key] == {
            "value": "<redacted>", "redacted": True, "source": "config",
        }
    assert values["config_txt"]["AuthNZ.max_tokens"] == {"value": "1200", "redacted": False, "source": "config"}
    assert values["evaluations"]["clients[0].address"] == {
        "value": "<redacted>", "redacted": True, "source": "env",
    }


def test_failed_ini_publication_retains_file_and_cache(admin, monkeypatch):
    client, ini, _ = admin
    before = ini.read_bytes()
    real_replace = os.replace
    refreshes = []
    monkeypatch.setattr(config, "clear_config_cache", lambda: refreshes.append(True))

    def reject_ini(source, dest):
        if Path(dest) == ini:
            raise OSError("fixture config publish failure")
        real_replace(source, dest)

    monkeypatch.setattr(os, "replace", reject_ini)
    response = client.post(BASE + "/import", json={"sections": {"Main": {"new": "value"}}})
    assert response.status_code >= 500 and ini.read_bytes() == before  # nosec B101
    assert refreshes == []  # nosec B101
    assert client.get(BASE + "/profiles/pre_import").status_code == 200  # nosec B101


def test_privileged_detail_keeps_interpolated_sections(admin):
    client, _, _ = admin
    assert client.post(BASE + "/profiles/snapshot", json={"name": "copy"}).status_code == 200  # nosec B101
    detail = client.get(BASE + "/profiles/copy").json()
    assert detail["sections"]["Main"]["path"] == "common/path"  # nosec B101
    assert detail["sections"]["Main"]["literal"] == "50%"  # nosec B101
    assert detail["sections"]["Main"]["shared"] == "common"  # nosec B101


@pytest.mark.parametrize(
    "contents", ["", "[]", '{"saved": {"sections": 0}}', '{"saved":{"sections":{}}, "saved":{"sections":{}}}']
)
def test_malformed_store_fails_closed_even_on_explicit_save(admin, contents):
    client, _, profiles = admin
    profiles.write_text(contents, encoding="utf-8")
    result = client.post(BASE + "/profiles/snapshot", json={"name": "copy"})
    assert result.status_code >= 500  # nosec B101
    assert profiles.read_text(encoding="utf-8") == contents  # nosec B101


def test_concurrent_edits_leave_each_rollback_at_its_own_predecessor(admin):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    client, _, _ = admin
    start = Barrier(2)

    def edit(section):
        start.wait(timeout=10)
        return client.put(BASE + "/sections/" + section, json={"values": {"marker": section}}).status_code

    with ThreadPoolExecutor(max_workers=2) as workers:
        assert list(workers.map(edit, ("alpha", "beta"))) == [200, 200]  # nosec B101
    alpha = client.get(BASE + "/profiles/pre_edit_alpha").json()["sections"]
    beta = client.get(BASE + "/profiles/pre_edit_beta").json()["sections"]
    assert ("beta" in alpha) != ("alpha" in beta)  # nosec B101
    assert "alpha" not in alpha and "beta" not in beta  # nosec B101
    assert set(client.get(BASE + "/export").json()["sections"]) == {"Main", "alpha", "beta"}  # nosec B101


@pytest.mark.skipif(os.name != "nt", reason="Native Windows file ACL")
def test_windows_snapshot_has_protected_owner_and_system_dacl(admin):
    import ctypes
    from ctypes import wintypes

    client, _, profiles = admin
    assert client.post(BASE + "/profiles/snapshot", json={"name": "private"}).status_code == 200  # nosec B101
    security = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    descriptor, sddl = ctypes.c_void_p(), ctypes.c_wchar_p()
    get_security = security.GetNamedSecurityInfoW
    get_security.argtypes = [wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD] + [ctypes.c_void_p] * 5
    get_security.restype = wintypes.DWORD
    error = get_security(str(profiles), 1, 4, None, None, None, None, ctypes.byref(descriptor))
    assert not error  # nosec B101
    try:
        convert = security.ConvertSecurityDescriptorToStringSecurityDescriptorW
        convert.argtypes = [ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p]
        convert.restype = wintypes.BOOL
        assert convert(descriptor, 1, 4, ctypes.byref(sddl), None)  # nosec B101
        assert sddl.value.startswith("D:P")  # nosec B101
        assert sddl.value.count("(") == 2  # nosec B101
        assert ";;;OW)" in sddl.value and ";;;SY)" in sddl.value  # nosec B101
    finally:
        kernel.LocalFree(ctypes.cast(sddl, ctypes.c_void_p))
        kernel.LocalFree(descriptor)


@pytest.mark.parametrize(
    "sections",
    [
        {"A": {"value": "invalid 25%"}},
        {"A": {"value": "%(missing)s"}},
        {"A": {"value": "line1\rline2"}},
        {"A": {"value": "line1\r    line2"}},
        {"": {"value": "ok"}},
        {"   ": {"value": "ok"}},
        {"Bad\nSec": {"value": "ok"}},
        {"Bad\rSec": {"value": "ok"}},
        {"Bad]Sec": {"value": "ok"}},
        {"A": {"": "ok"}},
        {"A": {"   ": "ok"}},
        {"A": {"bad\nkey": "ok"}},
        {"A": {"bad\rkey": "ok"}},
        {"A": {"bad=key": "ok"}},
        {"A": {"bad:key": "ok"}},
        {"A": {"#comment": "ok"}},
    ],
)
def test_invalid_import_preserves_ini_and_previous_rollback(admin, sections):
    client, ini, profiles = admin
    assert client.post(BASE + "/import", json={"sections": {"A": {"value": "valid"}}}).status_code == 200  # nosec B101
    previous = ini.read_bytes(), profiles.read_bytes()
    result = client.post(BASE + "/import", json={"sections": sections})
    assert result.status_code == 422  # nosec B101
    assert (ini.read_bytes(), profiles.read_bytes()) == previous  # nosec B101
    assert client.get(BASE + "/export").status_code == 200  # nosec B101


@pytest.mark.parametrize(
    ("section_path", "values"),
    [
        ("Main", {"path": "%(missing)s"}),
        ("Main", {"literal": "invalid 25%"}),
        ("Main", {"value": "line1\rline2"}),
        ("Main", {"value": "line1\r    line2"}),
        ("Main", {"": "ok"}),
        ("Main", {"bad\nkey": "ok"}),
        ("Main", {"bad\rkey": "ok"}),
        ("Main", {"bad=key": "ok"}),
        ("Main", {"bad:key": "ok"}),
        ("Bad]Sec", {"key": "ok"}),
        ("Bad%0aSec", {"key": "ok"}),
        ("Bad%0dSec", {"key": "ok"}),
        ("%20", {"key": "ok"}),
    ],
)
def test_invalid_section_update_returns_422_and_preserves_ini(admin, section_path, values):
    client, ini, profiles = admin
    assert client.post(BASE + "/profiles/snapshot", json={"name": "baseline"}).status_code == 200  # nosec B101
    previous = ini.read_bytes(), profiles.read_bytes()
    result = client.put(f"{BASE}/sections/{section_path}", json={"values": values})
    assert result.status_code == 422  # nosec B101
    assert (ini.read_bytes(), profiles.read_bytes()) == previous  # nosec B101
    assert client.get(BASE + "/export").status_code == 200  # nosec B101


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_multiline_section_update_accepts_normal_newlines(admin, newline):
    client, ini, _ = admin
    result = client.put(
        BASE + "/sections/Main", json={"values": {"value": f"line1{newline}line2"}}
    )
    assert result.status_code == 200  # nosec B101
    parser = configparser.ConfigParser()
    parser.read(ini, encoding="utf-8")
    assert parser.get("Main", "value") == "line1\nline2"  # nosec B101
