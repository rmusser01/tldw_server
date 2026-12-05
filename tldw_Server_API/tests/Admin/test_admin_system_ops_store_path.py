"""Configured Admin stores must not share another profile's feature flags."""

from __future__ import annotations

import json
import os
import subprocess  # nosec B404 -- Fixed Python child verifies normal import-time configuration.
import sys
from pathlib import Path

import pytest

from tldw_Server_API.app.services import admin_system_ops_service as service

ROOT = Path(__file__).resolve().parents[3]
CHILD = """
import json,sys
from pathlib import Path
from tldw_Server_API.app.services import admin_system_ops_service as service
expected=Path(sys.argv[1])
if service._STORE_PATH != expected:
    raise AssertionError('Configured store was not selected before write')
if not Path(service.__file__).is_relative_to(Path(sys.argv[3])):
    raise AssertionError('Child imported a different source checkout')
service.upsert_feature_flag(key=sys.argv[2],scope='user',enabled=True,description=None,
 org_id=None,user_id=7,target_user_ids=None,rollout_percent=100,variant_value=None,actor='test',note=None)
flags=service.list_feature_flags(scope='user',user_id=7)
print(json.dumps([flag['key'] for flag in flags]))
"""


@pytest.mark.parametrize("system_root_key", ["SystemRoot", "SYSTEMROOT", "systemroot"])
def test_configured_store_children_preserve_only_required_os_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, system_root_key: str
) -> None:
    """Keep Windows bootstrap state without inheriting application overrides."""
    system_root = str(tmp_path / "windows")
    monkeypatch.setattr(
        os,
        "environ",
        {
            system_root_key: system_root,
            "PATH": "synthetic-executable-path",
            "HOME": str(tmp_path),
            "SYSTEM_OPS_STORE_PATH": "unrelated-profile.json",
            "DATABASE_URL": "sqlite:///unrelated-profile.db",
            "TEST_MODE": "1",
            "JWT_SECRET_KEY": str(tmp_path / "unrelated-signing-key"),
        },
    )
    children: list[str] = []

    def capture_child(args: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        """Inspect the real fixture's environment without starting a process."""
        env = kwargs["env"]
        if env.get(system_root_key) != system_root:
            raise AssertionError("Configured-store child lost Windows SystemRoot")
        expected_keys = {
            system_root_key,
            "PATH",
            "HOME",
            "PYTHONPATH",
            "PYTHONDONTWRITEBYTECODE",
            "SYSTEM_OPS_STORE_PATH",
        }
        if set(env) != expected_keys:
            raise AssertionError("Configured-store child inherited unrelated settings")
        path, key = Path(args[-3]), args[-2]
        if env["SYSTEM_OPS_STORE_PATH"] != str(path) or kwargs["timeout"] != 15:
            raise AssertionError("Configured-store child configuration changed")
        children.append(key)
        path.parent.mkdir(parents=True)
        path.write_bytes(json.dumps([key]).encode("utf-8"))
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps([key]), stderr="")

    monkeypatch.setattr(subprocess, "run", capture_child)
    test_separate_configured_stores_do_not_share_user_flags(tmp_path)
    if children != ["synthetic.alpha", "synthetic.beta"]:
        raise AssertionError("Both independently configured children were not exercised")


def test_separate_configured_stores_do_not_share_user_flags(tmp_path: Path) -> None:
    """Use real module initialization and JSON operations in separate processes."""
    first_bytes = None
    for name in ("alpha", "beta"):
        path = tmp_path / name / "system_ops.json"
        key = "synthetic." + name
        env = {
            key: value
            for key, value in os.environ.items()
            if key in {"HOME", "USER", "PATH", "LANG", "LC_ALL"} or key.casefold() == "systemroot"
        }
        env.update(PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1", SYSTEM_OPS_STORE_PATH=str(path))
        child = subprocess.run(  # nosec B603 -- Fixed interpreter/script and controlled private fixture paths.
            [sys.executable, "-B", "-c", CHILD, str(path), key, str(ROOT)],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if child.returncode != 0:
            raise AssertionError("Real configured-store child failed: " + child.stderr[-2000:])
        if json.loads(child.stdout) != [key]:
            raise AssertionError("A profile observed another profile's flag")
        if name == "alpha":
            first_bytes = path.read_bytes()
        elif (tmp_path / "alpha/system_ops.json").read_bytes() != first_bytes:
            raise AssertionError("The second profile changed the first store")


@pytest.mark.parametrize("value", [None, "", "  "])
def test_absent_or_blank_setting_preserves_legacy_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv("SYSTEM_OPS_STORE_PATH", raising=False)
    else:
        monkeypatch.setenv("SYSTEM_OPS_STORE_PATH", value)
    monkeypatch.setattr(service, "get_database_dir", lambda: str(tmp_path))
    if service._default_store_path() != tmp_path / "system_ops.json":
        raise AssertionError("Legacy Admin store path changed")


def test_configured_store_does_not_consult_legacy_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "separate/system_ops.json"
    monkeypatch.setenv("SYSTEM_OPS_STORE_PATH", "  " + str(path) + "  ")

    def unexpected_legacy_root() -> str:
        raise AssertionError("Configured profile consulted the shared legacy root")

    monkeypatch.setattr(service, "get_database_dir", unexpected_legacy_root)
    if service._default_store_path() != path:
        raise AssertionError("Configured Admin store path changed")
