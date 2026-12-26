"""Parallel PostgreSQL fixtures must never replace another worker's database."""

import subprocess
from unittest.mock import Mock
from uuid import uuid4

import pytest

from tldw_Server_API.tests._plugins import postgres


@pytest.mark.parametrize("exists", [True, False])
def test_postgres_startup_reuses_named_container(monkeypatch: pytest.MonkeyPatch, exists: bool) -> None:
    """Start or create a named container without passing credentials in argv."""
    monkeypatch.setenv("TLDW_TEST_PG_CONTAINER_NAME", "fixture-db")
    monkeypatch.setenv("TLDW_TEST_PG_IMAGE", "postgres:18")
    monkeypatch.delenv("TLDW_TEST_NO_DOCKER", raising=False)
    monkeypatch.setattr(postgres, "shutil", Mock(which=Mock(return_value="/usr/bin/docker")))
    monkeypatch.setattr(postgres, "_tcp_reachable", Mock(side_effect=[False, True]))
    run = Mock(return_value=subprocess.CompletedProcess([], 0 if exists else 1))
    monkeypatch.setattr(postgres, "subprocess", Mock(run=run))
    credential = uuid4().hex
    assert postgres._ensure_postgres_available("localhost", 5432, "tester", credential, require_pg=True)
    commands = [call.args[0] for call in run.call_args_list]
    assert [cmd[1] for cmd in commands] == (["start"] if exists else ["start", "run"])
    assert commands[0][-1] == "fixture-db"
    assert all(credential not in str(cmd) for cmd in commands)
    if not exists:
        assert run.call_args.kwargs["env"]["POSTGRES_PASSWORD"] == credential
