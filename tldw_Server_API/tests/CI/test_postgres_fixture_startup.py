"""Parallel PostgreSQL fixtures must never replace another worker's database."""

import socket
import subprocess
import threading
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
    monkeypatch.setattr(postgres, "_tcp_reachable", Mock(return_value=False))
    monkeypatch.setattr(postgres, "_postgres_answers", Mock(return_value=True))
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


@pytest.mark.parametrize(
    ("host", "published"),
    [
        ("localhost", ["127.0.0.1:15432:5432"]),
        ("127.0.0.1", ["127.0.0.1:15432:5432"]),
        ("::1", ["127.0.0.1:15432:5432", "[::1]:15432:5432"]),
    ],
)
def test_postgres_container_is_published_on_loopback_only(
    monkeypatch: pytest.MonkeyPatch, host: str, published: list[str]
) -> None:
    """The password is in the repository, so other machines must not reach the server."""
    monkeypatch.delenv("TLDW_TEST_NO_DOCKER", raising=False)
    monkeypatch.setattr(postgres, "shutil", Mock(which=Mock(return_value="/usr/bin/docker")))
    monkeypatch.setattr(postgres, "_tcp_reachable", Mock(return_value=False))
    monkeypatch.setattr(postgres, "_postgres_answers", Mock(return_value=True))
    run = Mock(return_value=subprocess.CompletedProcess([], 1))
    monkeypatch.setattr(postgres, "subprocess", Mock(run=run))
    assert postgres._ensure_postgres_available(host, 15432, "tester", uuid4().hex, require_pg=True)
    command = run.call_args.args[0]
    assert [command[i + 1] for i, arg in enumerate(command) if arg in {"-p", "--publish"}] == published


@pytest.mark.parametrize(("reply", "answers"), [(b"", False), (b"N", True), (b"S", True)])
def test_open_port_counts_only_when_postgres_answers(reply: bytes, answers: bool) -> None:
    """Docker's proxy accepts connections, then closes them, before PostgreSQL listens."""
    with socket.create_server(("127.0.0.1", 0)) as server:

        def serve() -> None:
            conn, _ = server.accept()
            with conn:
                conn.recv(8)
                conn.sendall(reply)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        assert postgres._postgres_answers("127.0.0.1", server.getsockname()[1]) is answers
        thread.join(5)


@pytest.mark.parametrize("port_open", [True, False])
def test_silent_port_leaves_the_alternate_port_to_the_caller(
    monkeypatch: pytest.MonkeyPatch, port_open: bool
) -> None:
    """Callers try the alternate port after a failed CREATE DATABASE, so an occupied port must get that far."""
    monkeypatch.setattr(postgres, "_tcp_reachable", Mock(return_value=port_open))
    monkeypatch.setattr(postgres, "_postgres_answers", Mock(return_value=False))
    monkeypatch.setattr(postgres, "time", Mock())
    monkeypatch.setattr(postgres, "shutil", Mock(which=Mock(return_value="/usr/bin/docker")))
    monkeypatch.setattr(postgres, "start_postgres_container", Mock())
    assert postgres._ensure_postgres_available("127.0.0.1", 15432, "tester", "", require_pg=True) is port_open


def test_open_port_waits_for_postgres_without_starting_docker(monkeypatch: pytest.MonkeyPatch) -> None:
    """A container that another worker has just started opens its port before PostgreSQL listens."""
    monkeypatch.setattr(postgres, "_tcp_reachable", Mock(return_value=True))
    monkeypatch.setattr(postgres, "_postgres_answers", answers := Mock(side_effect=[False, False, True]))
    monkeypatch.setattr(postgres, "time", Mock())
    monkeypatch.setattr(postgres, "start_postgres_container", start := Mock())
    assert postgres._ensure_postgres_available("127.0.0.1", 15432, "tester", uuid4().hex, require_pg=True)
    assert answers.call_count == 3
    start.assert_not_called()
