"""PostgreSQL health checks must wait for the real server.

On first start the postgres image runs a temporary server that listens only on its Unix socket, then
restarts. ``pg_isready`` without a host asks that socket, so the container turns healthy too early.
"""

import re
import textwrap
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
PRODUCTION = "Dockerfiles/docker-compose.production.yml"
GUIDES = ("Deployment/horizontal-scaling.md", "User_Guides/Server/Multi-User_Deployment_Guide.md")
SOURCES = sorted(
    str(path.relative_to(ROOT))
    for path in (
        *(ROOT / "Dockerfiles").rglob("*.y*ml"),
        *(ROOT / ".github/workflows").glob("*.y*ml"),
        *(ROOT / "Docs" / guide for guide in GUIDES),
        *(ROOT / "Docs/Published" / guide for guide in GUIDES),
    )
    if "pg_isready" in path.read_text(encoding="utf-8")
)


def _documents(source: str) -> Iterator[dict]:
    text = (ROOT / source).read_text(encoding="utf-8")
    blocks = [text]
    if source.endswith(".md"):
        blocks = [
            textwrap.dedent(block)
            for block in re.findall(r"^ *```ya?ml\n(.*?)^ *```", text, re.DOTALL | re.MULTILINE)
            if "pg_isready" in block
        ]
    for block in blocks:
        yield yaml.safe_load(block)


def _health_checks(source: str) -> list[tuple[str, dict]]:
    """Return the health command and the environment of each container that runs pg_isready."""
    found = []
    for document in _documents(source):
        for owner in (document, *document.get("jobs", {}).values()):
            for service in (owner.get("services") or {}).values():
                test = (service.get("healthcheck") or {}).get("test", "")
                command = test if isinstance(test, str) else " ".join(test)
                command += str(service.get("options", ""))
                if "pg_isready" in command:
                    found.append((command, service.get("environment") or {}))
    return found


def _socket_calls(command: str, environment: object) -> list[str]:
    """Return the pg_isready calls that do not ask 127.0.0.1."""
    pghost = environment.get("PGHOST") if isinstance(environment, dict) else None
    calls = re.findall(r"pg_isready[^|&;]*", command)
    hosts = [re.search(r"\s(?:-h|--host)[ =]*(\S+)", call) for call in calls]
    return [
        call for call, host in zip(calls, hosts, strict=True) if (host[1] if host else pghost) != "127.0.0.1"
    ]


@pytest.mark.unit
@pytest.mark.parametrize("source", SOURCES)
def test_postgres_health_check_asks_the_tcp_server(source: str) -> None:
    checks = _health_checks(source)
    lines = (ROOT / source).read_text(encoding="utf-8").splitlines()
    used = sum(line.count("pg_isready") for line in lines if not line.lstrip().startswith("#"))
    assert sum(command.count("pg_isready") for command, _ in checks) == used, "a pg_isready call is not checked here"
    assert not [call for command, environment in checks for call in _socket_calls(command, environment)]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("command", "environment", "asks_tcp"),
    (
        ("pg_isready -h 127.0.0.1 -U x", {}, True),
        ("pg_isready -U x", {"PGHOST": "127.0.0.1"}, True),
        ("pg_isready -U x", {}, False),
        ("pg_isready -h 127.0.0.1 || pg_isready -U x", {}, False),
        ("pg_isready -h /var/run/postgresql", {"PGHOST": "127.0.0.1"}, False),
    ),
)
def test_socket_calls_are_found(command: str, environment: dict, asks_tcp: bool) -> None:
    assert (not _socket_calls(command, environment)) is asks_tcp


@pytest.mark.unit
def test_production_health_check_passes_the_preflight_of_released_images() -> None:
    """A rollback runs the older image's preflight on this file, and it accepts only this command."""
    [(command, _)] = _health_checks(PRODUCTION)
    assert command == 'CMD-SHELL pg_isready -U "$$POSTGRES_USER" -d "$$POSTGRES_DB"'
