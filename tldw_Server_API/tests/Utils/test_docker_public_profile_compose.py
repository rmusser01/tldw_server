from __future__ import annotations

import json
import os
import re
import shutil
import subprocess  # nosec B404
import sys
from pathlib import Path, PurePosixPath

import pytest
import yaml


def _compose(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _require(condition: bool, message: str) -> None:
    if not condition:
        pytest.fail(message)


def _require_equal(actual: object, expected: object, message: str) -> None:
    if actual != expected:
        pytest.fail(f"{message}: expected {expected!r}, got {actual!r}")


def _literal(*parts: str) -> str:
    return "".join(parts)


def _write_text_lf(path: Path, text: str) -> None:
    path.write_bytes(text.encode("utf-8"))


def _entrypoint_command(*args: str) -> list[str]:
    shell = "/bin/sh"
    if os.name == "nt":
        shell = shutil.which("sh") or shutil.which("bash") or ""
        if not shell:
            pytest.skip("POSIX shell is required to execute the container entrypoint script")
    return [shell, "Dockerfiles/entrypoints/tldw-app-first-run.sh", *args]


def _windows_shell_path(path: os.PathLike[str] | str) -> str:
    path_text = os.fspath(path).replace("\\", "/")
    if len(path_text) >= 2 and path_text[1] == ":":
        drive = path_text[0].lower()
        tail = path_text[2:]
        if not tail.startswith("/"):
            tail = f"/{tail}"
        return f"/{drive}{tail}"
    return path_text


def _shell_path(path: Path) -> str:
    if os.name == "nt":
        return _windows_shell_path(path)
    return str(path)


def test_single_user_compose_has_no_postgres_service_or_dependency() -> None:
    compose = _compose("Dockerfiles/docker-compose.single-user.yml")
    _require("postgres" not in compose["services"], "single-user compose should not define postgres")
    app = compose["services"]["app"]
    depends_on = app.get("depends_on", {})
    _require("postgres" not in depends_on, "app should not depend on postgres")
    env = "\n".join(app["environment"])
    _require("AUTH_MODE=${AUTH_MODE:-single_user}" in env, "app should default to single-user auth")
    _require(
        "DATABASE_URL=${DATABASE_URL:-sqlite:///./Databases/users.db}" in env,
        "app should default to local SQLite auth database",
    )


def test_single_user_compose_uses_non_overlapping_user_database_volume() -> None:
    compose = _compose("Dockerfiles/docker-compose.single-user.yml")
    app = compose["services"]["app"]
    volumes = "\n".join(app["volumes"])
    _require("app-data:/app/Databases" in volumes, "app should mount app-data at /app/Databases")
    _require(
        "/app/Databases/user_databases" not in volumes,
        "single-user compose should not mount a separate user_databases volume",
    )
    _require(
        "chroma-data" not in "\n".join(compose.get("volumes", {})),
        "single-user compose should not define a chroma-data volume",
    )


def test_single_user_compose_app_contract() -> None:
    app = _compose("Dockerfiles/docker-compose.single-user.yml")["services"]["app"]

    _require_equal(
        app["build"],
        {
            "context": "..",
            "dockerfile": "Dockerfiles/Dockerfile.prod",
        },
        "app should build from the production Dockerfile at repo root",
    )
    _require_equal(app["image"], "tldw-server:prod", "app image should match the production tag")
    _require_equal(
        app["ports"],
        ["127.0.0.1:8000:8000"],
        "app should publish API port 8000 on localhost only",
    )
    _require_equal(
        app["depends_on"]["redis"]["condition"],
        "service_healthy",
        "app should wait for redis health",
    )

    env = "\n".join(app["environment"])
    for expected in (
        "AUTH_MODE=${AUTH_MODE:-single_user}",
        "SINGLE_USER_API_KEY=${SINGLE_USER_API_KEY:-change-me}",
        "tldw_production=${tldw_production:-false}",
        "DATABASE_URL=${DATABASE_URL:-sqlite:///./Databases/users.db}",
        "JOBS_DB_URL=${JOBS_DB_URL:-}",
        "REDIS_URL=${REDIS_URL:-redis://redis:6379}",
        "UVICORN_WORKERS=${UVICORN_WORKERS:-2}",
        "LOG_LEVEL=${LOG_LEVEL:-info}",
    ):
        _require(expected in env, f"app environment should include {expected}")

    _require_equal(
        app["healthcheck"],
        {
            "test": [
                "CMD",
                "python",
                "-c",
                "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/internal/ready', timeout=3).status == 200 else 1)",
            ],
            "interval": "10s",
            "timeout": "5s",
            "retries": 12,
            "start_period": "30s",
        },
        "app healthcheck should probe internal readiness with onboarding-friendly retries",
    )


def test_single_user_compose_redis_contract() -> None:
    redis = _compose("Dockerfiles/docker-compose.single-user.yml")["services"]["redis"]

    _require_equal(redis["image"], "redis:7-alpine", "redis image should use alpine Redis 7")
    _require("ports" not in redis, "single-user Redis should stay internal-only")
    _require_equal(
        redis["command"],
        "redis-server --appendonly yes --maxmemory 512mb --maxmemory-policy allkeys-lru",
        "redis should use appendonly storage with bounded memory",
    )
    _require_equal(redis["volumes"], ["redis_data:/data"], "redis should persist data in redis_data")
    _require_equal(
        redis["healthcheck"],
        {
            "test": ["CMD", "redis-cli", "ping"],
            "interval": "10s",
            "timeout": "5s",
            "retries": 5,
        },
        "redis healthcheck should use redis-cli ping",
    )


def test_single_user_compose_declares_only_required_volumes() -> None:
    volumes = _compose("Dockerfiles/docker-compose.single-user.yml")["volumes"]

    _require_equal(set(volumes), {"app-data", "redis_data"}, "single-user compose should only define required volumes")


def test_single_user_and_webui_compose_do_not_pin_container_names() -> None:
    compose_paths = (
        "Dockerfiles/docker-compose.single-user.yml",
        "Dockerfiles/docker-compose.webui.yml",
    )

    for compose_path in compose_paths:
        services = _compose(compose_path)["services"]
        for service_name, service in services.items():
            _require(
                "container_name" not in service,
                f"{compose_path} service {service_name} should not set container_name "
                "so COMPOSE_PROJECT_NAME isolation works",
            )


def test_webui_overlay_depends_on_app_health() -> None:
    webui = _compose("Dockerfiles/docker-compose.webui.yml")["services"]["webui"]
    _require_equal(
        webui["depends_on"]["app"]["condition"],
        "service_healthy",
        "WebUI overlay should wait for app health",
    )


def test_webui_overlay_publishes_localhost_only() -> None:
    webui = _compose("Dockerfiles/docker-compose.webui.yml")["services"]["webui"]

    _require_equal(
        webui["ports"],
        ["127.0.0.1:8080:3000"],
        "WebUI should publish port 8080 on localhost only",
    )


def test_multi_user_compose_mounts_postgres_18_volume_at_parent_dir() -> None:
    compose = _compose("Dockerfiles/docker-compose.multi-user-postgres.yml")
    postgres = compose["services"]["postgres"]
    _require_equal(postgres["image"], "postgres:18-bookworm", "postgres should use Postgres 18 Bookworm")
    _require(
        "postgres_data:/var/lib/postgresql" in postgres["volumes"],
        "postgres should mount postgres_data at the Postgres 18 parent data directory",
    )


@pytest.fixture(scope="module")
def docker_compose_cli() -> str:
    docker = shutil.which("docker")
    if not docker or subprocess.run(  # nosec B603
        [docker, "compose", "version"], check=False, capture_output=True
    ).returncode:
        pytest.skip("docker compose is not available")
    return docker


@pytest.mark.parametrize(
    "guide",
    [
        "Docs/AuthNZ/AUTHNZ_DATABASE_CONFIG.md",
        "Docs/User_Guides/Server/Multi-User_Deployment_Guide.md",
        "Docs/Published/User_Guides/Server/Multi-User_Deployment_Guide.md",
    ],
)
def test_pg18_compose_guide_mounts_the_cluster_on_declared_storage(guide: str) -> None:
    text = Path(guide).read_text(encoding="utf-8")
    snippets = (yaml.safe_load(block.partition("\n```")[0]) for block in text.split("```yaml\n")[1:])
    services = [doc["services"]["postgres"] for doc in snippets if "postgres" in doc.get("services", {})]
    _require_equal(len(services), 1, "Expected the guide's PostgreSQL Compose service")
    service = services[0]
    _require(service["image"].startswith("postgres:18"), "Expected a PostgreSQL 18 example")
    _require("postgres_data:/var/lib/postgresql" in service["volumes"], "PG18 must persist its data parent")


def _render_services(docker_compose_cli: str, tmp_path: Path, files: list[str]) -> dict:
    """Ask Compose to resolve the selected files, including merge directives."""
    env_file = tmp_path / "compose.env"
    env_file.write_text("PGDATA=/var/lib/postgresql/data\n", encoding="utf-8")
    env = {
        **os.environ,
        "TLDW_ENV_FILE": str(env_file),
        "TLDW_BACKUP_DIR": str(tmp_path),
        "TLDW_PUBLIC_DOMAIN": "test.invalid",
        "TLDW_ACME_EMAIL": "admin@test.invalid",
        "TLDW_EDGE_SUBNET": "192.0.2.0/25",
        "TLDW_BACKEND_SUBNET": "192.0.2.128/25",
        "TLDW_APP_IMAGE": "test/app:1",
        "CADDY_IMAGE": "caddy:2",
        "REDIS_IMAGE": "redis:7",
        "POSTGRES_IMAGE": "postgres:18-bookworm",
    }
    command = [docker_compose_cli, "compose", "-p", "profile-test", "--env-file", str(env_file)]
    for filename in files:
        command.extend(["-f", str(Path("Dockerfiles") / filename)])
    rendered = subprocess.run(  # nosec B603
        [*command, "config", "--format", "json"], check=True, capture_output=True, text=True, env=env
    )
    return json.loads(rendered.stdout)["services"]


@pytest.mark.parametrize(
    ("overlays", "proxy"),
    [
        ([], None),
        (["docker-compose.proxy.yml"], "caddy"),
        (["docker-compose.proxy-nginx.yml"], "nginx"),
        (["docker-compose.webui.yml", "docker-compose.proxy.yml"], "caddy"),
    ],
)
def test_rendered_api_port_publication(
    docker_compose_cli: str, tmp_path: Path, overlays: list[str], proxy: str | None
) -> None:
    """An empty YAML list alone does not remove the base publication during a merge."""
    services = _render_services(docker_compose_cli, tmp_path, ["docker-compose.yml", *overlays])
    app = services["app"]
    if proxy is None:
        (port,) = app["ports"]
        assert (port["published"], port["target"]) == ("8000", 8000)
        return

    _require(not app.get("ports"), "The API must not publish a host port behind the proxy")
    assert "8000" in app["expose"]
    assert set(app["networks"]).intersection(services[proxy]["networks"])
    assert {(p["published"], p["target"]) for p in services[proxy]["ports"]} == {
        ("80", 80),
        ("443", 443),
    }


_DATABASE_PORTS = {5432, 6379, 6432}  # PostgreSQL, Redis, PgBouncer


def _exposes_a_database(port: object) -> bool:
    """Whether a ports entry, in short or long syntax, publishes a database port beyond 127.0.0.1."""
    if isinstance(port, dict):
        host, target = port.get("host_ip"), str(port["target"])
    else:
        host, _, _ = str(port).partition(":")
        target = str(port).rsplit(":", 1)[-1]  # ${NAME:-5432} leaves its default
    numbers = [int(number) for number in re.findall(r"\d+", target)]  # two for a range
    return host != "127.0.0.1" and any(min(numbers) <= number <= max(numbers) for number in _DATABASE_PORTS)


@pytest.mark.parametrize(
    ("port", "exposed"),
    [
        ("127.0.0.1:5432:5432", False),
        ("127.0.0.1:15432:5432/tcp", False),
        ({"target": 6379, "published": "6379", "host_ip": "127.0.0.1"}, False),
        ("8080:15432", False),
        ("5432:5432", True),
        (5432, True),
        ("0.0.0.0:15432:5432/tcp", True),
        ("[::]:6379:6379", True),
        ("5432-5433:5432-5433", True),
        ("6432:${PORT:-6432}", True),
        ({"target": 6379, "published": "6379"}, True),
    ],
)
def test_database_port_check_reads_every_ports_form(port: object, exposed: bool) -> None:
    _require_equal(_exposes_a_database(port), exposed, f"{port}")


@pytest.mark.parametrize(
    "path", sorted((Path(__file__).parents[3] / "Dockerfiles").rglob("*compose*.yml")), ids=lambda path: path.name
)
def test_compose_files_publish_databases_on_loopback_only(path: Path) -> None:
    """These services have no password or a published fallback one."""
    services = yaml.safe_load(path.read_text(encoding="utf-8").replace("!reset", ""))["services"]
    exposed = [
        (name, port)
        for name, service in services.items()
        for port in service.get("ports") or ()
        if _exposes_a_database(port)
    ]
    _require_equal(exposed, [], f"{path} publishes a database beyond this machine")


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        (["docker-compose.yml"], {5432, 6379}),
        (["docker-compose.host-storage.yml"], {5432, 6379}),
        (["docker-compose.postgres.yml"], {5432}),
        (["docker-compose.pg.yml"], {5432, 6432}),
        (["docker-compose.yml", "docker-compose.postgres.yml"], {5432, 6379}),
        (["docker-compose.yml", "docker-compose.pg.yml"], {5432, 6379, 6432}),
    ],
    ids=["base", "host", "standalone", "pgvector", "base-standalone", "base-pgvector"],
)
def test_rendered_database_ports_are_published_once_on_loopback(
    docker_compose_cli: str, tmp_path: Path, files: list[str], expected: set[int]
) -> None:
    """Compose adds port lists up: two files that bind one port to different addresses cannot start together."""
    services = _render_services(docker_compose_cli, tmp_path, files)
    published = sorted(
        (port.get("host_ip"), port["published"], port["target"])
        for service in services.values()
        for port in service.get("ports") or ()
        if port["target"] in _DATABASE_PORTS
    )
    _require_equal(published, [("127.0.0.1", str(port), port) for port in sorted(expected)], "Published ports")


@pytest.mark.parametrize(
    ("files", "service_name", "source"),
    [
        (["docker-compose.yml"], "postgres", "postgres_data"),
        (["docker-compose.yml", "docker-compose.override.yml"], "postgres", "postgres_data"),
        (["docker-compose.host-storage.yml"], "postgres", "docker-data/postgres"),
        (["docker-compose.postgres.yml"], "postgres", "postgres_data"),
        (["docker-compose.pg.yml"], "postgres", "pg_data"),
        (["docker-compose.postgres-ci.yml"], "postgres-ci", "postgres_data_ci"),
        (["docker-compose.multi-user-postgres.yml"], "postgres", "postgres_data"),
        (["docker-compose.production.yml"], "postgres", "postgres_data"),
    ],
    ids=["base", "base-override", "host", "standalone", "pgvector", "ci", "multi-user", "production"],
)
def test_rendered_postgres_storage_uses_the_image_volume(
    docker_compose_cli: str, tmp_path: Path, files: list[str], service_name: str, source: str
) -> None:
    """A child mount leaves the image's version-specific cluster on an anonymous volume."""
    postgres = _render_services(docker_compose_cli, tmp_path, files)[service_name]
    (mount,) = postgres["volumes"]
    _require_equal(mount["target"], "/var/lib/postgresql", "PostgreSQL 18 should mount its data parent")
    pgdata = postgres["environment"].get("PGDATA", "/var/lib/postgresql/18/docker")
    _require(PurePosixPath(pgdata).is_relative_to(mount["target"]), "PGDATA must be on the declared storage")
    if source == "docker-data/postgres":
        _require_equal(mount["type"], "bind", "host storage should remain a bind mount")
        _require_equal(Path(mount["source"]), Path(source).resolve(), "host storage source changed")
    else:
        _require_equal((mount["type"], mount["source"]), ("volume", source), "named storage source changed")


def test_multi_user_compose_exposes_required_auth_env() -> None:
    app = _compose("Dockerfiles/docker-compose.multi-user-postgres.yml")["services"]["app"]
    env = "\n".join(app["environment"])
    for key in (
        "AUTH_MODE=multi_user",
        "POSTGRES_HOST=postgres",
        "POSTGRES_PORT=5432",
        "REDIS_URL=redis://redis:6379",
        "tldw_production=${tldw_production:-false}",
        "UVICORN_WORKERS=${UVICORN_WORKERS:-2}",
        "LOG_LEVEL=${LOG_LEVEL:-info}",
    ):
        _require(key in env, f"multi-user app environment should include {key}")


def test_multi_user_compose_uses_raw_env_file_for_app_and_postgres() -> None:
    services = _compose("Dockerfiles/docker-compose.multi-user-postgres.yml")["services"]
    expected = [
        {
            "path": "${TLDW_ENV_FILE:-../tldw_Server_API/Config_Files/.env}",
            "required": True,
            "format": "raw",
        }
    ]

    _require_equal(services["app"].get("env_file"), expected, "app should load generated env as raw env_file")
    _require_equal(
        services["postgres"].get("env_file"),
        expected,
        "postgres should load generated env as raw env_file",
    )


def test_multi_user_compose_does_not_interpolate_secret_env_vars() -> None:
    compose_text = Path("Dockerfiles/docker-compose.multi-user-postgres.yml").read_text(encoding="utf-8")

    for forbidden in (
        "${ADMIN_PASSWORD",
        "${POSTGRES_PASSWORD",
        "${JWT_SECRET_KEY",
        "${SESSION_ENCRYPTION_KEY",
        "${MCP_JWT_SECRET",
        "${MCP_API_KEY_SALT",
        "${BYOK_ENCRYPTION_KEY",
    ):
        _require(forbidden not in compose_text, f"compose should not interpolate secret {forbidden}")


def test_multi_user_compose_requires_single_postgres_password_source() -> None:
    compose_path = Path("Dockerfiles/docker-compose.multi-user-postgres.yml")
    compose_text = compose_path.read_text(encoding="utf-8")
    compose = _compose(str(compose_path))
    app_env = "\n".join(compose["services"]["app"]["environment"])

    _require("TestPassword123!" not in compose_text, "public multi-user compose should not embed a known password")
    _require(
        "postgresql://" not in app_env,
        "compose should not construct app DB URLs with raw POSTGRES_PASSWORD interpolation",
    )
    _require(
        "POSTGRES_PASSWORD" not in app_env,
        "app should receive POSTGRES_PASSWORD only through raw env_file",
    )
    _require(
        "environment" not in compose["services"]["postgres"],
        "postgres should receive POSTGRES_* only through raw env_file",
    )


def test_multi_user_compose_publishes_api_localhost_only() -> None:
    app = _compose("Dockerfiles/docker-compose.multi-user-postgres.yml")["services"]["app"]

    _require_equal(
        app["ports"],
        ["127.0.0.1:8000:8000"],
        "multi-user app should publish API port 8000 on localhost only",
    )


def test_multi_user_compose_postgres_and_redis_stay_internal_only() -> None:
    services = _compose("Dockerfiles/docker-compose.multi-user-postgres.yml")["services"]

    for service_name in ("postgres", "redis"):
        _require(
            "ports" not in services[service_name],
            f"multi-user {service_name} should not publish host ports by default",
        )


def test_multi_user_compose_does_not_pin_container_names() -> None:
    services = _compose("Dockerfiles/docker-compose.multi-user-postgres.yml")["services"]

    for service_name, service in services.items():
        _require(
            "container_name" not in service,
            f"multi-user service {service_name} should not set container_name "
            "so COMPOSE_PROJECT_NAME isolation works",
        )


def test_multi_user_compose_app_includes_redis_url() -> None:
    app = _compose("Dockerfiles/docker-compose.multi-user-postgres.yml")["services"]["app"]
    env = "\n".join(app["environment"])

    _require(
        "REDIS_URL=redis://redis:6379" in env,
        "multi-user app should point at internal Redis by default",
    )


def test_multi_user_compose_app_waits_for_postgres_and_redis_health() -> None:
    app = _compose("Dockerfiles/docker-compose.multi-user-postgres.yml")["services"]["app"]

    _require_equal(
        app["depends_on"]["postgres"]["condition"],
        "service_healthy",
        "multi-user app should wait for postgres health",
    )
    _require_equal(
        app["depends_on"]["redis"]["condition"],
        "service_healthy",
        "multi-user app should wait for redis health",
    )


def test_multi_user_entrypoint_errors_when_no_admin_env_and_no_users() -> None:
    script = Path("Dockerfiles/entrypoints/tldw-app-first-run.sh").read_text(encoding="utf-8")
    error_message = "ERROR: Multi-user mode has no admin user and no admin bootstrap env."
    branch_start = script.index('if [ "$has_users" = "0" ]; then')
    branch_end = script.index("\n      fi", branch_start)
    no_users_branch = script[branch_start:branch_end]

    _require(error_message in no_users_branch, "entrypoint should explain missing admin bootstrap")
    _require("exit 1" in no_users_branch, "entrypoint should exit when no users and no admin env exist")


def test_multi_user_entrypoint_distinguishes_user_probe_failure() -> None:
    script = Path("Dockerfiles/entrypoints/tldw-app-first-run.sh").read_text(encoding="utf-8")

    _require(
        "ERROR: Could not verify whether existing multi-user accounts exist." in script,
        "entrypoint should report user probe failures separately from zero users",
    )
    _require(
        "except Exception as exc:" in script and "sys.exit(1)" in script,
        "entrypoint user probe should print exceptions and fail nonzero",
    )
    _require(
        '2>/dev/null || echo "0"' not in script,
        "entrypoint should not suppress probe errors and convert them to zero users",
    )
    _require(
        "return False" not in script,
        "entrypoint user probe should not convert exceptions into false",
    )


def test_multi_user_entrypoint_derives_postgres_urls_with_runtime_quoting() -> None:
    script = Path("Dockerfiles/entrypoints/tldw-app-first-run.sh").read_text(encoding="utf-8")

    for expected in (
        "load_env_file()",
        "TLDW_DATABASE_URL_OVERRIDE",
        "TLDW_JOBS_DB_URL_OVERRIDE",
        "unset AUTH_MODE SINGLE_USER_API_KEY DATABASE_URL JOBS_DB_URL",
        "unset TLDW_DATABASE_URL_OVERRIDE TLDW_JOBS_DB_URL_OVERRIDE",
        "from urllib.parse import quote",
        "POSTGRES_PASSWORD",
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "POSTGRES_DB",
        "JOBS_DB_URL",
    ):
        _require(expected in script, f"entrypoint should derive Postgres URLs using {expected}")
    _require(
        "quote(" in script,
        "entrypoint should URL-quote structured Postgres credentials before deriving DATABASE_URL",
    )
    _require('. "$ENV_FILE"' not in script, "entrypoint should not shell-source env files")
    _require("dotenv_values" not in script, "entrypoint should not use dotenv parsing for raw Compose env files")
    _require('line.split("=", 1)' in script, "entrypoint should parse raw env lines as KEY=rest")


def test_entrypoint_loads_env_file_with_literal_dollar_signs(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()
    _write_text_lf(
        env_file,
        "\n".join(
            (
                "AUTH_MODE=multi_user",
                "POSTGRES_USER=tldw_user",
                "POSTGRES_DB=tldw_users",
                "POSTGRES_PASSWORD=abc$def:ghi/with#chars%",
                "ADMIN_USERNAME=tldw-admin",
                "ADMIN_PASSWORD=Admin$Dollar1!",
                "MCP_JWT_SECRET=mcp_jwt_secret_for_entrypoint_test_32_chars",
                "MCP_API_KEY_SALT=mcp_api_salt_for_entrypoint_test_32_chars",
                "BYOK_ENCRYPTION_KEY=byok_secret_for_entrypoint_test_32_chars",
            )
        )
        + "\n",
    )

    result = subprocess.run(  # nosec B603
        _entrypoint_command("true"),
        check=False,
        capture_output=True,
        text=True,
        env=_entrypoint_process_env(env_file, marker_dir),
    )

    assert result.returncode == 0, result.stderr
    assert "unbound variable" not in result.stderr


def test_entrypoint_loads_raw_env_file_values_without_dotenv_rewriting(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()
    postgres_secret = _literal("abc ", "#def", "$ghi")
    admin_secret = _literal("Admin ", "#", "$Dollar", "1!")
    _write_text_lf(
        env_file,
        "\n".join(
            (
                "AUTH_MODE=multi_user",
                "POSTGRES_USER=tldw_user",
                "POSTGRES_DB=tldw_users",
                f"POSTGRES_PASSWORD={postgres_secret}",
                "ADMIN_USERNAME=tldw-admin",
                f"ADMIN_PASSWORD={admin_secret}",
                "MCP_JWT_SECRET=mcp_jwt_secret_for_entrypoint_test_32_chars",
                "MCP_API_KEY_SALT=mcp_api_salt_for_entrypoint_test_32_chars",
                "BYOK_ENCRYPTION_KEY=byok_secret_for_entrypoint_test_32_chars",
            )
        )
        + "\n",
    )

    result = subprocess.run(  # nosec B603
        _entrypoint_command("/usr/bin/env"),
        check=False,
        capture_output=True,
        text=True,
        env=_entrypoint_process_env(env_file, marker_dir),
    )

    assert result.returncode == 0, result.stderr
    assert f"POSTGRES_PASSWORD={postgres_secret}\n" in result.stdout
    assert f"ADMIN_PASSWORD={admin_secret}\n" in result.stdout
    assert "unbound variable" not in result.stderr


def test_entrypoint_loads_exported_quoted_env_values_with_equals(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()
    database_url = "postgresql://override_user:pa==ss@postgres:5432/override_db?sslmode=require"
    jobs_url = "postgresql://jobs_user:pa==ss@postgres:5432/jobs_db?application_name=tldw=jobs"
    _write_text_lf(
        env_file,
        "\n".join(
            (
                ' export AUTH_MODE = "multi_user" ',
                "POSTGRES_USER=tldw_user",
                "POSTGRES_DB=tldw_users",
                "POSTGRES_PASSWORD=abc$def:ghi/with#chars%",
                "ADMIN_USERNAME=tldw-admin",
                "ADMIN_PASSWORD=Admin$Dollar1!",
                "MCP_JWT_SECRET=mcp_jwt_secret_for_entrypoint_test_32_chars",
                "MCP_API_KEY_SALT=mcp_api_salt_for_entrypoint_test_32_chars",
                "BYOK_ENCRYPTION_KEY=byok_secret_for_entrypoint_test_32_chars",
                f'export TLDW_DATABASE_URL_OVERRIDE="{database_url}"',
                f"TLDW_JOBS_DB_URL_OVERRIDE='{jobs_url}'",
            )
        )
        + "\n",
    )

    result = subprocess.run(  # nosec B603
        _entrypoint_command("/usr/bin/env"),
        check=False,
        capture_output=True,
        text=True,
        env=_entrypoint_process_env(env_file, marker_dir),
    )

    assert result.returncode == 0, result.stderr
    assert "AUTH_MODE=multi_user\n" in result.stdout
    assert f"DATABASE_URL={database_url}\n" in result.stdout
    assert f"JOBS_DB_URL={jobs_url}\n" in result.stdout
    assert f'TLDW_DATABASE_URL_OVERRIDE="{database_url}"' not in result.stdout
    assert f"TLDW_JOBS_DB_URL_OVERRIDE='{jobs_url}'" not in result.stdout


def _entrypoint_process_env(env_file: Path, marker_dir: Path) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin"),
    }
    for key in ("PYTHONPATH", "HOME", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL"):
        value = os.environ.get(key)
        if value:
            env[key] = value
    env["TLDW_ENV_FILE"] = _shell_path(env_file)
    env["TLDW_AUTH_MARKER_DIR"] = _shell_path(marker_dir)
    return env


def test_entrypoint_process_env_does_not_copy_host_environment(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()
    monkeypatch.setenv("ENTRYPOINT_TEST_HOST_SECRET", "must-not-leak")

    env = _entrypoint_process_env(env_file, marker_dir)

    assert "ENTRYPOINT_TEST_HOST_SECRET" not in env
    assert env["TLDW_ENV_FILE"] == _shell_path(env_file)
    assert env["TLDW_AUTH_MARKER_DIR"] == _shell_path(marker_dir)


def test_windows_shell_path_converts_drive_paths_for_git_bash() -> None:
    _require_equal(
        _windows_shell_path(r"C:\Users\runneradmin\AppData\Local\Temp\tldw\.env"),
        "/c/Users/runneradmin/AppData/Local/Temp/tldw/.env",
        "Windows drive paths should be visible to Git Bash subprocesses",
    )
    _require_equal(
        _windows_shell_path("D:/a/tldw_server/tldw_server"),
        "/d/a/tldw_server/tldw_server",
        "Windows forward-slash drive paths should be visible to Git Bash subprocesses",
    )


def _compose_process_env(env_file: Path, marker_dir: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = _entrypoint_process_env(env_file, marker_dir)
    env.update(
        {
            "AUTH_MODE": "multi_user",
            "POSTGRES_USER": "tldw_user",
            "POSTGRES_DB": "tldw_users",
            "POSTGRES_PASSWORD": _literal("abc", "$def", ":ghi", "/with", "#chars", "%"),
            "ADMIN_USERNAME": "admin",
            "ADMIN_PASSWORD": _literal("Admin", "$Dollar", "1!"),
            "MCP_JWT_SECRET": _literal("mcp_jwt_secret", "_for_entrypoint_test_32_chars"),
            "MCP_API_KEY_SALT": "mcp_api_salt_for_entrypoint_test_32_chars",
            "BYOK_ENCRYPTION_KEY": "byok_secret_for_entrypoint_test_32_chars",
        }
    )
    if extra:
        env.update(extra)
    return env


def _write_entrypoint_env(path: Path, extra_lines: tuple[str, ...] = ()) -> None:
    _write_text_lf(
        path,
        "\n".join(
            (
                "AUTH_MODE=multi_user",
                "POSTGRES_USER=tldw_user",
                "POSTGRES_DB=tldw_users",
                "POSTGRES_PASSWORD=abc$def:ghi/with#chars%",
                "ADMIN_USERNAME=tldw-admin",
                "ADMIN_PASSWORD=Admin$Dollar1!",
                "MCP_JWT_SECRET=mcp_jwt_secret_for_entrypoint_test_32_chars",
                "MCP_API_KEY_SALT=mcp_api_salt_for_entrypoint_test_32_chars",
                "BYOK_ENCRYPTION_KEY=byok_secret_for_entrypoint_test_32_chars",
                *extra_lines,
            )
        )
        + "\n",
    )


def _run_entrypoint_with_env(env_file: Path, marker_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # nosec B603
        _entrypoint_command("true"),
        check=False,
        capture_output=True,
        text=True,
        env=_compose_process_env(env_file, marker_dir),
    )


def test_entrypoint_honors_compose_process_env_when_env_file_missing(tmp_path: Path) -> None:
    env_file = tmp_path / "missing.env"
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()

    result = subprocess.run(  # nosec B603
        _entrypoint_command("true"),
        check=False,
        capture_output=True,
        text=True,
        env=_compose_process_env(env_file, marker_dir),
    )

    assert result.returncode == 0, result.stderr
    assert "[entrypoint] Created" not in result.stdout
    if env_file.exists():
        assert "DATABASE_URL=sqlite:///./Databases/users.db" not in env_file.read_text(encoding="utf-8")
    assert "sqlite:///./Databases/users.db" not in result.stderr
    assert "ERROR: Multi-user mode refuses DATABASE_URL" not in result.stderr


def test_entrypoint_rejects_process_env_stale_database_url_without_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / "missing.env"
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()

    result = subprocess.run(  # nosec B603
        _entrypoint_command("true"),
        check=False,
        capture_output=True,
        text=True,
        env=_compose_process_env(
            env_file,
            marker_dir,
            extra={"DATABASE_URL": "sqlite:///./Databases/users.db"},
        ),
    )

    assert result.returncode != 0
    assert "ERROR: Multi-user mode refuses DATABASE_URL from the docker env file." in result.stderr
    assert "TLDW_DATABASE_URL_OVERRIDE" in result.stderr
    assert not env_file.exists()


def test_entrypoint_rejects_process_env_stale_jobs_database_url_without_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / "missing.env"
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()

    result = subprocess.run(  # nosec B603
        _entrypoint_command("true"),
        check=False,
        capture_output=True,
        text=True,
        env=_compose_process_env(
            env_file,
            marker_dir,
            extra={"JOBS_DB_URL": "sqlite:///./Databases/jobs.db"},
        ),
    )

    assert result.returncode != 0
    assert "ERROR: Multi-user mode refuses JOBS_DB_URL from the docker env file." in result.stderr
    assert "TLDW_JOBS_DB_URL_OVERRIDE" in result.stderr
    assert not env_file.exists()


def test_entrypoint_rejects_existing_env_file_stale_database_urls_with_compose_process_env(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()
    _write_entrypoint_env(
        env_file,
        (
            "DATABASE_URL=sqlite:///./Databases/users.db",
            "JOBS_DB_URL=sqlite:///./Databases/jobs.db",
        ),
    )

    result = subprocess.run(  # nosec B603
        _entrypoint_command("true"),
        check=False,
        capture_output=True,
        text=True,
        env=_compose_process_env(env_file, marker_dir),
    )

    assert result.returncode != 0
    assert "ERROR: Multi-user mode refuses DATABASE_URL from the docker env file." in result.stderr
    assert "TLDW_DATABASE_URL_OVERRIDE" in result.stderr


def test_entrypoint_missing_compose_postgres_env_errors_without_single_user_file(tmp_path: Path) -> None:
    env_file = tmp_path / "missing.env"
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()
    env = _compose_process_env(env_file, marker_dir)
    env.pop("POSTGRES_PASSWORD")

    result = subprocess.run(  # nosec B603
        _entrypoint_command("true"),
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode != 0
    assert "ERROR: Multi-user mode requires POSTGRES_PASSWORD or TLDW_DATABASE_URL_OVERRIDE." in result.stderr
    assert "[entrypoint] Created" not in result.stdout
    assert not env_file.exists()


def test_multi_user_entrypoint_rejects_stale_env_database_urls(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()
    _write_entrypoint_env(
        env_file,
        (
            "DATABASE_URL=sqlite:///./Databases/users.db",
            "JOBS_DB_URL=sqlite:///./Databases/jobs.db",
        ),
    )

    result = _run_entrypoint_with_env(env_file, marker_dir)

    assert result.returncode != 0
    assert "ERROR: Multi-user mode refuses DATABASE_URL from the docker env file." in result.stderr
    assert "TLDW_DATABASE_URL_OVERRIDE" in result.stderr


def test_multi_user_entrypoint_rejects_stale_env_jobs_database_url(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()
    _write_entrypoint_env(env_file, ("JOBS_DB_URL=sqlite:///./Databases/jobs.db",))

    result = _run_entrypoint_with_env(env_file, marker_dir)

    assert result.returncode != 0
    assert "ERROR: Multi-user mode refuses JOBS_DB_URL from the docker env file." in result.stderr
    assert "TLDW_JOBS_DB_URL_OVERRIDE" in result.stderr


def test_multi_user_entrypoint_accepts_explicit_database_url_overrides(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()
    _write_entrypoint_env(
        env_file,
        (
            "DATABASE_URL=sqlite:///./Databases/users.db",
            "JOBS_DB_URL=sqlite:///./Databases/jobs.db",
            "TLDW_DATABASE_URL_OVERRIDE=postgresql://override_user:override_pass@postgres:5432/override_db",
            "TLDW_JOBS_DB_URL_OVERRIDE=postgresql://override_user:override_pass@postgres:5432/override_jobs",
        ),
    )

    result = _run_entrypoint_with_env(env_file, marker_dir)

    assert result.returncode == 0, result.stderr


def test_multi_user_entrypoint_does_not_persist_explicit_database_url_overrides(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()
    _write_entrypoint_env(
        env_file,
        (
            "TLDW_DATABASE_URL_OVERRIDE=postgresql://override_user:override_pass@postgres:5432/override_db",
            "TLDW_JOBS_DB_URL_OVERRIDE=postgresql://override_user:override_pass@postgres:5432/override_jobs",
        ),
    )

    result = _run_entrypoint_with_env(env_file, marker_dir)

    assert result.returncode == 0, result.stderr
    content = env_file.read_text(encoding="utf-8")
    assert "\nDATABASE_URL=" not in content
    assert "\nJOBS_DB_URL=" not in content
    assert "TLDW_DATABASE_URL_OVERRIDE=postgresql://override_user:override_pass@postgres:5432/override_db" in content
    assert "TLDW_JOBS_DB_URL_OVERRIDE=postgresql://override_user:override_pass@postgres:5432/override_jobs" in content


def test_multi_user_entrypoint_fails_when_admin_bootstrap_fails(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    marker_dir = tmp_path / "markers"
    wrapper_dir = tmp_path / "bin"
    marker_dir.mkdir()
    wrapper_dir.mkdir()
    _write_entrypoint_env(env_file)
    python_wrapper = wrapper_dir / "python"
    _write_text_lf(
        python_wrapper,
        "\n".join(
            (
                "#!/bin/sh",
                'real_python="${TLDW_TEST_REAL_PYTHON:-}"',
                'if [ -z "$real_python" ]; then',
                '  echo "[test-wrapper] TLDW_TEST_REAL_PYTHON is required" >&2',
                "  exit 127",
                "fi",
                'if [ "$1" = "-m" ] && [ "$2" = "tldw_Server_API.app.core.AuthNZ.initialize" ]; then',
                '  echo "[test-wrapper] initialize succeeded"',
                "  exit 0",
                "fi",
                'if [ "$1" = "-m" ] && [ "$2" = "tldw_Server_API.app.core.AuthNZ.create_admin" ]; then',
                '  echo "[test-wrapper] create_admin failed" >&2',
                "  exit 42",
                "fi",
                'exec "$real_python" "$@"',
            )
        )
        + "\n",
    )
    python_wrapper.chmod(0o700)
    # Keep this test focused on admin bootstrap failure; env-file parsing has
    # dedicated coverage above and Git Bash path/env handling differs on Windows.
    env = _compose_process_env(env_file, marker_dir)
    env["PYTHON_BIN"] = _shell_path(python_wrapper)
    env["TLDW_TEST_REAL_PYTHON"] = _shell_path(Path(sys.executable))

    result = subprocess.run(  # nosec B603
        _entrypoint_command("uvicorn"),
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode != 0
    assert "[test-wrapper] create_admin failed" in result.stdout
    assert "ERROR: Admin bootstrap failed; refusing to continue startup." in result.stderr


def test_production_docker_command_runs_first_use_auth_before_guarded_launcher(tmp_path: Path) -> None:
    if os.name == "nt":
        pytest.skip("Production Docker command is POSIX shell-specific")

    dockerfile = Path("Dockerfiles/Dockerfile.prod").read_text(encoding="utf-8")
    cmd_line = next(line for line in dockerfile.splitlines() if line.startswith("CMD ["))
    docker_command = json.loads(cmd_line.removeprefix("CMD "))
    assert "tldw_Server_API.scripts.run_server_guarded_mcp" in docker_command[-1]

    env_file = tmp_path / ".env"
    marker_dir = tmp_path / "markers"
    wrapper_dir = tmp_path / "bin"
    call_log = tmp_path / "python-calls.log"
    marker_dir.mkdir()
    wrapper_dir.mkdir()
    _write_text_lf(
        env_file,
        "\n".join(
            (
                "AUTH_MODE=single_user",
                "SINGLE_USER_API_KEY=secure-entrypoint-key-1234567890",
                "MCP_JWT_SECRET=mcp_jwt_secret_for_entrypoint_test_32_chars",
                "MCP_API_KEY_SALT=mcp_api_salt_for_entrypoint_test_32_chars",
                "BYOK_ENCRYPTION_KEY=byok_secret_for_entrypoint_test_32_chars",
            )
        )
        + "\n",
    )
    python_wrapper = wrapper_dir / "python"
    _write_text_lf(
        python_wrapper,
        "\n".join(
            (
                "#!/bin/sh",
                'echo "$*" >> "$TLDW_TEST_PYTHON_CALL_LOG"',
                'if [ "$1" = "-m" ] && [ "$2" = "tldw_Server_API.app.core.AuthNZ.initialize" ]; then',
                "  exit 0",
                "fi",
                'if [ "$1" = "-m" ] && [ "$2" = "tldw_Server_API.scripts.run_server_guarded_mcp" ]; then',
                "  exit 0",
                "fi",
                'exec "$TLDW_TEST_REAL_PYTHON" "$@"',
            )
        )
        + "\n",
    )
    python_wrapper.chmod(0o700)
    env = _entrypoint_process_env(env_file, marker_dir)
    env["PATH"] = f"{wrapper_dir}:{env['PATH']}"
    env["PYTHON_BIN"] = str(python_wrapper)
    env["TLDW_TEST_REAL_PYTHON"] = sys.executable
    env["TLDW_TEST_PYTHON_CALL_LOG"] = str(call_log)

    result = subprocess.run(  # nosec B603
        _entrypoint_command(*docker_command),
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    assert (marker_dir / ".authnz_initialized_single_user").is_file()
    calls = call_log.read_text(encoding="utf-8")
    assert "-m tldw_Server_API.app.core.AuthNZ.initialize --non-interactive" in calls
    assert "-m tldw_Server_API.scripts.run_server_guarded_mcp" in calls


def test_multi_user_entrypoint_rejects_stale_env_database_url_when_structured_postgres_exists() -> None:
    script = Path("Dockerfiles/entrypoints/tldw-app-first-run.sh").read_text(encoding="utf-8")

    _require(
        'elif [ -n "${POSTGRES_PASSWORD:-}" ]; then' in script,
        "entrypoint should prefer structured Postgres credentials when POSTGRES_PASSWORD is present",
    )
    _require(
        'DATABASE_URL="$TLDW_DATABASE_URL_OVERRIDE"' in script,
        "entrypoint should expose an explicit advanced database URL override",
    )
    for expected in (
        "ERROR: Multi-user mode refuses DATABASE_URL from the docker env file.",
        "ERROR: Multi-user mode refuses JOBS_DB_URL from the docker env file.",
        "Remove DATABASE_URL from the docker-multi-postgres env file",
        "Remove JOBS_DB_URL from the docker-multi-postgres env file",
    ):
        _require(expected in script, f"entrypoint should include stale URL rejection message {expected}")
    _require(
        '[ -z "$incoming_database_url" ]' not in script,
        "entrypoint should not let stale env-file DATABASE_URL block structured Postgres derivation",
    )
    _require(
        'elif [ -n "$incoming_database_url" ]; then' not in script,
        "entrypoint should not accept stale env-file DATABASE_URL as a multi-user fallback",
    )
    _require(
        'elif [ -n "$incoming_jobs_db_url" ]; then' not in script,
        "entrypoint should not accept stale env-file JOBS_DB_URL as a multi-user fallback",
    )


def test_multi_user_entrypoint_requires_postgres_or_explicit_database_override() -> None:
    script = Path("Dockerfiles/entrypoints/tldw-app-first-run.sh").read_text(encoding="utf-8")
    multi_user_start = script.index('if [ "$AUTH_MODE" = "multi_user" ]; then')
    single_user_else = script.index("\nelse\n  DATABASE_URL=", multi_user_start)
    multi_user_branch = script[multi_user_start:single_user_else]

    _require(
        "ERROR: Multi-user mode requires POSTGRES_PASSWORD or TLDW_DATABASE_URL_OVERRIDE." in script,
        "entrypoint should fail clearly instead of falling back to SQLite in multi-user mode",
    )
    _require(
        "for the bundled docker-multi-postgres profile" in script,
        "entrypoint should explain the bundled profile requirement",
    )
    _require(
        "sqlite:///./Databases/users.db" not in multi_user_branch,
        "entrypoint should not use SQLite fallback in the multi-user branch",
    )


def test_dockerignore_excludes_public_setup_env_secrets() -> None:
    dockerignore = Path(".dockerignore").read_text(encoding="utf-8")
    patterns = {
        line.strip() for line in dockerignore.splitlines() if line.strip() and not line.lstrip().startswith("#")
    }

    for expected in (
        ".env",
        ".env.*",
        ".ENV",
        ".ENV.*",
        "tldw_Server_API/Config_Files/.env",
        "tldw_Server_API/Config_Files/.env.*",
        "tldw_Server_API/Config_Files/.ENV",
        "tldw_Server_API/Config_Files/.ENV.*",
    ):
        _require(expected in patterns, f".dockerignore should exclude {expected} from image build context")


def test_multi_user_entrypoint_does_not_persist_derived_database_urls() -> None:
    script = Path("Dockerfiles/entrypoints/tldw-app-first-run.sh").read_text(encoding="utf-8")

    for expected in (
        "database_url_derived=1",
        "jobs_db_url_derived=1",
        '[ "$database_url_derived" = "0" ]',
        '[ "$jobs_db_url_derived" = "0" ]',
    ):
        _require(expected in script, f"entrypoint should track non-persistent derived URL state with {expected}")
    _require(
        '[ "$env_file_had_database_url" = "0" ]' not in script,
        "entrypoint should not let stale env-file DATABASE_URL block structured Postgres derivation",
    )


def test_start_docker_multi_uses_raw_service_env_file_not_compose_env_file() -> None:
    makefile = Path("Makefile").read_text(encoding="utf-8")
    start = makefile.index("\nstart-docker-multi:")
    end = makefile.index("\nverify-docker-multi:", start)
    target = makefile[start:end]

    _require('--env-file "$(TLDW_ENV_FILE)"' not in target, "start-docker-multi should not use compose --env-file")
    _require("Run: make setup-docker-multi" in target, "start-docker-multi should preflight missing env file")
    _require(
        'TLDW_ENV_FILE="$$TLDW_ENV_FILE_ABS" docker compose',
        "start-docker-multi should pass an absolute TLDW_ENV_FILE path to compose",
    )


def test_multi_user_compose_raw_env_file_preserves_dollar_signs(tmp_path: Path, docker_compose_cli: str) -> None:
    env_file = tmp_path / "compose.env"
    postgres_secret = _literal("abc ", "#def", "$ghi")
    admin_secret = _literal("Admin ", "#", "$Dollar", "1!")
    env_file.write_text(
        "\n".join(
            (
                "AUTH_MODE=multi_user",
                "POSTGRES_USER=tldw_user",
                "POSTGRES_DB=tldw_users",
                f"POSTGRES_PASSWORD={postgres_secret}",
                "ADMIN_USERNAME=tldw-admin",
                f"ADMIN_PASSWORD={admin_secret}",
                "JWT_SECRET_KEY=jwt_secret_key_for_compose_config_32_chars",
                "SESSION_ENCRYPTION_KEY=session_secret_for_compose_config_32_chars",
                "MCP_JWT_SECRET=mcp_jwt_secret_for_compose_config_32_chars",
                "MCP_API_KEY_SALT=mcp_api_salt_for_compose_config_32_chars",
                "BYOK_ENCRYPTION_KEY=byok_secret_for_compose_config_32_chars",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    env = {**os.environ, "TLDW_ENV_FILE": str(env_file)}

    result = subprocess.run(  # nosec B603
        [docker_compose_cli, "compose", "-f", "Dockerfiles/docker-compose.multi-user-postgres.yml", "config"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    config = yaml.safe_load(result.stdout)
    app_env = config["services"]["app"]["environment"]
    postgres_env = config["services"]["postgres"]["environment"]
    assert app_env["ADMIN_PASSWORD"] == _literal("Admin ", "#", "$$Dollar", "1!")
    assert app_env["POSTGRES_PASSWORD"] == _literal("abc ", "#def", "$$ghi")
    assert postgres_env["POSTGRES_PASSWORD"] == _literal("abc ", "#def", "$$ghi")
    assert '"' not in app_env["ADMIN_PASSWORD"]
    assert '"' not in app_env["POSTGRES_PASSWORD"]
