"""Validate container build inputs, and that the embeddings workers run on the API's stores."""

import json
import os
import shlex
import shutil
import subprocess  # nosec B404
import sys
from pathlib import Path, PurePosixPath

import pytest
import tomllib
import yaml

ROOT = Path(__file__).resolve().parents[3]
CONTAINERS = ("Dockerfile.worker", "Dockerfile.audio_gpu_worker", "Dockerfile.prod")
STAGES = ("chunking", "embedding", "storage", "content")
API_FILES = ("docker-compose.yml", "docker-compose.host-storage.yml", "docker-compose.multi-user-postgres.yml")


def _copy_inputs(dockerfile: str) -> list[tuple[Path, PurePosixPath]]:
    """Resolve repository COPY instructions in the first /app build stage."""
    inputs = []
    stages = 0
    for line in (ROOT / "Dockerfiles" / dockerfile).read_text().splitlines():
        if line.startswith("FROM "):
            stages += 1
            if stages > 1:
                break
        if not line.startswith("COPY "):
            continue
        tokens = shlex.split(line)[1:]
        if any(token.startswith("--from=") for token in tokens):
            continue
        tokens = [token for token in tokens if not token.startswith("--")]
        destination = PurePosixPath(tokens[-1])
        for source in tokens[:-1]:
            path = ROOT / source
            target = destination
            if tokens[-1].endswith("/") and path.is_file():
                target /= path.name
            inputs.append((path, target))
    return inputs


@pytest.mark.unit
@pytest.mark.parametrize("dockerfile", CONTAINERS)
def test_worker_copy_sources_exist(dockerfile: str) -> None:
    """A stale root Config_Files reference must fail before release publishing."""
    missing = [str(path.relative_to(ROOT)) for path, _ in _copy_inputs(dockerfile) if not path.exists()]
    assert not missing, f"COPY sources missing from build context: {missing}"


@pytest.mark.unit
@pytest.mark.parametrize("dockerfile", CONTAINERS)
def test_worker_build_covers_declared_local_package_inputs(dockerfile: str) -> None:
    """Every manifest-declared package and profile data file must reach /app."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    setuptools = config["tool"]["setuptools"]
    required = [Path("LICENSE"), Path("LICENSES")]
    required.extend(Path(path) for path in setuptools["packages"]["find"]["where"] if path != ".")
    for patterns in setuptools["data-files"].values():
        for pattern in patterns:
            required.extend(path.relative_to(ROOT) for path in ROOT.glob(pattern))

    copies = _copy_inputs(dockerfile)
    missing = []
    for path in required:
        target = PurePosixPath("/app") / path.as_posix()
        if not any(
            source.exists()
            and (ROOT / path).is_relative_to(source)
            and destination / (ROOT / path).relative_to(source).as_posix() == target
            for source, destination in copies
        ):
            missing.append(str(path))
    assert not missing, f"Declared package inputs omitted from builder: {missing}"


@pytest.mark.unit
def test_production_image_installs_the_kitten_tts_extra() -> None:
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text())
    dockerfile = (ROOT / "Dockerfiles" / "Dockerfile.prod").read_text()
    assert manifest["project"]["optional-dependencies"]["TTS_kitten_tts"]
    assert 'pip install --prefix=/install ".[TTS_kitten_tts]"' in dockerfile


@pytest.mark.unit
def test_production_image_prepares_a_runtime_kitten_tts_cache() -> None:
    dockerfile = (ROOT / "Dockerfiles" / "Dockerfile.prod").read_text()
    assert "install -d -o appuser -g appuser /app/cache/kitten_tts" in dockerfile


@pytest.mark.unit
@pytest.mark.parametrize("stage", STAGES)
def test_embeddings_compose_mounts_package_config_and_shared_storage(stage: str) -> None:
    """Each worker must see the checkout at the editable install's package path and take its data mounts from the API."""
    compose = ROOT / "Dockerfiles" / "docker-compose.embeddings.yml"
    service = yaml.safe_load(compose.read_text())["services"][f"{stage}-workers"]
    mounts = {target: source for source, target, *_ in (volume.split(":") for volume in service["volumes"])}
    assert "/app" not in mounts
    package = (compose.parent / mounts["/app/tldw_Server_API"]).resolve()
    config = (compose.parent / mounts["/app/Config_Files"]).resolve()
    assert package == ROOT / "tldw_Server_API"
    assert config == package / "Config_Files"
    assert (config / "config.txt").is_file()
    assert (config / ".env.example").is_file()
    assert service["volumes_from"] == ["app"]
    assert not [target for target in mounts if target.startswith("/app/Databases")], "hides the API's storage"
    if stage == "embedding":
        assert (compose.parent / mounts["/app/Models"]).resolve() == ROOT / "models"


@pytest.mark.unit
@pytest.mark.parametrize("stage", STAGES)
def test_embeddings_compose_workers_skip_the_jobs_schema_step(stage: str) -> None:
    """Repeating the Jobs DDL for each message deadlocks with other workers' updates."""
    compose = ROOT / "Dockerfiles" / "docker-compose.embeddings.yml"
    service = yaml.safe_load(compose.read_text())["services"][f"{stage}-workers"]
    assert "JOBS_PG_SKIP_SCHEMA_INIT=true" in service["environment"]


def _start(service: dict, script: Path, databases: Path, **extra: str) -> subprocess.CompletedProcess[str]:
    """Run a container start script with the environment Compose gives the service, and print the resulting one."""
    env = {key: value for key, value in service["environment"].items() if value is not None}
    env |= {
        "PATH": os.defpath,
        "HOME": str(databases.parent),
        "PYTHON_BIN": sys.executable,
        "PYTHONPATH": str(ROOT),
        "TLDW_AUTH_MARKER_DIR": str(databases),
        **extra,
    }
    dump = [sys.executable, "-c", "import json, os; print('ENV=' + json.dumps(dict(os.environ)))"]
    return subprocess.run(  # nosec B603
        [shutil.which("sh"), str(script), *dump], cwd=databases.parent, env=env, capture_output=True, text=True,
        timeout=120,
    )


def _settings(result: subprocess.CompletedProcess[str]) -> dict:
    assert result.returncode == 0, result.stderr
    env = json.loads(result.stdout.rsplit("ENV=", 1)[1])
    names = ("AUTH_MODE", "DATABASE_URL", "REDIS_URL", "SINGLE_USER_API_KEY", "JWT_SECRET_KEY", "BYOK_ENCRYPTION_KEY")
    # Unset and blank both mean the SQLite default in the shared Databases directory.
    return {name: env.get(name) for name in names} | {"JOBS_DB_URL": env.get("JOBS_DB_URL") or ""}


def _script(service: dict) -> Path:
    """Map the worker's entrypoint back to the checkout file it is mounted from."""
    path = PurePosixPath(service["entrypoint"][-1])
    for volume in service["volumes"]:
        if path.is_relative_to(volume["target"]):
            return Path(volume["source"]) / path.relative_to(volume["target"])
    raise AssertionError(f"{path} is not mounted from the checkout")


@pytest.fixture(scope="module", params=API_FILES)
def embeddings_stack(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, Path, dict]:
    """The merged services, a started API's Databases directory, and the settings that API resolved."""
    docker = shutil.which("docker")
    if not docker or subprocess.run([docker, "compose", "version"], capture_output=True).returncode:  # nosec B603
        pytest.skip("docker compose is not available")
    tmp = tmp_path_factory.mktemp("stack")
    env = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", str(tmp))}
    mode = "single_user"
    if "multi-user" in request.param:
        mode = "multi_user"
        env_file = tmp / "api.env"
        # The multi-user file forces AUTH_MODE on the API, whatever its env file says.
        env_file.write_text(
            "AUTH_MODE=single_user\nPOSTGRES_DB=tldw\nPOSTGRES_USER=tldw\nPOSTGRES_PASSWORD=p@ss$1/x\n"
            + "".join(f"{name}={'k' * 43}=\n" for name in (
                "JWT_SECRET_KEY", "MCP_JWT_SECRET", "MCP_API_KEY_SALT", "BYOK_ENCRYPTION_KEY"))
        )
        env["TLDW_ENV_FILE"] = str(env_file)
    command = [docker, "compose", "-p", "embeddings-test"]
    for name in (request.param, "docker-compose.embeddings.yml"):
        command += ["-f", str(ROOT / "Dockerfiles" / name)]
    config = subprocess.run(  # nosec B603
        [*command, "config", "--format", "json"], env=env, capture_output=True, text=True, timeout=60)
    assert config.returncode == 0, config.stderr
    services = json.loads(config.stdout)["services"]
    databases = tmp / "Databases"
    databases.mkdir()
    # The multi-user API writes to the env file inside its image, which does not exist here.
    image_env = {"TLDW_ENV_FILE": str(tmp / "image.env")} if mode == "multi_user" else {}
    script = ROOT / "Dockerfiles/entrypoints/tldw-app-first-run.sh"
    api = _settings(_start(services["app"], script, databases, **image_env))
    (databases / f".authnz_initialized_{mode}").touch()  # the API's auth initialization leaves this
    assert api["AUTH_MODE"] == mode
    return services, databases, api


@pytest.mark.unit
@pytest.mark.parametrize("stage", STAGES)
def test_embeddings_workers_share_the_api_redis_and_storage(
    embeddings_stack: tuple[dict, Path, dict], stage: str
) -> None:
    """Compose must give both sides the redis service and the API's own mounts, whichever API file is used."""
    services, _, _ = embeddings_stack
    app, worker = services["app"], services[f"{stage}-workers"]
    assert app["environment"]["REDIS_URL"] == worker["environment"]["REDIS_URL"] == "redis://redis:6379"
    assert "default" in set(app["networks"]) & set(worker["networks"]) & set(services["redis"]["networks"])
    assert "/app/Databases" in {volume["target"] for volume in app["volumes"]}
    assert worker.get("volumes_from") == ["app"]
    assert not [v["target"] for v in worker["volumes"] if v["target"].startswith("/app/Databases")]
    assert worker["depends_on"]["app"]["condition"] == "service_healthy"


@pytest.mark.unit
@pytest.mark.parametrize("stage", STAGES)
def test_embeddings_workers_resolve_the_api_settings(embeddings_stack: tuple[dict, Path, dict], stage: str) -> None:
    """A worker on other settings updates no root job, reads another account store or drops an ownerless job's error."""
    services, databases, api = embeddings_stack
    worker = services[f"{stage}-workers"]

    def files() -> dict:
        return {path.name: (path.stat().st_ino, path.stat().st_mode, path.read_bytes()) for path in databases.iterdir()}

    before = files()
    assert _settings(_start(worker, _script(worker), databases)) == api
    # Workers run as root: a rewritten private file would lock the API's user out of its own key.
    assert files() == before


@pytest.mark.unit
def test_embeddings_worker_refuses_to_start_without_an_initialized_api(
    embeddings_stack: tuple[dict, Path, dict], tmp_path: Path
) -> None:
    """Guessing a mode would put the worker on another Jobs database without an error."""
    worker = embeddings_stack[0]["chunking-workers"]
    (tmp_path / "Databases").mkdir()
    result = _start(worker, _script(worker), tmp_path / "Databases")
    assert result.returncode != 0
    assert "API" in result.stderr
