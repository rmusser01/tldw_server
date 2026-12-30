"""Validate container build inputs, and that the embeddings workers run on the API's stores."""

import json
import os
import re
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
API_FILES = (
    "docker-compose.yml", "docker-compose.single-user.yml", "docker-compose.host-storage.yml",
    "docker-compose.multi-user-postgres.yml",
)
API_SCRIPT = ROOT / "Dockerfiles/entrypoints/tldw-app-first-run.sh"
EMBEDDINGS_FILE = ROOT / "Dockerfiles/docker-compose.embeddings.yml"


def _embeddings_services() -> dict:
    return yaml.safe_load(EMBEDDINGS_FILE.read_text())["services"]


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


@pytest.mark.unit
@pytest.mark.parametrize("stage", STAGES)
def test_embeddings_compose_workers_skip_the_jobs_schema_step(stage: str) -> None:
    """Repeating the Jobs DDL for each message deadlocks with other workers' updates."""
    compose = ROOT / "Dockerfiles" / "docker-compose.embeddings.yml"
    service = yaml.safe_load(compose.read_text())["services"][f"{stage}-workers"]
    assert "JOBS_PG_SKIP_SCHEMA_INIT=true" in service["environment"]


@pytest.mark.unit
@pytest.mark.parametrize("stage", ("embedding", "content"))
def test_embeddings_workers_keep_downloaded_models_in_the_checkout(stage: str) -> None:
    """Both stages load local models; a mount at another path loses the downloads with the container."""
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create

    store = Path(Embeddings_Create._normalize_model_storage_base_dir("./models/embedding_models_data/"))
    in_container = PurePosixPath("/app") / store.relative_to(ROOT).as_posix()
    kept = [
        (EMBEDDINGS_FILE.parent / source).resolve() / in_container.relative_to(target)
        for source, target, *_ in (volume.split(":") for volume in _embeddings_services()[f"{stage}-workers"]["volumes"])
        if in_container.is_relative_to(target)
    ]
    assert kept == [store]


def _checkout_source(service: str, target: str) -> Path:
    """The checkout path mounted at the target, with the default of a ${NAME:-default} source."""
    for volume in _embeddings_services()[service]["volumes"]:
        source, found = re.sub(r"\$\{\w+:-(.*?)\}", r"\1", volume).split(":")[:2]
        if found == target:
            return (EMBEDDINGS_FILE.parent / source).resolve()
    raise AssertionError(f"{service} mounts nothing at {target}")


@pytest.mark.unit
def test_embeddings_monitoring_mounts_the_shipped_files() -> None:
    """Docker creates an empty directory for a missing source, so check the files, not only that the path exists."""
    prometheus = yaml.safe_load(_checkout_source("prometheus", "/etc/prometheus/prometheus.yml").read_text())
    targets = {
        (job["metrics_path"], target)
        for job in prometheus["scrape_configs"] for c in job["static_configs"] for target in c["targets"]
    }
    assert targets == {("/metrics", "app:8000"), ("/api/v1/mcp/metrics/prometheus", "app:8000")}
    assert "default" in _embeddings_services()["prometheus"]["networks"], "the API is only on this network"
    assert (_checkout_source("grafana", "/etc/grafana/provisioning") / "datasources/prometheus.yml").is_file()
    assert list(_checkout_source("grafana", "/var/lib/grafana/dashboards").glob("*.json"))


@pytest.mark.unit
def test_embeddings_monitoring_alert_queries_have_a_time_range() -> None:
    """Grafana refuses a data source query without one, and does not start when a provisioned rule is refused."""
    alerts = list(_checkout_source("grafana", "/etc/grafana/provisioning/alerting").glob("*.yml"))
    assert alerts
    refused = [
        (path.name, rule["uid"], query["refId"])
        for path in alerts
        for group in yaml.safe_load(path.read_text())["groups"] for rule in group["rules"] for query in rule["data"]
        if query["datasourceUid"] != "__expr__"
        and not query.get("relativeTimeRange", {}).get("from", 0) > query.get("relativeTimeRange", {}).get("to", 0)
    ]
    assert refused == []


GRAFANA_MATH_FUNCTIONS = {
    "abs", "log", "nan", "is_nan", "inf", "infn", "is_inf", "null", "is_null", "is_number", "round", "ceil", "floor",
}


def _grafana_rule_faults(rule: dict) -> list[str]:
    """Reasons why Grafana cannot evaluate a rule, or evaluates less than the rule says."""
    steps = {step["refId"]: step for step in rule["data"]}
    used, faults = {rule["condition"]}, []
    for ref, step in steps.items():
        model = step["model"]
        if step["datasourceUid"] != "__expr__":
            if not model.get("instant") or model.get("range"):
                faults.append(f"{ref}: a condition needs one number per series, so an instant query")
        elif model["type"] == "math":
            used.update(re.findall(r"\$\{?(\w+)", model["expression"]))
            names = set(re.findall(r"(?<![${\w.])[A-Za-z_]\w*", model["expression"]))
            faults += [f"{ref}: {name} is no Grafana function, a query is $NAME" for name in names - GRAFANA_MATH_FUNCTIONS]
        elif model["type"] == "threshold":
            used.add(model.get("expression"))
            evaluators = [condition.get("evaluator", {}) for condition in model.get("conditions", ())]
            if len(evaluators) != 1 or not evaluators[0].get("type") or not evaluators[0].get("params"):
                faults.append(f"{ref}: a threshold needs exactly one condition, with an evaluator type and params")
        else:
            faults.append(f"{ref}: this test does not know the type {model['type']}")
    if rule.get("execErrState") != "Error":
        faults.append("without execErrState Error, the rule fires when Prometheus cannot be reached")
    if steps.get(rule["condition"], {}).get("model", {}).get("type") != "threshold":
        faults.append("the condition is no threshold, so NaN from an idle server would fire")
    if used != set(steps):
        faults.append(f"steps {sorted(steps)}, but the condition and the expressions use {sorted(map(str, used))}")
    return faults


@pytest.mark.unit
def test_embeddings_monitoring_alert_rules_can_be_evaluated() -> None:
    """Grafana starts with a rule it cannot evaluate, and then raises an error or a false alarm for it."""
    alerts = list(_checkout_source("grafana", "/etc/grafana/provisioning/alerting").glob("*.yml"))
    assert alerts
    groups = [(path.name, group) for path in alerts for group in yaml.safe_load(path.read_text())["groups"]]
    assert [name for name, group in groups if not group.get("folder")] == [], "Grafana refuses a group without a folder"
    faults = {
        f"{name} {rule['uid']}": found
        for name, group in groups for rule in group["rules"]
        if (found := _grafana_rule_faults(rule))
    }
    assert faults == {}


@pytest.mark.unit
def test_embeddings_compose_does_not_expose_redis_to_the_network() -> None:
    """Redis has no password, and the tools that reach it have none or a default one.

    Its own port is the API file's choice: Compose adds port lists up, it does not replace them.
    """
    services = _embeddings_services()
    assert "ports" not in services["redis"]
    ports = [port for service in services.values() for port in service.get("ports", ())]
    assert ports
    assert [port for port in ports if not port.startswith("127.0.0.1:")] == []


@pytest.mark.unit
@pytest.mark.parametrize("stage", STAGES)
def test_embeddings_workers_can_be_scaled(stage: str) -> None:
    """Compose refuses --scale for a service with a fixed container name."""
    assert "container_name" not in _embeddings_services()[f"{stage}-workers"]


def _gpu_services(services: dict) -> list[str]:
    return [
        name for name, service in services.items()
        if service.get("deploy", {}).get("resources", {}).get("reservations", {}).get("devices")
    ]


@pytest.mark.unit
def test_embeddings_stack_starts_without_a_gpu() -> None:
    """Docker does not start a container whose GPU reservation the host cannot meet."""
    assert _gpu_services(_embeddings_services()) == []


def _start(
    service: dict, script: Path, databases: Path, *, server: bool = False, **extra: str
) -> subprocess.CompletedProcess[str]:
    """Run a container start script with the environment Compose gives the service, and print the resulting one."""
    env = {key: value for key, value in service["environment"].items() if value is not None}
    env |= {
        "PATH": os.defpath,
        "HOME": str(databases.parent),
        "PYTHON_BIN": sys.executable,
        "PYTHONPATH": str(ROOT),
        "TMPDIR": str(databases.parent),
        "TLDW_AUTH_MARKER_DIR": str(databases),
        "TLDW_RUN_AUTH_INIT_ON_START": "0",  # needs a live database
        **extra,
    }
    dump = [sys.executable, "-c", "import json, os; print('ENV=' + json.dumps(dict(os.environ)))"]
    if server:
        dump.append("uvicorn")  # the API's script tells a server start by its command
    return subprocess.run(  # nosec B603
        [shutil.which("sh"), str(script), *dump], cwd=databases.parent, env=env, capture_output=True, text=True,
        timeout=120,
    )


def _settings(result: subprocess.CompletedProcess[str]) -> dict:
    assert result.returncode == 0, result.stderr
    env = json.loads(result.stdout.rsplit("ENV=", 1)[1])
    names = ["AUTH_MODE", "DATABASE_URL", "REDIS_URL", "SINGLE_USER_API_KEY", "BYOK_ENCRYPTION_KEY"]
    if env["AUTH_MODE"] == "multi_user":
        names.append("JWT_SECRET_KEY")  # a leftover one is unused in single-user mode
    # Unset and blank both mean the default in the shared Databases directory.
    paths = ("JOBS_DB_URL", "JOBS_DB_PATH", "USER_DB_BASE_DIR")
    return {name: env.get(name) for name in names} | {name: env.get(name) or "" for name in paths}


def _start_api(app: dict, databases: Path) -> dict:
    """Start the API of the merged config on this directory and return the settings it resolved."""
    # The multi-user API writes to the env file inside its image, which does not exist here.
    multi = app["environment"]["AUTH_MODE"] == "multi_user"
    image_env = {"TLDW_ENV_FILE": str(databases.parent / "image.env")} if multi else {}
    return _settings(_start(app, API_SCRIPT, databases, server=True, **image_env))


def _script(service: dict) -> Path:
    """Map the worker's entrypoint back to the checkout file it is mounted from."""
    path = PurePosixPath(service["entrypoint"][-1])
    for volume in service["volumes"]:
        if path.is_relative_to(volume["target"]):
            return Path(volume["source"]) / path.relative_to(volume["target"])
    raise AssertionError(f"{path} is not mounted from the checkout")


def _merged(
    api_file: str, tmp: Path, env_file: Path | None = None, *overlays: str, exported: dict | None = None
) -> dict:
    """Resolve the API file, the embeddings file and any overlays as an operator would, with only these settings."""
    docker = shutil.which("docker")
    if not docker or subprocess.run([docker, "compose", "version"], capture_output=True).returncode:  # nosec B603
        pytest.skip("docker compose is not available")
    env = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", str(tmp)), **(exported or {})}
    if env_file:
        env["TLDW_ENV_FILE"] = str(env_file)
    command = [docker, "compose", "-p", "embeddings-test"]
    for name in (api_file, EMBEDDINGS_FILE.name, *overlays):
        command += ["-f", str(ROOT / "Dockerfiles" / name)]
    config = subprocess.run(  # nosec B603
        [*command, "config", "--format", "json"], env=env, capture_output=True, text=True, timeout=60)
    assert config.returncode == 0, config.stderr
    return json.loads(config.stdout)["services"]


@pytest.mark.unit
@pytest.mark.parametrize("api_file", [name for name in API_FILES if "multi-user" not in name])
@pytest.mark.parametrize(("exported", "expected"), [
    ({}, "127.0.0.1,::1"),
    # An empty allowlist lets every client in.
    ({"MCP_ALLOWED_IPS": ""}, "127.0.0.1,::1"),
    ({"MCP_ALLOWED_IPS": "127.0.0.1,::1,172.30.0.200"}, "127.0.0.1,::1,172.30.0.200"),
])
def test_api_gets_the_mcp_allowlist_of_the_operator(
    api_file: str, exported: dict, expected: str, tmp_path: Path
) -> None:
    """Without it a Prometheus container gets 403 from the MCP metrics; the default stays loopback only."""
    app = _merged(api_file, tmp_path, exported=exported)["app"]
    assert app["environment"].get("MCP_ALLOWED_IPS") == expected


MULTI_USER_ENV = (
    # The multi-user file forces AUTH_MODE on the API, whatever its env file says.
    "AUTH_MODE=single_user\nPOSTGRES_DB=tldw\nPOSTGRES_USER=tldw\nPOSTGRES_PASSWORD='p@ss/x'\n"
    + "".join(f"{name}={'k' * 43}=\n" for name in (
        "JWT_SECRET_KEY", "MCP_JWT_SECRET", "MCP_API_KEY_SALT", "BYOK_ENCRYPTION_KEY"))
)


@pytest.fixture(scope="module", params=API_FILES)
def embeddings_stack(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, Path, dict]:
    """The merged services, a started API's Databases directory, and the settings that API resolved."""
    tmp = tmp_path_factory.mktemp("stack")
    env_file = None
    if "multi-user" in request.param:
        env_file = tmp / "api.env"
        env_file.write_text(MULTI_USER_ENV)
    services = _merged(request.param, tmp, env_file)
    databases = tmp / "Databases"
    databases.mkdir()
    api = _start_api(services["app"], databases)
    assert api["AUTH_MODE"] == ("multi_user" if env_file else "single_user")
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
@pytest.mark.parametrize("api_file", API_FILES)
def test_embeddings_gpu_file_reserves_a_gpu_for_the_embedding_workers(api_file: str, tmp_path: Path) -> None:
    env_file = tmp_path / "api.env"
    env_file.write_text(MULTI_USER_ENV)
    services = _merged(api_file, tmp_path, env_file, "docker-compose.embeddings-gpu.yml")
    assert _gpu_services(services) == ["embedding-workers"]
    # The overlay must add to the worker, not replace its environment.
    assert services["embedding-workers"]["environment"]["REDIS_URL"] == "redis://redis:6379"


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
    # A file rewritten by another user would lock the API out of its own key.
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


@pytest.mark.unit
def test_embeddings_worker_ignores_storage_settings_of_the_checkout(
    embeddings_stack: tuple[dict, Path, dict]
) -> None:
    """The app loads the mounted checkout's .env last, for unset names only; the API's container never sees that file."""
    services, databases, _ = embeddings_stack
    worker = services["storage-workers"]
    result = _start(worker, _script(worker), databases)
    env = json.loads(result.stdout.rsplit("ENV=", 1)[1])
    assert {"JOBS_DB_URL", "JOBS_DB_PATH", "USER_DB_BASE_DIR"} <= set(env)


@pytest.mark.unit
def test_embeddings_worker_follows_the_api_after_a_mode_switch(tmp_path: Path) -> None:
    """The single- and multi-user files share the app-data volume; the env file may still name the other mode."""
    env_file = tmp_path / "api.env"
    env_file.write_text(MULTI_USER_ENV)
    databases = tmp_path / "Databases"
    databases.mkdir()
    for api_file in ("docker-compose.yml", "docker-compose.multi-user-postgres.yml", "docker-compose.yml"):
        services = _merged(api_file, tmp_path, env_file)
        api = _start_api(services["app"], databases)
        worker = services["embedding-workers"]
        assert _settings(_start(worker, _script(worker), databases)) == api, api_file


@pytest.mark.unit
def test_embeddings_worker_reads_the_default_env_file_of_the_multi_user_api(tmp_path: Path) -> None:
    """The multi-user file works without TLDW_ENV_FILE; its API reads Config_Files/.env then."""
    env_file = tmp_path / "Config_Files" / ".env"
    env_file.parent.mkdir()
    env_file.write_text("# comment\nREDIS_URL=redis://localhost:6379\n" + MULTI_USER_ENV)
    databases = tmp_path / "Databases"
    databases.mkdir()
    # Compose would read the checkout's .env, which a test must not write: resolve the same file by its path.
    api = _start_api(_merged("docker-compose.multi-user-postgres.yml", tmp_path, env_file)["app"], databases)
    worker = _merged("docker-compose.yml", tmp_path)["chunking-workers"]
    # In the container the scripts and Config_Files are mounted side by side.
    scripts = shutil.copytree(API_SCRIPT.parent, tmp_path / "entrypoints")
    assert _settings(_start(worker, scripts / _script(worker).name, databases)) == api


@pytest.mark.unit
@pytest.mark.parametrize("owner", ["10001", "0"])
def test_embeddings_worker_runs_as_the_user_of_the_api(tmp_path: Path, owner: str) -> None:
    """Whoever opens a user's vector store first creates its private lock file; root's would lock the API out."""
    services = _merged("docker-compose.yml", tmp_path)
    databases = tmp_path / "Databases"
    databases.mkdir()
    api = _start_api(services["app"], databases)
    tools, calls = tmp_path / "bin", tmp_path / "setpriv.args"
    tools.mkdir()
    for name, body in {
        "id": "echo ${FAKE_UID:-0}",
        "stat": f"[ \"${{3##*/}}\" = .auth_mode ] && echo {owner}:10002",
        # Record the options, then run the command behind them as that user.
        "setpriv": f'while case "$1" in --*) true ;; *) false ;; esac; do echo "$1" >>"{calls}"; shift; done\n'
                   f'FAKE_UID={owner} exec "$@"',
    }.items():
        (tools / name).write_text(f"#!/bin/sh\n{body}\n")
        (tools / name).chmod(0o755)
    worker = services["storage-workers"]
    result = _start(worker, _script(worker), databases, PATH=f"{tools}:{os.defpath}")
    assert _settings(result) == api
    options = calls.read_text().split() if calls.exists() else []
    if owner == "0":
        assert options == []
    else:
        assert {"--reuid=10001", "--regid=10002", "--clear-groups"} <= set(options)
        # The checkout and models/ belong to the host's user; without this the worker cannot download a model.
        assert {"--inh-caps=-all,+dac_override", "--ambient-caps=-all,+dac_override"} <= set(options)
