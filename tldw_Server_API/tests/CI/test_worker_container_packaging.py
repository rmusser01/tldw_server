"""Validate that container build inputs can satisfy the root package manifest."""

import shlex
from pathlib import Path, PurePosixPath

import pytest
import tomllib
import yaml

ROOT = Path(__file__).resolve().parents[3]
CONTAINERS = ("Dockerfile.worker", "Dockerfile.audio_gpu_worker", "Dockerfile.prod")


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


API_COMPOSE_FILES = (
    "docker-compose.yml",
    "docker-compose.single-user.yml",
    "docker-compose.multi-user-postgres.yml",
    "docker-compose.host-storage.yml",
    "docker-compose.production.yml",
)


def _api_owned_folders() -> set[str]:
    """Return the folders that Dockerfile.prod gives to the API's user."""
    text = (ROOT / "Dockerfiles" / "Dockerfile.prod").read_text().replace("\\\n", " ")
    owned = set()
    for command in text.replace("&&", "\n").splitlines():
        for prefix in ("install -d -o appuser -g appuser ", "chown appuser:appuser "):
            if prefix in command:
                owned.update(shlex.split(command.split(prefix, 1)[1]))
    return owned


@pytest.mark.unit
def test_production_image_owns_the_models_and_user_databases_folders() -> None:
    """/app belongs to root, so the API's user cannot create these two itself (TASK-18705)."""
    assert {"/app/models", "/app/Databases/user_databases"} <= _api_owned_folders()


@pytest.mark.unit
@pytest.mark.parametrize("compose_file", API_COMPOSE_FILES)
def test_api_volume_targets_belong_to_the_api_user(compose_file: str) -> None:
    """Docker creates a fresh volume as root when the image has no folder at its target."""
    service = yaml.safe_load((ROOT / "Dockerfiles" / compose_file).read_text())["services"]["app"]
    targets = {volume.split(":")[1] for volume in service["volumes"]}
    assert targets <= _api_owned_folders()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("compose_file", "source"),
    (
        ("docker-compose.yml", "models-data"),
        ("docker-compose.single-user.yml", "models-data"),
        ("docker-compose.multi-user-postgres.yml", "models-data"),
        ("docker-compose.host-storage.yml", "../docker-data/models"),
    ),
)
def test_api_compose_files_keep_downloaded_models(compose_file: str, source: str) -> None:
    """Without a mount, recreating the container deletes every downloaded model."""
    compose = yaml.safe_load((ROOT / "Dockerfiles" / compose_file).read_text())
    assert f"{source}:/app/models" in compose["services"]["app"]["volumes"]
    if not source.startswith(".."):
        assert source in compose["volumes"]


@pytest.mark.unit
@pytest.mark.parametrize("stage", ("chunking", "embedding", "storage", "content"))
def test_embeddings_compose_mounts_package_config_and_shared_storage(stage: str) -> None:
    """Each worker must see the checkout at the editable install's package path."""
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
    assert mounts["/app/Databases"] == "app-data"
    assert mounts["/app/Databases/user_databases"] == "chroma-data"
    if stage == "embedding":
        assert (compose.parent / mounts["/app/Models"]).resolve() == ROOT / "models"
