import json
import re
import tomllib
from pathlib import Path, PurePosixPath

DOCKER_README = Path("tldw_Server_API/app/core/MCP_unified/docker/README.md")
DOCKERFILE = Path("tldw_Server_API/app/core/MCP_unified/docker/Dockerfile")
ROOT_DOCKERFILE = Path("Dockerfiles/Dockerfile.prod")
ENTRYPOINT = Path("tldw_Server_API/app/core/MCP_unified/docker/entrypoint.sh")
CORE_README = Path("tldw_Server_API/app/core/MCP_unified/README.md")


def _ensure(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def test_mcp_specific_docker_path_is_marked_experimental() -> None:
    _ensure(DOCKER_README.exists(), "MCP-specific Docker status README is missing")
    text = DOCKER_README.read_text(encoding="utf-8").lower()

    _ensure(
        "experimental" in text,
        "MCP-specific Docker README should mark this path experimental",
    )
    _ensure(
        "not the supported standalone gateway" in text,
        "MCP-specific Docker README should not imply this is the supported standalone gateway",
    )
    _ensure(
        "embedded in tldw server today" in text,
        "MCP-specific Docker README should point users back to the embedded TLDW Server path",
    )


def test_mcp_specific_dockerfile_does_not_claim_production_readiness() -> None:
    _ensure(DOCKERFILE.exists(), "MCP-specific Dockerfile is missing")
    text = DOCKERFILE.read_text(encoding="utf-8").lower()

    _ensure(
        "experimental" in text,
        "MCP-specific Dockerfile should mark this path experimental",
    )
    for stale_phrase in (
        "optimized for production deployment",
        "production-ready",
        "production grade",
    ):
        _ensure(
            stale_phrase not in text,
            f"MCP-specific Dockerfile should not claim {stale_phrase!r}",
        )


def test_primary_mcp_readme_flags_docker_deployment_as_experimental() -> None:
    text = CORE_README.read_text(encoding="utf-8").lower()
    docker_section = text.split("### docker deployment", 1)[1].split("##", 1)[0]

    _ensure(
        "experimental" in docker_section,
        "Core MCP README Docker section should warn that the MCP-specific image is experimental",
    )
    _ensure(
        "not the supported standalone gateway" in docker_section,
        "Core MCP README Docker section should not present this path as the supported standalone gateway",
    )


def test_mcp_entrypoint_script_exists_and_execs_command() -> None:
    _ensure(ENTRYPOINT.exists(), "MCP Docker entrypoint script is missing")
    entrypoint = ENTRYPOINT.read_text(encoding="utf-8")
    _ensure('exec "$@"' in entrypoint, "Entrypoint does not exec the runtime command")
    _ensure("mkdir -p /data" not in entrypoint, "Entrypoint should not rely on runtime directory creation under /data")


def test_root_dockerfile_installs_standalone_mcp_package_source() -> None:
    _ensure(ROOT_DOCKERFILE.exists(), "Root production Dockerfile is missing")
    dockerfile = ROOT_DOCKERFILE.read_text(encoding="utf-8")
    copy_index = dockerfile.find("COPY apps/mcp-unified/src /app/apps/mcp-unified/src")
    # The root package may be installed with extras, e.g. ".[TTS_kitten_tts]" (TASK-15614).
    install_match = re.search(r'pip install --prefix=/install "?\.(?:\[[^\]]*\])?"?(?=\s|$)', dockerfile)
    install_index = install_match.start() if install_match else -1

    _ensure(copy_index >= 0, "Root Docker image must copy standalone MCP Unified source")
    _ensure(install_index >= 0, "Root Docker image must install the root package")
    _ensure(copy_index < install_index, "Standalone MCP Unified source must be copied before pip install")


def test_experimental_image_builds_all_installed_packages() -> None:
    """Ensure the wheel sees every source root declared in the host manifest."""
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    roots = project["tool"]["setuptools"]["packages"]["find"]["where"]
    recipe = DOCKERFILE.read_text(encoding="utf-8")
    build, install, _ = recipe.partition("pip install --no-cache-dir .")
    _ensure(bool(install), "Install the distribution before copying its runtime environment")
    # A parent copy includes both source and data files for the profile package.
    copies = {
        PurePosixPath(src)
        for src, dst in re.findall(r"^COPY (\S+) (\S+)$", build, re.MULTILINE)
        if PurePosixPath(src) == PurePosixPath(dst)
    }
    for root in roots:
        source = "tldw_Server_API" if root == "." else root
        _ensure(
            any(PurePosixPath(source).is_relative_to(path) for path in copies),
            f"Missing package source {source}",
        )
    _ensure("pip install -e" not in recipe, "An editable checkout will not survive the builder")


def test_experimental_image_uses_the_host_asgi_target() -> None:
    """Keep the runtime command importable outside a source checkout."""
    recipe = DOCKERFILE.read_text(encoding="utf-8")
    command = json.loads(next(line[4:] for line in recipe.splitlines() if line.startswith("CMD ")))
    _ensure("tldw_Server_API.app.main:app" in command, "Start the installed host app")
    _ensure("USER mcp" in recipe, "Run the host as the MCP user")
    _ensure("/api/v1/mcp/health" in recipe, "Probe the embedded MCP router")
