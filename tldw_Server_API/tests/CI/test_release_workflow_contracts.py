import os
import subprocess  # nosec B404 -- Execute trusted CI shell against disposable filesystem shims.
import sys
from pathlib import Path

import pytest
import yaml

from tldw_Server_API.tests.CI.test_merge_queue_gate_workflows import _evaluate


def _load(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _workflow_on(workflow: dict) -> dict:
    return workflow[True]


def _get_step(steps: list[dict], name: str) -> dict:
    """Return a named workflow step or fail the contract test clearly."""
    matching = [step for step in steps if step.get("name") == name]
    assert matching, f"{name} step missing"
    return matching[0]


def test_publish_docker_workflow_is_release_driven() -> None:
    workflow = _load(".github/workflows/publish-docker.yml")
    on = _workflow_on(workflow)

    assert "release" in on
    assert on["release"] == {"types": ["published"]}
    assert "workflow_dispatch" in on


def test_publish_docker_matrix_remains_app_worker_audio_worker() -> None:
    workflow = _load(".github/workflows/publish-docker.yml")
    matrix = workflow["jobs"]["push_to_registries"]["strategy"]["matrix"]["include"]

    assert [entry["name"] for entry in matrix] == ["app", "worker", "audio-worker"]


@pytest.mark.unit
def test_publish_docker_release_workflow_targets_ghcr_only() -> None:
    """Docker release publishing must target GHCR and avoid Docker Hub credentials."""
    workflow = _load(".github/workflows/publish-docker.yml")
    job = workflow["jobs"]["push_to_registries"]
    steps = job["steps"]
    meta_step = _get_step(steps, "Extract metadata (tags, labels) for GHCR")

    assert "DOCKERHUB_IMAGE" not in workflow.get("env", {})
    assert not any(step.get("name") == "Log in to Docker Hub" for step in steps)
    assert "DOCKERHUB" not in meta_step["with"]["images"]
    assert "matrix.dockerhub_suffix" not in meta_step["with"]["images"]
    assert "${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}${{ matrix.ghcr_suffix }}" in meta_step["with"]["images"]
    assert all("dockerhub_suffix" not in entry for entry in job["strategy"]["matrix"]["include"])


@pytest.mark.unit
def test_publish_pypi_workflow_runs_targeted_release_contract_gate() -> None:
    """PyPI release gating must avoid running the full backend test suite.

    Returns:
        None. The pytest assertions encode the release workflow contract.
    """
    workflow = _load(".github/workflows/publish-pypi.yml")
    on = _workflow_on(workflow)
    steps = workflow["jobs"]["release-gate"]["steps"]
    install_step = _get_step(steps, "Install FFmpeg and PortAudio (Linux)")
    setup_step = _get_step(steps, "Setup Python")
    deps_step = _get_step(steps, "Install test dependencies")
    tests_step = _get_step(steps, "Run release contract tests")
    smoke_step = _get_step(steps, "Run minimal startup smoke")

    assert on["push"] == {"branches": ["main"]}  # nosec B101
    assert install_step["uses"] == "./.github/actions/setup-ffmpeg"  # nosec B101
    assert install_step["with"]["install-ffmpeg"] == "false"  # nosec B101
    assert install_step["with"]["install-portaudio"] == "true"  # nosec B101
    assert steps.index(install_step) < steps.index(setup_step) < steps.index(deps_step)  # nosec B101
    assert 'python -m pip install -e ".[dev]"' in deps_step["run"]  # nosec B101
    assert "tldw_Server_API/tests/CI/test_pypi_workflow_contracts.py" in tests_step["run"]  # nosec B101
    assert all(  # nosec B101
        line.strip() != "python -m pytest -q" for line in tests_step["run"].splitlines()
    )
    assert smoke_step["run"] == "python Helper_Scripts/ci/minimal_env_smoke.py --timeout 150"  # nosec B101


def test_publish_ghcr_main_workflow_remains_push_to_main_driven() -> None:
    workflow = _load(".github/workflows/publish-ghcr-main.yml")
    assert _workflow_on(workflow) == {"workflow_call": None}
    caller = _load(".github/workflows/publish-pypi.yml")
    assert _workflow_on(caller)["push"] == {"branches": ["main"]}
    job = caller["jobs"]["rolling-image"]
    assert job["uses"] == "./.github/workflows/publish-ghcr-main.yml"
    assert job["needs"] == "qualify"
    condition = job["if"]
    for event, output, expected in (("push", "true", True), ("push", "", False), ("workflow_dispatch", "true", False)):
        context = {
            "github.event_name": event,
            "needs.qualify.result": "success",
            "needs.qualify.outputs.qualified": output,
        }
        assert _evaluate(condition, context) is expected


def test_publish_ghcr_main_matrix_is_backend_only_during_frontend_freeze() -> None:
    workflow = _load(".github/workflows/publish-ghcr-main.yml")
    matrix = workflow["jobs"]["publish-ghcr-main"]["strategy"]["matrix"]["include"]

    assert matrix == [
        {
            "name": "app",
            "dockerfile": "Dockerfiles/Dockerfile.prod",
            "image_suffix": "",
            "build_args": "",
        }
    ]


def test_publish_ghcr_main_preserves_backend_publish_controls() -> None:
    workflow = _load(".github/workflows/publish-ghcr-main.yml")
    steps = workflow["jobs"]["publish-ghcr-main"]["steps"]
    metadata = _get_step(steps, "Extract metadata (tags, labels) for GHCR")
    publish = _get_step(steps, "Build and push Docker images")
    attestation = _get_step(steps, "Generate artifact attestation (GHCR)")

    assert metadata["with"]["tags"].splitlines() == [
        "type=raw,value=main",
        "type=sha,format=short",
    ]
    assert publish["with"] == {
        "context": ".",
        "file": "${{ matrix.dockerfile }}",
        "push": True,
        "build-args": "${{ matrix.build_args }}",
        "tags": "${{ steps.meta.outputs.tags }}",
        "labels": "${{ steps.meta.outputs.labels }}",
        "cache-from": "type=gha",
        "cache-to": "type=gha,mode=max",
    }
    assert attestation["with"] == {
        "subject-name": "${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}${{ matrix.image_suffix }}",
        "subject-digest": "${{ steps.push.outputs.digest }}",
        "push-to-registry": True,
    }


def test_container_build_check_covers_workers_without_publishing_images() -> None:
    workflow = _load(".github/workflows/container-build-check.yml")
    job = workflow["jobs"]["build"]
    matrix = job["strategy"]["matrix"]["include"]
    build = _get_step(job["steps"], "Build container images")

    assert [entry["name"] for entry in matrix] == ["app", "worker", "audio-worker", "webui", "admin-ui"]
    assert [entry["dockerfile"] for entry in matrix] == [
        "Dockerfiles/Dockerfile.prod",
        "Dockerfiles/Dockerfile.worker",
        "Dockerfiles/Dockerfile.audio_gpu_worker",
        "Dockerfiles/Dockerfile.webui",
        "Dockerfiles/Dockerfile.admin-ui",
    ]
    assert build["with"]["push"] is False
    assert workflow["permissions"] == {"contents": "read"}
    assert [entry["backend"] for entry in matrix] == [True, True, True, False, False]
    assert build["with"]["load"] == "${{ matrix.backend }}"


def test_worker_container_build_has_a_finite_cold_image_budget() -> None:
    """Cold worker image loading gets headroom without widening other jobs."""
    workflow = _load(".github/workflows/container-build-check.yml")
    job = workflow["jobs"]["build"]
    matrix = job["strategy"]["matrix"]["include"]

    assert job["timeout-minutes"] == "${{ matrix.timeout_minutes || 30 }}"
    assert {entry["name"]: entry.get("timeout_minutes", 30) for entry in matrix} == {
        "app": 30,
        "worker": 45,
        "audio-worker": 30,
        "webui": 30,
        "admin-ui": 30,
    }



@pytest.mark.parametrize(
    "image,should_prepare",
    [("worker", True), ("audio-worker", True), ("app", False), ("webui", False),
     ("admin-ui", False), ("other-worker", False)],
)
def test_worker_disk_preparation_precedes_builder_and_keeps_other_images_scoped(
    image: str, should_prepare: bool,
) -> None:
    """Prepare both worker images while preserving all other runner SDKs."""
    workflow = _load(".github/workflows/container-build-check.yml")
    job = workflow["jobs"]["build"]
    steps = job["steps"]
    preparation = _get_step(steps, "Reclaim unused worker runner SDKs")

    assert job["runs-on"] == "ubuntu-latest"  # nosec B101 -- This cleanup belongs to the disposable hosted runner.
    assert _evaluate(preparation["if"], {"matrix.name": image}) is should_prepare  # nosec B101 -- Select only the two worker images.
    assert steps.index(_get_step(steps, "Checkout")) < steps.index(preparation)  # nosec B101 -- Checkout is preserved.
    assert steps.index(preparation) < steps.index(_get_step(steps, "Set up Docker Buildx"))  # nosec B101 -- Reclaim capacity before builder storage exists.
    assert not preparation.get("continue-on-error", False)  # nosec B101 -- Failed cleanup must fail the worker job.


@pytest.mark.parametrize("cleanup_exit", [0, 73])
def test_worker_disk_preparation_reclaims_only_unused_sdks_and_propagates_errors(
    tmp_path: Path, cleanup_exit: int,
) -> None:
    """Execute the real shell, replacing only privileged deletion with a private filesystem."""
    steps = _load(".github/workflows/container-build-check.yml")["jobs"]["build"]["steps"]
    preparation = _get_step(steps, "Reclaim unused worker runner SDKs")
    for name in ("dotnet", "android"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "sdk.bin").write_bytes(b"unused hosted SDK")
    preserved = tmp_path / "checkout-and-docker-data"
    preserved.write_bytes(b"required build inputs")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sudo = bin_dir / "sudo"
    sudo.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, shutil, sys\n"
        "expected = ['rm', '-rf', '--', '/usr/share/dotnet', '/usr/local/lib/android']\n"
        "if sys.argv[1:] != expected:\n"
        "    raise SystemExit(91)\n"
        "failure = int(os.environ['WORKER_CLEANUP_EXIT'])\n"
        "if failure:\n"
        "    raise SystemExit(failure)\n"
        "root = pathlib.Path(os.environ['WORKER_CLEANUP_ROOT'])\n"
        "for name in ('dotnet', 'android'):\n"
        "    shutil.rmtree(root / name)\n",
        encoding="utf-8",
    )
    sudo.chmod(0o700)
    df_calls = tmp_path / "df-calls"
    df = bin_dir / "df"
    df.write_text('#!/bin/sh\nprintf "df\\n" >> "$WORKER_DF_CALLS"\n', encoding="utf-8")
    df.chmod(0o700)
    result = subprocess.run(  # nosec B603, B607 -- Trusted checked-in shell; sudo is a bounded private filesystem shim.
        ["bash", "-e", "-o", "pipefail", "-c", preparation["run"]],
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "WORKER_CLEANUP_ROOT": str(tmp_path),
            "WORKER_CLEANUP_EXIT": str(cleanup_exit),
            "WORKER_DF_CALLS": str(df_calls),
        },
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert df_calls.read_text().splitlines() == ["df"] * (1 if cleanup_exit else 2)  # nosec B101 -- Refusal stops before the post-cleanup report.
    assert result.returncode == cleanup_exit, result.stderr  # nosec B101 -- Cleanup refusal must not be swallowed.
    assert (tmp_path / "dotnet").exists() == bool(cleanup_exit)  # nosec B101 -- Successful preparation actually frees SDK storage.
    assert (tmp_path / "android").exists() == bool(cleanup_exit)  # nosec B101 -- Both unused SDK trees are removed.
    assert preserved.read_bytes() == b"required build inputs"  # nosec B101 -- Build inputs are never cleaned.

def test_container_backend_smoke_uses_the_built_image_and_isolated_imports() -> None:
    """Backend packaging omissions must fail before the matrix result is green."""
    workflow = _load(".github/workflows/container-build-check.yml")
    steps = workflow["jobs"]["build"]["steps"]
    build = _get_step(steps, "Build container images")
    smoke = _get_step(steps, "Verify backend local package imports")

    assert steps.index(smoke) > steps.index(build)
    assert smoke["if"] == "matrix.backend"
    assert smoke["env"]["IMAGE_REF"] == build["with"]["tags"]
    assert "docker image inspect --format" in smoke["run"]
    assert '"$image_id" -I -c' in smoke["run"]
    assert "--entrypoint python" in smoke["run"]
    assert "import mcp_unified; import tldw_profile_core" in smoke["run"]
    assert "--network none" in smoke["run"]
    assert "--read-only" in smoke["run"]
    assert not smoke.get("continue-on-error", False)


@pytest.mark.parametrize(
    ("worker", "step_name"),
    [
        ("worker", "Smoke embedding worker commands"),
        ("audio-worker", "Smoke audio worker command"),
    ],
)
def test_worker_startup_smoke_uses_the_loaded_matrix_image(worker: str, step_name: str) -> None:
    """Exercise worker startup on the runner that already built the corresponding image."""
    steps = _load(".github/workflows/container-build-check.yml")["jobs"]["build"]["steps"]
    build = _get_step(steps, "Build container images")
    smoke = _get_step(steps, step_name)
    assert steps.index(smoke) > steps.index(build)
    assert smoke["if"] == f"matrix.name == '{worker}'"
    assert smoke["env"]["IMAGE_REF"] == build["with"]["tags"]
    assert smoke["timeout-minutes"] > 0
    assert not smoke.get("continue-on-error", False)


def test_frontend_required_enforces_shared_hooks_and_preserves_full_lint() -> None:
    """Shared UI must reach the hook gate even though frontend lint runs locally."""
    workflow = _load(".github/workflows/frontend-required.yml")
    steps = workflow["jobs"]["frontend-required"]["steps"]
    lint = _get_step(steps, "Run frontend lint")
    hooks = _get_step(steps, "Run shared UI lint and hook enforcement")

    assert lint["run"] == "bun run lint"
    assert lint["working-directory"] == "apps/tldw-frontend"
    assert hooks["if"] == lint["if"]
    assert hooks["working-directory"] == "apps/tldw-frontend"
    assert hooks["run"] == "node scripts/check-shared-hooks.mjs"
    assert not hooks.get("continue-on-error", False)
