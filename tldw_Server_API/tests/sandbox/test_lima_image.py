"""Validate the image passed to Lima without creating a virtual machine."""

from __future__ import annotations

import hashlib
import platform
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tldw_Server_API.app.core.Sandbox.models import RunPhase, RunSpec, RuntimeType
from tldw_Server_API.app.core.Sandbox.runners import lima_runner

_IMAGE_PREFIX = "https://cloud-images.ubuntu.com/releases/24.04/release/ubuntu-24.04-server-cloudimg-"


def _spec(base_image: str | None) -> RunSpec:
    return RunSpec(session_id=None, runtime=RuntimeType.lima, base_image=base_image, command=["echo", "ok"])


@pytest.fixture
def created_configs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict]:
    """Record the YAML consumed by limactl and simulate a successful shell."""
    configs: list[dict] = []
    limactl = str(tmp_path / "Host Tools" / "limactl")
    monkeypatch.setattr(lima_runner.shutil, "which", lambda name: limactl if name == "limactl" else None)

    def run(args: list[str], **kwargs: object) -> SimpleNamespace:
        assert args[0] == limactl
        if args[1] == "create":
            configs.append(yaml.safe_load(Path(args[-1]).read_text(encoding="utf-8")))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setenv("TLDW_SANDBOX_LIMA_AVAILABLE", "1")
    monkeypatch.setenv("TLDW_SANDBOX_LIMA_VERSION", "test")
    monkeypatch.delenv("TLDW_SANDBOX_LIMA_FAKE_EXEC", raising=False)
    monkeypatch.setattr(lima_runner, "subprocess", SimpleNamespace(run=run))
    return configs


def test_lima_status_identifies_only_the_selected_source(
    monkeypatch: pytest.MonkeyPatch, created_configs: list[dict]
) -> None:
    runner = lima_runner.LimaRunner()
    for index, (machine, arch, suffix, requested) in enumerate(
        [
            ("x86_64", "x86_64", "amd64", None),
            ("AMD64", "x86_64", "amd64", "ubuntu-24.04"),
            ("arm64", "aarch64", "arm64", "ubuntu:24.04"),
            ("aarch64", "aarch64", "arm64", f"{_IMAGE_PREFIX}arm64.img"),
        ]
    ):
        monkeypatch.setattr(platform, "machine", lambda machine=machine: machine)
        spec = _spec(requested)
        spec.cpu = index + 1
        spec.env = {"RUN": str(index)}
        status = runner.start_run(f"lima-image-{index}", spec)
        expected = f"{_IMAGE_PREFIX}{suffix}.img"
        config = created_configs[index]
        assert status.phase == RunPhase.completed
        assert config["arch"] == arch
        assert config["images"] == [{"location": expected, "arch": arch}]
        assert status.base_image == expected
        assert status.image_digest is None

    assert len({config["mounts"][0]["location"] for config in created_configs}) == 4


@pytest.mark.parametrize("requested", ["alpine:3", f"{_IMAGE_PREFIX}arm64.img"])
def test_lima_rejects_unavailable_source_before_vm_creation(
    monkeypatch: pytest.MonkeyPatch, created_configs: list[dict], requested: str
) -> None:
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    with pytest.raises(ValueError, match="unsupported_lima_image"):
        lima_runner.LimaRunner().start_run("not-booted", _spec(requested))
    assert created_configs == []


def test_lima_fake_execution_keeps_requested_image_scaffold(
    monkeypatch: pytest.MonkeyPatch, created_configs: list[dict]
) -> None:
    monkeypatch.setenv("TLDW_SANDBOX_LIMA_FAKE_EXEC", "1")
    result = lima_runner.LimaRunner().start_run("fake-lima-image", _spec("custom:test"))
    assert result.phase == RunPhase.completed
    assert result.image_digest == "sha256:" + hashlib.sha256(b"custom:test").hexdigest()
    assert result.message == "Lima execution (scaffold)"
    assert created_configs == []
