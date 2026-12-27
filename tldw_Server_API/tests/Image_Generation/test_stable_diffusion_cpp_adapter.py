import base64
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Image_Generation.adapters import stable_diffusion_cpp_adapter as stable_module
from tldw_Server_API.app.core.Image_Generation.adapters.base import ImageGenRequest
from tldw_Server_API.app.core.Image_Generation.config import ImageGenerationConfig
from tldw_Server_API.app.core.Image_Generation.exceptions import ImageBackendUnavailableError, ImageGenerationError


def _make_config(**overrides) -> ImageGenerationConfig:
    base = dict(
        default_backend="stable_diffusion_cpp",
        enabled_backends=["stable_diffusion_cpp"],
        max_width=1024,
        max_height=1024,
        max_pixels=1024 * 1024,
        max_steps=50,
        max_prompt_length=1000,
        inline_max_bytes=4000000,
        sd_cpp_diffusion_model_path=None,
        sd_cpp_llm_path=None,
        sd_cpp_binary_path=None,
        sd_cpp_model_path=None,
        sd_cpp_vae_path=None,
        sd_cpp_lora_paths=[],
        sd_cpp_allowed_extra_params=[],
        sd_cpp_default_steps=25,
        sd_cpp_default_cfg_scale=7.5,
        sd_cpp_default_sampler="euler_a",
        sd_cpp_device="auto",
        sd_cpp_timeout_seconds=120,
        swarmui_base_url=None,
        swarmui_default_model=None,
        swarmui_swarm_token=None,
        swarmui_allowed_extra_params=[],
        swarmui_timeout_seconds=120,
        openrouter_image_base_url=None,
        openrouter_image_api_key=None,
        openrouter_image_default_model=None,
        openrouter_image_allowed_extra_params=[],
        openrouter_image_timeout_seconds=120,
        novita_image_base_url=None,
        novita_image_api_key=None,
        novita_image_default_model=None,
        novita_image_allowed_extra_params=[],
        novita_image_timeout_seconds=180,
        novita_image_poll_interval_seconds=2,
        together_image_base_url=None,
        together_image_api_key=None,
        together_image_default_model=None,
        together_image_allowed_extra_params=[],
        together_image_timeout_seconds=120,
        modelstudio_image_base_url=None,
        modelstudio_image_api_key=None,
        modelstudio_image_default_model=None,
        modelstudio_image_region="sg",
        modelstudio_image_mode="auto",
        modelstudio_image_poll_interval_seconds=2,
        modelstudio_image_timeout_seconds=180,
        modelstudio_image_allowed_extra_params=[],
    )
    base.update(overrides)
    return ImageGenerationConfig(**base)


@pytest.fixture
def project(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    Path("tools").mkdir()
    binary = Path("tools/private-sd")
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o700)
    Path("weights/loras").mkdir(parents=True)
    for name in ("private-model", "diffusion", "vae", "llm", "override"):
        (Path("weights") / name).touch()
    return tmp_path.resolve()


def _adapter(monkeypatch, **overrides):
    config = _make_config(
        **{
            "sd_cpp_binary_path": "tools/private-sd",
            "sd_cpp_model_path": "weights/private-model",
            **overrides,
        }
    )
    monkeypatch.setattr(stable_module, "get_image_generation_config", lambda: config)
    return stable_module.StableDiffusionCppAdapter()


def _request(model=None, **extra_params):
    return ImageGenRequest(
        backend="stable_diffusion_cpp",
        prompt="private-positive",
        negative_prompt="private-negative",
        width=512,
        height=512,
        steps=20,
        cfg_scale=7.5,
        seed=None,
        sampler=None,
        model=model,
        format="png",
        extra_params=extra_params,
    )


def _write_output(cmd):
    output = Path(cmd[cmd.index("-o") + 1])
    assert output.is_absolute()
    output.write_bytes(
        base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR4nGMAAQAABQABDQottAAAAABJRU5ErkJggg==")
    )
    return SimpleNamespace(returncode=0)


@pytest.mark.parametrize("outcome", ["success", "failure", "timeout", "launch_error"])
def test_stable_diffusion_diagnostics_redact_prompt_paths_and_tokens(monkeypatch, project, outcome):
    def fake_run(cmd, **kwargs):
        assert "private-positive" in cmd and "private-negative" in cmd and "private-token" in cmd
        if outcome == "timeout":
            raise stable_module.subprocess.TimeoutExpired(cmd, 1)
        if outcome == "launch_error":
            raise OSError(f"failed to run {cmd}")
        if outcome == "failure":
            return SimpleNamespace(returncode=1, stderr=f"private-stderr {cmd}")
        return _write_output(cmd)

    monkeypatch.setattr(stable_module.subprocess, "run", fake_run)
    adapter = _adapter(monkeypatch, sd_cpp_allowed_extra_params=["cli_args", "private-option"])
    request = _request(cli_args=["--api-key", "private-token"], **{"private-option": "private-value"})
    logs = []
    sink_id = stable_module.logger.add(logs.append, format="{message}")
    try:
        if outcome == "success":
            assert adapter.generate(request).content_type == "image/png"
        else:
            with pytest.raises(ImageGenerationError) as exc:
                adapter.generate(request)
            assert "private-" not in "".join(traceback.format_exception(exc.value))
    finally:
        stable_module.logger.remove(sink_id)

    diagnostic = "".join(logs)
    assert "private-" not in diagnostic
    assert "stable-diffusion.cpp: generation started" in diagnostic
    event = "completed" if outcome == "success" else "failed"
    assert f"stable-diffusion.cpp: generation {event}" in diagnostic


@pytest.mark.parametrize("override", [None, "weights/override"])
def test_relative_paths_use_server_directory_and_diffusion_precedence(monkeypatch, project, override):
    def fake_run(cmd, *, cwd, **kwargs):
        assert Path(cwd) == project / "tools"
        assert Path(cmd[0]) == project / "tools/private-sd"
        assert "--model" not in cmd
        for flag, name in (
            ("--diffusion-model", override or "weights/diffusion"),
            ("--vae", "weights/vae"),
            ("--llm", "weights/llm"),
            ("--lora-model-dir", "weights/loras"),
        ):
            assert cmd[cmd.index(flag) + 1] == str(project / name)
        return _write_output(cmd)

    monkeypatch.setattr(stable_module.subprocess, "run", fake_run)
    adapter = _adapter(
        monkeypatch,
        sd_cpp_diffusion_model_path="weights/diffusion",
        sd_cpp_vae_path="weights/vae",
        sd_cpp_llm_path="weights/llm",
        sd_cpp_lora_paths=["weights/loras"],
    )
    assert adapter.generate(_request(model=override)).content_type == "image/png"


def test_absolute_paths_and_explicit_extra_inputs(monkeypatch, project):
    binary = project / "tools/private-sd"
    model = project / "weights/private-model"

    def fake_run(cmd, *, cwd, **kwargs):
        assert cmd[:3] == [str(binary), "--model", str(model)]
        assert cwd == str(binary.parent)
        assert cmd.count("--llm") == 1
        assert cmd[cmd.index("--llm") + 1] == str(project / "weights/override")
        assert cmd[cmd.index("--vae") + 1] == str(project / "weights/vae")
        assert f"--lora-model-dir={project / 'weights/loras'}" in cmd
        return _write_output(cmd)

    monkeypatch.setattr(stable_module.subprocess, "run", fake_run)
    adapter = _adapter(
        monkeypatch,
        sd_cpp_binary_path=str(binary),
        sd_cpp_model_path=str(model),
        sd_cpp_llm_path="weights/llm",
        sd_cpp_allowed_extra_params=["llm", "cli_args"],
    )
    request = _request(llm="weights/override", cli_args=["--vae", "weights/vae", "--lora-model-dir=weights/loras"])
    assert adapter.generate(request).content_type == "image/png"


@pytest.mark.parametrize(
    "fields",
    [
        {"sd_cpp_binary_path": "weights/private-model"},
        {"sd_cpp_binary_path": "tools"},
        {"sd_cpp_model_path": "weights"},
        {"sd_cpp_model_path": "weights/private-missing"},
        {"sd_cpp_vae_path": "weights/private-missing"},
        {"sd_cpp_llm_path": "weights"},
        {"sd_cpp_lora_paths": ["weights/private-model"]},
        {"sd_cpp_lora_paths": ["weights/private-missing"]},
    ],
)
def test_invalid_inputs_rejected_before_launch(monkeypatch, project, fields):
    def unexpected_run(*args, **kwargs):
        pytest.fail("invalid input reached subprocess")

    monkeypatch.setattr(stable_module.subprocess, "run", unexpected_run)
    with pytest.raises(ImageBackendUnavailableError) as exc:
        _adapter(monkeypatch, **fields).generate(_request())
    assert "private-" not in str(exc.value)
