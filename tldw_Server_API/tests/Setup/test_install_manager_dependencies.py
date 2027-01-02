import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types

import pytest

from tldw_Server_API.app.core.Setup import install_manager
from tldw_Server_API.app.core.Setup.install_schema import InstallPlan, TTSInstall
from tldw_Server_API.app.core.exceptions import SetupSubprocessError


class _CapturingLogger:
    def __init__(self):
        self.records = []

    def info(self, message, *args, **kwargs):
        self.records.append(("info", message, args, dict(kwargs)))

    def debug(self, message, *args, **kwargs):
        self.records.append(("debug", message, args, dict(kwargs)))

    def exception(self, message, *args, **kwargs):
        self.records.append(("exception", message, args, dict(kwargs)))

    def warning(self, message, *args, **kwargs):
        self.records.append(("warning", message, args, dict(kwargs)))


def _joined_records(logger: _CapturingLogger) -> str:
    return "\n".join(f"{level} {message} {args!r} {kwargs!r}" for level, message, args, kwargs in logger.records)


@pytest.fixture(autouse=True)
def reset_dependency_cache():
    install_manager._INSTALLED_DEPENDENCIES.clear()  # noqa: SLF001
    yield
    install_manager._INSTALLED_DEPENDENCIES.clear()  # noqa: SLF001


def _read_status(path: str):
    with open(path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def test_install_status_file_candidate_failure_log_is_sanitized(tmp_path, monkeypatch):
    status_dir = tmp_path / "private" / "install-state"
    logger = _CapturingLogger()

    def _raise_write_probe(directory: Path) -> None:
        raise OSError(f"install status write denied at {directory}")

    monkeypatch.setattr(install_manager, "logger", logger)
    monkeypatch.setattr(install_manager, "_candidate_status_dirs", lambda: [status_dir])
    monkeypatch.setattr(install_manager, "probe_state_directory", _raise_write_probe)

    assert install_manager._resolve_status_file() is None

    joined = _joined_records(logger)
    assert "Install status directory not writable" in joined
    assert str(status_dir) not in joined
    assert "install status write denied" not in joined
    assert "exc_info" not in joined


def test_dependencies_skipped_when_pip_disabled(monkeypatch):


    plan = {
        'stt': [{'engine': 'faster_whisper', 'models': ['small']}],
        'tts': [],
        'embeddings': {'huggingface': [], 'custom': [], 'onnx': []},
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        monkeypatch.setenv('TLDW_INSTALL_STATE_DIR', tmpdir)
        monkeypatch.setenv('TLDW_SETUP_SKIP_PIP', '1')
        monkeypatch.setenv('TLDW_SETUP_SKIP_DOWNLOADS', '1')

        executed = []

        def fake_subprocess(cmd, check=False, capture_output=True, text=True):  # noqa: ARG001
            executed.append(cmd)
            return

        monkeypatch.setattr(install_manager, '_run_subprocess', fake_subprocess)

        install_manager.execute_install_plan(plan)

        status_path = os.path.join(tmpdir, install_manager.STATUS_FILENAME)
        payload = _read_status(status_path)
        step_names = {entry['name']: entry['status'] for entry in payload['steps']}

        assert step_names.get('deps:stt:faster_whisper') in {'skipped', 'completed'}
        assert not executed, "Subprocess should not run when pip is disabled"


def test_dependencies_trigger_pip_install(monkeypatch):


    plan = {
        'stt': [{'engine': 'faster_whisper', 'models': ['small']}],
        'tts': [],
        'embeddings': {'huggingface': [], 'custom': [], 'onnx': []},
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        monkeypatch.setenv('TLDW_INSTALL_STATE_DIR', tmpdir)
        monkeypatch.delenv('TLDW_SETUP_SKIP_PIP', raising=False)
        monkeypatch.setenv('TLDW_SETUP_SKIP_DOWNLOADS', '1')

        commands = []

        original_find_spec = importlib.util.find_spec

        def fake_find_spec(name):

            if name == 'faster_whisper':
                return None
            return original_find_spec(name)

        monkeypatch.setattr(importlib.util, 'find_spec', fake_find_spec)

        def fake_subprocess(cmd, check=False, capture_output=True, text=True):  # noqa: ARG001
            commands.append(cmd)
            return

        # The test selects pip explicitly even in uv-managed environments without pip.
        def pip_probe(command, **kwargs):
            assert command == [sys.executable, "-m", "pip", "--version"]
            return types.SimpleNamespace(returncode=0)

        monkeypatch.setattr(install_manager, "_cuda_available", lambda: False)
        monkeypatch.setattr(install_manager.subprocess, "run", pip_probe)
        monkeypatch.setattr(install_manager, '_run_subprocess', fake_subprocess)

        install_manager.execute_install_plan(plan)

        assert commands, "Expected pip install command to execute"
        pip_cmd = commands[0]
        assert pip_cmd[:4] == [install_manager.sys.executable, '-m', 'pip', 'install']
        assert any('faster-whisper' in part for part in pip_cmd)


@pytest.mark.parametrize("pip_available", [True, False], ids=["pip", "uv"])
@pytest.mark.parametrize("failure", [None, "nonzero", "timeout", "spawn"])
def test_private_index_stays_in_child_argv_only(monkeypatch, tmp_path, pip_available, failure):
    import traceback

    index = "https://index-user:index-marker@packages.invalid/private-marker/simple?sig=query-marker"
    monkeypatch.setenv("TLDW_SETUP_PIP_INDEX_URL", index)
    monkeypatch.delenv("TLDW_SETUP_SKIP_PIP", raising=False)
    monkeypatch.setenv("TLDW_INSTALL_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(install_manager, "_LATEST_STATUS_DATA", None)
    monkeypatch.setattr(install_manager.shutil, "which", lambda name: "/fake/uv")
    monkeypatch.setitem(install_manager.STT_DEPENDENCIES, "demo", [install_manager.PipRequirement("demo-package")])
    logger = _CapturingLogger()
    monkeypatch.setattr(install_manager, "logger", logger)
    commands = []

    def run(command, **kwargs):
        if "--version" in command:
            return types.SimpleNamespace(returncode=0 if pip_available else 1)
        commands.append(command)
        if failure == "timeout":
            raise install_manager.subprocess.TimeoutExpired(command, 3)
        if failure == "spawn":
            raise OSError(f"unable to execute {command}")
        # Simulate an echoed URL split before the userinfo terminator at the snippet limit.
        padding = b"x" * (install_manager.SUBPROCESS_OUTPUT_SNIPPET_CHARS - index.index("@") - 1)
        echoed = padding + b" " + index.encode()
        kwargs["stdout"].write(echoed)
        kwargs["stderr"].write(echoed)
        return types.SimpleNamespace(returncode=17 if failure else 0)

    monkeypatch.setattr(install_manager.subprocess, "run", run)
    status = install_manager.InstallationStatus(InstallPlan.model_validate({"stt": [], "tts": []}))
    errors = []
    diagnostic = ""
    if failure:
        with pytest.raises(SetupSubprocessError) as caught:
            install_manager._install_backend_dependencies("stt", "demo", status, errors)
        diagnostic = "".join(traceback.format_exception(caught.value))
        assert len(commands) == 2
    else:
        install_manager._install_backend_dependencies("stt", "demo", status, errors)
        assert len(commands) == 1
    assert commands[0][0] == (sys.executable if pip_available else "/fake/uv")
    assert all(command[-2:] == ["--index-url", index] for command in commands)
    observed = "\n".join([
        _joined_records(logger), diagnostic, str(errors), str(status.data),
        str(install_manager.get_install_status_snapshot()),
        (tmp_path / install_manager.STATUS_FILENAME).read_text(encoding="utf-8"),
    ])
    for marker in ("index-user", "index-marker", "private-marker", "query-marker"):
        assert marker not in observed
    assert "demo-package" in observed
    if failure == "nonzero":
        assert "exit code 17" in str(caught.value)


def test_run_subprocess_redacts_pip_index_credentials(monkeypatch):
    logger = _CapturingLogger()
    monkeypatch.setattr(install_manager, "logger", logger)

    def fake_run(command, check=False, capture_output=True, text=True, timeout=None, **kwargs):  # noqa: ARG001
        if kwargs.get("stdout") is not None:
            kwargs["stdout"].write(b"")
        if kwargs.get("stderr") is not None:
            kwargs["stderr"].write(b"")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(install_manager.subprocess, "run", fake_run)

    install_manager._run_subprocess(
        [
            install_manager.sys.executable,
            "-m",
            "pip",
            "install",
            "--index-url",
            "https://user:secret-token@example.test/simple",
            "demo-package",
        ]
    )

    joined = _joined_records(logger)
    assert "secret-token" not in joined
    assert "user:secret-token" not in joined
    assert "[redacted]" in joined


def test_run_subprocess_uses_timeout_and_redacts_timeout_errors(monkeypatch):
    logger = _CapturingLogger()
    observed_timeouts: list[float | None] = []
    monkeypatch.setattr(install_manager, "logger", logger)
    monkeypatch.setenv("TLDW_SETUP_SUBPROCESS_TIMEOUT_SECONDS", "7")

    def fake_run(command, check=False, capture_output=True, text=True, timeout=None, **_kwargs):  # noqa: ARG001
        observed_timeouts.append(timeout)
        raise install_manager.subprocess.TimeoutExpired(cmd=command, timeout=timeout)

    monkeypatch.setattr(install_manager.subprocess, "run", fake_run)

    with pytest.raises(SetupSubprocessError, match="timed out after 7"):
        install_manager._run_subprocess(
            [
                install_manager.sys.executable,
                "-m",
                "pip",
                "install",
                "--index-url",
                "https://user:secret-token@example.test/simple",
                "demo-package",
            ]
        )

    assert observed_timeouts == [7.0]
    joined = _joined_records(logger)
    assert "secret-token" not in joined
    assert "user:secret-token" not in joined


def test_run_subprocess_decodes_non_utf8_output_safely(monkeypatch):
    logger = _CapturingLogger()
    monkeypatch.setattr(install_manager, "logger", logger)

    def fake_run(command, check=False, capture_output=True, text=True, timeout=None, **kwargs):  # noqa: ARG001
        kwargs["stdout"].write(b"ok: \xff https://user:secret-token@example.test/simple")
        kwargs["stderr"].write(b"")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(install_manager.subprocess, "run", fake_run)

    install_manager._run_subprocess(["demo-command"])

    joined = _joined_records(logger)
    assert "secret-token" not in joined
    assert "[redacted]" in joined


def test_run_subprocess_raises_custom_error_for_nonzero_exit(monkeypatch):
    def fake_run(command, check=False, capture_output=True, text=True, timeout=None, **kwargs):  # noqa: ARG001
        kwargs["stdout"].write(b"")
        kwargs["stderr"].write(b"\xff failed https://user:secret-token@example.test/simple")
        return types.SimpleNamespace(returncode=2, stdout="", stderr="")

    monkeypatch.setattr(install_manager.subprocess, "run", fake_run)

    with pytest.raises(SetupSubprocessError) as exc_info:
        install_manager._run_subprocess(["demo-command"])

    message = str(exc_info.value)
    assert "secret-token" not in message
    assert "[redacted]" in message


def test_install_plan_rejects_custom_embeddings_without_trust_acknowledgement():
    with pytest.raises(ValueError, match="trust acknowledgement"):
        InstallPlan.model_validate(
            {
                "stt": [],
                "tts": [],
                "embeddings": {"huggingface": [], "custom": ["custom/requires-trust"], "onnx": []},
            }
        )


def test_install_plan_accepts_custom_embeddings_with_trust_acknowledgement():
    plan = InstallPlan.model_validate(
        {
            "stt": [],
            "tts": [],
            "embeddings": {
                "huggingface": [],
                "custom": ["custom/allowed-with-ack"],
                "onnx": [],
                "trusted_custom_model_acknowledged": True,
            },
        }
    )

    assert plan.embeddings.custom == ["custom/allowed-with-ack"]
    assert plan.embeddings.trusted_custom_model_acknowledged is True


def test_install_plan_json_schema_does_not_embed_serializer_callables():
    schema = InstallPlan.model_json_schema()

    trusted_ack_schema = schema["$defs"]["EmbeddingsInstall"]["properties"][
        "trusted_custom_model_acknowledged"
    ]
    assert "exclude_if" not in trusted_ack_schema


def test_unpinned_vcs_requirement_is_blocked_by_default(monkeypatch):
    monkeypatch.delenv("TLDW_SETUP_ALLOW_UNPINNED_VCS", raising=False)
    monkeypatch.setattr(install_manager, "_pip_allowed", lambda: True)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setattr(
        install_manager.subprocess,
        "run",
        lambda *_args, **_kwargs: types.SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    executed: list[list[str]] = []
    monkeypatch.setattr(install_manager, "_run_subprocess", lambda cmd: executed.append(cmd))

    with pytest.raises(install_manager.PipInstallBlockedError, match="Unpinned VCS"):
        install_manager._ensure_requirement(
            install_manager.PipRequirement(
                package="git+https://github.com/example/unpinned.git",
                import_name="example_unpinned",
            )
        )

    assert executed == []


def test_vcs_requirement_revision_accepts_commit_after_repo_without_dot_git():
    commit = "a" * 40

    assert install_manager._is_unpinned_vcs_requirement(
        f"git+https://github.com/org/repo@{commit}#egg=repo"
    ) is False


def test_vcs_requirement_revision_accepts_ssh_userinfo_and_dot_git_commit():
    commit = "b" * 40

    assert install_manager._is_unpinned_vcs_requirement(
        f"git+ssh://git@github.com/org/repo.git@{commit}#egg=repo"
    ) is False


def test_pinned_vcs_requirement_without_dot_git_is_not_blocked(monkeypatch):
    commit = "c" * 40
    requirement = f"git+https://github.com/org/repo@{commit}#egg=repo"
    executed: list[list[str]] = []
    monkeypatch.delenv("TLDW_SETUP_ALLOW_UNPINNED_VCS", raising=False)
    monkeypatch.setattr(install_manager, "_pip_allowed", lambda: True)
    monkeypatch.setattr(
        install_manager.subprocess,
        "run",
        lambda *_args, **_kwargs: types.SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    monkeypatch.setattr(install_manager, "_run_subprocess", lambda cmd: executed.append(cmd))

    install_manager._ensure_requirement(install_manager.PipRequirement(package=requirement))

    assert executed
    assert executed[0][-1] == requirement


def test_install_plan_accepts_kitten_tts():
    plan = InstallPlan(tts=[TTSInstall(engine='kitten_tts', variants=['nano'])])

    assert plan.tts[0].engine == 'kitten_tts'
    assert plan.tts[0].variants == ['nano']


def test_install_plan_accepts_omnivoice():
    plan = InstallPlan(tts=[TTSInstall(engine='omnivoice')])

    assert plan.tts[0].engine == 'omnivoice'
    assert plan.tts[0].variants == []


def test_kitten_tts_dependencies_trigger_pip_install(monkeypatch):

    plan = {
        'stt': [],
        'tts': [{'engine': 'kitten_tts', 'variants': ['nano']}],
        'embeddings': {'huggingface': [], 'custom': [], 'onnx': []},
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        monkeypatch.setenv('TLDW_INSTALL_STATE_DIR', tmpdir)
        monkeypatch.delenv('TLDW_SETUP_SKIP_PIP', raising=False)
        monkeypatch.setenv('TLDW_SETUP_SKIP_DOWNLOADS', '1')

        commands = []

        original_find_spec = importlib.util.find_spec

        def fake_find_spec(name):
            if name == 'phonemizer':
                return object()
            if name in {'espeakng_loader', 'huggingface_hub'}:
                return None
            return original_find_spec(name)

        monkeypatch.setattr(importlib.util, 'find_spec', fake_find_spec)
        monkeypatch.setattr(install_manager, '_install_kitten_tts', lambda _variants: None, raising=False)

        def fake_subprocess(cmd, check=False, capture_output=True, text=True):  # noqa: ARG001
            commands.append(cmd)
            return

        monkeypatch.setattr(install_manager, '_run_subprocess', fake_subprocess)

        install_manager.execute_install_plan(plan)

        assert commands, "Expected pip install commands for KittenTTS dependencies"
        flattened = ' '.join(' '.join(cmd) for cmd in commands)
        assert 'phonemizer-fork' in flattened
        assert 'espeakng_loader' in flattened


def test_install_kitten_tts_rejects_unknown_variants(monkeypatch):
    monkeypatch.setattr(install_manager, "_ensure_downloads_allowed", lambda _label: None)
    monkeypatch.setattr(
        install_manager,
        "_resolve_kitten_tts_prefetch_settings",
        lambda: {"cache_dir": "cache/kitten_tts", "revision": None},
        raising=False,
    )

    fake_module = types.SimpleNamespace(
        download_model_assets=lambda *_args, **_kwargs: pytest.fail("unknown variants should fail before downloads")
    )
    monkeypatch.setitem(
        sys.modules,
        "tldw_Server_API.app.core.TTS.vendors.kittentts_compat",
        fake_module,
    )

    with pytest.raises(ValueError, match="Unsupported KittenTTS variants: custom"):
        install_manager._install_kitten_tts(["custom"])


def test_cuda_available_requires_successful_nvidia_probe(monkeypatch):
    monkeypatch.delenv("TLDW_SETUP_FORCE_CPU", raising=False)
    monkeypatch.delenv("TLDW_SETUP_FORCE_GPU", raising=False)
    monkeypatch.setenv("CUDA_HOME", "/opt/cuda")
    monkeypatch.setattr(install_manager.shutil, "which", lambda _name: None)

    def fake_run(*_args, **_kwargs):
        raise AssertionError("nvidia-smi probe should not run when it is unavailable")

    monkeypatch.setattr(install_manager.subprocess, "run", fake_run)

    assert install_manager._cuda_available() is False


def test_cuda_available_accepts_verified_nvidia_smi(monkeypatch):
    monkeypatch.delenv("TLDW_SETUP_FORCE_CPU", raising=False)
    monkeypatch.delenv("TLDW_SETUP_FORCE_GPU", raising=False)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setattr(install_manager.shutil, "which", lambda _name: "/usr/bin/nvidia-smi")

    def fake_run(cmd, check, capture_output, text, timeout):  # noqa: ARG001
        assert cmd == ["/usr/bin/nvidia-smi", "-L"]
        assert timeout == 3
        return types.SimpleNamespace(returncode=0, stdout="GPU 0: Test GPU\n", stderr="")

    monkeypatch.setattr(install_manager.subprocess, "run", fake_run)

    assert install_manager._cuda_available() is True


@pytest.mark.parametrize(("cpu", "gpu", "expected"), [("1", "0", False), ("0", "1", True), ("1", "1", False)])
def test_cuda_package_overrides_do_not_need_an_inventory_probe(monkeypatch, cpu, gpu, expected):
    monkeypatch.setenv("TLDW_SETUP_FORCE_CPU", cpu)
    monkeypatch.setenv("TLDW_SETUP_FORCE_GPU", gpu)

    def unexpected_probe(_name):
        pytest.fail("forced package selection should not inspect the device inventory")

    monkeypatch.setattr(install_manager.shutil, "which", unexpected_probe)
    assert install_manager.cuda_available() is expected


def test_install_kitten_tts_prefetch_uses_configured_cache_dir(monkeypatch):
    monkeypatch.setattr(install_manager, "_ensure_downloads_allowed", lambda _label: None)
    monkeypatch.setattr(
        install_manager,
        "_resolve_kitten_tts_prefetch_settings",
        lambda: {"cache_dir": "cache/kitten_tts", "revision": None},
        raising=False,
    )

    download_calls: list[tuple[str, str | None, bool, str | None]] = []

    fake_module = types.SimpleNamespace(
        download_model_assets=lambda repo_id, *, cache_dir=None, auto_download=True, revision=None: download_calls.append(
            (repo_id, cache_dir, auto_download, revision)
        )
    )
    monkeypatch.setitem(
        sys.modules,
        "tldw_Server_API.app.core.TTS.vendors.kittentts_compat",
        fake_module,
    )

    install_manager._install_kitten_tts(["nano"])

    assert download_calls == [
        ("KittenML/kitten-tts-nano-0.8", "cache/kitten_tts", True, None)
    ]


def _patch_omnivoice_sidecar_installer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    config_patched: bool,
) -> list[tuple[str, object]]:
    from Helper_Scripts.TTS_Installers import install_tts_omnivoice_sidecar as installer

    calls: list[tuple[str, object]] = []
    source_checkout = tmp_path / "OmniVoice"
    model_path = tmp_path / "models" / "OmniVoice"
    model_path.mkdir(parents=True)
    monkeypatch.setenv("TLDW_OMNIVOICE_MODEL_PATH", str(model_path))

    monkeypatch.setattr(
        installer,
        "resolve_source_checkout",
        lambda repo_root=None: calls.append(("resolve_source_checkout", repo_root)) or source_checkout,
        raising=True,
    )
    monkeypatch.setattr(
        installer,
        "build_runtime_layout",
        lambda runtime_base, repo_root=None: calls.append(("build_runtime_layout", runtime_base)) or types.SimpleNamespace(
            runtime_base=Path(runtime_base),
            venv_dir=Path(runtime_base) / ".venv",
            runtime_dir=Path(runtime_base) / "runtime",
            logs_dir=Path(runtime_base) / "logs",
            interpreter_path=Path(runtime_base) / ".venv" / "bin" / "python",
        ),
        raising=True,
    )
    monkeypatch.setattr(
        installer,
        "create_runtime_layout",
        lambda layout: calls.append(("create_runtime_layout", layout.runtime_base)),
        raising=True,
    )
    monkeypatch.setattr(
        installer,
        "clone_repository",
        lambda repo_url, source_dir: calls.append(("clone_repository", repo_url, source_dir)),
        raising=True,
    )
    monkeypatch.setattr(
        installer,
        "validate_source_checkout",
        lambda source_dir: calls.append(("validate_source_checkout", source_dir)),
        raising=True,
    )
    monkeypatch.setattr(
        installer,
        "create_virtualenv",
        lambda venv_dir: calls.append(("create_virtualenv", venv_dir)),
        raising=True,
    )
    monkeypatch.setattr(
        installer,
        "install_sidecar_runtime",
        lambda *, interpreter_path, repo_root, source_checkout: calls.append(
            ("install_sidecar_runtime", interpreter_path, repo_root, source_checkout)
        ),
        raising=True,
    )
    monkeypatch.setattr(
        installer,
        "validate_runtime_layout",
        lambda layout: calls.append(("validate_runtime_layout", layout.runtime_base)) or [],
        raising=True,
    )
    monkeypatch.setattr(
        installer,
        "validate_local_model_path",
        lambda path: calls.append(("validate_local_model_path", path)) or path,
        raising=True,
    )
    monkeypatch.setattr(
        installer,
        "patch_tts_config",
        lambda **kwargs: calls.append(("patch_tts_config", kwargs["config_path"], kwargs["model_path"])) or config_patched,
        raising=True,
    )

    return calls


def test_omnivoice_install_routes_to_sidecar_installer(monkeypatch, tmp_path):
    calls = _patch_omnivoice_sidecar_installer(
        monkeypatch,
        tmp_path,
        config_patched=True,
    )

    install_manager._install_omnivoice()

    assert [entry[0] for entry in calls] == [
        "validate_local_model_path",
        "resolve_source_checkout",
        "build_runtime_layout",
        "create_runtime_layout",
        "clone_repository",
        "validate_source_checkout",
        "create_virtualenv",
        "install_sidecar_runtime",
        "validate_runtime_layout",
        "patch_tts_config",
    ]
    patch_call = calls[-1]
    assert patch_call[0] == "patch_tts_config"
    assert patch_call[2] == tmp_path / "models" / "OmniVoice"


def test_omnivoice_install_fails_when_config_patch_does_not_update_provider(
    monkeypatch,
    tmp_path,
):
    calls = _patch_omnivoice_sidecar_installer(
        monkeypatch,
        tmp_path,
        config_patched=False,
    )

    with pytest.raises(RuntimeError, match="provider configuration could not be updated"):
        install_manager._install_omnivoice()

    assert [entry[0] for entry in calls][-1] == "patch_tts_config"


def test_omnivoice_install_normalizes_config_patch_system_exit(monkeypatch, tmp_path):
    calls = _patch_omnivoice_sidecar_installer(
        monkeypatch,
        tmp_path,
        config_patched=True,
    )

    def _raise_patch_error(**kwargs):  # noqa: ARG001
        calls.append(("patch_tts_config", kwargs["config_path"], kwargs["model_path"]))
        raise SystemExit("unsafe config path")

    from Helper_Scripts.TTS_Installers import install_tts_omnivoice_sidecar as installer

    monkeypatch.setattr(installer, "patch_tts_config", _raise_patch_error, raising=True)

    with pytest.raises(RuntimeError, match="unsafe config path"):
        install_manager._install_omnivoice()

    assert [entry[0] for entry in calls][-1] == "patch_tts_config"


@pytest.mark.parametrize(
    ("failing_step", "error_text"),
    [
        ("clone_repository", "git clone failed"),
        ("validate_source_checkout", "Incomplete OmniVoice checkout"),
        ("create_virtualenv", "failed interpreter at .venv"),
    ],
)
def test_omnivoice_install_normalizes_provisioning_system_exit(
    monkeypatch,
    tmp_path,
    failing_step,
    error_text,
):
    calls = _patch_omnivoice_sidecar_installer(
        monkeypatch,
        tmp_path,
        config_patched=True,
    )

    def _raise_system_exit(*_args, **_kwargs):
        calls.append((failing_step,))
        raise SystemExit(error_text)

    from Helper_Scripts.TTS_Installers import install_tts_omnivoice_sidecar as installer

    monkeypatch.setattr(installer, failing_step, _raise_system_exit, raising=True)

    with pytest.raises(RuntimeError, match=error_text):
        install_manager._install_omnivoice()

    assert [entry[0] for entry in calls][-1] == failing_step


def test_omnivoice_install_requires_explicit_model_path(monkeypatch):
    monkeypatch.setattr(install_manager, "_ensure_downloads_allowed", lambda _label: None, raising=True)
    monkeypatch.delenv("TLDW_OMNIVOICE_MODEL_PATH", raising=False)

    with pytest.raises(RuntimeError, match="TLDW_OMNIVOICE_MODEL_PATH"):
        install_manager._install_omnivoice()


def test_omnivoice_install_rejects_invalid_model_path(monkeypatch, tmp_path):
    from Helper_Scripts.TTS_Installers import install_tts_omnivoice_sidecar as installer

    missing_model_path = tmp_path / "missing"

    monkeypatch.setattr(install_manager, "_ensure_downloads_allowed", lambda _label: None, raising=True)
    monkeypatch.setenv("TLDW_OMNIVOICE_MODEL_PATH", str(missing_model_path))
    monkeypatch.setattr(
        installer,
        "resolve_source_checkout",
        lambda repo_root=None: pytest.fail("source checkout should not resolve for invalid model path"),
        raising=True,
    )

    with pytest.raises(RuntimeError, match="OmniVoice model path"):
        install_manager._install_omnivoice()


def test_omnivoice_install_checks_download_policy_before_running_installer(monkeypatch):
    calls: list[tuple[str, object]] = []

    def _blocked(label):
        calls.append(("ensure_downloads_allowed", label))
        raise install_manager.DownloadBlockedError("downloads blocked for test")

    monkeypatch.setattr(install_manager, "_ensure_downloads_allowed", _blocked, raising=True)

    with pytest.raises(install_manager.DownloadBlockedError, match="downloads blocked for test"):
        install_manager._install_omnivoice()

    assert calls == [("ensure_downloads_allowed", "OmniVoice sidecar runtime")]


@pytest.fixture
def installer_inventory():
    from Helper_Scripts.ci.outbound_inventory import Inventory

    root = Path(__file__).resolve().parents[3]
    return Inventory.load(root / "Helper_Scripts/ci/outbound_inventory.json")


def _capture_package_install_commands(monkeypatch, *, fallback_to_uv=False):
    """Record install argv and treat the pip version command as a local fixture."""
    commands = []

    def probe(command, **_kwargs):
        assert command == [sys.executable, "-m", "pip", "--version"]
        return types.SimpleNamespace(returncode=0)

    def record(command):
        commands.append(command)
        if fallback_to_uv and command[0] == sys.executable:
            raise SetupSubprocessError("fixture pip install failed")

    monkeypatch.setattr(install_manager.subprocess, "run", probe)
    monkeypatch.setattr(install_manager, "_run_subprocess", record)
    monkeypatch.setattr(install_manager.shutil, "which", lambda name: "/fixture/uv" if name == "uv" else None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    monkeypatch.delenv("TLDW_SETUP_SKIP_PIP", raising=False)
    monkeypatch.delenv("TLDW_SETUP_PIP_INDEX_URL", raising=False)
    return commands


@pytest.mark.parametrize(
    ("cuda", "fallback_to_uv", "onnx_asset"),
    [(False, False, "onnxruntime"), (True, True, "onnxruntime-gpu")],
    ids=["cpu-python-pip", "cuda-uv-fallback"],
)
def test_kokoro_package_install_argv_matches_reviewed_inventory(
    monkeypatch, installer_inventory, cuda, fallback_to_uv, onnx_asset,
):
    commands = _capture_package_install_commands(monkeypatch, fallback_to_uv=fallback_to_uv)
    monkeypatch.setenv("TLDW_SETUP_PIP_INDEX_URL", "https://fixture-index.invalid/simple")
    monkeypatch.setattr(install_manager, "_cuda_available", lambda: cuda)
    requirements = install_manager.TTS_DEPENDENCIES["kokoro"]
    install_manager._install_requirement_list(requirements)

    assets = installer_inventory.capabilities["setup.python-packages"].assets
    expected = []
    for asset_id in ("kokoro", "kokoro-onnx", onnx_asset, "phonemizer", "espeak-phonemizer", "huggingface-hub"):
        argv = [assets[asset_id].identity.resource, "--index-url", "https://fixture-index.invalid/simple"]
        expected.append([sys.executable, "-m", "pip", "install", "--upgrade", "--no-input", *argv])
        if fallback_to_uv:
            expected.append(["/fixture/uv", "pip", "install", "--upgrade", *argv])
    assert commands == expected


@pytest.mark.parametrize(("backend", "asset_id"), [("higgs", "higgs-audio"), ("vibevoice", "vibevoice")])
def test_installer_vcs_argv_matches_reviewed_source_when_enabled(monkeypatch, installer_inventory, backend, asset_id):
    commands = _capture_package_install_commands(monkeypatch)
    monkeypatch.delenv("TLDW_SETUP_ALLOW_UNPINNED_VCS", raising=False)
    requirement, = (item for item in install_manager.TTS_DEPENDENCIES[backend] if item.package.startswith("git+"))

    with pytest.raises(install_manager.PipInstallBlockedError, match="Unpinned VCS"):
        install_manager._ensure_requirement(requirement)
    assert commands == []

    monkeypatch.setenv("TLDW_SETUP_ALLOW_UNPINNED_VCS", "1")
    install_manager._ensure_requirement(requirement)
    asset = installer_inventory.capabilities["setup.python-packages"].assets[asset_id]
    assert commands == [[sys.executable, "-m", "pip", "install", "--upgrade", "--no-input", asset.identity.resource]]


def test_omnivoice_sidecar_argv_matches_reviewed_inventory(monkeypatch, tmp_path, installer_inventory):
    from Helper_Scripts.TTS_Installers import install_tts_omnivoice_sidecar as installer

    checkout = tmp_path / "sources" / "checkout"
    interpreter = tmp_path / "venv/bin/python"
    commands = []

    def record(command, *, cwd=None):
        commands.append((command, cwd))

    monkeypatch.setattr(installer, "_run_checked_command", record)
    monkeypatch.setattr(installer.shutil, "which", lambda name: "/fixture/git" if name == "git" else None)
    installer.clone_repository(installer.DEFAULT_REPO_URL, checkout)
    assert checkout.parent.is_dir()
    checkout.mkdir()  # Represents the checkout created by the mocked git command.
    installer.install_sidecar_runtime(interpreter_path=interpreter, repo_root=tmp_path, source_checkout=checkout)

    assets = installer_inventory.capabilities["setup.omnivoice"].assets
    pip = [str(interpreter), "-m", "pip", "install"]
    assert commands == [
        (["/fixture/git", "clone", assets["omnivoice.repo"].identity.resource, str(checkout)], None),
        ([*pip, "--upgrade", assets["pip"].identity.resource], None),
        ([*pip, *(assets[key].identity.resource for key in ("fastapi", "uvicorn", "httpx", "pydantic", "loguru"))], None),
        ([*pip, "-e", str(checkout)], tmp_path),
    ]
