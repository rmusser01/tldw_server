"""Offline CLI checks using disposable Python environments with no pip or model weights."""

import os
import venv
from pathlib import Path

import pytest
import yaml
from Helper_Scripts.TTS_Installers import install_tts_omnivoice_sidecar as installer

pytestmark = pytest.mark.unit
_CONFIG = "providers:\n  omnivoice:\n    enabled: false\n"


def _stage(venv_dir: Path, *, with_pip_stub: bool = True) -> Path:
    """Build an isolated interpreter and stand-ins for the sidecar dependencies."""
    venv.EnvBuilder(with_pip=False, symlinks=os.name != "nt").create(venv_dir)
    packages = next(venv_dir.glob("[Ll]ib/**/site-packages"))
    deps = ("fastapi", "uvicorn", "httpx", "pydantic", "loguru", "pip") if with_pip_stub else (
        "fastapi",
        "uvicorn",
        "httpx",
        "pydantic",
        "loguru",
    )
    for name in deps:
        (packages / f"{name}.py").touch()
    module = packages / "omnivoice.py"
    module.write_text("class OmniVoice:\n    def from_pretrained(self): raise AssertionError('model load')\n")
    return module


@pytest.fixture
def runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Never use real configuration, git or package installation."""
    monkeypatch.setattr(installer, "resolve_repo_root", lambda: tmp_path)
    monkeypatch.setattr(installer.shutil, "which", lambda name: "/fixture/git")
    monkeypatch.setattr(installer, "_run_checked_command", lambda *a, **kw: pytest.fail("unexpected git/pip"))
    config = tmp_path / "tts.yaml"
    config.write_text(_CONFIG)
    source = tmp_path / "source"
    layout = installer.build_runtime_layout(tmp_path / "sidecar", repo_root=tmp_path)
    module = _stage(layout.venv_dir)
    args = [
        "--runtime-base",
        str(layout.runtime_base),
        "--source-dir",
        str(source),
        "--config-path",
        str(config),
        "--model-path",
        "future-model",
        "--skip-model-check",
        "--skip-install",
    ]
    return layout, config, source, module, args


@pytest.mark.parametrize("checkout", [True, False])
def test_ready_environment_needs_no_git(runtime, monkeypatch, checkout):
    layout, config, source, module, args = runtime
    monkeypatch.setattr(installer.shutil, "which", lambda name: None)
    if checkout:
        (source / "omnivoice").mkdir(parents=True)
        (source / "omnivoice/__init__.py").touch()
        (source / "pyproject.toml").touch()
    else:
        args.append("--skip-clone")
    assert installer.main(args) == 0
    assert yaml.safe_load(config.read_text())["providers"]["omnivoice"]["enabled"]
    assert module.is_file()
    assert layout.interpreter_path.is_file()


def test_clone_still_requires_git(runtime, monkeypatch):
    _, config, _, _, args = runtime
    monkeypatch.setattr(installer.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="git"):
        installer.main(args)
    assert config.read_text() == _CONFIG


@pytest.mark.parametrize("fault", ["absent", "broken", "incompatible", "dependency", "interpreter", "checkout"])
def test_incomplete_runtime_never_enables_provider(runtime, fault, monkeypatch):
    layout, config, source, module, args = runtime
    if fault == "absent":
        module.unlink()
        monkeypatch.setenv("PYTHONPATH", str(config.parent))
        (config.parent / "omnivoice.py").write_text("class OmniVoice:\n    from_pretrained = int\n")
    elif fault == "broken":
        module.write_text("raise ImportError('incomplete')\n")
    elif fault == "incompatible":
        module.write_text("class OmniVoice: pass\n")
    elif fault == "dependency":
        (module.parent / "uvicorn.py").unlink()
    elif fault == "interpreter":
        layout.interpreter_path.unlink()
    else:
        source.mkdir()
        (source / "preserve").touch()
    with pytest.raises(SystemExit):
        installer.main([*args, "--skip-clone"])
    assert config.read_text() == _CONFIG
    if fault == "checkout":
        assert (source / "preserve").exists()


def test_explicit_recreation_keeps_previous_files_and_restores_on_failure(runtime, monkeypatch):
    layout, config, source, module, args = runtime
    args.remove("--skip-install")
    (source / "omnivoice").mkdir(parents=True)
    (source / "omnivoice/__init__.py").touch()
    (source / "pyproject.toml").touch()
    marker = layout.venv_dir / "old"
    marker.touch()
    args.append("--recreate-venv")
    original_create = venv.EnvBuilder.create

    def rebuild(builder, target):
        original_create(venv.EnvBuilder(with_pip=False, symlinks=os.name != "nt"), target)

    with monkeypatch.context() as m:
        m.setattr(venv.EnvBuilder, "create", rebuild)
        m.setattr(installer, "install_sidecar_runtime", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("pip fail")))
        with pytest.raises(RuntimeError, match="pip fail"):
            installer.main(args)
    assert marker.exists() and module.exists()
    assert config.read_text() == _CONFIG

    def stub_install(*, interpreter_path, repo_root, source_checkout):
        packages = next(layout.venv_dir.glob("[Ll]ib/**/site-packages"))
        for name in ("fastapi", "uvicorn", "httpx", "pydantic", "loguru", "pip"):
            (packages / f"{name}.py").touch()
        (packages / "omnivoice.py").write_text("class OmniVoice:\n    from_pretrained = int\n")

    monkeypatch.setattr(venv.EnvBuilder, "create", rebuild)
    monkeypatch.setattr(installer, "install_sidecar_runtime", stub_install)
    assert installer.main(args) == 0
    assert not marker.exists()
    assert len(list(layout.runtime_base.rglob("old"))) == 1
    assert yaml.safe_load(config.read_text())["providers"]["omnivoice"]["enabled"]


def test_recreate_with_skip_install_fails_fast_without_moving_venv(runtime, monkeypatch):
    layout, config, _, module, args = runtime
    clone_called = False

    def _fail_clone(*_a, **_kw):
        nonlocal clone_called
        clone_called = True
        pytest.fail("clone_repository should not run for --recreate-venv --skip-install")

    monkeypatch.setattr(installer, "clone_repository", _fail_clone)
    with pytest.raises(SystemExit, match="cannot be combined with --skip-install"):
        installer.main([*args, "--recreate-venv"])
    assert not clone_called
    assert module.exists()
    assert not list(layout.runtime_base.glob(".omnivoice-backup-*"))
    assert config.read_text() == _CONFIG


def test_recreate_handles_corrupted_non_utf8_pyvenv_cfg(runtime):
    layout, config, source, _, args = runtime
    args.remove("--skip-install")
    (source / "omnivoice").mkdir(parents=True)
    (source / "omnivoice/__init__.py").touch()
    (source / "pyproject.toml").touch()
    (layout.venv_dir / "pyvenv.cfg").write_bytes(b"\xff\xfe\x00invalid")
    with pytest.raises(SystemExit, match="unrecognized"):
        installer.main([*args, "--recreate-venv"])
    assert config.read_text() == _CONFIG


def test_install_rejects_existing_venv_missing_pip(runtime):
    layout, config, source, module, args = runtime
    args.remove("--skip-install")
    (source / "omnivoice").mkdir(parents=True)
    (source / "omnivoice/__init__.py").touch()
    (source / "pyproject.toml").touch()
    (module.parent / "pip.py").unlink()
    with pytest.raises(SystemExit, match="interpreter or pip.*--recreate-venv"):
        installer.main(args)
    assert config.read_text() == _CONFIG


def test_create_virtualenv_missing_pyvenv_cfg_gives_manual_removal_guidance(tmp_path):
    broken_dir = tmp_path / ".venv"
    broken_dir.mkdir()
    with pytest.raises(SystemExit, match="Repair or remove the directory manually"):
        installer.create_virtualenv(broken_dir)


def test_preserve_virtualenv_cleans_backup_on_initial_rename_error_and_preserves_original_error_on_rollback_failure(
    runtime, monkeypatch
):
    layout, _, _, _, _ = runtime
    orig_rename = Path.rename

    def _fail_first_rename(self: Path, target: Path):
        if self == layout.venv_dir:
            raise OSError("locked by process")
        return orig_rename(self, target)

    with monkeypatch.context() as m:
        m.setattr(Path, "rename", _fail_first_rename)
        with pytest.raises(OSError, match="locked by process"):
            with installer._preserve_virtualenv(layout.venv_dir, recreate=True):
                pass
    assert not list(layout.runtime_base.glob(".omnivoice-backup-*"))

    def _fail_restore_rename(self: Path, target: Path):
        if target == layout.venv_dir:
            raise OSError("restore denied")
        return orig_rename(self, target)

    with monkeypatch.context() as m:
        m.setattr(Path, "rename", _fail_restore_rename)
        with pytest.raises(RuntimeError, match="original provisioning error"):
            with installer._preserve_virtualenv(layout.venv_dir, recreate=True):
                raise RuntimeError("original provisioning error")


def test_supervisor_normalizes_out_of_repo_relative_python_path(runtime, tmp_path):
    from tldw_Server_API.app.core.TTS.adapters.omnivoice_sidecar_supervisor import OmniVoiceSidecarSupervisor

    layout, _, _, _, _ = runtime
    nested_repo = tmp_path / "repo"
    nested_repo.mkdir()
    rel = os.path.relpath(layout.interpreter_path, nested_repo)
    supervisor = OmniVoiceSidecarSupervisor(provider_config={"extra_params": {"python_path": rel}}, repo_root=nested_repo)
    resolved = supervisor._resolve_interpreter()
    assert ".." not in Path(resolved).parts
    assert Path(resolved) == layout.interpreter_path


@pytest.mark.parametrize("linked", [False, True])
def test_recreate_refuses_unrelated_directory_or_link(runtime, linked):
    layout, config, source, _, args = runtime
    args.remove("--skip-install")
    (source / "omnivoice").mkdir(parents=True)
    (source / "omnivoice/__init__.py").touch()
    (source / "pyproject.toml").touch()
    original = layout.runtime_base / "original"
    layout.venv_dir.rename(original)
    if linked:
        layout.venv_dir.symlink_to(original, target_is_directory=True)
    else:
        layout.venv_dir.mkdir()
        (layout.venv_dir / "unrelated").touch()
    with pytest.raises(SystemExit):
        installer.main([*args, "--recreate-venv"])
    assert config.read_text() == _CONFIG
    assert (original / "pyvenv.cfg").is_file()
    assert layout.venv_dir.is_symlink() if linked else (layout.venv_dir / "unrelated").exists()


def test_supervisor_uses_same_venv_interpreter_as_installer(runtime):
    from tldw_Server_API.app.core.TTS.adapters.omnivoice_sidecar_supervisor import OmniVoiceSidecarSupervisor

    layout, config, _, _, args = runtime
    installer.main([*args, "--skip-clone"])
    provider = yaml.safe_load(config.read_text())["providers"]["omnivoice"]
    supervisor = OmniVoiceSidecarSupervisor(provider_config=provider, repo_root=config.parent)
    assert Path(supervisor._resolve_interpreter()) == layout.interpreter_path


def test_default_install_reuses_interpreter_and_rechecks_imports_after_install(runtime, monkeypatch):
    layout, config, source, module, args = runtime
    args.remove("--skip-install")
    monkeypatch.setattr(installer.shutil, "which", lambda name: None)
    (source / "src/omnivoice").mkdir(parents=True)
    (source / "src/omnivoice/__init__.py").touch()
    (source / "setup.py").touch()
    marker = layout.venv_dir / "preserved"
    marker.touch()
    module.unlink()
    monkeypatch.setattr(installer, "install_sidecar_runtime", lambda **kwargs: None)
    with pytest.raises(SystemExit, match="imports"):
        installer.main(args)
    assert config.read_text() == _CONFIG

    def repair(**kwargs):
        module.write_text("class OmniVoice:\n    from_pretrained = int\n")

    monkeypatch.setattr(installer, "install_sidecar_runtime", repair)
    assert installer.main(args) == 0
    assert marker.exists()


def test_incomplete_interpreter_cannot_run_install_commands(runtime):
    layout, config, source, _, args = runtime
    args.remove("--skip-install")
    (source / "omnivoice").mkdir(parents=True)
    (source / "omnivoice/__init__.py").touch()
    (source / "setup.py").touch()
    layout.interpreter_path.unlink()
    with pytest.raises(SystemExit, match="interpreter"):
        installer.main(args)
    assert config.read_text() == _CONFIG


def test_recreate_refuses_linked_runtime_root_before_writing_to_it(runtime, monkeypatch):
    layout, config, _, _, args = runtime
    args.remove("--skip-install")
    original = layout.runtime_base.rename(layout.runtime_base.with_name("other-runtime"))
    layout.runtime_base.symlink_to(original, target_is_directory=True)
    monkeypatch.setattr(installer, "clone_repository", lambda *_a, **_kw: pytest.fail("should not clone"))
    monkeypatch.setattr(installer, "create_virtualenv", _stage)
    with pytest.raises(SystemExit, match="linked"):
        installer.main([*args, "--recreate-venv"])
    assert not (original / "logs").exists()
    assert config.read_text() == _CONFIG
