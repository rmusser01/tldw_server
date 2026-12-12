"""Exercise the host and container first-run tools against isolated synthetic configuration."""

import os
import re
import shutil
import sqlite3
import stat
import subprocess  # nosec B404
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tldw_Server_API.app.core.AuthNZ.api_key_crypto import parse_api_key
from tldw_Server_API.app.core.AuthNZ.settings import Settings

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Docker bootstrap uses a POSIX shell and file modes")

ROOT = Path(__file__).resolve().parents[3]
HELPER = ROOT / "Helper_Scripts/docker_prepare_env.sh"
ENTRYPOINT = ROOT / "Dockerfiles/entrypoints/tldw-app-first-run.sh"


def _tools(tmp_path, generation):
    """Expose normal shell tools plus exactly one key generation environment."""
    bin_dir = tmp_path / f"bin-{generation}"
    bin_dir.mkdir()
    for name in (
        "bash",
        "awk",
        "dirname",
        "basename",
        "mkdir",
        "mktemp",
        "cp",
        "mv",
        "rm",
        "cat",
        "tr",
        "chmod",
        "sleep",
        "flock",
        "perl",
    ):
        if executable := shutil.which(name):
            (bin_dir / name).symlink_to(executable)
    if generation == "python":
        (bin_dir / "python3").symlink_to(sys.executable)
    else:
        (bin_dir / "openssl").symlink_to(shutil.which("openssl") or pytest.skip("OpenSSL unavailable"))
    return {"PATH": str(bin_dir), "HOME": str(tmp_path), "LC_ALL": "C"}


def _command(env_file, template):
    return [shutil.which("bash"), str(HELPER), str(env_file), str(template)]


def _run(command, env, cwd):
    return subprocess.run(  # nosec B603
        command, cwd=cwd, env=env, capture_output=True, text=True, timeout=20, umask=0
    )


def _value(path, name):
    return next(line.split("=", 1)[1] for line in path.read_text().splitlines() if line.startswith(name + "="))


def _production_accepts(key, monkeypatch):
    monkeypatch.setenv("TLDW_PRODUCTION", "true")
    monkeypatch.delenv("TLDW_ALLOW_LEGACY_SINGLE_USER_KEY", raising=False)
    assert re.fullmatch(r"tldw_[a-f0-9]{12}\.[A-Za-z0-9_-]{43}", key)
    assert parse_api_key(key) is not None
    # Exercise the actual production validator in isolation from unrelated auth settings.
    settings = Settings.model_construct(AUTH_MODE="single_user", SINGLE_USER_API_KEY=key)
    settings._validate_api_key()


@pytest.mark.parametrize("generation", ["python", "openssl"])
@pytest.mark.parametrize("source", ["missing", "template", "existing"])
def test_real_host_helper_publishes_private_canonical_key(tmp_path, monkeypatch, generation, source):
    env = _tools(tmp_path, generation)
    dest, template = tmp_path / "app.env", tmp_path / "template"
    fixture = "# keep this comment\nOTHER_SETTING=some fixture text\nSINGLE_USER_API_KEY=CHANGE_ME_TO_SECURE_API_KEY\n"
    if source != "missing":
        original = dest if source == "existing" else template
        original.write_text(fixture)
        original.chmod(0o600)
    command = _command(dest, template)
    result = _run(command, env, tmp_path)
    assert result.returncode == 0, result.stderr
    key = _value(dest, "SINGLE_USER_API_KEY")
    _production_accepts(key, monkeypatch)
    assert dest.stat().st_mode & 0o777 == 0o600
    assert key not in result.stdout + result.stderr
    assert _value(dest, "AUTH_MODE") == "single_user"
    assert _value(dest, "DATABASE_URL") == "sqlite:///./Databases/users.db"
    if source != "missing":
        assert dest.read_text().startswith("# keep this comment\nOTHER_SETTING=some fixture text\n")
    contents = dest.read_bytes()
    repeated = _run(command, env, tmp_path)
    assert repeated.returncode == 0 and dest.read_bytes() == contents
    assert key not in repeated.stdout + repeated.stderr


@pytest.mark.parametrize("allowed", [False, True])
def test_existing_legacy_key_retained_in_production(tmp_path, allowed):
    env = _tools(tmp_path, "python")
    dest, template = tmp_path / "app.env", tmp_path / "missing"
    legacy = "synthetic-existing-operator-credential"
    dest.write_text(
        f"AUTH_MODE=single_user\nSINGLE_USER_API_KEY={legacy}\nDATABASE_URL=synthetic\n"
        f"TLDW_PRODUCTION=true\nTLDW_ALLOW_LEGACY_SINGLE_USER_KEY={'true' if allowed else 'false'}\n"
    )
    original = dest.read_bytes()
    result = _run(_command(dest, template), env, tmp_path)
    assert (result.returncode == 0) is allowed
    assert dest.read_bytes() == original
    assert "legacy" in (result.stdout + result.stderr).lower()
    assert legacy not in result.stdout + result.stderr


def test_failed_atomic_publish_keeps_existing_env_and_cleans_stage(tmp_path):
    env = _tools(tmp_path, "python")
    dest = tmp_path / "live" / "app.env"
    dest.parent.mkdir()
    original = b"# keep this fixture\nSINGLE_USER_API_KEY=CHANGE_ME_TO_SECURE_API_KEY\n"
    dest.write_bytes(original)
    dest.chmod(0o600)
    mv = Path(env["PATH"]) / "mv"
    mv.unlink()
    mv.write_text("#!/bin/sh\nexit 19\n")
    mv.chmod(0o700)
    result = _run(_command(dest, tmp_path / "missing"), env, tmp_path)
    assert result.returncode != 0
    assert dest.read_bytes() == original and list(dest.parent.iterdir()) == [dest]


@pytest.mark.parametrize(("first_generator", "second_generator"), [("python", "openssl"), ("openssl", "python")])
def test_overlapping_helpers_publish_once_from_private_staging(tmp_path, first_generator, second_generator):
    env = _tools(tmp_path, first_generator)
    second_env = _tools(tmp_path, second_generator)
    dest = tmp_path / "live" / "app.env"
    dest.parent.mkdir()
    template, ready, release = (tmp_path / n for n in ("template", "ready", "release"))
    template.write_text("# fixture\nSINGLE_USER_API_KEY=CHANGE_ME_TO_SECURE_API_KEY\n")
    mv = Path(env["PATH"]) / "mv"
    original_mv = mv.resolve()
    mv.unlink()
    mv.write_text(
        '#!/bin/sh\nif mkdir "$GATE" 2>/dev/null; then\n'
        '  printf "%s" "$1" > "$READY"\n  while test ! -f "$RELEASE"; do sleep 0.05; done\n'
        'fi\nexec "$REAL_MV" "$@"\n'
    )
    mv.chmod(0o700)
    env.update(GATE=str(tmp_path / "gate"), READY=str(ready), RELEASE=str(release), REAL_MV=str(original_mv))
    command = _command(dest, template)
    options = {
        "cwd": tmp_path,
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "umask": 0,
    }
    with subprocess.Popen(command, **options) as first:  # nosec B603
        second = None
        try:
            deadline = time.monotonic() + 10
            while not ready.exists() and time.monotonic() < deadline and first.poll() is None:
                time.sleep(0.02)
            assert ready.is_file()
            stage = Path(ready.read_text())
            assert stage.parent == dest.parent and stat.S_IMODE(stage.stat().st_mode) == 0o600
            assert not dest.exists()
            staged_key = _value(stage, "SINGLE_USER_API_KEY")
            second = subprocess.Popen(command, **{**options, "env": second_env})  # nosec B603
            with pytest.raises(subprocess.TimeoutExpired):
                second.wait(timeout=0.3)
        finally:
            release.touch()
            first_output = first.communicate(timeout=10)
            if second:
                second_output = second.communicate(timeout=10)
    assert first.returncode == second.returncode == 0
    assert _value(dest, "SINGLE_USER_API_KEY") == staged_key
    assert staged_key not in "".join((*first_output, *second_output))
    assert list(dest.parent.iterdir()) == [dest]


def test_make_bootstrap_and_container_entrypoint_keep_production_key(tmp_path, monkeypatch):
    env_file, template = tmp_path / "app.env", tmp_path / "template"
    template.write_text("AUTH_MODE=single_user\n")
    clean = {"PATH": os.defpath, "HOME": str(tmp_path)}
    make = [
        shutil.which("make"),
        "quickstart-docker-bootstrap",
        f"TLDW_ENV_FILE={env_file}",
        f"TLDW_ENV_TEMPLATE={template}",
    ]
    result = _run(make, clean, ROOT)
    assert result.returncode == 0
    key = _value(env_file, "SINGLE_USER_API_KEY")
    _production_accepts(key, monkeypatch)
    for case in ("prepared", "fresh"):
        dest = env_file if case == "prepared" else tmp_path / "fresh.env"
        child_env = dict(
            clean,
            TLDW_ENV_FILE=str(dest),
            TLDW_AUTH_MARKER_DIR=str(tmp_path / "markers"),
            PYTHON_BIN=sys.executable,
            PYTHONPATH=str(ROOT),
            TLDW_RUN_AUTH_INIT_ON_START="0",
        )
        result = _run([shutil.which("sh"), str(ENTRYPOINT), "true"], child_env, tmp_path)
        assert result.returncode == 0, result.stderr
        persisted = _value(dest, "SINGLE_USER_API_KEY")
        _production_accepts(persisted, monkeypatch)
        assert persisted not in result.stdout + result.stderr
        if case == "prepared":
            assert persisted == key


def test_short_existing_entrypoint_value_is_never_rotated(tmp_path):
    dest = tmp_path / "app.env"
    existing = "retained-short"
    dest.write_text(f"AUTH_MODE=single_user\nSINGLE_USER_API_KEY={existing}\n")
    child_env = {
        "PATH": os.defpath,
        "HOME": str(tmp_path),
        "TLDW_ENV_FILE": str(dest),
        "PYTHON_BIN": sys.executable,
        "PYTHONPATH": str(ROOT),
        "TLDW_RUN_AUTH_INIT_ON_START": "0",
        "TLDW_AUTH_MARKER_DIR": str(tmp_path / "markers"),
    }
    result = _run([shutil.which("sh"), str(ENTRYPOINT), "true"], child_env, tmp_path)
    assert result.returncode != 0
    assert _value(dest, "SINGLE_USER_API_KEY") == existing
    assert existing not in result.stdout + result.stderr


def _container_start(install, volume, incoming=None, *, configured_env=None, production=False, allow_legacy=False):
    """Run the installed entrypoint and have the offline launcher fingerprint its actual process key."""
    install.mkdir(parents=True, exist_ok=True)
    volume.mkdir(parents=True, exist_ok=True)
    entrypoint = install / "tldw-app-first-run"
    shutil.copyfile(ENTRYPOINT, entrypoint)
    env_file = configured_env or volume / ".single-user.env"
    env = {
        "PATH": os.defpath,
        "HOME": str(install),
        "PYTHON_BIN": sys.executable,
        "PYTHONPATH": str(ROOT),
        "AUTH_MODE": "single_user",
        "TLDW_PRODUCTION": str(production).lower(),
        "TLDW_ALLOW_LEGACY_SINGLE_USER_KEY": str(allow_legacy).lower(),
        "TLDW_AUTH_MARKER_DIR": str(volume),
        "DATABASE_URL": f"sqlite:///{volume / 'users.db'}",
    }
    if configured_env is not None:
        env["TLDW_ENV_FILE"] = str(configured_env)
    if incoming is not None:
        env["SINGLE_USER_API_KEY"] = incoming
    launcher = (
        "import hashlib, os, pathlib; "
        "from dotenv import dotenv_values; "
        "assert dotenv_values(os.environ['TLDW_ENV_FILE'], interpolate=False)['SINGLE_USER_API_KEY'] "
        "== os.environ['SINGLE_USER_API_KEY']; "
        "pathlib.Path('launched').write_text(hashlib.sha256(os.environ['SINGLE_USER_API_KEY'].encode()).hexdigest())"
    )
    result = _run([shutil.which("sh"), str(entrypoint), sys.executable, "-c", launcher], env, install)
    if env_file.is_file():
        key = _value(env_file, "SINGLE_USER_API_KEY")
        if key and key in result.stdout + result.stderr:
            pytest.fail("entrypoint disclosed the configured credential")
    return result, env_file


@pytest.mark.parametrize("incoming", ["change-me", None], ids=["compose-placeholder", "unset"])
def test_single_user_key_survives_restart_recreation_and_rotation(tmp_path, incoming):
    install, volume = tmp_path / "original", tmp_path / "app-data"
    result, env_file = _container_start(install, volume, incoming)
    assert result.returncode == 0
    assert parse_api_key(_value(env_file, "SINGLE_USER_API_KEY")) is not None
    first = (install / "launched").read_text()
    with sqlite3.connect(volume / "users.db") as auth_state:
        auth_state.execute("CREATE TABLE fixture_owner (id INTEGER PRIMARY KEY)")
        auth_state.execute("INSERT INTO fixture_owner VALUES (1)")
    (volume / ".authnz_initialized_single_user").touch()
    assert _container_start(install, volume, incoming)[0].returncode == 0
    assert (install / "launched").read_text() == first

    # Only the mounted application state crosses the container boundary.
    restored_volume = tmp_path / "restored-data"
    shutil.copytree(volume, restored_volume)
    fresh = tmp_path / "recreated"
    assert _container_start(fresh, restored_volume, incoming)[0].returncode == 0
    assert (fresh / "launched").read_text() == first
    with sqlite3.connect(restored_volume / "users.db") as auth_state:
        assert auth_state.execute("SELECT id FROM fixture_owner").fetchone() == (1,)

    rotated = "tldw_123456789abc." + "a" * 43
    result, rotated_env = _container_start(fresh, restored_volume, rotated)
    assert result.returncode == 0
    assert _value(rotated_env, "SINGLE_USER_API_KEY") == rotated
    replacement = (fresh / "launched").read_text()
    assert replacement != first
    assert _container_start(install, restored_volume, "change-me")[0].returncode == 0
    assert (install / "launched").read_text() == replacement

    assert stat.S_IMODE(rotated_env.stat().st_mode) == 0o600
    assert _container_start(fresh, restored_volume, "too-short")[0].returncode != 0
    assert _container_start(fresh, restored_volume, "change-me")[0].returncode == 0
    assert (fresh / "launched").read_text() == replacement


def test_first_containers_share_one_bootstrap_env(tmp_path):
    volume = tmp_path / "app-data"
    installs = [tmp_path / str(i) for i in range(4)]
    with ThreadPoolExecutor(max_workers=len(installs)) as executor:
        futures = [executor.submit(_container_start, install, volume, "change-me") for install in installs]
        assert all(future.result()[0].returncode == 0 for future in futures)
    assert len({(install / "launched").read_text() for install in installs}) == 1


def test_rejected_production_rotation_preserves_durable_key(tmp_path):
    volume, install = tmp_path / "volume", tmp_path / "install"
    assert _container_start(install, volume, production=True)[0].returncode == 0
    expected = (install / "launched").read_text()
    attempt, _ = _container_start(install, volume, "long-legacy-key-without-production-opt-in", production=True)
    assert attempt.returncode != 0
    assert _container_start(tmp_path / "fresh", volume, "change-me", production=True)[0].returncode == 0
    assert (tmp_path / "fresh" / "launched").read_text() == expected
    accepted, _ = _container_start(
        install, volume, "long-legacy-key-with-production-opt-in", production=True, allow_legacy=True
    )
    assert accepted.returncode == 0
    assert (install / "launched").read_text() != expected



def test_mounted_env_retains_deliberate_operator_edits_and_accepts_overrides(tmp_path):
    import hashlib

    old = tmp_path / "operator" / ".env"
    old.parent.mkdir(parents=True)
    legacy = "synthetic-existing-operator-credential"
    old.write_text(f"AUTH_MODE=single_user\nSINGLE_USER_API_KEY={legacy}\n")
    migrated_volume = tmp_path / "legacy-data"
    assert _container_start(tmp_path / "first", migrated_volume, "change-me", configured_env=old)[0].returncode == 0
    assert (tmp_path / "first" / "launched").read_text() == hashlib.sha256(legacy.encode()).hexdigest()
    rotated = "synthetic-operator-rotated-credential"
    old.write_text(old.read_text().replace(legacy, rotated))
    fresh = tmp_path / "upgrade-recreated"
    assert _container_start(fresh, migrated_volume, "change-me", configured_env=old)[0].returncode == 0
    assert (fresh / "launched").read_text() == hashlib.sha256(rotated.encode()).hexdigest()
    assert not (migrated_volume / ".single-user.env").exists()


def test_host_preserves_existing_quoted_values_and_file_layout(tmp_path):
    env = _tools(tmp_path, "python")
    dest = tmp_path / "app.env"
    canonical = "tldw_0123456789ab.synthetic-canonical-fixture"
    original = (
        "# fixture comment\n\nexport AUTH_MODE = 'single_user'\n"
        f'SINGLE_USER_API_KEY="{canonical}"\nDATABASE_URL="fixture=with spaces"\n'
        "OTHER=literal # preserved without a trailing newline"
    )
    dest.write_text(original)
    dest.chmod(0o644)
    result = _run(_command(dest, tmp_path / "missing"), env, tmp_path)
    assert result.returncode == 0
    assert dest.read_text() == original and stat.S_IMODE(dest.stat().st_mode) == 0o600
    assert canonical not in result.stdout + result.stderr


@pytest.mark.parametrize(
    ("runtime", "legacy_allowed", "key", "ok"),
    [
        ("development", "", "legacy-development-value", True),
        ("LIVE", "YES", "legacy-long-enough-for-production", True),
        ("Production", "true", "short-legacy-12345", False),
    ],
)
def test_host_respects_runtime_legacy_key_policy(tmp_path, runtime, legacy_allowed, key, ok):
    env = _tools(tmp_path, "python")
    env.update(APP_ENV=runtime, TLDW_ALLOW_LEGACY_SINGLE_USER_KEY=legacy_allowed)
    dest = tmp_path / "app.env"
    dest.write_text(f"SINGLE_USER_API_KEY={key}\n")
    result = _run(_command(dest, tmp_path / "missing"), env, tmp_path)
    assert (result.returncode == 0) is ok
    assert _value(dest, "SINGLE_USER_API_KEY") == key
    assert key not in result.stdout + result.stderr


@pytest.mark.parametrize("quote", ["", "'", '"'])
@pytest.mark.parametrize("value", ["canonical", "placeholder"])
def test_commented_auth_assignments_match_dotenv_at_host_and_entrypoint(tmp_path, monkeypatch, quote, value):
    from dotenv import dotenv_values

    canonical = "tldw_0123456789ab.fixture-existing-canonical-value"
    configured = canonical if value == "canonical" else "CHANGE_ME_TO_SECURE_API_KEY"
    auth_line = (
        "AUTH_MODE=single_user"
        if value == "canonical"
        else f"AUTH_MODE={quote}single_user{quote}  # mode chosen by operator"
    )
    key_line = f'SINGLE_USER_API_KEY={quote}{configured}{quote}  # operator\'s "quoted note"'
    retained_line = "OTHER_SETTING=arbitrary # keep unrelated text"
    source = f"{auth_line}\n{key_line}\nDATABASE_URL=existing\nTLDW_PRODUCTION=true\n{retained_line}\n"
    host, entry = tmp_path / "host.env", tmp_path / "entry.env"
    host.write_text(source)
    entry.write_text(source)
    original = dotenv_values(host, interpolate=False)
    assert original["SINGLE_USER_API_KEY"] == configured and original["AUTH_MODE"] == "single_user"
    result = _run(_command(host, tmp_path / "missing"), _tools(tmp_path, "python"), tmp_path)
    assert result.returncode == 0, result.stderr
    secret = dotenv_values(host, interpolate=False)["SINGLE_USER_API_KEY"]
    if value == "canonical":
        assert host.read_text() == source and secret == canonical
    else:
        _production_accepts(secret, monkeypatch)
        assert key_line.replace(configured, secret) in host.read_text()
    assert auth_line in host.read_text() and retained_line in host.read_text()
    assert secret not in result.stdout + result.stderr
    # The probe compares the process credential privately with the dotenv value.
    process_check = (
        "import os,sys; from dotenv import dotenv_values; "
        "from tldw_Server_API.app.core.AuthNZ.api_key_crypto import parse_api_key; "
        "stored=dotenv_values(os.environ['TLDW_ENV_FILE'],interpolate=False)['SINGLE_USER_API_KEY']; "
        "sys.exit(0 if os.environ['AUTH_MODE']=='single_user' and parse_api_key(stored) "
        "and os.environ['SINGLE_USER_API_KEY']==stored else 1)"
    )
    child = {
        "PATH": os.defpath,
        "HOME": str(tmp_path),
        "PYTHON_BIN": sys.executable,
        "TLDW_ENV_FILE": str(entry),
        "TLDW_RUN_AUTH_INIT_ON_START": "0",
        "TLDW_AUTH_MARKER_DIR": str(tmp_path / "markers"),
    }
    started = _run([shutil.which("sh"), str(ENTRYPOINT), sys.executable, "-c", process_check], child, ROOT)
    assert started.returncode == 0, started.stderr
    content = entry.read_text()
    assert auth_line in content and retained_line in content
    if value == "canonical":
        assert key_line in content
    assert dotenv_values(entry, interpolate=False)["SINGLE_USER_API_KEY"] not in started.stdout + started.stderr
