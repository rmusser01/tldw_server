"""Exercise both operator CLIs using disposable synthetic settings."""

import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest
from dotenv import dotenv_values

SCRIPTS = Path(__file__).resolve().parents[2] / "Config_Files"
REPO = SCRIPTS.parents[1]
LOCAL = ("kobold", "llama", "ooba", "tabby", "vllm", "ollama", "aphrodite")
pytestmark = pytest.mark.integration


def command_env(directory, overrides=None):
    env = {
        "PATH": os.defpath,
        "PYTHONPATH": os.pathsep.join([str(REPO), *filter(None, sys.path)]),
        "PYTHONDONTWRITEBYTECODE": "1",
        "TLDW_ENV_FILE": str(directory / ".env"),
        "TLDW_ENV_FILE_EXCLUSIVE": "true",
        "TLDW_CONFIG_FILE": str(directory / "config.txt"),
    }
    # Windows needs SystemRoot to initialize Winsock when asyncio imports _overlapped.
    system_root = os.environ.get("SystemRoot")
    if system_root and Path(system_root).is_dir():
        env["SystemRoot"] = system_root
    env.update(overrides or {})
    return env


@pytest.mark.parametrize("root_kind", ["directory", "missing", "file"])
def test_cli_env_preserves_only_valid_system_root(tmp_path, monkeypatch, root_kind):
    root = tmp_path / "Windows"
    if root_kind == "directory":
        root.mkdir()
    elif root_kind == "file":
        root.touch()
    monkeypatch.setenv("SystemRoot", str(root))
    monkeypatch.setenv("OPENAI_API_KEY", "parent-only-sentinel")

    env = command_env(tmp_path, {"AUTH_MODE": "single_user"})

    assert env.get("SystemRoot") == (str(root) if root_kind == "directory" else None)
    assert "OPENAI_API_KEY" not in env
    assert env["AUTH_MODE"] == "single_user"


def run_python(directory, args, *, stdin="", overrides=None):
    env = command_env(directory, overrides)
    return subprocess.run(
        [sys.executable, *args],
        cwd=directory,
        env=env,
        input=stdin,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=30,
    )


def cli(directory, command, *args, stdin="", overrides=None, fixed_time=False):
    # The focused script resolves its default config relative to itself.
    for script in SCRIPTS.glob("*.py"):
        shutil.copyfile(script, directory / script.name)
    argv = [f"migrate_{command}.py", *args]
    if fixed_time:
        freeze = """
import datetime, runpy, sys
class FixedDateTime(datetime.datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2020, 7, 8, 9, 10, 11, tzinfo=tz)
datetime.datetime = FixedDateTime
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        argv = ["-c", freeze, *argv]
    return run_python(directory, argv, stdin=stdin, overrides=overrides)


def assert_runtime(directory, expected, **overrides):
    script = """
import json, sys
from tldw_Server_API.app.core.config import load_and_log_configs
settings = load_and_log_configs()
for provider, expected in json.load(sys.stdin).items():
    assert settings[provider + '_api']['api_key'] == expected, provider
"""
    result = run_python(directory, ["-c", script], stdin=json.dumps(expected), overrides=overrides)
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("command", ["api_keys", "config"])
def test_copy_fills_blank_template_and_verifies_literal_keys(tmp_path, command):
    value = r"synthetic 90% # sample = one\\two's " + '"end"'
    src = tmp_path / "config.txt"
    src.write_text(f"[API]\nopenai_api_key = {value}\n", encoding="utf-8")
    original = src.read_bytes()
    env = tmp_path / ".env"
    template = "# operator\nexport OPENAI_API_KEY = '' # fill this\nOTHER='a # b'\n"
    env.write_text(template)
    (tmp_path / ".env.example").write_text("OPENAI_API_KEY=\n")
    result = cli(tmp_path, command)
    assert result.returncode == 0, result.stdout
    assert value not in result.stdout
    assert dotenv_values(env)["OPENAI_API_KEY"] == value
    assert "# operator" in env.read_text() and "# fill this" in env.read_text()
    assert "OTHER='a # b'" in env.read_text()
    assert src.read_bytes() == original
    assert "still contain" in result.stdout.lower()
    assert "--remove-from-config" in result.stdout


@pytest.mark.parametrize("command", ["api_keys", "config"])
@pytest.mark.parametrize("section", ["API", "Local-API"])
def test_all_local_keys_reach_fresh_runtime_and_process_override(tmp_path, command, section):
    expected = {name: f"synthetic-{name}" for name in LOCAL}
    src = tmp_path / "config.txt"
    src.write_text(f"[{section}]\n" + "".join(f"{k}_api_key = {v}\n" for k, v in expected.items()))
    result = cli(tmp_path, command)
    assert result.returncode == 0, result.stdout
    assert all(v not in result.stdout for v in expected.values())
    assert dotenv_values(tmp_path / ".env") == {f"{k.upper()}_API_KEY": v for k, v in expected.items()}
    cleanup = cli(tmp_path, "api_keys", "--remove-from-config")
    assert cleanup.returncode == 0, cleanup.stdout
    assert all(v not in src.read_text() for v in expected.values())
    assert_runtime(tmp_path, expected)
    assert_runtime(tmp_path, {**expected, "llama": "synthetic-process"}, LLAMA_API_KEY="synthetic-process")


@pytest.mark.parametrize("command", ["api_keys", "config"])
def test_private_unique_recoverable_backups_and_atomic_destination(tmp_path, command):
    src = tmp_path / "config.txt"
    env = tmp_path / ".env"
    template = tmp_path / ".env.example"
    template.write_text("# sample\nOPENAI_API_KEY=\n")
    template.chmod(0o644)
    for revision in (1, 2):
        src.write_text(f"[API]\nopenai_api_key = synthetic-v{revision}\n")
        src.chmod(0o644)
        args = ["--force"] if command == "api_keys" else []
        result = cli(tmp_path, command, *args, stdin="y\n", fixed_time=True)
        assert result.returncode == 0, result.stdout
    folder = tmp_path if command == "api_keys" else tmp_path / "backups"
    backups = list(folder.glob("config.txt.backup_*"))
    assert sorted(p.read_text() for p in backups) == [f"[API]\nopenai_api_key = synthetic-v{i}\n" for i in (1, 2)]
    (old_env,) = folder.glob(".env.backup_*")
    assert dotenv_values(old_env)["OPENAI_API_KEY"] == "synthetic-v1"
    backups.append(old_env)
    if os.name == "posix":
        assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in [env, *backups])


@pytest.mark.parametrize("command", ["api_keys", "config"])
def test_dry_run_cancel_and_no_input_are_distinct(tmp_path, command):
    src = tmp_path / "config.txt"
    src.write_text("[API]\nopenai_api_key = synthetic-source\n")
    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=synthetic-destination\n")
    before = src.read_bytes(), env.read_bytes()
    dry = cli(tmp_path, command, "--dry-run")
    assert dry.returncode == 0 and "dry run" in dry.stdout.lower(), dry.stdout
    assert before == (src.read_bytes(), env.read_bytes())
    assert not list(tmp_path.rglob("*.backup_*"))
    blocked = cli(tmp_path, command, stdin="n\n")
    assert blocked.returncode == (1 if command == "config" else 0), blocked.stdout
    assert ("cancel" if command == "config" else "conflict") in blocked.stdout.lower()
    assert before == (src.read_bytes(), env.read_bytes())
    src.write_text("[API]\nopenai_api_key = <openai_api_key>\n")
    nothing = cli(tmp_path, command)
    assert nothing.returncode == 0 and "no api keys" in nothing.stdout.lower()


def test_cleanup_handles_equal_conflicting_and_copied_items_independently(tmp_path):
    src = tmp_path / "config.txt"
    src.write_bytes(
        b"# retain this preamble\r\n[API]\r\nopenai_api_key: synthetic-existing\r\n"
        b"groq_api_key = synthetic-conflicting\r\ncohere_api_key = synthetic-first\r\n"
        b"    synthetic-second\r\n; preserve comment\r\nnonsecret = %(other)s\r\n"
    )
    env = tmp_path / ".env"
    env.write_text("export OPENAI_API_KEY='synthetic-existing'\nGROQ_API_KEY=other\n")
    result = cli(tmp_path, "api_keys", "--remove-from-config")
    assert result.returncode == 0, result.stdout
    assert "already equal" in result.stdout.lower() and "conflict" in result.stdout.lower()
    assert src.read_bytes() == (
        b"# retain this preamble\r\n[API]\r\nopenai_api_key: <openai_api_key>\r\n"
        b"groq_api_key = synthetic-conflicting\r\ncohere_api_key = <cohere_api_key>\r\n"
        b"; preserve comment\r\nnonsecret = %(other)s\r\n"
    )
    assert dotenv_values(env)["COHERE_API_KEY"] == "synthetic-first\nsynthetic-second"
    assert "synthetic" not in result.stdout


@pytest.mark.parametrize("command", ["api_keys", "config"])
@pytest.mark.parametrize("unrepresentable", ["synthetic-\x00-marker", "synthetic-" + "$" + "{OTHER}-marker"])
def test_unrepresentable_values_fail_without_disclosing_or_partial_publication(tmp_path, command, unrepresentable):
    src = tmp_path / "config.txt"
    src.write_text(f"[API]\nopenai_api_key = synthetic-valid\ngroq_api_key = {unrepresentable}\n")
    env = tmp_path / ".env"
    env.write_text("# existing\n")
    before = src.read_bytes(), env.read_bytes()
    args = ["--remove-from-config"] if command == "api_keys" else []
    result = cli(tmp_path, command, *args)
    assert result.returncode != 0, result.stdout
    assert "GROQ_API_KEY" in result.stdout and "synthetic" not in result.stdout
    assert before == (src.read_bytes(), env.read_bytes())


def invoke_main(directory, command, monkeypatch, *args):
    from tldw_Server_API.Config_Files import migrate_api_keys, migrate_config

    module = migrate_api_keys if command == "api_keys" else migrate_config
    monkeypatch.setattr(module, "__file__", str(directory / f"migrate_{command}.py"))
    monkeypatch.setattr(sys, "argv", [module.__file__, *args])
    try:
        module.main()
    except SystemExit as exc:
        return exc.code
    return 0


@pytest.mark.parametrize("command", ["api_keys", "config"])
@pytest.mark.parametrize("failure", ["write", "publish"])
def test_failed_private_stage_preserves_previous_files(tmp_path, monkeypatch, command, failure):
    src = tmp_path / "config.txt"
    src.write_text("[API]\nopenai_api_key=synthetic-new\n")
    env = tmp_path / ".env"
    env.write_text("# previous\n")
    before = src.read_bytes(), env.read_bytes()
    staged = []
    real_replace = os.replace

    def replace(stage, destination):
        if Path(destination) == env:
            staged.append(Path(stage))
            assert Path(stage).parent == env.parent
            if os.name == "posix":
                assert stat.S_IMODE(Path(stage).stat().st_mode) == 0o600
            raise OSError("fixture publication failure")
        return real_replace(stage, destination)

    def fail_sync(fd):
        assert stat.S_IMODE(os.fstat(fd).st_mode) == 0o600 or os.name != "posix"
        raise OSError("fixture write failure")

    if failure == "write":
        monkeypatch.setattr(os, "fsync", fail_sync)
    else:
        monkeypatch.setattr(os, "replace", replace)
    args = ["--remove-from-config"] if command == "api_keys" else ["--no-backup"]
    assert invoke_main(tmp_path, command, monkeypatch, *args) == 1
    assert (src.read_bytes(), env.read_bytes()) == before
    assert not any(p.exists() for p in staged)
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".") and p != env]


def test_cleanup_verifies_durable_destination_after_publication(tmp_path, monkeypatch):
    src = tmp_path / "config.txt"
    src.write_text("[API]\nopenai_api_key=synthetic-source\n")
    env = tmp_path / ".env"
    env.write_text("# before\n")
    expected = src.read_bytes()
    real_replace = os.replace

    def replace(stage, destination):
        real_replace(stage, destination)
        if Path(destination) == env:
            env.write_text("OPENAI_API_KEY=synthetic-replacement\n")

    monkeypatch.setattr(os, "replace", replace)
    assert invoke_main(tmp_path, "api_keys", monkeypatch, "--remove-from-config") == 1
    assert src.read_bytes() == expected


def test_source_aliases_and_existing_process_override_remain_distinct(tmp_path):
    src = tmp_path / "config.txt"
    src.write_text(
        "[Local-API]\nllama_api_key = canonical-synthetic\n"
        "[API]\nllama_api_key = older-synthetic\nopenai_api_key = file-synthetic\n"
    )
    result = cli(tmp_path, "api_keys", "--remove-from-config", overrides={"OPENAI_API_KEY": "process-synthetic"})
    assert result.returncode == 0, result.stdout
    assert dotenv_values(tmp_path / ".env")["LLAMA_API_KEY"] == "canonical-synthetic"
    assert "canonical-synthetic" not in src.read_text()
    assert "older-synthetic" in src.read_text() and "file-synthetic" in src.read_text()
    assert "synthetic" not in result.stdout


def test_equal_value_resolved_only_from_session_retains_source(tmp_path):
    src = tmp_path / "config.txt"
    src.write_text("[API]\nopenai_api_key = synthetic-from-session\n")
    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=$" + "{SESSION_ONLY}\n")
    before = src.read_bytes(), env.read_bytes()
    result = cli(
        tmp_path,
        "api_keys",
        "--remove-from-config",
        overrides={"SESSION_ONLY": "synthetic-from-session"},
    )
    assert result.returncode == 0, result.stdout
    assert (src.read_bytes(), env.read_bytes()) == before
    assert "retained" in result.stdout.lower() and "synthetic" not in result.stdout


def test_existing_unloadable_setting_prevents_lost_cleanup(tmp_path):
    src = tmp_path / "config.txt"
    src.write_text("[API]\nopenai_api_key = synthetic-source\n")
    env = tmp_path / ".env"
    env.write_bytes(b"OTHER=invalid\x00value\nOPENAI_API_KEY=synthetic-source\n")
    before = src.read_bytes(), env.read_bytes()
    result = cli(tmp_path, "api_keys", "--remove-from-config")
    assert result.returncode != 0 and "synthetic" not in result.stdout
    assert (src.read_bytes(), env.read_bytes()) == before


def test_migrated_native_tokenizer_receives_its_server_configured_key(tmp_path):
    src = tmp_path / "config.txt"
    src.write_text("[Local-API]\nllama_api_IP = http://127.0.0.1:8999\nllama_api_key = synthetic-server\n")
    result = cli(tmp_path, "api_keys", "--remove-from-config")
    assert result.returncode == 0, result.stdout
    script = """
import configparser
from types import SimpleNamespace
from tldw_Server_API.app.core.LLM_Calls.tokenizer_resolver import resolve_provider_native_tokenizer
def capture(**kwargs):
    return SimpleNamespace(**kwargs)
def settings(**options):
    result = resolve_provider_native_tokenizer('llama', 'fixture', adapter_cls=capture, **options)
    assert result.available
    return result.encoding.api_key
assert settings() == 'synthetic-server'
provided = configparser.ConfigParser()
provided.read_dict({'Local-API': {'llama_api_IP': 'http://127.0.0.1:8998'}})
assert settings(config_parser=provided) is None
assert settings(config_loader=lambda: provided) is None
"""
    probe = run_python(tmp_path, ["-c", script])
    assert probe.returncode == 0, probe.stdout


def test_general_migration_preserves_endpoint_and_focused_search_scope(tmp_path):
    src = tmp_path / "config.txt"
    src.write_text(
        "[API]\ncustom_openai_api_ip = http://127.0.0.1:8000\n"
        "[Search-Engines]\nsearch_engine_api_key_bing = synthetic-bing\n"
        "[Embeddings]\nembedding_api_url = http://localhost:8080/v1/embeddings\n"
    )
    result = cli(tmp_path, "config")
    assert result.returncode == 0
    assert dotenv_values(tmp_path / ".env") == {"CUSTOM_OPENAI_API_IP": "http://127.0.0.1:8000"}
    result = cli(tmp_path, "api_keys", "--remove-from-config")
    assert result.returncode == 0
    assert dotenv_values(tmp_path / ".env")["BING_SEARCH_API_KEY"] == "synthetic-bing"
    assert "custom_openai_api_ip = http://127.0.0.1:8000" in src.read_text()


def test_cleanup_accepts_self_contained_dotenv_reference(tmp_path):
    src = tmp_path / "config.txt"
    src.write_text("[API]\nopenai_api_key = synthetic-in-file\n")
    env = tmp_path / ".env"
    original = "LOCAL_SOURCE='synthetic-in-file'\nOPENAI_API_KEY=$" + "{LOCAL_SOURCE}\n"
    env.write_text(original)
    result = cli(tmp_path, "api_keys", "--remove-from-config")
    assert result.returncode == 0, result.stdout
    assert env.read_text() == original
    assert src.read_text() == "[API]\nopenai_api_key = <openai_api_key>\n"


def test_readback_reports_source_failure_after_successful_env_publish(tmp_path, monkeypatch):
    src = tmp_path / "config.txt"
    original = "[API]\nopenai_api_key = synthetic-local\n"
    src.write_text(original)
    real_replace = os.replace

    def replace(stage, destination):
        if Path(destination) == src:
            raise OSError("fixture source publication failure")
        real_replace(stage, destination)

    monkeypatch.setattr(os, "replace", replace)
    assert invoke_main(tmp_path, "api_keys", monkeypatch, "--remove-from-config") == 1
    assert src.read_text() == original
    assert dotenv_values(tmp_path / ".env")["OPENAI_API_KEY"] == "synthetic-local"
    assert not list(tmp_path.glob(".migration-*"))


def test_actual_overwrite_prompt_detects_intervening_destination_edit(tmp_path):
    src = tmp_path / "config.txt"
    src.write_text("[API]\nopenai_api_key = synthetic-source\n")
    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=synthetic-previous\n")
    with (tmp_path / "transcript.log").open("w+") as transcript:
        with subprocess.Popen(
            [sys.executable, "-u", str(SCRIPTS / "migrate_config.py"), "--config-dir", str(tmp_path)],
            cwd=tmp_path,
            env=command_env(tmp_path),
            stdin=subprocess.PIPE,
            stdout=transcript,
            stderr=subprocess.STDOUT,
            text=True,
        ) as worker:
            try:
                for _ in range(300):
                    if "Overwrite existing values?" in (tmp_path / "transcript.log").read_text():
                        break
                    if worker.poll() is not None:
                        pytest.fail("Migration exited before prompting")
                    time.sleep(0.02)
                else:
                    pytest.fail("Migration did not prompt")
                latest = "OPENAI_API_KEY=synthetic-previous\nOTHER=changed-by-operator\n"
                env.write_text(latest)
                worker.communicate("y\n", timeout=15)
            finally:
                if worker.poll() is None:
                    worker.kill()
        transcript.seek(0)
        output = transcript.read()
    assert worker.returncode == 1
    assert env.read_text() == latest
    assert "changed" in output.lower() and "synthetic" not in output


def test_valueless_export_with_inline_comment_receives_configured_value(tmp_path):
    src = tmp_path / "config.txt"
    src.write_text("[API]\nopenai_api_key=synthetic-value\n")
    env = tmp_path / ".env"
    env.write_text("export OPENAI_API_KEY  # keep me\n")
    result = cli(tmp_path, "api_keys", "--remove-from-config")
    assert result.returncode == 0, result.stdout
    assert dotenv_values(env)["OPENAI_API_KEY"] == "synthetic-value"
    assert "# keep me" in env.read_text()


def test_general_migrator_retains_public_inspection_results(tmp_path):
    from tldw_Server_API.Config_Files.migrate_config import ConfigMigrator

    (tmp_path / "config.txt").write_text("[API]\nopenai_api_key = synthetic-source\n")
    (tmp_path / ".env").write_text("OTHER=synthetic-existing\n")
    migrator = ConfigMigrator(tmp_path)
    assert migrator.migrate(dry_run=True)
    assert migrator.extracted_keys == {"OPENAI_API_KEY": "synthetic-source"}
    assert migrator.existing_env_keys == {"OTHER": "synthetic-existing"}


@pytest.mark.parametrize("command", ["api_keys", "config"])
def test_terminal_backslashes_survive_following_quoted_assignments(tmp_path, command):
    src = tmp_path / "config.txt"
    src.write_text("[API]\nopenai_api_key = short\\\ngroq_api_key = long # literal\\\n")
    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=\nGROQ_API_KEY=\nSINGLE='one'\nDOUBLE=\"two\"\n")
    result = cli(tmp_path, command)
    assert result.returncode == 0, result.stdout
    assert dotenv_values(env) == {
        "OPENAI_API_KEY": "short\\",
        "GROQ_API_KEY": "long # literal\\",
        "SINGLE": "one",
        "DOUBLE": "two",
    }
    assert_runtime(tmp_path, {"openai": "short\\", "groq": "long # literal\\"})


def test_force_overwrite_replaces_quoted_values_with_escaped_quotes_without_leaking_tail(tmp_path):
    src = tmp_path / "config.txt"
    src.write_text("[API]\nopenai_api_key = rotated-openai\ngroq_api_key = rotated-groq\n")
    env = tmp_path / ".env"
    env.write_text(
        "OPENAI_API_KEY='old\\' # leaked-single-tail'  # keep-single-comment\n"
        'GROQ_API_KEY="old\\" # leaked-double-tail"  # keep-double-comment\n'
    )
    result = cli(tmp_path, "api_keys", "--force")
    assert result.returncode == 0, result.stdout
    written = env.read_text()
    assert "leaked-single-tail" not in written
    assert "leaked-double-tail" not in written
    assert "# keep-single-comment" in written
    assert "# keep-double-comment" in written
    assert dotenv_values(env) == {
        "OPENAI_API_KEY": "rotated-openai",
        "GROQ_API_KEY": "rotated-groq",
    }
