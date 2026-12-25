import io
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.DB_Backups import (
    _POSTGRES_BACKUP_EXTS,
    _SQLITE_BACKUP_EXTS,
    _sanitize_backup_label,
    _validate_backup_name,
    create_postgres_backup,
    restore_postgres_backup,
)


@pytest.mark.parametrize(
    ("label", "fallback", "expected"),
    [
        (" My DB!@# ", "db", "My_DB"),
        ("__leading__", "db", "leading"),
        ("--", "fallback", "fallback"),
        ("", "fallback", "fallback"),
    ],
)
def test_sanitize_backup_label(label: str, fallback: str, expected: str) -> None:
    assert _sanitize_backup_label(label, fallback) == expected


def test_sanitize_backup_label_truncates_long_names() -> None:
    label = "a" * 200
    assert _sanitize_backup_label(label, "db") == "a" * 100


@pytest.mark.parametrize("name", ["backup.db", "data.sqlib"])
def test_validate_backup_name_accepts_sqlite_names(name: str) -> None:
    assert _validate_backup_name(name, _SQLITE_BACKUP_EXTS) == name


def test_validate_backup_name_trims_whitespace() -> None:
    assert _validate_backup_name(" backup.db ", _SQLITE_BACKUP_EXTS) == "backup.db"


def test_validate_backup_name_accepts_postgres_dumps() -> None:
    assert _validate_backup_name("content.dump", _POSTGRES_BACKUP_EXTS) == "content.dump"


@pytest.mark.parametrize(
    "name",
    [
        "../evil.db",
        "subdir/evil.db",
        "/abs.db",
        "-flag.db",
        "backup.txt",
        "",
        "   ",
    ],
)
def test_validate_backup_name_rejects_invalid_names(name: str) -> None:
    assert _validate_backup_name(name, _SQLITE_BACKUP_EXTS) is None


def _postgres_backend_stub(*, database: str = "tldw") -> SimpleNamespace:
    return SimpleNamespace(
        backend_type=BackendType.POSTGRESQL,
        config=DatabaseConfig(
            backend_type=BackendType.POSTGRESQL,
            pg_host="localhost",
            pg_port=5432,
            pg_database=database,
            pg_user="postgres",
            pg_password=None,
        ),
    )


def test_restore_postgres_backup_accepts_explicit_dump_path_within_backup_base(
    monkeypatch,
    tmp_path,
) -> None:
    backup_base = tmp_path / "backups"
    dump_dir = backup_base / "authnz" / "1"
    dump_dir.mkdir(parents=True, exist_ok=True)
    dump_path = dump_dir / "authnz_pgdump_20260101_010101.dump"
    dump_path.write_text("dump-bytes", encoding="utf-8")

    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(backup_base))
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.DB_Backups.shutil.which",
        lambda tool: "/fixture/bin/" + tool,
    )

    paths: list[Path] = []

    def _fake_run(cmd, *, env, timeout_seconds):
        if cmd[0].endswith("/psql"):
            return SimpleNamespace(returncode=0, stdout="f\n")
        staged = Path(cmd[-1])
        assert staged != dump_path and staged.read_bytes() == b"dump-bytes"
        paths.append(staged)
        if "--list" in cmd:
            replacement = dump_path.with_name("replacement.dump")
            replacement.write_bytes(b"replacement-after-inspection")
            replacement.replace(dump_path)
            return SimpleNamespace(returncode=0, stdout="1; 1259 1 TABLE public ordinary owner\n")
        assert "-c" not in cmd
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.DB_Backups._run_postgres_tool",
        _fake_run,
    )

    result = restore_postgres_backup(
        _postgres_backend_stub(database="authdb"),
        str(dump_path),
        drop_first=False,
    )

    assert result == "ok"
    assert len(paths) == 2 and paths[0] == paths[1]
    assert dump_path.read_bytes() == b"replacement-after-inspection"


def test_restore_postgres_backup_rejects_path_outside_backup_base(
    monkeypatch,
    tmp_path,
) -> None:
    backup_base = tmp_path / "backups"
    backup_base.mkdir(parents=True, exist_ok=True)
    outside_dump = tmp_path / "outside.dump"
    outside_dump.write_text("dump", encoding="utf-8")

    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(backup_base))
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.DB_Backups.shutil.which",
        lambda _name: "/usr/bin/pg_restore",
    )

    result = restore_postgres_backup(_postgres_backend_stub(), str(outside_dump))
    assert result.startswith("dump not found:")


def test_create_postgres_backup_sanitizes_runtime_failures(
    monkeypatch,
    tmp_path,
) -> None:
    backup_base = tmp_path / "backups"
    backup_dir = backup_base / "postgres"
    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(backup_base))
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.DB_Backups.shutil.which",
        lambda _name: "/usr/bin/pg_dump",
    )

    def _fail_run(*_args, **_kwargs):
        raise RuntimeError("pg_dump leaked password at /private/.pgpass")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.DB_Backups.subprocess.run",
        _fail_run,
    )

    result = create_postgres_backup(_postgres_backend_stub(), str(backup_dir))

    assert result == "pg_dump error"
    assert "leaked password" not in result
    assert "/private/.pgpass" not in result


def test_restore_postgres_backup_sanitizes_runtime_failures(
    monkeypatch,
    tmp_path,
) -> None:
    backup_base = tmp_path / "backups"
    dump_path = backup_base / "authnz_pgdump_20260101_010101.dump"
    backup_base.mkdir(parents=True, exist_ok=True)
    dump_path.write_text("dump-bytes", encoding="utf-8")
    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(backup_base))
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.DB_Backups.shutil.which",
        lambda _name: "/usr/bin/pg_restore",
    )

    def _fail_run(*_args, **_kwargs):
        raise RuntimeError("pg_restore leaked password at /private/.pgpass")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.DB_Backups._run_postgres_tool",
        _fail_run,
    )

    result = restore_postgres_backup(_postgres_backend_stub(), str(dump_path))

    assert result == "pg_restore error"
    assert "leaked password" not in result
    assert "/private/.pgpass" not in result


@pytest.mark.parametrize("uncertain", ["archive", "destination"])
def test_postgres_restore_refuses_ambiguous_probes_before_mutating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, uncertain: str,
) -> None:
    from tldw_Server_API.app.core.DB_Management import DB_Backups as backups

    archive = tmp_path / "archive.dump"
    archive.write_bytes(b"archive")
    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(tmp_path))
    monkeypatch.setattr(backups.shutil, "which", lambda tool: "/fixture/bin/" + tool)
    probes = []

    def tool(command, *, env, timeout_seconds):
        assert "-1" not in command, "an uncertain probe must not invoke restore"
        if "--list" in command:
            probes.append("archive")
            listing = "unrecognized" if uncertain == "archive" else "1; 1259 1 TABLE public ordinary owner"
            return SimpleNamespace(returncode=0, stdout=listing)
        assert command[0].endswith("/psql")
        probes.append("destination")
        return SimpleNamespace(returncode=0, stdout="unknown")

    monkeypatch.setattr(backups, "_run_postgres_tool", tool)
    result = restore_postgres_backup(_postgres_backend_stub(), str(archive))
    assert "could not be verified" in result
    assert probes == (["archive"] if uncertain == "archive" else ["archive", "destination"])


@pytest.mark.parametrize(
    ("entries", "expected"),
    [
        ("1; 3079 15 EXTENSION - unverified_fixture_extension", None),
        ("1; 3079 15 EXTENSION - pg_trgm", False),
        ("1; 3079 15 EXTENSION - uuid-ossp", False),
        ("1; 2615 15 SCHEMA - conversation_tool_preferences owner", False),
        ("1; 1259 15 TABLE public ordinary conversation_tool_preferences", False),
        ("1; 1259 15 TABLE conversation_tool_preferences ordinary owner", False),
        ("1; 2606 15 CONSTRAINT public ordinary ordinary_pkey conversation_tool_preferences", False),
        ("1; 2606 16 FK CONSTRAINT conversation_tool_preferences ordinary ordinary_fk owner", False),
        ("1; 2606 17 CONSTRAINT public ordinary conversation_tool_preferences owner", True),
        ("1; 1259 15 TABLE public Conversation_Tool_Preferences owner", True),
        ("1; 0 15 TABLE DATA public conversation_tool_preferences owner", True),
    ],
)
def test_archive_gate_distinguishes_extension_and_relation_entries(entries, expected):
    from tldw_Server_API.app.core.DB_Management.conversation_preference_restore_guard import (
        postgres_archive_mentions_preferences,
    )

    assert postgres_archive_mentions_preferences(entries) is expected


@pytest.mark.parametrize("bounded", [False, True])
def test_restore_auth_files_follow_the_existing_recovery_scope(tmp_path, monkeypatch, bounded):
    from tldw_Server_API.app.core.DB_Management import DB_Backups as backups

    archive = tmp_path / "archive.dump"
    archive.write_bytes(b"archive")
    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(tmp_path))
    auth = {
        "PGSSLROOTCERT": "/fixture/roots.pem", "PGSSLCERT": "/fixture/client.pem",
        "PGSSLKEY": "/fixture/client.key", "PGPASSFILE": "/fixture/password-file",
    }
    for name, path in auth.items():
        monkeypatch.setenv(name, path)
    monkeypatch.setenv("PGHOSTADDR", "not-the-configured-host")
    monkeypatch.setattr(backups.shutil, "which", lambda tool: "/fixture/bin/" + tool)
    connected_tools = []

    def tool_output(command, env):
        if "--list" in command:
            assert not auth.keys() & env.keys()
            return "1; 1259 1 TABLE public ordinary owner\n"
        connected_tools.append(Path(command[0]).name)
        assert "PGHOSTADDR" not in env
        assert {name: env[name] for name in auth if name in env} == ({} if bounded else auth)
        if command[0].endswith("/psql"):
            statements = [command[i + 1] for i, arg in enumerate(command) if arg == "-c"]
            assert statements[:2] == ["BEGIN READ ONLY", "SET LOCAL search_path = pg_catalog"]
            assert statements[-1] == "ROLLBACK"
            assert "pg_catalog.pg_class" in statements[2]
        return "f\n"

    def popen(command, *, env, **kwargs):
        stdout = tool_output(command, env)
        return SimpleNamespace(returncode=0, communicate=lambda timeout: (stdout, ""))

    def run(command, *, env, **kwargs):
        return SimpleNamespace(returncode=0, stdout=tool_output(command, env), stderr="")

    monkeypatch.setattr(backups.subprocess, "Popen", popen)
    monkeypatch.setattr(backups.subprocess, "run", run)
    assert restore_postgres_backup(_postgres_backend_stub(), str(archive), timeout_seconds=10 if bounded else None) == "ok"
    assert connected_tools == ["psql", "pg_restore"]


@pytest.mark.parametrize("timeout", [None, 10])
def test_both_tools_honor_backend_dsn_and_omit_credentials_from_diagnostics(monkeypatch, tmp_path, timeout):
    from tldw_Server_API.app.core.DB_Management import DB_Backups as backups

    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(tmp_path))
    monkeypatch.setattr(backups.shutil, "which", lambda tool: "/fixture/bin/" + tool)
    backend = _postgres_backend_stub()
    backend.config.connection_string = (
        "postgresql://backup%20role:dummy%2Fcredential@db.example:5440/backup%20store"
        "?sslmode=verify-full&sslrootcert=%2Fcerts%2Ftrusted%20roots.pem&connect_timeout=7"
    )
    credential = "dummy/credential"
    invocations = []

    def tool(command, *, env, timeout_seconds):
        if "--list" in command:
            return SimpleNamespace(returncode=0, stdout="1; 1259 1 TABLE public ordinary owner\n")
        correct = (
            command[command.index("-h") + 1] == "db.example"
            and command[command.index("-p") + 1] == "5440"
            and command[command.index("-U") + 1] == "backup role"
            and (command[-1] if command[0].endswith("pg_dump") else command[command.index("-d") + 1]) == "backup store"
            and env.get("PGPASSWORD") == credential
            and env.get("PGSSLMODE") == "verify-full"
            and env.get("PGSSLROOTCERT") == "/certs/trusted roots.pem"
            and env.get("PGCONNECT_TIMEOUT") == "7"
            and all("dummy" not in arg for arg in command)
        )
        invocations.append(correct)
        if command[0].endswith("psql"):
            return SimpleNamespace(returncode=0, stdout="f\n")
        return SimpleNamespace(returncode=1, stdout="", stderr=credential)

    monkeypatch.setattr(backups, "_run_postgres_tool", tool)
    legacy = tmp_path / "content_pgdump_20200101_010101.dump"
    legacy.write_bytes(b"archive")
    logs = io.StringIO()
    sink = backups.logger.add(logs)
    try:
        dump = create_postgres_backup(backend, str(tmp_path), timeout_seconds=timeout)
        restored = restore_postgres_backup(backend, str(legacy), timeout_seconds=timeout)
    finally:
        backups.logger.remove(sink)
    assert invocations == [True, True, True]
    assert dump.startswith("pg_dump failed") and restored.startswith("pg_restore failed")
    assert "dummy" not in dump + restored + logs.getvalue()
