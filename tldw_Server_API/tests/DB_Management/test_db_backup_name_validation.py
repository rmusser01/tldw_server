import io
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
        lambda _name: "/usr/bin/pg_restore",
    )

    observed: dict[str, list[str]] = {}

    def _fake_run(cmd, env, capture_output, text):
        observed["cmd"] = cmd
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.DB_Backups.subprocess.run",
        _fake_run,
    )

    result = restore_postgres_backup(
        _postgres_backend_stub(database="authdb"),
        str(dump_path),
        drop_first=False,
    )

    assert result == "ok"
    assert observed["cmd"][-1] == str(dump_path)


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
        "tldw_Server_API.app.core.DB_Management.DB_Backups.subprocess.run",
        _fail_run,
    )

    result = restore_postgres_backup(_postgres_backend_stub(), str(dump_path))

    assert result == "pg_restore error"
    assert "leaked password" not in result
    assert "/private/.pgpass" not in result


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

    class FailedProcess:
        returncode = 1
        stderr = credential

        def communicate(self, timeout):
            return "", self.stderr

    def tool(command, *, env, **kwargs):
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
        return FailedProcess()

    monkeypatch.setattr(backups.subprocess, "run" if timeout is None else "Popen", tool)
    legacy = tmp_path / "content_pgdump_20200101_010101.dump"
    legacy.write_bytes(b"archive")
    logs = io.StringIO()
    sink = backups.logger.add(logs)
    try:
        dump = create_postgres_backup(backend, str(tmp_path), timeout_seconds=timeout)
        restored = restore_postgres_backup(backend, str(legacy), timeout_seconds=timeout)
    finally:
        backups.logger.remove(sink)
    assert invocations == [True, True]
    assert dump.startswith("pg_dump failed") and restored.startswith("pg_restore failed")
    assert "dummy" not in dump + restored + logs.getvalue()
