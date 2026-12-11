"""Production SQLite restore must not replace conversation tool preference state."""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
from contextlib import closing
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management import DB_Backups
from tldw_Server_API.app.core.DB_Management.DB_Backups import restore_sqlite_database_file

_REFUSED = "conversation_preference_restore_requires_offline_handoff"


def _database(path: Path, label: str, *, protected: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE sentinel (value TEXT)")
        conn.execute("INSERT INTO sentinel VALUES (?)", (label,))
        if protected:
            # Even an empty or malformed reserved table must trigger refusal.
            conn.execute("CREATE TABLE Conversation_Tool_Preferences (placeholder TEXT)")


def _sentinel(path: Path) -> str:
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
        return conn.execute("SELECT value FROM sentinel").fetchone()[0]


@pytest.mark.parametrize("protected", ["source", "destination"])
def test_managed_sqlite_restore_refuses_either_side_without_overwrite(tmp_path: Path, protected: str) -> None:
    snapshot, target = tmp_path / "snapshot.db", tmp_path / "live.db"
    _database(snapshot, "snapshot", protected=protected == "source")
    _database(target, "live", protected=protected == "destination")
    before = target.read_bytes()

    with pytest.raises(sqlite3.OperationalError, match=_REFUSED):
        restore_sqlite_database_file(source_db_path=str(snapshot), target_db_path=str(target))

    assert target.read_bytes() == before
    assert _sentinel(target) == "live"


def test_protected_sqlite_archive_does_not_create_destination(tmp_path: Path) -> None:
    snapshot, target = tmp_path / "snapshot.db", tmp_path / "unused" / "live.db"
    _database(snapshot, "snapshot", protected=True)
    with pytest.raises(sqlite3.OperationalError, match=_REFUSED):
        restore_sqlite_database_file(source_db_path=str(snapshot), target_db_path=str(target))
    assert not target.parent.exists()


def test_unprotected_sqlite_restore_still_copies_data(tmp_path: Path) -> None:
    snapshot, target = tmp_path / "snapshot.db", tmp_path / "live.db"
    _database(snapshot, "snapshot")
    _database(target, "live")
    restore_sqlite_database_file(source_db_path=str(snapshot), target_db_path=str(target))
    assert _sentinel(target) == "snapshot"


def test_missing_sqlite_source_does_not_create_either_file(tmp_path: Path) -> None:
    snapshot, target = tmp_path / "gone.db", tmp_path / "unused" / "live.db"
    with pytest.raises(sqlite3.OperationalError):
        restore_sqlite_database_file(source_db_path=str(snapshot), target_db_path=str(target))
    assert not snapshot.exists()
    assert not target.parent.exists()


@pytest.mark.parametrize("protected", ["source", "destination", "neither"])
def test_standalone_sqlite_export_refuses_to_replace_protected_files(tmp_path: Path, protected: str) -> None:
    source, target = tmp_path / "source.db", tmp_path / "existing.db"
    _database(source, "source", protected=protected == "source")
    _database(target, "existing", protected=protected == "destination")
    before = target.read_bytes()

    if protected == "neither":
        assert DB_Backups.backup_sqlite_database_file(source, target) == target
        assert _sentinel(target) == "source"
    else:
        with pytest.raises(sqlite3.OperationalError, match=_REFUSED):
            DB_Backups.backup_sqlite_database_file(source, target)
        assert target.read_bytes() == before


def test_standalone_sqlite_export_keeps_new_protected_snapshots_available(tmp_path: Path) -> None:
    source, snapshot = tmp_path / "source.db", tmp_path / "new.db"
    _database(source, "source", protected=True)

    assert DB_Backups.backup_sqlite_database_file(source, snapshot) == snapshot
    with closing(sqlite3.connect(f"{snapshot.as_uri()}?mode=ro", uri=True)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM Conversation_Tool_Preferences").fetchone() == (0,)


@pytest.mark.parametrize("entry_point", ["direct", "individual"])
def test_refusing_protected_sqlite_target_does_not_checkpoint_retained_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry_point: str,
) -> None:
    snapshot, target = tmp_path / "snapshot.db", tmp_path / "live.db"
    _database(snapshot, "snapshot")
    _database(target, "live")
    # Emulate a previous writer exiting without SQLite closing the last handle.
    writer = """
import os, sqlite3, sys
conn = sqlite3.connect(sys.argv[1])
conn.execute("PRAGMA journal_mode=WAL")
conn.execute("CREATE TABLE conversation_tool_preferences (value TEXT)")
conn.commit()
os._exit(0)
"""
    subprocess.run(  # nosec B603 -- fixed fixture script with an owned destination only.
        [sys.executable, "-B", "-c", writer, str(target)], check=True, timeout=15,
    )
    wal = Path(f"{target}-wal")
    before = (target.read_bytes(), wal.read_bytes())
    if entry_point == "direct":
        with pytest.raises(sqlite3.OperationalError, match=_REFUSED):
            restore_sqlite_database_file(source_db_path=str(snapshot), target_db_path=str(target))
    else:
        monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(tmp_path))
        monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
        result = DB_Backups.restore_single_db_backup(str(target), str(tmp_path), "live", snapshot.name)
        assert _REFUSED in result
        assert not list(tmp_path.glob("live_pre_restore_*.db"))

    assert (target.read_bytes(), wal.read_bytes()) == before


def test_sqlite_restore_copies_the_inspected_wal_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot, target = tmp_path / "snapshot.db", tmp_path / "live.db"
    _database(snapshot, "snapshot")
    _database(target, "live")
    copy_pages = DB_Backups._backup_sqlite_pages
    with closing(sqlite3.connect(snapshot)) as writer:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)

        def advance_source(source: sqlite3.Connection, destination: sqlite3.Connection, timeout: float) -> None:
            with writer:
                writer.execute("CREATE TABLE conversation_tool_preferences (value TEXT)")
            copy_pages(source, destination, timeout)

        monkeypatch.setattr(DB_Backups, "_backup_sqlite_pages", advance_source)
        restore_sqlite_database_file(source_db_path=str(snapshot), target_db_path=str(target))
        assert writer.execute("SELECT name FROM sqlite_master WHERE name = 'conversation_tool_preferences'").fetchone()
    with closing(sqlite3.connect(target)) as conn:
        row = conn.execute("SELECT name FROM sqlite_master WHERE name = 'conversation_tool_preferences'").fetchone()
        assert row is None
    assert _sentinel(target) == "snapshot"


@pytest.mark.parametrize("protected", ["source", "destination", "neither"])
@pytest.mark.parametrize("store", ["sqlite", "chroma"])
def test_legacy_sqlite_copy_refuses_protected_files_before_safety_copy(
    tmp_path: Path, protected: str, store: str,
) -> None:
    bash = shutil.which("bash")
    sqlite = shutil.which("sqlite3")
    if bash is None or sqlite is None:
        pytest.skip("The legacy restore script requires bash and sqlite3")
    sandbox_root = tmp_path / "project"
    scripts = sandbox_root / "Helper_Scripts"
    scripts.mkdir(parents=True)
    source_script = Path(__file__).resolve().parents[3] / "Helper_Scripts" / "restore_all.sh"
    copied_script = scripts / source_script.name
    shutil.copyfile(source_script, copied_script)
    backup = tmp_path / "backup"
    if store == "sqlite":
        relative = Path("user_databases/101/ChaChaNotes.db")
        snapshot, target = backup / relative, sandbox_root / "Databases" / relative
    else:
        snapshot = tmp_path / "incoming" / "chroma_storage" / "chroma.sqlite3"
        target = sandbox_root / "chroma_storage" / "chroma.sqlite3"
    _database(snapshot, "snapshot", protected=protected == "source")
    _database(target, "live", protected=protected == "destination")
    if store == "chroma":
        archive = backup / "chromadb" / "project_chroma_storage.tar.gz"
        archive.parent.mkdir(parents=True)
        with tarfile.open(archive, mode="w:gz") as output:
            output.add(snapshot.parent, arcname="chroma_storage")
    before = target.read_bytes()

    result = subprocess.run(  # nosec B603 -- execute only the repository script copied into the owned fixture.
        [bash, str(copied_script), str(backup)], cwd=sandbox_root,
        env={"PATH": os.environ["PATH"], "HOME": str(tmp_path)},
        capture_output=True, text=True, timeout=15, check=False,
    )

    if protected == "neither":
        assert result.returncode == 0, result.stderr
        assert _sentinel(target) == "snapshot"
    else:
        assert result.returncode != 0
        assert _REFUSED in result.stderr
        assert target.read_bytes() == before
        assert not list(target.parent.glob("*.pre_restore_*"))
        assert not list(sandbox_root.glob("chroma_storage.pre_restore_*"))
