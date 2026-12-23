"""Restore packed, populated ChaCha histories produced by the two released constructors."""

import tarfile
from pathlib import Path

_FIXTURES = Path(__file__).resolve().parents[1] / "DB_Management" / "fixtures"


def historical_sqlite_file(tmp_path, history, version):
    """Read only the named file from our fixture, without extracting filesystem paths."""
    path = tmp_path / "chacha.sqlite"
    archive_name = "chacha_dev_scope_revisions.tar.xz" if version >= 90 else "chacha_sqlite_87_89.tar.xz"
    if version == 92:
        archive_name = "chacha_pins_sync_histories.tar.xz"
    with tarfile.open(_FIXTURES / archive_name) as archive:
        with archive.extractfile(f"{history}-{version}.sqlite") as fixture:
            path.write_bytes(fixture.read())
    return path


def load_postgres_history(backend, history, version):
    """Restore a release pg_dump in the fixture-owned disposable PostgreSQL database."""
    archive_name = "chacha_dev_scope_revisions.tar.xz" if version >= 96 else "chacha_postgres_93_95.tar.xz"
    if version == 98:
        archive_name = "chacha_pins_sync_histories.tar.xz"
    with tarfile.open(_FIXTURES / archive_name) as archive:
        with archive.extractfile(f"{history}-{version}.sql") as member:
            dump = member.read().decode()
    with backend.transaction() as conn:
        conn.execute(dump, prepare=False)
        conn.execute("RESET ALL")
        if history == "dev":
            conn.execute("SELECT set_config('app.current_user_id','300001',true)")
            conn.execute("INSERT INTO workspaces(id,name,client_id) VALUES('study-ws','Historical study','300001')")
            conn.execute(
                "INSERT INTO research_study_outputs VALUES('300001','study-ws','old-study',%s,'quiz',1,'{}','2026-12-01')",
                ("f" * 64,),
            )
