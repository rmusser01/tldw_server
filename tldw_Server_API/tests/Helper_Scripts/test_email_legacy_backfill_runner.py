"""Run the SQLite legacy backfill through its CLI and the scoped email reader."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from Helper_Scripts.checks import email_legacy_backfill_runner as runner

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

pytestmark = pytest.mark.integration


@pytest.fixture
def run_cli(monkeypatch, capsys):
    def invoke(path: Path, *args: str) -> dict:
        monkeypatch.setattr(sys, "argv", ["backfill", "--db-path", str(path), *args])
        capsys.readouterr()
        runner.main()
        return json.loads(capsys.readouterr().out)

    return invoke


def _seed(db: MediaDatabase, name: str, owner: int | None, org: int | None = None) -> int:
    with scoped_context(user_id=owner, active_org_id=org):
        media_id, _, _ = db.add_media_with_keywords(
            url=f"email://{name}",
            title=name,
            content=f"Mail body for {name}",
            media_type="email",
            keywords=["email"],
            author="sender@example.com",
            owner_user_id=owner,
            safe_metadata=json.dumps(
                {
                    "email": {
                        "to": "reader@example.com",
                        "labels": ["Inbox"],
                        "attachments": [{"name": "receipt.txt"}],
                        "source_message_id": name,
                    }
                }
            ),
        )
    return int(media_id)


def _results(db: MediaDatabase, user: int, org: int | None = None) -> list:
    with scoped_context(user_id=user, active_org_id=org):
        rows, _ = db.search_email_messages(query="label:inbox")
        return [row["media_id"] for row in rows]


@pytest.mark.parametrize("org", [None, 38])
async def test_infer_scope_from_media_and_retry(tmp_path, run_cli, org):
    from tldw_Server_API.app.api.v1.endpoints.email import search_email_messages

    path = tmp_path / "mail.db"
    db = MediaDatabase(client_id="import", db_path=str(path))
    try:
        media_id = _seed(db, "first", 42, org)
        assert run_cli(path)["tenant_id"] == ("user:42" if org is None else "org:38")
        assert run_cli(path)["ingested"] == 0
        assert _results(db, 42, org) == [media_id]
        assert _results(db, 42, 42 if org is None else None) == []
        assert _results(db, 41) == []
        for user_id, active_org_id, expected in [(42, org, [media_id]), (41, None, [])]:
            with scoped_context(user_id=user_id, active_org_id=active_org_id):
                result = await search_email_messages(q="first", limit=10, offset=0, db=db)
            assert [row["media_id"] for row in result["items"]] == expected
    finally:
        db.close_connection()


def test_only_trust_configured_user_path(tmp_path, run_cli, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    path = tmp_path / "42" / DatabasePaths.MEDIA_DB_NAME
    path.parent.mkdir()
    db = MediaDatabase(client_id="import", db_path=str(path))
    try:
        media_id = _seed(db, "old", None)
        assert run_cli(path)["tenant_id"] == "user:42"
        assert _results(db, 42) == [media_id]
    finally:
        db.close_connection()


@pytest.mark.parametrize(
    "args",
    [
        (),
        ("--tenant-id", "legacy_backfill_worker"),
        ("--tenant-id", "org:0"),
        ("--tenant-id", "user:9223372036854775808"),
    ],
)
def test_missing_or_invalid_tenant_fails_before_mutation(tmp_path, run_cli, capsys, args):
    path = tmp_path / "mail.db"
    db = MediaDatabase(client_id="import", db_path=str(path))
    try:
        _seed(db, "old", None)
    finally:
        db.close_connection()
    before = path.read_bytes()
    with pytest.raises(SystemExit) as error:
        run_cli(path, *args)
    assert error.value.code == 2
    assert "--tenant-id" in capsys.readouterr().err
    assert path.read_bytes() == before
    assert run_cli(path, "--tenant-id", "user:42")["ingested"] == 1


def test_mixed_scope_requires_explicit_owner_and_filters_rows(tmp_path, run_cli):
    path = tmp_path / "mail.db"
    db = MediaDatabase(client_id="import", db_path=str(path))
    try:
        personal = _seed(db, "personal", 42)
        org = _seed(db, "org", 42, 42)
        for args in [(), ("--tenant-id", "user:41")]:
            with pytest.raises(SystemExit):
                run_cli(path, *args)
        assert run_cli(path, "--tenant-id", "user:42")["ingested"] == 1
        assert _results(db, 42) == [personal]
        assert _results(db, 42, 42) == []
        assert run_cli(path, "--tenant-id", "org:42")["ingested"] == 1
        assert _results(db, 42, 42) == [org]
    finally:
        db.close_connection()


def test_repair_synthetic_graph_even_after_checkpoint_without_reassigning_others(tmp_path, run_cli):
    path = tmp_path / "mail.db"
    db = MediaDatabase(client_id="legacy_backfill_worker", db_path=str(path))
    try:
        mine = _seed(db, "mine", 42)
        other = _seed(db, "other", 42, 42)
        assert db.run_email_legacy_backfill_worker(tenant_id="legacy_backfill_worker")["ingested"] == 2
        # A correct-tenant retry in the old implementation skipped both rows.
        db.run_email_legacy_backfill_worker(tenant_id="user:42")
        row = db.execute_query("SELECT id FROM email_messages WHERE media_id = ?", (mine,)).fetchone()
        message_id = int(row["id"])
        result = run_cli(path, "--tenant-id", "user:42")
        assert result["repaired"] == 1
        assert run_cli(path, "--tenant-id", "user:42")["repaired"] == 0
        assert _results(db, 42) == [mine]
        with scoped_context(user_id=42):
            detail = db.get_email_message_detail(email_message_id=message_id)
        assert detail["source"]["source_key"] == "email://mine"
        assert detail["participants"]["to"][0]["email"] == "reader@example.com"
        assert detail["labels"][0]["label_name"] == "Inbox"
        assert detail["attachments"][0]["filename"] == "receipt.txt"
        assert run_cli(path, "--tenant-id", "org:42")["repaired"] == 1
        assert _results(db, 42, 42) == [other]
        assert _results(db, 42) == [mine]
        assert db.execute_query("SELECT COUNT(*) FROM email_messages").fetchone()[0] == 2
    finally:
        db.close_connection()


def test_repair_rolls_back_on_real_identity_collision(tmp_path, run_cli, capsys):
    path = tmp_path / "mail.db"
    db = MediaDatabase(client_id="import", db_path=str(path))
    try:
        for name in ("first", "conflicting", "real"):
            media_id = _seed(db, name, 42)
            tenant = "user:42" if name == "real" else "legacy_backfill_worker"
            db.upsert_email_message_graph(
                media_id=media_id,
                tenant_id=tenant,
                source_key=f"legacy-media:{tenant}",
                source_message_id="first" if name == "first" else "duplicate",
                labels=["Inbox"],
            )
        with pytest.raises(SystemExit):
            run_cli(path)
        assert "rolled back" in capsys.readouterr().err
        assert _results(db, 42) == [media_id]
        assert db.search_email_messages(query="label:inbox", tenant_id="legacy_backfill_worker")[1] == 2
    finally:
        db.close_connection()


def test_reuse_destination_source_and_joins_without_changing_real_message(tmp_path, run_cli):
    path = tmp_path / "mail.db"
    db = MediaDatabase(client_id="import", db_path=str(path))
    try:
        legacy = _seed(db, "legacy", 42)
        real = _seed(db, "real", 42)
        for media_id, tenant in [(real, "user:42"), (legacy, "legacy_backfill_worker")]:
            db.upsert_email_message_graph(
                media_id=media_id,
                tenant_id=tenant,
                source_key=f"legacy-media:{tenant}",
                source_message_id=str(media_id),
                metadata={"email": {"to": "reader@example.com"}},
                labels=["Inbox"],
            )
        assert run_cli(path)["repaired"] == 1
        assert sorted(_results(db, 42)) == [legacy, real]
        assert db.execute_query("SELECT source_key FROM email_sources").fetchall()[0][0] == "legacy-media:user:42"
        assert db.execute_query("SELECT COUNT(*) FROM email_sources").fetchone()[0] == 1
        assert db.execute_query("SELECT COUNT(*) FROM email_participants").fetchone()[0] == 1
        assert db.execute_query("SELECT COUNT(*) FROM email_labels").fetchone()[0] == 1
        assert db.execute_query("PRAGMA foreign_key_check").fetchall() == []
    finally:
        db.close_connection()


def test_missing_file_not_created(tmp_path, run_cli):
    path = tmp_path / "missing.db"
    with pytest.raises(SystemExit):
        run_cli(path, "--tenant-id", "user:42")
    assert not path.exists()


def test_shared_synthetic_participant_does_not_leak_another_owners_display_name(tmp_path, run_cli):
    path = tmp_path / "mail.db"
    db = MediaDatabase(client_id="import", db_path=str(path))
    try:
        for name, owner in (("Personal", 42), ("Confidential", 43)):
            media_id = _seed(db, name, owner)
            db.upsert_email_message_graph(
                media_id=media_id,
                tenant_id="legacy_backfill_worker",
                source_key="archive",
                source_message_id=name,
                metadata={"email": {"to": f"{name} <reader@example.com>"}},
            )
        assert run_cli(path, "--tenant-id", "user:42")["repaired"] == 1
        with scoped_context(user_id=42):
            rows, _ = db.search_email_messages(query=None)
            detail = db.get_email_message_detail(email_message_id=rows[0]["email_message_id"])
        assert detail["participants"]["to"][0]["display_name"] == "Personal"
    finally:
        db.close_connection()


def test_mixed_ownership_and_unknown_legacy_rows_require_reconciliation(tmp_path, run_cli, capsys):
    path = tmp_path / "mail.db"
    db = MediaDatabase(client_id="import", db_path=str(path))
    try:
        _seed(db, "missing", None)
        _seed(db, "personal", 42)
        with pytest.raises(SystemExit):
            run_cli(path, "--tenant-id", "user:42")
        assert "owner_user_id" in capsys.readouterr().err
        assert db.execute_query("SELECT COUNT(*) FROM email_messages").fetchone()[0] == 0
    finally:
        db.close_connection()


def test_reject_mismatched_configured_user_directory(tmp_path, run_cli, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    path = tmp_path / "41" / DatabasePaths.MEDIA_DB_NAME
    path.parent.mkdir()
    db = MediaDatabase(client_id="import", db_path=str(path))
    try:
        _seed(db, "wrong", 42)
        with pytest.raises(SystemExit):
            run_cli(path)
        assert db.execute_query("SELECT COUNT(*) FROM email_messages").fetchone()[0] == 0
    finally:
        db.close_connection()


def test_real_tenant_on_same_media_is_never_reassigned_or_duplicated(tmp_path, run_cli):
    path = tmp_path / "mail.db"
    db = MediaDatabase(client_id="import", db_path=str(path))
    try:
        media_id = _seed(db, "linked", 42)
        db.upsert_email_message_graph(
            media_id=media_id,
            tenant_id="org:23",
            source_key="org-archive",
            labels=["Inbox"],
        )
        result = run_cli(path)
        assert result["repaired"] == result["ingested"] == 0
        assert _results(db, 42) == []
        assert _results(db, 42, 23) == [media_id]
        assert db.execute_query("SELECT COUNT(*) FROM email_messages").fetchone()[0] == 1
    finally:
        db.close_connection()


def test_repair_includes_soft_deleted_legacy_worker_emails(tmp_path, run_cli):
    path = tmp_path / "mail.db"
    db = MediaDatabase(client_id="legacy_backfill_worker", db_path=str(path))
    try:
        media_id = _seed(db, "trashed", 42)
        assert db.run_email_legacy_backfill_worker(tenant_id="legacy_backfill_worker")["ingested"] == 1
        with db.transaction() as conn:
            conn.execute("UPDATE Media SET deleted = 1, version = version + 1 WHERE id = ?", (media_id,))
        result = run_cli(path)
        assert result["tenant_id"] == "user:42"
        assert result["repaired"] == 1
        row = db.execute_query("SELECT tenant_id FROM email_messages WHERE media_id = ?", (media_id,)).fetchone()
        assert row is not None and row["tenant_id"] == "user:42"
    finally:
        db.close_connection()


def test_resolve_legacy_email_target_canonicalizes_relative_path(tmp_path, monkeypatch):
    from pathlib import Path
    from tldw_Server_API.app.core.DB_Management.media_db.email_legacy_backfill import (
        resolve_legacy_email_target,
    )

    path = tmp_path / "relative_mail.db"
    db = MediaDatabase(client_id="legacy_backfill_worker", db_path=str(path))
    try:
        _seed(db, "rel", 42)
    finally:
        db.close_connection()
    monkeypatch.chdir(tmp_path)
    target = resolve_legacy_email_target(Path("relative_mail.db"), None)
    assert target.tenant_id == "user:42"
