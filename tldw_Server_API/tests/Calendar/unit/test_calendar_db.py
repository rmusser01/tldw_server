from __future__ import annotations

from contextlib import AbstractContextManager
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3

import pytest
from pytest import MonkeyPatch

from tldw_Server_API.app.core.Calendar.errors import CalendarReadOnlyError, CalendarValidationError
from tldw_Server_API.app.core.DB_Management.Calendar_DB import (
    CalendarDatabase,
    CalendarRow,
    ExternalCalendarBindingRow,
)

pytestmark = pytest.mark.unit


def test_independent_review_revoked_account_can_be_deleted(calendar_db: CalendarDatabase) -> None:
    """Wiping credentials must not make subsequent account cleanup impossible."""
    secret = calendar_db.create_secret_ref(
        tenant_id="default", user_id=1, provider="caldav", encrypted_payload="encrypted-test-payload",
    )
    account = calendar_db.create_external_account(
        tenant_id="default", user_id=1, provider="caldav", display_name="Cleanup", secret_ref=secret,
    )
    calendar_db.revoke_external_account(account.id)
    reopened = CalendarDatabase(calendar_db.db_path)
    deleted = reopened.delete_external_account(account.id)
    assert deleted.status == "deleted"
    assert deleted.secret_ref is None
    assert reopened.list_external_accounts_for_user(user_id=1) == []
    with pytest.raises(CalendarValidationError):
        reopened.resolve_secret_ref(secret)


def test_outer_transaction_rolls_back_nested_item_and_recurrence(calendar_db: CalendarDatabase) -> None:
    calendar = _create_calendar(calendar_db)
    with pytest.raises(RuntimeError):
        with calendar_db.transaction():
            item = calendar_db.create_item(
                calendar_id=calendar.id, kind="event", title="Rollback", start_at="2026-06-05T09:00:00Z"
            )
            calendar_db.upsert_recurrence(calendar_item_id=item.id, rrule="FREQ=DAILY;COUNT=2")
            assert calendar_db.get_item(item.id).title == "Rollback"
            raise RuntimeError("rollback outer unit")
    assert (
        calendar_db.list_items_for_expansion(
            calendar_ids=[calendar.id], window_start="2026-06-01", window_end="2026-06-08"
        )
        == []
    )


@pytest.fixture
def calendar_db(tmp_path: Path) -> CalendarDatabase:
    db = CalendarDatabase(db_path=tmp_path / "calendar.db")
    db.ensure_schema()
    return db


def _create_calendar(db: CalendarDatabase) -> CalendarRow:
    return db.create_calendar(
        tenant_id="default",
        owner_user_id=1,
        org_id=None,
        name="Research",
        timezone="America/Los_Angeles",
        color="#2563eb",
    )


def _create_binding(
    db: CalendarDatabase, *, tenant_id: str = "default", user_id: int = 1,
) -> ExternalCalendarBindingRow:
    """Create a personal calendar and provider account in the isolated test database."""
    calendar = db.create_calendar(
        tenant_id=tenant_id, owner_user_id=user_id, org_id=None, name="Imported", timezone="UTC"
    )
    account = db.create_external_account(
        tenant_id=tenant_id, user_id=user_id, provider="caldav", display_name="Private", secret_ref=None
    )
    return db.create_external_binding(account_id=account.id, calendar_id=calendar.id, remote_calendar_id="remote")


@pytest.mark.parametrize("revive", [False, True])
def test_polling_cadence_defaults_omitted_interval_to_hourly(
    calendar_db: CalendarDatabase, revive: bool,
) -> None:
    """New and revived bindings persist an hourly interval when it is omitted."""
    binding = _create_binding(calendar_db)
    if revive:
        calendar_db.delete_external_binding(binding.id)
        binding = calendar_db.create_external_binding(
            account_id=binding.account_id, calendar_id=binding.calendar_id, remote_calendar_id="remote",
        )

    reopened = CalendarDatabase(db_path=calendar_db.db_path)
    assert reopened.get_external_binding(binding.id).sync_interval_minutes == 60


@pytest.mark.parametrize("next_scan_at", [None, "2026-06-05T17:00:00+00:00", "2026-06-05T19:00:00+00:00"])
def test_polling_cadence_explicit_null_is_manual_only(
    calendar_db: CalendarDatabase, next_scan_at: str | None,
) -> None:
    """An explicit null interval is never periodically due, even with a stale scan time."""
    existing = _create_binding(calendar_db)
    binding = calendar_db.create_external_binding(
        account_id=existing.account_id, calendar_id=existing.calendar_id, remote_calendar_id="manual",
        sync_interval_minutes=None, next_scan_at=next_scan_at,
    )

    assert binding.sync_interval_minutes is None
    due = calendar_db.list_sync_enabled_bindings_due_for_scan(now_iso="2026-06-05T18:00:00+00:00")
    assert binding.id not in {row.id for row in due}


def test_polling_cadence_legacy_null_remains_manual_after_reopen(calendar_db: CalendarDatabase) -> None:
    """Opening an existing null-interval row must not turn it into a hot poller."""
    binding = _create_binding(calendar_db)
    calendar_db.update_external_binding(binding.id, sync_interval_minutes=None, next_scan_at=None)
    reopened = CalendarDatabase(db_path=calendar_db.db_path)
    reopened.ensure_schema()

    assert reopened.get_external_binding(binding.id).sync_interval_minutes is None
    for now in ["2026-06-05T18:00:00+00:00", "2026-06-05T18:01:00+00:00"]:
        assert reopened.list_sync_enabled_bindings_due_for_scan(now_iso=now) == []


@pytest.mark.parametrize("interval", [15, 120])
@pytest.mark.parametrize(("next_scan_at", "is_due"), [
    (None, True),
    ("2026-06-05T17:00:00+00:00", True),
    ("2026-06-05T18:00:00+00:00", True),
    ("2026-06-05T18:00:01+00:00", False),
])
def test_polling_cadence_positive_intervals_respect_due_boundary(
    calendar_db: CalendarDatabase, interval: int, next_scan_at: str | None, is_due: bool,
) -> None:
    """Positive intervals allow the first scan and retain the inclusive due-time boundary."""
    binding = _create_binding(calendar_db)
    calendar_db.update_external_binding(binding.id, sync_interval_minutes=interval, next_scan_at=next_scan_at)

    due = calendar_db.list_sync_enabled_bindings_due_for_scan(now_iso="2026-06-05T18:00:00+00:00")
    assert (binding.id in {row.id for row in due}) is is_due


@pytest.mark.parametrize("binding_state", ["sync_disabled", "disabled", "deleted"])
def test_polling_cadence_excludes_disabled_bindings(
    calendar_db: CalendarDatabase, binding_state: str,
) -> None:
    """A positive cadence cannot bypass any existing binding-disable boundary."""
    binding = _create_binding(calendar_db)
    calendar_db.update_external_binding(binding.id, sync_interval_minutes=60)
    if binding_state == "sync_disabled":
        calendar_db.update_external_binding(binding.id, sync_enabled=False)
    elif binding_state == "disabled":
        calendar_db.disable_external_binding(binding.id)
    else:
        calendar_db.delete_external_binding(binding.id)

    assert calendar_db.list_sync_enabled_bindings_due_for_scan(now_iso="2026-06-05T18:00:00+00:00") == []


def test_provider_binding_owners_filters_tenant_and_omits_missing_ids(calendar_db: CalendarDatabase) -> None:
    first = _create_binding(calendar_db)
    second = _create_binding(calendar_db, user_id=2)
    other_tenant = _create_binding(calendar_db, tenant_id="other")

    owners = calendar_db.list_provider_binding_owners(
        iter([first.id, second.id, other_tenant.id, first.id, -1]), tenant_id="default"
    )

    assert owners == {first.id: 1, second.id: 2}
    assert calendar_db.list_provider_binding_owners([first.id, other_tenant.id], tenant_id="other") == {
        other_tenant.id: 1
    }
    assert calendar_db.list_provider_binding_owners([-1], tenant_id="default") == {}


@pytest.mark.parametrize("cleanup_kind", ["account", "binding"])
def test_provider_binding_owners_retains_deleted_ownership(
    calendar_db: CalendarDatabase, cleanup_kind: str,
) -> None:
    binding = _create_binding(calendar_db)
    if cleanup_kind == "account":
        calendar_db.delete_external_account(binding.account_id)
    else:
        calendar_db.delete_external_binding(binding.id)

    assert calendar_db.list_provider_binding_owners([binding.id], tenant_id="default") == {binding.id: 1}


def test_provider_binding_owners_empty_input_does_not_open_connection(
    calendar_db: CalendarDatabase, monkeypatch: MonkeyPatch,
) -> None:
    def unexpected_connection() -> None:
        pytest.fail("An empty ownership batch must not open a DB connection")

    monkeypatch.setattr(calendar_db, "connection", unexpected_connection)

    assert calendar_db.list_provider_binding_owners(iter([]), tenant_id="default") == {}


def test_calendar_db_creates_personal_calendar(calendar_db: CalendarDatabase) -> None:
    calendar = _create_calendar(calendar_db)

    assert calendar.name == "Research"
    assert calendar.owner_user_id == 1
    assert calendar.archived_at is None


def test_calendar_db_creates_owner_membership_automatically(calendar_db: CalendarDatabase) -> None:
    calendar = _create_calendar(calendar_db)

    memberships = calendar_db.list_memberships(calendar.id)

    assert len(memberships) == 1
    assert memberships[0].calendar_id == calendar.id
    assert memberships[0].principal_type == "user"
    assert memberships[0].principal_id == "1"
    assert memberships[0].role == "owner"


def test_create_item_rejects_provider_owned_local_creates(calendar_db: CalendarDatabase) -> None:
    calendar = _create_calendar(calendar_db)
    start_at = datetime(2026, 6, 5, 17, 0, tzinfo=timezone.utc).isoformat()
    end_at = datetime(2026, 6, 5, 18, 0, tzinfo=timezone.utc).isoformat()

    with pytest.raises(CalendarReadOnlyError):
        calendar_db.create_item(
            calendar_id=calendar.id,
            kind="event",
            title="Provider meeting",
            source_owner="provider",
            provider_owned=True,
            start_at=start_at,
            end_at=end_at,
        )


def test_remote_deleted_provider_tombstones_are_hidden_from_window_queries(calendar_db: CalendarDatabase) -> None:
    calendar = _create_calendar(calendar_db)
    account = calendar_db.create_external_account(
        tenant_id="default",
        user_id=1,
        provider="caldav",
        display_name="Fastmail",
        secret_ref=None,
        account_metadata_json='{"principal": "user@example.com"}',
    )
    binding = calendar_db.create_external_binding(
        account_id=account.id,
        calendar_id=calendar.id,
        remote_calendar_id="remote-calendar",
        remote_display_name="Remote Calendar",
    )
    start = datetime(2026, 6, 5, 17, 0, tzinfo=timezone.utc)
    end = start + timedelta(hours=1)
    item = calendar_db.upsert_provider_item(
        calendar_id=calendar.id,
        external_binding_id=binding.id,
        source_uid="remote-event-1",
        title="Imported meeting",
        start_at=start.isoformat(),
        end_at=end.isoformat(),
        provider_payload_json='{"uid": "remote-event-1"}',
    )

    calendar_db.mark_provider_item_remote_deleted(
        external_binding_id=binding.id,
        source_uid="remote-event-1",
        remote_deleted_at=(end + timedelta(days=1)).isoformat(),
    )

    assert calendar_db.get_item(item.id, include_deleted=True).remote_deleted_at is not None
    visible_items = calendar_db.list_items_window(
        calendar_ids=[calendar.id],
        window_start=(start - timedelta(days=1)).isoformat(),
        window_end=(end + timedelta(days=1)).isoformat(),
    )
    assert visible_items == []


def test_external_account_rows_expose_secret_ref_not_credential_payload(calendar_db: CalendarDatabase) -> None:
    secret_ref = calendar_db.create_secret_ref(
        tenant_id="default",
        user_id=1,
        provider="caldav",
        encrypted_payload="encrypted-token-payload",
    )

    account = calendar_db.create_external_account(
        tenant_id="default",
        user_id=1,
        provider="caldav",
        display_name="Fastmail",
        secret_ref=secret_ref,
        account_metadata_json='{"principal": "user@example.com"}',
    )

    fetched = calendar_db.get_external_account(account.id)

    assert fetched.secret_ref == secret_ref
    assert "encrypted-token-payload" not in repr(fetched)
    assert calendar_db.resolve_secret_ref(secret_ref) == "encrypted-token-payload"


@pytest.mark.parametrize("account_cleanup_method", ["revoke", "delete"])
def test_external_account_cleanup_wipes_secret_payload(
    calendar_db: CalendarDatabase, account_cleanup_method: str,
) -> None:
    secret_ref = calendar_db.create_secret_ref(
        tenant_id="default",
        user_id=1,
        provider="caldav",
        encrypted_payload="encrypted-token-payload",
    )
    account = calendar_db.create_external_account(
        tenant_id="default",
        user_id=1,
        provider="caldav",
        display_name="Fastmail",
        secret_ref=secret_ref,
    )

    if account_cleanup_method == "revoke":
        calendar_db.revoke_external_account(account.id)
    else:
        calendar_db.delete_external_account(account.id)

    with pytest.raises(CalendarValidationError):
        calendar_db.resolve_secret_ref(secret_ref)
    with calendar_db.connection() as conn:
        row = conn.execute(
            """
            SELECT encrypted_payload, deleted_at
            FROM calendar_external_account_secrets
            WHERE secret_ref = ?
            """,
            (secret_ref,),
        ).fetchone()
    assert row is not None
    assert row["encrypted_payload"] == ""
    assert row["deleted_at"] is not None


def test_external_binding_stores_window_and_provider_capabilities(calendar_db: CalendarDatabase) -> None:
    calendar = _create_calendar(calendar_db)
    account = calendar_db.create_external_account(
        tenant_id="default",
        user_id=1,
        provider="caldav",
        display_name="Fastmail",
        secret_ref=None,
    )

    binding = calendar_db.create_external_binding(
        account_id=account.id,
        calendar_id=calendar.id,
        remote_calendar_id="remote-calendar",
        remote_display_name="Remote Calendar",
        lookback_days=30,
        lookahead_days=60,
        provider_capabilities_json='{"read_only": true, "supports_vevent": true}',
    )

    assert binding.lookback_days == 30
    assert binding.lookahead_days == 60
    assert binding.provider_capabilities_json == '{"read_only": true, "supports_vevent": true}'


@pytest.mark.parametrize(
    ("calendar_owner_user_id", "org_id"),
    [
        (1, 42),
        (2, None),
    ],
)
def test_external_binding_rejects_org_or_other_user_calendar(
    calendar_db: CalendarDatabase,
    calendar_owner_user_id: int,
    org_id: int | None,
) -> None:
    calendar = calendar_db.create_calendar(
        tenant_id="default",
        owner_user_id=calendar_owner_user_id,
        org_id=org_id,
        name="Shared Calendar",
        timezone="UTC",
        color="#2563eb",
    )
    account = calendar_db.create_external_account(
        tenant_id="default",
        user_id=1,
        provider="caldav",
        display_name="Fastmail",
        secret_ref=None,
    )

    with pytest.raises(CalendarValidationError):
        calendar_db.create_external_binding(
            account_id=account.id,
            calendar_id=calendar.id,
            remote_calendar_id="remote-calendar",
        )


def test_provider_upsert_rejects_calendar_id_that_does_not_match_binding(calendar_db: CalendarDatabase) -> None:
    calendar = _create_calendar(calendar_db)
    other_calendar = calendar_db.create_calendar(
        tenant_id="default",
        owner_user_id=1,
        org_id=None,
        name="Other Personal Calendar",
        timezone="UTC",
        color="#16a34a",
    )
    account = calendar_db.create_external_account(
        tenant_id="default",
        user_id=1,
        provider="caldav",
        display_name="Fastmail",
        secret_ref=None,
    )
    binding = calendar_db.create_external_binding(
        account_id=account.id,
        calendar_id=calendar.id,
        remote_calendar_id="remote-calendar",
    )

    with pytest.raises(CalendarValidationError):
        calendar_db.upsert_provider_item(
            calendar_id=other_calendar.id,
            external_binding_id=binding.id,
            source_uid="remote-event-1",
            title="Imported meeting",
            start_at=datetime(2026, 6, 5, 17, 0, tzinfo=timezone.utc).isoformat(),
        )


@pytest.mark.parametrize(
    "account_kwargs",
    [
        {"tenant_id": "other", "user_id": 1, "provider": "caldav"},
        {"tenant_id": "default", "user_id": 2, "provider": "caldav"},
        {"tenant_id": "default", "user_id": 1, "provider": "google"},
    ],
)
def test_create_external_account_rejects_secret_ref_scope_mismatch(
    calendar_db: CalendarDatabase, account_kwargs: dict[str, str | int],
) -> None:
    secret_ref = calendar_db.create_secret_ref(
        tenant_id="default",
        user_id=1,
        provider="caldav",
        encrypted_payload="encrypted-token-payload",
    )

    with pytest.raises(CalendarValidationError):
        calendar_db.create_external_account(
            display_name="Fastmail",
            secret_ref=secret_ref,
            **account_kwargs,
        )


def test_scoped_secret_ref_access_rejects_mismatched_owner(calendar_db: CalendarDatabase) -> None:
    secret_ref = calendar_db.create_secret_ref(
        tenant_id="default",
        user_id=1,
        provider="caldav",
        encrypted_payload="encrypted-token-payload",
    )

    with pytest.raises(CalendarValidationError):
        calendar_db.resolve_secret_ref_scoped(
            secret_ref,
            tenant_id="default",
            user_id=2,
            provider="caldav",
        )
    with pytest.raises(CalendarValidationError):
        calendar_db.delete_secret_ref_scoped(
            secret_ref,
            tenant_id="default",
            user_id=2,
            provider="caldav",
        )

    assert calendar_db.resolve_secret_ref(secret_ref) == "encrypted-token-payload"
    calendar_db.delete_secret_ref_scoped(
        secret_ref,
        tenant_id="default",
        user_id=1,
        provider="caldav",
    )
    with pytest.raises(CalendarValidationError):
        calendar_db.resolve_secret_ref(secret_ref)


def test_external_binding_can_rebind_remote_calendar_after_soft_delete(calendar_db: CalendarDatabase) -> None:
    calendar = _create_calendar(calendar_db)
    account = calendar_db.create_external_account(
        tenant_id="default",
        user_id=1,
        provider="caldav",
        display_name="Fastmail",
        secret_ref=None,
    )
    binding = calendar_db.create_external_binding(
        account_id=account.id,
        calendar_id=calendar.id,
        remote_calendar_id="remote-calendar",
        remote_display_name="Remote Calendar",
    )

    calendar_db.delete_external_binding(binding.id)
    rebound = calendar_db.create_external_binding(
        account_id=account.id,
        calendar_id=calendar.id,
        remote_calendar_id="remote-calendar",
        remote_display_name="Remote Calendar Rebound",
    )

    assert rebound.id == binding.id
    assert rebound.sync_enabled is True
    assert rebound.disabled_at is None
    assert rebound.deleted_at is None
    assert rebound.remote_display_name == "Remote Calendar Rebound"


def test_external_binding_rejects_non_active_account(calendar_db: CalendarDatabase) -> None:
    calendar = _create_calendar(calendar_db)
    account = calendar_db.create_external_account(
        tenant_id="default",
        user_id=1,
        provider="caldav",
        display_name="Fastmail",
        secret_ref=None,
        status="revoked",
    )

    with pytest.raises(CalendarValidationError):
        calendar_db.create_external_binding(
            account_id=account.id,
            calendar_id=calendar.id,
            remote_calendar_id="remote-calendar",
        )


@pytest.mark.parametrize("account_state", ["inactive", "revoked", "deleted"])
def test_due_scan_excludes_non_active_accounts(calendar_db: CalendarDatabase, account_state: str) -> None:
    calendar = _create_calendar(calendar_db)
    account = calendar_db.create_external_account(
        tenant_id="default",
        user_id=1,
        provider="caldav",
        display_name="Fastmail",
        secret_ref=None,
    )
    binding = calendar_db.create_external_binding(
        account_id=account.id,
        calendar_id=calendar.id,
        remote_calendar_id="remote-calendar",
        next_scan_at="2026-06-05T17:00:00+00:00",
    )
    with calendar_db.transaction() as conn:
        if account_state == "deleted":
            conn.execute(
                "UPDATE external_calendar_accounts SET deleted_at = ? WHERE id = ?",
                ("2026-06-05T17:00:00+00:00", account.id),
            )
        elif account_state == "revoked":
            conn.execute(
                """
                UPDATE external_calendar_accounts
                SET status = 'revoked', revoked_at = ?
                WHERE id = ?
                """,
                ("2026-06-05T17:00:00+00:00", account.id),
            )
        else:
            conn.execute(
                "UPDATE external_calendar_accounts SET status = 'inactive' WHERE id = ?",
                (account.id,),
            )

    due_bindings = calendar_db.list_sync_enabled_bindings_due_for_scan(now_iso="2026-06-05T18:00:00+00:00")

    assert binding.id not in {due_binding.id for due_binding in due_bindings}


def test_destructive_account_cleanup_preserves_copied_tldw_item(calendar_db: CalendarDatabase) -> None:
    calendar = _create_calendar(calendar_db)
    account = calendar_db.create_external_account(
        tenant_id="default",
        user_id=1,
        provider="caldav",
        display_name="Fastmail",
        secret_ref=None,
    )
    binding = calendar_db.create_external_binding(
        account_id=account.id,
        calendar_id=calendar.id,
        remote_calendar_id="remote-calendar",
    )
    start = datetime(2026, 6, 5, 17, 0, tzinfo=timezone.utc)
    provider_item = calendar_db.upsert_provider_item(
        calendar_id=calendar.id,
        external_binding_id=binding.id,
        source_uid="remote-event-1",
        title="Imported meeting",
        start_at=start.isoformat(),
        end_at=(start + timedelta(hours=1)).isoformat(),
    )
    copied_item = calendar_db.create_item(
        calendar_id=calendar.id,
        kind="event",
        title="Copied meeting",
        start_at=start.isoformat(),
        end_at=(start + timedelta(hours=1)).isoformat(),
        copied_from_item_id=provider_item.id,
    )

    calendar_db.delete_external_account(
        account.id,
        destructive_imported_record_cleanup=True,
    )

    copied_after_cleanup = calendar_db.get_item(copied_item.id, include_deleted=True)
    assert copied_after_cleanup.source_owner == "tldw"
    assert copied_after_cleanup.copied_from_item_id is None


def test_tag_overlays_batch_filters_actor_body_deletion_and_requested_ids(
    calendar_db: CalendarDatabase,
) -> None:
    calendar = _create_calendar(calendar_db)
    items = [
        calendar_db.create_item(
            calendar_id=calendar.id, kind="event", title=f"Item {index}", start_at="2026-06-05T09:00:00Z"
        )
        for index in range(3)
    ]
    first = calendar_db.create_annotation(calendar_item_id=items[1].id, author_user_id=1, body="", tags_json=["a"])
    second = calendar_db.create_annotation(calendar_item_id=items[0].id, author_user_id=1, body="", tags_json=["b"])
    third = calendar_db.create_annotation(calendar_item_id=items[1].id, author_user_id=1, body="", tags_json=["c"])
    calendar_db.create_annotation(calendar_item_id=items[1].id, author_user_id=2, body="", tags_json=["private"])
    calendar_db.create_annotation(calendar_item_id=items[1].id, author_user_id=1, body="Comment", tags_json=["comment"])
    calendar_db.create_annotation(calendar_item_id=items[2].id, author_user_id=1, body="", tags_json=["outside"])
    deleted = calendar_db.create_annotation(calendar_item_id=items[1].id, author_user_id=1, body="", tags_json=["deleted"])
    calendar_db.delete_annotation(deleted.id)

    overlays = calendar_db.list_tag_overlays_for_items(
        iter([items[1].id, items[0].id, items[1].id, -1]), author_user_id=1
    )

    assert overlays == {items[1].id: [first, third], items[0].id: [second]}


def test_tag_overlays_batch_returns_empty_without_opening_connection(
    calendar_db: CalendarDatabase, monkeypatch: MonkeyPatch,
) -> None:
    def unexpected_connection() -> None:
        pytest.fail("An empty overlay batch must not open a DB connection")

    monkeypatch.setattr(calendar_db, "connection", unexpected_connection)

    assert calendar_db.list_tag_overlays_for_items(iter([]), author_user_id=1) == {}


def test_tag_overlays_batch_reads_fifty_items_in_one_select(calendar_db: CalendarDatabase) -> None:
    calendar = _create_calendar(calendar_db)
    item_ids: list[int] = []
    for index in range(50):
        item = calendar_db.create_item(
            calendar_id=calendar.id, kind="event", title=f"Item {index}", start_at="2026-06-05T09:00:00Z"
        )
        item_ids.append(item.id)
        calendar_db.create_annotation(calendar_item_id=item.id, author_user_id=1, body="", tags_json=["tag"])
    statements: list[str] = []
    with calendar_db.transaction() as conn:
        conn.set_trace_callback(statements.append)
        try:
            overlays = calendar_db.list_tag_overlays_for_items(iter(item_ids), author_user_id=1)
        finally:
            conn.set_trace_callback(None)

    assert len(overlays) == 50
    assert len([sql for sql in statements if sql.lstrip().upper().startswith("SELECT")]) == 1


def test_remote_tombstone_cleanup_preserves_copied_tldw_item(calendar_db: CalendarDatabase) -> None:
    calendar = _create_calendar(calendar_db)
    account = calendar_db.create_external_account(
        tenant_id="default",
        user_id=1,
        provider="caldav",
        display_name="Fastmail",
        secret_ref=None,
    )
    binding = calendar_db.create_external_binding(
        account_id=account.id,
        calendar_id=calendar.id,
        remote_calendar_id="remote-calendar",
    )
    start = datetime(2026, 6, 5, 17, 0, tzinfo=timezone.utc)
    provider_item = calendar_db.upsert_provider_item(
        calendar_id=calendar.id,
        external_binding_id=binding.id,
        source_uid="remote-event-1",
        title="Imported meeting",
        start_at=start.isoformat(),
        end_at=(start + timedelta(hours=1)).isoformat(),
    )
    copied_item = calendar_db.create_item(
        calendar_id=calendar.id,
        kind="event",
        title="Copied meeting",
        start_at=start.isoformat(),
        end_at=(start + timedelta(hours=1)).isoformat(),
        copied_from_item_id=provider_item.id,
    )
    remote_deleted_at = (start + timedelta(days=1)).isoformat()
    calendar_db.mark_provider_item_remote_deleted(
        external_binding_id=binding.id,
        source_uid="remote-event-1",
        remote_deleted_at=remote_deleted_at,
    )

    deleted_count = calendar_db.delete_remote_tombstones_eligible_for_cleanup(
        before_iso=(start + timedelta(days=2)).isoformat()
    )

    copied_after_cleanup = calendar_db.get_item(copied_item.id, include_deleted=True)
    assert deleted_count == 1
    assert copied_after_cleanup.source_owner == "tldw"
    assert copied_after_cleanup.copied_from_item_id is None


def test_connection_configures_wal_and_busy_timeout(tmp_path: Path) -> None:
    """File-backed Calendar connections enable WAL, busy_timeout, and foreign keys."""
    db = CalendarDatabase(db_path=tmp_path / "wal_calendar.db")
    with db.connection() as conn:
        journal_mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        busy_timeout = int(conn.execute("PRAGMA busy_timeout").fetchone()[0])
        foreign_keys = int(conn.execute("PRAGMA foreign_keys").fetchone()[0])
    assert journal_mode == "wal"
    assert busy_timeout > 0
    assert foreign_keys == 1


def test_ensure_schema_is_memoized_per_resolved_path_and_skips_begin_before_ddl(
    tmp_path: Path, monkeypatch: MonkeyPatch,
) -> None:
    """Repeated repository opens skip DDL via schema_once and never start BEGIN before DDL."""
    from tldw_Server_API.app.core.DB_Management import schema_once

    schema_once.reset("calendar")
    db_path = tmp_path / "memo_calendar.db"
    apply_calls: list[Path] = []
    transaction_calls_during_schema = 0
    original_apply = CalendarDatabase._apply_schema
    original_transaction = CalendarDatabase.transaction
    in_apply = False

    def traced_apply(self: CalendarDatabase) -> None:
        nonlocal in_apply
        apply_calls.append(self.db_path)
        in_apply = True
        try:
            original_apply(self)
        finally:
            in_apply = False

    def traced_transaction(self: CalendarDatabase) -> AbstractContextManager[sqlite3.Connection]:
        nonlocal transaction_calls_during_schema
        if in_apply:
            transaction_calls_during_schema += 1
        return original_transaction(self)

    monkeypatch.setattr(CalendarDatabase, "_apply_schema", traced_apply)
    monkeypatch.setattr(CalendarDatabase, "transaction", traced_transaction)

    # First open creates the file (unmemoized), second memoizes it, subsequent opens skip DDL.
    CalendarDatabase(db_path=db_path)
    CalendarDatabase(db_path=db_path)
    assert len(apply_calls) == 2

    CalendarDatabase(db_path=db_path)
    CalendarDatabase(db_path=tmp_path / "." / "memo_calendar.db")
    assert len(apply_calls) == 2
    assert transaction_calls_during_schema == 0

    # If a table is dropped, verify() detects it and rebuilds the schema.
    with CalendarDatabase(db_path=db_path).connection() as conn:
        conn.execute("DROP TABLE calendar_links")
        conn.commit()
    CalendarDatabase(db_path=db_path)
    assert len(apply_calls) == 3
