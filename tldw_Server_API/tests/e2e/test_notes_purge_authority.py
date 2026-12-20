"""The actual home routes bind one affirmative decision to its actor, selection and backups."""

import base64
import hashlib
import json
import secrets

import pytest

from tldw_Server_API.app.core.DB_Management.notes_deletion_home import NotesDeletionHome
from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import LedgerLocation, NotesDeletionLedger
from tldw_Server_API.tests.e2e import test_chatbook_sync_v2_restore as transport
from tldw_Server_API.tests.e2e import test_notes_first_link_inventory as inventory

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]
harness = transport.harness
journal = inventory.journal
BASE = "/api/v1/sync"
PATH = BASE + "/notes/purges"
OWNER = "user-1"
FEATURE = "notes.purge.v1"


def register(client, device, proof):
    return client.post(
        BASE + "/devices/register",
        json={
            "device_id": device,
            "display_name": device,
            "client_type": "chatbook",
            "capabilities": {
                "features": {
                    FEATURE: {
                        "version": 1,
                        "available": True,
                        "proof_sha256": digest(proof),
                    }
                }
            },
        },
    )


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


@pytest.fixture
def home(journal, tmp_path_factory, tmp_path, monkeypatch, request):
    return provision_home(journal, tmp_path_factory, tmp_path, monkeypatch, reserved=getattr(request, "param", None) == "reserved")


def provision_home(journal, tmp_path_factory, tmp_path, monkeypatch, *, reserved=False):
    """Provision the real external ledger for the supplied authenticated product and journal."""
    client = journal.client
    proofs = {name: secrets.token_hex(32) for name in ("device-a", "device-b")}
    for device, proof in proofs.items():
        assert register(client, device, proof).status_code == 200
    if reserved:
        reserved = client.post(BASE + "/profile/bootstrap", json={
            "mode": "offline_sync", "device_id": "device-a", "requested_domains": [],
            "client_instance": {"manual_profile_reservation_v1": True},
        })
        assert reserved.is_success, reserved.text
    bootstrap = client.post(BASE + "/profile/bootstrap", json={"mode": "server_frontend", "device_id": "device-a"})
    assert bootstrap.status_code == 200, bootstrap.text
    dataset = bootstrap.json()["active_dataset_id"]
    scope = {"authority_id": "home-1", "owner_id": OWNER, "dataset_id": dataset, "dataset_generation": "original"}
    note = journal.chacha_db.add_note("Private title", "private body")
    cap = client.post(BASE + "/notes/first-link-capture", json={"dataset_id": dataset, "device_id": "device-a"})
    assert cap.status_code == 200, cap.text
    head = journal.service.store.get_current_head(dataset, "notes.note", note)
    ext = tmp_path_factory.mktemp("independent-notes-deletions")
    ext.chmod(0o700)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    backups = tmp_path / "backups"
    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(backups))
    key = secrets.token_bytes(32)
    ledger, genesis = NotesDeletionLedger.provision(
        LedgerLocation(ext / "notes.db", tmp_path, backups), authority_id=scope["authority_id"], key=key
    )
    monkeypatch.setenv(
        "SYNC_V2_NOTES_DELETION_BINDINGS",
        json.dumps(
            {
                OWNER: {
                    dataset: {
                        "authority_id": scope["authority_id"],
                        "generation": "original",
                        "default_personal": True,
                        "ledger_id": ledger.ledger_id,
                        "path": str(ledger.location.path),
                        "key": base64.b64encode(key).decode(),
                        "genesis_mac": genesis.mac,
                    }
                }
            }
        ),
    )
    from tldw_Server_API.app.core.DB_Management import sync_owner_storage

    config = journal.service.store.db.backend.config
    monkeypatch.setattr(sync_owner_storage, "chacha_notes_db_for_user", lambda owner: journal.chacha_db)
    if journal.service.store.db.backend_type.value == "postgresql":
        from urllib.parse import quote

        url = (
            f"postgresql://{quote(config.pg_user, safe='')}:{quote(config.pg_password or '', safe='')}"
            f"@{config.pg_host}:{config.pg_port}/{quote(config.pg_database, safe='')}"
        )
        monkeypatch.setenv("SYNC_V2_DATABASE_URL", url)
    else:
        monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(config.sqlite_path))
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SINGLE_USER_TEST_API_KEY", secrets.token_urlsafe(32))
    journal.service.notes_deletion_home = NotesDeletionHome(journal.service.store.db)
    journal.service.notes_deletion_home.enroll(OWNER, dataset)
    item = {
        "note_id": note,
        "incarnation_id": head.client_envelope_id,
        "expected_head": {
            "server_cursor": head.server_cursor,
            "object_revision": head.object_revision,
            "object_hash": head.payload_hash,
        },
        "include_active_copies": True,
    }
    return journal, scope, proofs, item, ledger, genesis


def proof_header(secret):
    return {"X-Notes-Replica-Proof": secret}


def preview(home, **overrides):
    journal, scope, proofs, item, _, _ = home
    return journal.client.post(
        PATH + "/preview",
        headers=proof_header(proofs["device-a"]),
        json={"scope": scope, "origin_device_id": "device-a", "items": [item], **overrides},
    )


def submit(home, plan, *, key="key-1", **updates):
    journal, scope, proofs, _, _, _ = home
    return journal.client.post(
        PATH + "/commit",
        headers={**proof_header(proofs["device-a"]), "Idempotency-Key": key},
        json={
            "dataset_id": scope["dataset_id"],
            "device_id": "device-a",
            "plan_id": plan["plan_id"],
            "consent_id": plan["consent_id"],
            "confirmed": True,
            **updates,
        },
    )


@pytest.mark.parametrize("home", ["reserved"], indirect=True)
def test_purge_proof_requires_this_devices_notes_selection_for_a_new_decision(home):
    journal, scope, proofs, item, _, _ = home
    result = journal.client.post(
        PATH + "/preview", headers=proof_header(proofs["device-b"]),
        json={"scope": scope, "origin_device_id": "device-b", "items": [item]},
    )
    assert result.status_code == 404
    assert preview(home).is_success


def test_scoped_negotiation_and_one_consent_survive_lost_response(home):
    journal, scope, proofs, item, ledger, genesis = home
    client = journal.client
    cap = client.get(BASE + "/capabilities", params={"dataset_id": scope["dataset_id"]})
    assert cap.json().get("features", {}).get(FEATURE, {}).get("available") is True
    plan = preview(home)
    assert plan.status_code == 200, plan.text
    plan = plan.json()
    assert plan["scope"] == scope and plan["items"] == [item]
    assert ledger.recover(genesis).head == genesis
    assert submit(home, plan, confirmed=False).status_code == 400
    assert ledger.recover(genesis).head == genesis
    first = submit(home, plan)
    assert first.status_code == 202, first.text
    receipt = first.json()
    retry = submit(home, plan)
    assert retry.status_code == 202 and retry.json() == receipt
    assert submit(home, plan, consent_id="different").status_code == 409
    assert ledger.recover(genesis).head.sequence == 1
    assert journal.chacha_db.get_note_by_id(item["note_id"], include_deleted=True) is None
    params = {
        "dataset_id": scope["dataset_id"],
        "dataset_generation": scope["dataset_generation"],
        "device_id": "device-b",
        "after": 0,
        "limit": 1,
    }
    feed = client.get(PATH + "/barriers", params=params, headers=proof_header(proofs["device-b"]))
    assert feed.status_code == 200, feed.text
    assert feed.json()["barriers"] == [receipt["barrier"]]
    assert feed.json()["has_more"] is False
    assert set(receipt["barrier"]["items"][0]) == {"note_id", "incarnation_id"}
    detail = PATH + "/" + receipt["purge_id"]

    def status():
        return client.get(
            detail,
            params={"dataset_id": scope["dataset_id"], "device_id": "device-a"},
            headers=proof_header(proofs["device-a"]),
        ).json()

    assert status()["backups"] == plan["backups"]
    assert {p["state"] for p in status()["peers"]} == {"pending_offline"}
    ack = {
        **{k: receipt[k] for k in ("barrier_sequence", "purge_id")},
        "scope": scope,
        "device_id": "device-b",
        "device_incarnation": digest(proofs["device-b"]),
        "result": "owner_applied",
    }
    denied = client.post(detail + "/ack", json=ack, headers=proof_header(proofs["device-a"]))
    assert denied.status_code in (403, 409)
    for _ in range(2):
        response = client.post(detail + "/ack", json=ack, headers=proof_header(proofs["device-b"]))
        assert response.status_code == 200 and response.json() == ack
    assert {p["device_id"]: p["state"] for p in status()["peers"]} == {
        "device-a": "pending_offline",
        "device-b": "owner_applied",
    }


def test_empty_checklist_scan_allows_confirmed_deletion_after_a_native_save(home, tmp_path):
    import sqlite3
    from contextlib import closing

    from tldw_Server_API.app.api.v1.endpoints.notes import _reconcile_note_tasks_after_save
    from tldw_Server_API.app.core.Notes_Tasks.service import NotesTaskService

    journal, scope, _, item, ledger, genesis = home
    db = journal.chacha_db
    note = item["note_id"]
    survivor = db.add_note("Other", "keep this")
    for note_id in (note, survivor):
        _reconcile_note_tasks_after_save(
            db=db,
            note_data=db.get_note_by_id(note_id),
            current_user=transport._test_user(),
            task_service=NotesTaskService(),
        )

    def marker(note_id):
        return db.get_reconciliation_state(owner_user_id=OWNER, dataset_id="local-unbound", note_id=note_id)

    assert marker(note)["status"] == "clean" and marker(note)["item_count"] == 0
    with closing(sqlite3.connect(tmp_path / "before.db")) as before:
        db.get_connection().backup(before)
        review = preview(home)
        assert review.status_code == 200, review.text
        accepted = submit(home, review.json())
        assert accepted.status_code == 202, accepted.text
        assert ledger.recover(genesis).head.sequence == 1
        assert not marker(note) and marker(survivor)
        before.backup(db.get_connection())
        assert marker(note)
        journal.service.notes_deletion_home.require_ready(OWNER, scope["dataset_id"])
        assert db.get_note_by_id(note, include_deleted=True) is None
        assert not marker(note) and marker(survivor)


@pytest.mark.parametrize("independent", ["task", "activity", "other_dataset", "warnings", "items", "cursor", "future"])
def test_independent_task_scope_stays_fenced_at_confirmation_and_recovery(home, independent):
    from tldw_Server_API.app.core.DB_Management.notes_deletion_home import NotesDeletionCleanupPending
    from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import NotePurgeSelection
    from tldw_Server_API.app.core.Sync_Contracts.errors import SyncStoreError

    journal, scope, _, item, ledger, genesis = home
    db = journal.chacha_db
    review = preview(home)
    assert review.status_code == 200, review.text
    note = item["note_id"]
    task_scope = {"owner_user_id": OWNER, "dataset_id": "local-unbound", "note_id": note}
    db.set_reconciliation_state(
        **task_scope,
        note_version=2 if independent == "future" else 1,
        status="warnings" if independent == "warnings" else "clean",
        item_count=int(independent == "items"),
        warning_count=int(independent == "warnings"),
        cursor="pending" if independent == "cursor" else None,
    )
    if independent == "task":
        db.create_task(**task_scope, text="Local task")
    elif independent == "activity":
        db.record_task_event(**task_scope, event_type="task_created", actor_type="user")
    elif independent == "other_dataset":
        with db.transaction() as conn:
            conn.execute(
                "UPDATE note_task_reconciliation_state SET dataset_id='another-dataset' "
                "WHERE owner_user_id=? AND note_id=?",
                (OWNER, note),
            )
    for response in (submit(home, review.json()), preview(home)):
        assert response.status_code == 409 and response.json()["detail"]["error_code"] == "notes_purge_scope_unverified"
    assert ledger.recover(genesis).head == genesis

    # A different historical product can reappear after the independent ledger accepted the deletion.
    selection = NotePurgeSelection(
        OWNER,
        scope["dataset_id"],
        scope["dataset_generation"],
        "notes-purge-v1:restored",
        ((note, item["incarnation_id"]),),
    )
    ledger.append(genesis, "earlier-consent", selection)
    with pytest.raises(NotesDeletionCleanupPending, match="Native Notes cleanup requires recovery") as paused:
        journal.service.notes_deletion_home.require_ready(OWNER, scope["dataset_id"])
    assert isinstance(paused.value.__cause__, SyncStoreError)
    assert str(paused.value.__cause__) == "notes_purge_scope_unverified"
    assert db.get_connection().execute("SELECT 1 FROM notes WHERE id=?", (note,)).fetchone()
    assert (
        db.get_connection()
        .execute(
            "SELECT 1 FROM note_task_reconciliation_state WHERE note_id=?",
            (note,),
        )
        .fetchone()
    )


def test_opted_in_notes_frontier_proves_only_the_retired_sequence(home):
    journal, scope, _, first, _, _ = home
    client = journal.client
    binding = {"dataset_id": scope["dataset_id"], "device_id": "device-a"}
    inventory = BASE + "/notes/first-link-inventory"
    capture = BASE + "/notes/first-link-capture"

    def pages(opted_in):
        query = {"include_retired_cursor": True} if opted_in else {}
        responses = (
            client.get(inventory, params={**binding, **query}),
            client.post(capture, params=query, json=binding),
        )
        for response in responses:
            assert response.status_code == 200, response.text
        return [response.json() for response in responses]

    note = journal.chacha_db.add_note("Retire this", "Private newest text")
    for page in pages(True):
        assert "retired_through_server_cursor" not in page
    head = journal.service.store.get_current_head(scope["dataset_id"], "notes.note", note)
    latest = head.server_cursor
    assert latest > first["expected_head"]["server_cursor"]
    selected = {
        "note_id": note,
        "incarnation_id": head.client_envelope_id,
        "expected_head": {
            "server_cursor": latest,
            "object_revision": head.object_revision,
            "object_hash": head.payload_hash,
        },
        "include_active_copies": True,
    }
    plan = preview(home, items=[selected])
    assert plan.status_code == 200, plan.text
    assert submit(home, plan.json()).status_code == 202
    for page in pages(False):
        assert page["through_server_cursor"] == first["expected_head"]["server_cursor"]
        assert "retired_through_server_cursor" not in page
    for page in pages(True):
        assert page["through_server_cursor"] == first["expected_head"]["server_cursor"]
        assert page.get("retired_through_server_cursor") == latest
        assert note not in str(page) and "Private newest text" not in str(page)

    journal.chacha_db.add_note("Later", "A new Note after deletion")
    after = pages(True)[-1]
    assert after["through_server_cursor"] > latest
    assert after["retired_through_server_cursor"] == latest


@pytest.mark.parametrize("fault", ["legacy_receipt", "rewound_allocator"])
def test_retired_cursor_requires_physical_history_and_a_safe_allocator(home, fault):
    journal, scope, _, item, _, _ = home
    db = journal.service.store.db
    dataset = scope["dataset_id"]
    cursor = item["expected_head"]["server_cursor"]
    plan = preview(home)
    assert plan.status_code == 200
    assert submit(home, plan.json()).status_code == 202
    deletion_home = journal.service.notes_deletion_home
    assert deletion_home.retired_notes_cursor(OWNER, dataset) == cursor
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
    from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase

    if db.backend_type.value == "postgresql":
        with pytest.raises(DatabaseError, match="conflicting Sync ledger owner"):
            deletion_home.retired_notes_cursor("another-owner", dataset)
    other_home = NotesDeletionHome(SyncDatabase(backend=db.backend, user_id="another-owner", initialize=False))
    assert other_home.retired_notes_cursor("another-owner", dataset) is None
    assert deletion_home.retired_notes_cursor(OWNER, "another-dataset") is None

    if fault == "legacy_receipt":
        # Previously deployed barriers had identities and an independent ledger sequence, but no Notes cursor.
        with db.backend.transaction() as conn:
            db.execute("DROP INDEX idx_notes_deletion_retired_cursor", connection=conn)
            db.execute("ALTER TABLE sync_notes_deletion_barriers DROP COLUMN retired_notes_cursor", connection=conn)
        db.ensure_schema()
        result = journal.client.get(
            BASE + "/notes/first-link-inventory",
            params={"device_id": "device-a", "dataset_id": dataset, "include_retired_cursor": True},
        )
        assert result.status_code == 200, result.text
        assert result.json()["through_server_cursor"] == 0
        assert "retired_through_server_cursor" not in result.json()
        assert db.execute("SELECT 1 FROM sync_notes_purge_retired_envelopes WHERE dataset_id=?", (dataset,)).rows
        return

    with db.backend.transaction() as conn:
        if db.backend_type.value == "postgresql":
            db.execute(
                "SELECT setval(pg_get_serial_sequence('sync_envelopes','server_sequence'), ?, false)",
                (cursor,),
                connection=conn,
            )
        else:
            db.execute("UPDATE sqlite_sequence SET seq=? WHERE name='sync_envelopes'", (cursor - 1,), connection=conn)
    from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import LedgerUnavailable

    with pytest.raises(LedgerUnavailable, match="Notes journal sequence"):
        deletion_home.retired_notes_cursor(OWNER, dataset)
    journal.chacha_db.add_note("Must remain local", "new bytes")
    response = journal.client.post(
        BASE + "/notes/first-link-capture", json={"device_id": "device-a", "dataset_id": dataset}
    )
    assert response.status_code == 503, response.text
    assert not db.execute("SELECT 1 FROM sync_envelopes WHERE dataset_id=?", (dataset,)).rows


def test_stale_or_widened_plan_never_appends(home):
    journal, scope, _, item, ledger, genesis = home
    plan = preview(home)
    assert plan.status_code == 200, plan.text
    assert submit(home, plan.json(), items=[item]).status_code == 422
    transport._register_device(journal.client, "legacy", "Offline legacy")
    result = submit(home, plan.json())
    assert result.status_code == 409 and result.json()["detail"]["error_code"] == "notes_purge_peer_unsupported"
    assert preview(home).status_code == 409
    assert ledger.recover(genesis).head == genesis
    assert journal.chacha_db.get_note_by_id(item["note_id"])["content"] == "private body"


def test_other_owner_and_other_incarnation_cannot_obtain_a_plan(home):
    journal, scope, proofs, item, ledger, genesis = home
    assert preview(home, scope={**scope, "owner_id": "another"}).status_code == 404
    assert preview(home, items=[{**item, "incarnation_id": "other-incarnation"}]).status_code == 409
    assert register(journal.client, "device-a", proofs["device-b"]).status_code == 409
    result = journal.client.post(
        PATH + "/preview",
        headers=proof_header(proofs["device-b"]),
        json={"scope": scope, "origin_device_id": "device-a", "items": [item]},
    )
    assert result.status_code == 409
    assert ledger.recover(genesis).head == genesis


def test_expired_identical_selection_can_reuse_consent_and_changed_membership_cannot(home):
    journal, _, _, _, ledger, genesis = home
    first = preview(home).json()
    journal.service.store.db.execute("UPDATE sync_notes_purge_plans SET expires=0 WHERE plan_id=?", (first["plan_id"],))
    assert submit(home, first).status_code == 409
    again = preview(home).json()
    assert again["plan_id"] != first["plan_id"]
    assert again["consent_id"] == first["consent_id"]
    assert register(journal.client, "device-c", secrets.token_hex(32)).status_code == 200
    assert submit(home, again).json()["detail"]["error_code"] == "notes_purge_plan_changed"
    changed = preview(home).json()
    assert changed["consent_id"] != again["consent_id"]
    assert ledger.recover(genesis).head == genesis


def test_external_acceptance_recovers_exact_receipt_when_home_progress_is_lost(home, monkeypatch):
    journal, scope, proofs, _, ledger, genesis = home
    plan = preview(home).json()
    db = journal.service.store.db
    execute = db.execute

    def crash_before_home_install(sql, *args, **kwargs):
        if "UPDATE sync_notes_deletion_home" in sql and "quarantined=1" in sql:
            raise RuntimeError("interrupted after independent append")
        return execute(sql, *args, **kwargs)

    with monkeypatch.context() as crash:
        crash.setattr(db, "execute", crash_before_home_install)
        assert submit(home, plan).status_code == 500
    assert ledger.recover(genesis).head.sequence == 1
    db.execute("DELETE FROM sync_notes_purge_plans")
    receipt = submit(home, plan)
    assert receipt.status_code == 202, receipt.text
    assert ledger.recover(genesis).head.sequence == 1
    status = journal.client.get(
        PATH + "/" + receipt.json()["purge_id"],
        params={"dataset_id": scope["dataset_id"], "device_id": "device-a"},
        headers=proof_header(proofs["device-a"]),
    ).json()
    assert status["membership_recovered"] is False
    assert all(member["state"] != "owner_applied" for member in status["peers"])


def test_trash_only_confirmation_and_legacy_devices_require_positive_proof(home):
    journal, _, _, item, ledger, genesis = home
    assert preview(home, items=[{**item, "include_active_copies": False}]).status_code == 409
    transport._register_device(journal.client, "old", "Pre-proof enrollment")
    assert register(journal.client, "old", secrets.token_hex(32)).status_code == 409
    assert ledger.recover(genesis).head == genesis


def test_bootstrap_can_pin_a_fresh_incarnation_and_silent_refresh_keeps_it(harness):
    secret = secrets.token_hex(32)
    base = {"mode": "server_frontend", "device_id": "fresh-first-bootstrap"}
    feature = {"version": 1, "available": True, "proof_sha256": digest(secret)}
    fresh = harness.client.post(
        BASE + "/profile/bootstrap", json={**base, "client_instance": {"features": {FEATURE: feature}}}
    )
    assert fresh.status_code == 200, fresh.text
    assert fresh.json()["capabilities"]["compatibility_flags"]["notes_purge_device_proof_v1"] is True
    assert harness.client.post(BASE + "/profile/bootstrap", json=base).status_code == 200
    assert harness.service.store.get_device(OWNER, base["device_id"]).capabilities["features"][FEATURE] == feature
    assert register(harness.client, base["device_id"], secrets.token_hex(32)).status_code == 409


def test_content_free_reads_infer_enrolled_scope_and_replica_from_proof(home):
    journal, scope, proofs, _, _, _ = home
    plan = preview(home)
    assert plan.status_code == 200, plan.text
    accepted = submit(home, plan.json()).json()
    headers = proof_header(proofs["device-b"])
    detail = journal.client.get(PATH + "/" + accepted["purge_id"], headers=headers)
    assert detail.status_code == 200, detail.text
    assert detail.json()["items"] == accepted["barrier"]["items"]
    feed = journal.client.get(
        PATH + "/barriers",
        params={"dataset_id": scope["dataset_id"], "dataset_generation": scope["dataset_generation"]},
        headers=headers,
    )
    assert feed.status_code == 200 and feed.json()["barriers"] == [accepted["barrier"]]
    invalid = journal.client.get(
        PATH + "/barriers",
        params={"dataset_id": scope["dataset_id"], "dataset_generation": scope["dataset_generation"], "through": 100},
        headers=headers,
    )
    assert invalid.status_code == 422


def test_unqualified_recovery_record_cannot_command_replica_erasure(home):
    from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import NotePurgeSelection

    journal, scope, proofs, item, ledger, genesis = home
    ledger.append(
        genesis,
        "unqualified-operator-record",
        NotePurgeSelection(
            OWNER,
            scope["dataset_id"],
            scope["dataset_generation"],
            "old-operation",
            ((item["note_id"], item["incarnation_id"]),),
        ),
    )
    feed = journal.client.get(
        PATH + "/barriers",
        params={
            "dataset_id": scope["dataset_id"],
            "dataset_generation": scope["dataset_generation"],
            "device_id": "device-b",
        },
        headers=proof_header(proofs["device-b"]),
    )
    assert feed.status_code == 503
    assert "old-operation" not in feed.text


def test_contiguous_device_receipts_rewind_after_home_ack_rollback(home):
    journal, scope, proofs, first, _, _ = home
    client = journal.client
    dataset = scope["dataset_id"]
    note = journal.chacha_db.add_note("Second independent note", "second body")
    captured = client.post(BASE + "/notes/first-link-capture", json={"dataset_id": dataset, "device_id": "device-a"})
    assert captured.status_code == 200, captured.text
    head = journal.service.store.get_current_head(dataset, "notes.note", note)
    second = {
        "note_id": note,
        "incarnation_id": head.client_envelope_id,
        "include_active_copies": True,
        "expected_head": {
            "server_cursor": head.server_cursor,
            "object_revision": head.object_revision,
            "object_hash": head.payload_hash,
        },
    }
    plans = [preview(home, items=[item]).json() for item in (first, second)]
    receipts = []
    for index, plan in enumerate(plans):
        result = submit(home, plan, key=f"accept-{index}")
        assert result.status_code == 202, result.text
        receipts.append(result.json()["barrier"])
    secret = proofs["device-b"]
    params = {
        "dataset_id": dataset,
        "dataset_generation": scope["dataset_generation"],
        "device_id": "device-b",
        "after": receipts[1]["barrier_sequence"],
    }

    def feed():
        response = client.get(PATH + "/barriers", params=params, headers=proof_header(secret))
        assert response.status_code == 200, response.text
        assert response.json()["barriers"] == []
        return response.json()["acknowledged_through"]

    def ack(barrier):
        response = client.post(
            PATH + "/" + barrier["purge_id"] + "/ack",
            headers=proof_header(secret),
            json={
                "scope": scope,
                "device_id": "device-b",
                "device_incarnation": digest(secret),
                "result": "owner_applied",
                "purge_id": barrier["purge_id"],
                "barrier_sequence": barrier["barrier_sequence"],
            },
        )
        assert response.status_code == 200, response.text

    assert feed() == 0
    ack(receipts[1])
    assert feed() == 0
    ack(receipts[0])
    assert feed() == receipts[1]["barrier_sequence"]
    journal.service.store.db.execute("DELETE FROM sync_notes_purge_ack WHERE purge_id=?", (receipts[0]["purge_id"],))
    assert feed() == 0
    denied = client.get(
        BASE + "/pull", params={"dataset_id": dataset, "device_id": "device-b", "cursor": 0, "domain": "notes.note"}
    )
    assert denied.status_code == 409, denied.text
    assert denied.json()["detail"]["error_code"] == "notes_purge_barriers_required"
    ack(receipts[0])
    assert feed() == receipts[1]["barrier_sequence"]


def test_interleaved_offline_push_cannot_publish_after_external_acceptance(home, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    journal, scope, _, item, ledger, genesis = home
    plan = preview(home).json()
    appended = Event()
    stale_saw_external = Event()
    finish_acceptance = Event()
    append = NotesDeletionLedger.append
    recover = NotesDeletionLedger.recover

    def append_then_pause(authority, *args, **kwargs):
        result = append(authority, *args, **kwargs)
        appended.set()
        assert finish_acceptance.wait(15)
        return result

    def observe_old_home(authority, home_stamp, **kwargs):
        page = recover(authority, home_stamp, **kwargs)
        if appended.is_set() and page.head.sequence > home_stamp.sequence:
            stale_saw_external.set()
        return page

    monkeypatch.setattr(NotesDeletionLedger, "append", append_then_pause)
    monkeypatch.setattr(NotesDeletionLedger, "recover", observe_old_home)
    dataset = scope["dataset_id"]
    wire = transport._note_envelope(dataset_id=dataset, object_id=item["note_id"], stable_key="note:" + item["note_id"])

    def push():
        return journal.client.post(
            BASE + "/push", json={"dataset_id": dataset, "device_id": "device-a", "envelopes": [wire]}
        )

    with ThreadPoolExecutor(max_workers=2) as workers:
        commit = workers.submit(submit, home, plan)
        try:
            assert appended.wait(15)
            stale = workers.submit(push)
            assert stale_saw_external.wait(15)
        finally:
            finish_acceptance.set()
        confirmed = commit.result(timeout=20)
        first = stale.result(timeout=20)
    assert confirmed.status_code == 202, confirmed.text
    assert first.status_code == 503 or first.status_code == 200 and not first.json()["accepted"], first.text
    last = push()
    assert last.status_code == 200 and not last.json()["accepted"], last.text
    assert last.json()["rejected"][0]["error_code"] == "note_purged"
    assert journal.chacha_db.get_note_by_id(item["note_id"], include_deleted=True) is None
    assert ledger.recover(genesis).head.sequence == 1


def test_owner_edit_after_preview_and_multi_item_identity_change_refuse_atomically(home):
    journal, _, _, item, ledger, genesis = home
    missing = {**item, "note_id": "another-owned-location"}
    mismatch = preview(home, items=[item, missing])
    assert mismatch.status_code == 404
    plan = preview(home).json()
    journal.chacha_db.update_note(item["note_id"], {"content": "New unsent server revision"}, expected_version=1)
    refused = submit(home, plan)
    assert refused.status_code == 409 and refused.json()["detail"]["error_code"] == "notes_purge_plan_changed"
    assert journal.chacha_db.get_note_by_id(item["note_id"])["content"] == "New unsent server revision"
    assert ledger.recover(genesis).head == genesis


def test_legacy_capability_blob_cannot_impersonate_a_first_registration_proof(home):
    journal, _, proofs, _, ledger, genesis = home
    transport._register_device(journal.client, "legacy", "Earlier registration")
    untrusted_pin = {
        "features": {FEATURE: {"available": True, "version": 1, "proof_sha256": digest(proofs["device-a"])}}
    }
    journal.service.store.db.execute(
        "UPDATE sync_devices SET capabilities_json=? WHERE device_id=?", (json.dumps(untrusted_pin), "legacy")
    )
    refused = preview(home)
    assert refused.status_code == 409 and refused.json()["detail"]["error_code"] == "notes_purge_peer_unsupported"
    assert register(journal.client, "legacy", proofs["device-a"]).status_code == 409
    assert ledger.recover(genesis).head == genesis


def test_wrong_product_owner_never_advertises_or_admits_deletion(home, monkeypatch):
    journal, scope, _, _, ledger, genesis = home
    monkeypatch.setattr(journal.chacha_db, "_owner_user_id", "unrelated-principal")
    response = journal.client.get(BASE + "/capabilities", params={"dataset_id": scope["dataset_id"]})
    assert response.status_code == 200
    assert FEATURE not in response.json().get("features", {})
    assert preview(home).json()["detail"]["error_code"] == "notes_purge_unavailable"
    assert ledger.recover(genesis).head == genesis
