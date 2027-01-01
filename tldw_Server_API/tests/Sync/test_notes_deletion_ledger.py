"""Storage-level qualification for the external Notes deletion ledger."""

import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import (
    LedgerConflict,
    LedgerLocation,
    LedgerStamp,
    LedgerUnavailable,
    NotePurgeSelection,
    NotesDeletionLedger,
)


@pytest.fixture
def location(tmp_path):
    """Use distinct, private simulated live, backup and ledger directories."""
    home = tmp_path / "home"
    backups = tmp_path / "backups"
    external = tmp_path / "deletions"
    for folder in (home, backups, external):
        folder.mkdir(mode=0o700)
    return LedgerLocation(external / "ledger.db", home, backups)


def provision(location):
    return NotesDeletionLedger.provision(location, authority_id="home-a", key=b"k" * 32)


def selected(number=1):
    return NotePurgeSelection("owner-a", "notes", "generation-1", f"purge-{number}", ((f"note-{number}", "original"),))


def test_missing_external_ledger_is_never_created_by_recovery(location):
    ledger, genesis = provision(location)
    location.path.unlink()
    with pytest.raises(LedgerUnavailable):
        ledger.recover(genesis)
    assert not location.path.exists()


def test_provision_never_overwrites_an_existing_ledger(location):
    ledger, genesis = provision(location)
    with pytest.raises(LedgerUnavailable):
        provision(location)
    assert ledger.recover(genesis).head == genesis


@pytest.mark.parametrize("inside", ["home_root", "backup_root"])
def test_ledger_must_be_outside_both_ordinary_roots(location, inside):
    with pytest.raises(ValueError):
        provision(replace(location, path=getattr(location, inside) / "ledger.db"))


def test_symlink_cannot_disguise_included_ledger_directory(location):
    alias = location.path.parent / "alias"
    alias.symlink_to(location.home_root, target_is_directory=True)
    with pytest.raises(ValueError):
        provision(replace(location, path=alias / "ledger.db"))


def test_content_free_barriers_recover_from_an_older_home_snapshot(location):
    ledger, genesis = provision(location)
    first = ledger.append(genesis, "confirmed-plan", selected(1))
    second = ledger.append(first, "confirmed-plan", selected(2))
    third = ledger.append(second, "confirmed-plan", selected(3))
    page = ledger.recover(first, limit=1)
    assert (page.head, page.entries) == (third, ((second, selected(2)),))
    assert ledger.recover(second, limit=1).entries == ((third, selected(3)),)
    assert ledger.recover(third).entries == ()
    assert ledger.append(genesis, "confirmed-plan", selected(1)) == first


def test_stale_home_must_install_unseen_barriers_before_a_new_append(location):
    ledger, genesis = provision(location)
    ledger.append(genesis, "confirmed-plan", selected())
    with pytest.raises(LedgerConflict):
        ledger.append(genesis, "confirmed-plan", selected(2))


def test_same_operation_cannot_expand_scope_or_reuse_a_terminal_identity(location):
    ledger, genesis = provision(location)
    first = ledger.append(genesis, "confirmed-plan", selected(1))
    with pytest.raises(LedgerConflict):
        ledger.append(first, "confirmed-plan", replace(selected(), owner_id="owner-b"))
    with pytest.raises(LedgerConflict):
        ledger.append(first, "confirmed-plan", replace(selected(2), items=(("note-1", "reminted"),)))
    assert ledger.recover(first).entries == ()


def test_independent_scopes_can_use_the_same_wire_identity(location):
    ledger, genesis = provision(location)
    one = ledger.append(genesis, "confirmed-plan", selected(1))
    other = replace(selected(2), owner_id="owner-b", items=selected(1).items)
    assert ledger.recover(one).entries == ()
    two = ledger.append(one, "confirmed-plan", other)
    assert ledger.recover(one).entries == ((two, other),)


def test_older_external_copy_is_rejected_against_a_newer_home_stamp(location):
    ledger, genesis = provision(location)
    older = location.path.parent / "snapshot.db"
    shutil.copyfile(location.path, older)
    first = ledger.append(genesis, "confirmed-plan", selected())
    shutil.copyfile(older, location.path)
    with pytest.raises(LedgerUnavailable):
        ledger.recover(first)
    with pytest.raises(LedgerUnavailable):
        ledger.append(first, "confirmed-plan", selected(2))
    # No independent newer witness exists when the operator also rolls back the home.
    assert ledger.recover(genesis).head == genesis


def test_valid_fork_of_the_same_length_is_detected_by_home_stamp(location):
    ledger, genesis = provision(location)
    older = location.path.parent / "before.db"
    shutil.copyfile(location.path, older)
    first = ledger.append(genesis, "confirmed-plan", selected())
    shutil.copyfile(older, location.path)
    ledger.append(genesis, "confirmed-plan", selected(2))
    with pytest.raises(LedgerUnavailable):
        ledger.recover(first)


@pytest.mark.parametrize(
    "mutation",
    [
        "UPDATE entries SET selection = '{}'",
        "UPDATE entries SET mac = 'broken'",
        "DELETE FROM entries WHERE sequence = 1",
        "UPDATE identity SET head_sequence = 0",
    ],
)
def test_damaged_history_rejects_even_old_home_stamps(location, mutation):
    ledger, genesis = provision(location)
    ledger.append(genesis, "confirmed-plan", selected())
    with sqlite3.connect(location.path) as conn:
        conn.execute(mutation)
    with pytest.raises(LedgerUnavailable):
        ledger.recover(genesis)


def test_wrong_authority_key_ledger_id_and_relocated_file_are_rejected(location):
    ledger, genesis = provision(location)
    for impostor in (
        replace(ledger, authority_id="home-b"),
        replace(ledger, key=b"z" * 32),
        replace(ledger, ledger_id="foreign"),
    ):
        with pytest.raises(LedgerUnavailable):
            impostor.recover(genesis)
    moved = location.path.with_name("moved.db")
    location.path.rename(moved)
    with pytest.raises(LedgerUnavailable):
        replace(ledger, location=replace(location, path=moved)).recover(genesis)


def test_concurrent_same_operation_has_one_receipt(location):
    ledger, genesis = provision(location)
    with ThreadPoolExecutor(max_workers=4) as pool:
        stamps = list(pool.map(lambda _: ledger.append(genesis, "confirmed-plan", selected()), range(8)))
    assert len(set(stamps)) == 1
    assert len(ledger.recover(genesis).entries) == 1


def test_unverified_stamp_and_duplicate_or_unbounded_items_are_rejected(location):
    ledger, genesis = provision(location)
    with pytest.raises(LedgerUnavailable):
        ledger.recover(LedgerStamp(ledger.ledger_id, 0, "0" * 64))
    for items in (
        (),
        (("note-1", "a"), ("note-1", "b")),
        (("note-1", "a", "content"),),
        tuple((f"note-{i}", "active") for i in range(101)),
    ):
        with pytest.raises(ValueError):
            replace(selected(), items=items)


def test_restoring_an_actual_home_db_replays_missing_external_identities(location):
    """Restore an old synthetic consumer DB; use its recovered stamp to catch up."""
    from contextlib import closing

    ledger, genesis = provision(location)
    live = location.home_root / "projection.db"
    backup = location.backup_root / "old.db"
    with closing(sqlite3.connect(live)) as conn, closing(sqlite3.connect(backup)) as arch:
        conn.execute("CREATE TABLE stamp (ledger_id TEXT, seq INTEGER, mac TEXT)")
        conn.execute("CREATE TABLE installed (note_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO stamp VALUES (?, ?, ?)", (genesis.ledger_id, 0, genesis.mac))
        conn.commit()
        conn.backup(arch)
        first = ledger.append(genesis, "confirmed-plan", selected(1))
        conn.execute("INSERT INTO installed VALUES ('note-1')")
        conn.execute("UPDATE stamp SET seq=?, mac=?", (first.sequence, first.mac))
        conn.commit()
        arch.backup(conn)
        restored = LedgerStamp(*conn.execute("SELECT * FROM stamp").fetchone())
        assert restored == genesis
        assert conn.execute("SELECT * FROM installed").fetchall() == []
        page = ledger.recover(restored)
        with conn:
            for stamp, selection in page.entries:
                conn.executemany("INSERT INTO installed VALUES (?)", [(note_id,) for note_id, _ in selection.items])
                conn.execute("UPDATE stamp SET seq=?, mac=?", (stamp.sequence, stamp.mac))
        assert conn.execute("SELECT * FROM installed").fetchall() == [("note-1",)]
        assert ledger.recover(LedgerStamp(*conn.execute("SELECT * FROM stamp").fetchone())).entries == ()


def test_distinct_simultaneous_operations_cannot_both_append_on_stale_home(location):
    ledger, genesis = provision(location)

    def issue(number):
        try:
            return ledger.append(genesis, "confirmed-plan", selected(number))
        except LedgerConflict:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(issue, (1, 2)))
    assert sum(receipt is not None for receipt in receipts) == 1
    assert len(ledger.recover(genesis).entries) == 1


def test_missing_home_stamp_never_accepts_an_empty_ledger(location):
    ledger, _ = provision(location)
    with pytest.raises(LedgerUnavailable):
        ledger.recover(None)


def test_damaged_database_or_nonprivate_replacement_pauses_recovery(location):
    ledger, genesis = provision(location)
    location.path.chmod(0o644)
    with pytest.raises(LedgerUnavailable):
        ledger.recover(genesis)
    location.path.chmod(0o600)
    location.path.write_bytes(b"invalid database")
    with pytest.raises(LedgerUnavailable):
        ledger.recover(genesis)


def test_altered_schema_cannot_acknowledge_a_barrier_that_was_never_written(location):
    ledger, genesis = provision(location)
    with sqlite3.connect(location.path) as conn:
        conn.execute("CREATE TRIGGER broken BEFORE INSERT ON entries BEGIN SELECT RAISE(IGNORE); END")
    with pytest.raises(LedgerUnavailable):
        ledger.append(genesis, "confirmed-plan", selected())


def test_shared_protocol_fixture_can_supply_only_public_barrier_identities(location):
    import json

    fixture = Path(__file__).resolve().parents[3] / "Docs/API/fixtures/notes-purge-v1.json"
    barrier = json.loads(fixture.read_text())["examples"]["commit"]["response"]["barrier"]
    scope = barrier["scope"]
    ledger, genesis = NotesDeletionLedger.provision(location, authority_id=scope["authority_id"], key=b"k" * 32)
    selection = NotePurgeSelection(
        scope["owner_id"],
        scope["dataset_id"],
        scope["dataset_generation"],
        barrier["purge_id"],
        tuple((item["note_id"], item["incarnation_id"]) for item in barrier["items"]),
    )
    stamp = ledger.append(genesis, "confirmed-plan", selection)
    assert ledger.recover(genesis).entries == ((stamp, selection),)


def test_interrupted_header_write_rolls_back_barrier_insert(location, monkeypatch):
    ledger, genesis = provision(location)
    connect = sqlite3.connect

    def deny_head_update(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_authorizer(
            lambda action, table, *_: (
                sqlite3.SQLITE_DENY if (action, table) == (sqlite3.SQLITE_UPDATE, "identity") else sqlite3.SQLITE_OK
            )
        )
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", deny_head_update)
        with pytest.raises(LedgerUnavailable):
            ledger.append(genesis, "confirmed-plan", selected())
    assert ledger.recover(genesis).head == genesis
    assert ledger.append(genesis, "confirmed-plan", selected()).sequence == 1


def test_valid_record_order_is_independent_of_user_selection_order(location):
    ledger, genesis = provision(location)
    selection = replace(selected(), items=(("note-b", "b"), ("note-a", "a")))
    first = ledger.append(genesis, "confirmed-plan", selection)
    assert ledger.append(genesis, "confirmed-plan", replace(selection, items=tuple(reversed(selection.items)))) == first


def test_same_identity_selection_with_a_different_consent_cannot_reuse_the_receipt(location):
    ledger, genesis = provision(location)
    first = ledger.append(genesis, "confirmation-1", selected())
    with pytest.raises(LedgerConflict):
        ledger.append(first, "confirmation-2", selected())
    assert b"confirmation-1" not in location.path.read_bytes()


@given(st.lists(st.uuids(), min_size=1, max_size=100, unique=True))
def test_selection_order_preserves_scoped_identities_in_its_stored_form(identities):
    """Wire ordering must not affect idempotency or drop any original incarnation."""
    pairs = tuple((str(value), "original") for value in identities)
    selection = replace(selected(), items=pairs)
    assert selection.items == tuple(sorted(pairs))
    assert replace(selection, items=tuple(reversed(pairs))) == selection
    assert NotePurgeSelection._parse(selection._document()) == selection
