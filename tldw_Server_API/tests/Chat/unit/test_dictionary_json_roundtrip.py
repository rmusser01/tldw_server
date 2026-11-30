"""Dictionary JSON keeps browser numeric meaning and exported timing policy."""

import json

import pytest

from tldw_Server_API.app.core.Character_Chat.chat_dictionary import ChatDictionaryService
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, InputError

pytestmark = pytest.mark.integration
TIMING = {"sticky": 3, "cooldown": 4, "delay": 2}


@pytest.fixture(params=["sqlite", "postgres"])
def dictionary_service(request, tmp_path):
    """Use actual storage; PostgreSQL uses the official restricted per-test role."""
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    db = CharactersRAGDB(tmp_path / "dictionary-json.db", client_id="1", **({"backend": backend} if backend else {}))
    try:
        yield ChatDictionaryService(db)
    finally:
        db.close_all_connections()


def test_json_probability_one_survives_browser_number_encoding(dictionary_service):
    service = dictionary_service
    source = service.create_dictionary("Browser source")
    service.add_entry(source, pattern="B03-RAW-742", replacement="B03-COOKED-742", probability=1.0)
    exported = service.export_to_json(source)
    exported["name"] = "Browser imported"
    # JSON.stringify serializes numeric 1.0 as 1; both represent certainty here.
    exported["entries"][0]["probability"] = int(exported["entries"][0]["probability"])
    imported = service.import_from_json(json.loads(json.dumps(exported, default=str)))
    actual = service.get_entries(imported)[0]
    assert actual["probability"] == 1.0  # nosec B101 - persisted probability must survive browser JSON roundtrip.
    assert service.process_text("B03-RAW-742", dictionary_id=imported) == "B03-COOKED-742"  # nosec B101 - certainty gives deterministic real processing, without mocking RNG.


def test_json_export_uses_structured_timed_effects(dictionary_service):
    service = dictionary_service
    source = service.create_dictionary("Timed source")
    service.add_entry(source, pattern="raw", replacement="cooked", timed_effects=TIMING)
    exported = service.export_to_json(source)
    assert exported["entries"][0]["timed_effects"] == TIMING  # nosec B101 - the shipped JSON importer accepts a timing object, not an encoded string.


def test_json_import_retains_timed_effects(dictionary_service):
    service = dictionary_service
    imported = service.import_from_json(
        {
            "name": "Timed imported",
            "entries": [
                {"pattern": "raw", "replacement": "cooked", "timed_effects": TIMING},
            ],
        }
    )
    actual = service.get_entries(imported)[0]
    assert json.loads(actual["timed_effects"]) == TIMING  # nosec B101 - import must retain actual saved timing policy rather than dropping it.


@pytest.mark.parametrize(("value", "expected"), [(50, 0.5), (100, 1.0), (0.5, 0.5)])
def test_json_import_preserves_legacy_percentage_and_fraction_values(dictionary_service, value, expected):
    service = dictionary_service
    imported = service.import_from_json(
        {
            "name": "Compatible probability",
            "entries": [
                {"pattern": "raw", "replacement": "cooked", "probability": value},
            ],
        }
    )
    assert service.get_entries(imported)[0]["probability"] == expected  # nosec B101 - retain existing percentage imports and ordinary fractional JSON values.


def test_json_import_accepts_previously_exported_timing_string(dictionary_service):
    service = dictionary_service
    imported = service.import_from_json(
        {
            "name": "Archived timing",
            "entries": [
                {"pattern": "raw", "replacement": "cooked", "timed_effects": json.dumps(TIMING)},
            ],
        }
    )
    assert json.loads(service.get_entries(imported)[0]["timed_effects"]) == TIMING  # nosec B101 - existing exported files remain readable after the structured export correction.


@pytest.mark.parametrize("timing", [{"delay": -1}, {"delay": True}, "not-json"])
def test_json_import_rejects_invalid_timing_without_partial_dictionary(dictionary_service, timing):
    service = dictionary_service
    with pytest.raises(InputError):
        service.import_from_json(
            {
                "name": "Invalid timing",
                "entries": [
                    {"pattern": "raw", "replacement": "cooked", "timed_effects": timing},
                ],
            }
        )
    assert not any(row["name"] == "Invalid timing" for row in service.list_dictionaries(include_inactive=True))  # nosec B101 - rejected import must clean its newly created owned dictionary.


def test_direct_legacy_integer_writer_retains_percentage_meaning(dictionary_service):
    service = dictionary_service
    source = service.create_dictionary("Legacy integer writer")
    service.add_entry(source, pattern="raw", replacement="cooked", probability=1)
    assert service.get_entries(source)[0]["probability"] == 0.01  # nosec B101 - the fix belongs at the JSON boundary, not the legacy shared writer.


def _replace_archived_entries(service, dictionary_id, revision, entries):
    """Install an older on-disk snapshot shape without changing live entries."""
    with service.db.transaction() as conn:
        conn.execute(
            "UPDATE dictionary_version_history SET entries_snapshot=? WHERE dictionary_id=? AND revision=?",
            (json.dumps(entries, default=str), dictionary_id, revision),
        )


def test_export_import_clone_retain_all_timing_durations(dictionary_service):
    service = dictionary_service
    effects = {"sticky": 3, "cooldown": 60, "delay": 8}
    original = service.create_dictionary("timing source")
    service.add_entry(original, pattern="word", replacement="x", timed_effects=effects)
    exported = service.export_to_json(original)
    imported = service.import_from_json({**exported, "name": "timing imported"})
    clone = service.clone_dictionary(imported, "timing cloned")
    assert service.export_to_json(imported)["entries"][0]["timed_effects"] == effects  # nosec B101 - regression assertion
    assert service.export_to_json(clone)["entries"][0]["timed_effects"] == effects  # nosec B101 - regression assertion


@pytest.mark.parametrize("encoding", ["object", "string", "absent"])
def test_restore_historical_entry_without_id_or_timestamps(dictionary_service, encoding):
    service = dictionary_service
    original = service.create_dictionary("old dictionary")
    service.add_entry(original, pattern="different", replacement="changed")
    revision = service.list_dictionary_versions(original)[0][0]["revision"]
    effects = {"sticky": 3, "cooldown": 60, "delay": 8}
    old_entry = {"key": " prior ", "content": "old"}
    if encoding != "absent":
        old_entry["timed_effects"] = json.dumps(effects) if encoding == "string" else effects
    _replace_archived_entries(service, original, revision, [old_entry])
    service.revert_dictionary_to_revision(original, revision)
    entry = service.export_to_json(original)["entries"][0]
    assert entry["timed_effects"] == (effects if encoding != "absent" else dict.fromkeys(effects, 0))  # nosec B101 - regression assertion
    assert entry["id"] > 0 and entry["created_at"] is not None  # nosec B101 - regression assertion
    assert entry["pattern"] == " prior "  # nosec B101 - regression assertion


def test_restore_keeps_activity_ids_literal_text_and_entry_dates(dictionary_service):
    service = dictionary_service
    original = service.create_dictionary("stable identities")
    first = service.add_entry(original, pattern=" word ", replacement="X")
    second = service.add_entry(original, pattern="z", replacement="Z")
    with service.db.transaction() as conn:
        conn.execute(
            "UPDATE dictionary_entries SET created_at=?, updated_at=? WHERE id=?",
            ("2001-02-03 04:05:06", "2002-03-04 05:06:07", first),
        )
    service.update_dictionary(original, description="archive these dates")
    before = service.get_entry(first)
    revision = service.list_dictionary_versions(original)[0][0]["revision"]
    service.record_transform_activity(
        original, original_text=" word ", processed_text="X", entries_used=[first],
        replacements=1, iterations=1, token_budget_used=5, processing_time_ms=1,
    )
    service.reorder_entries(original, [second, first])
    service.update_entry(first, replacement="altered")
    service.delete_entry(second)
    service.revert_dictionary_to_revision(original, revision)

    assert [e["id"] for e in service.get_entries(original)] == [first, second]  # nosec B101 - regression assertion
    activities, _ = service.list_transform_activity(original)
    restored = service.get_entry(activities[0]["entries_used"][0])
    assert restored["id"] == first  # nosec B101 - regression assertion
    assert (restored["pattern"], restored["replacement"]) == (" word ", "X")  # nosec B101 - regression assertion
    assert (restored["created_at"], restored["updated_at"]) == (before["created_at"], before["updated_at"])  # nosec B101 - regression assertion
    assert service.process_text("somewordhere | word |", dictionary_id=original) == "somewordhere |X|"  # nosec B101 - regression assertion


def test_restore_foreign_entry_id_rolls_back_entries_metadata_and_history(dictionary_service):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError

    service = dictionary_service
    original = service.create_dictionary("rollback")
    first = service.add_entry(original, pattern="x", replacement="old")
    revision = service.list_dictionary_versions(original)[0][0]["revision"]
    saved = service.get_dictionary_version(original, revision)["entries"]
    other = service.create_dictionary("unrelated")
    foreign = service.add_entry(other, pattern="elsewhere", replacement="safe")
    _replace_archived_entries(service, original, revision, [*saved, {**saved[0], "id": foreign}])
    service.update_entry(first, replacement="current")
    service.update_dictionary(original, description="current description")
    current = service.get_dictionary(original)
    history = service.list_dictionary_versions(original)
    with pytest.raises(ConflictError):
        service.revert_dictionary_to_revision(original, revision)
    assert service.get_dictionary(original) == current  # nosec B101 - regression assertion
    assert service.list_dictionary_versions(original) == history  # nosec B101 - regression assertion
    assert service.get_entry(first)["replacement"] == "current"  # nosec B101 - regression assertion
    assert service.get_entry(foreign)["dictionary_id"] == other  # nosec B101 - regression assertion


def test_read_and_clone_previously_double_encoded_row(dictionary_service):
    service = dictionary_service
    source = service.create_dictionary("old clone")
    entry_id = service.add_entry(source, pattern="raw", replacement="text")
    effects = {"sticky": 3, "cooldown": 60, "delay": 8}
    with service.db.transaction() as conn:
        conn.execute(
            "UPDATE dictionary_entries SET timed_effects=? WHERE id=?",
            (json.dumps(json.dumps(effects)), entry_id),
        )
    assert service.export_to_json(source)["entries"][0]["timed_effects"] == effects  # nosec B101 - regression assertion
    clone = service.clone_dictionary(source, "clone of old clone")
    assert service.export_to_json(clone)["entries"][0]["timed_effects"] == effects  # nosec B101 - regression assertion


@pytest.mark.parametrize("bad_entries", [None, [None], [{"pattern": "x", "timed_effects": {"delay": -2}}]])
def test_malformed_history_preserves_live_state(dictionary_service, bad_entries):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

    service = dictionary_service
    source = service.create_dictionary("malformed history")
    entry = service.add_entry(source, pattern="unchanged", replacement="current")
    revision = service.list_dictionary_versions(source)[0][0]["revision"]
    _replace_archived_entries(service, source, revision, bad_entries)
    service.update_dictionary(source, description="latest")
    version = service.get_dictionary(source)["version"]
    with pytest.raises((InputError, CharactersRAGDBError)):
        service.revert_dictionary_to_revision(source, revision)
    assert service.get_dictionary(source)["version"] == version  # nosec B101 - regression assertion
    assert service.get_entry(entry)["pattern"] == "unchanged"  # nosec B101 - regression assertion


def test_revert_conflict_inside_caller_transaction_preserves_prior_work(dictionary_service):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError

    service = dictionary_service
    source = service.create_dictionary("nested rollback")
    entry = service.add_entry(source, pattern="word", replacement="old")
    revision = service.list_dictionary_versions(source)[0][0]["revision"]
    saved = service.get_dictionary_version(source, revision)["entries"]
    _replace_archived_entries(service, source, revision, [*saved, saved[0]])
    with pytest.raises(RuntimeError, match="caller rollback"), service.db.transaction() as conn:
        conn.execute("UPDATE dictionary_entries SET content=? WHERE id=?", ("caller edit", entry))
        with pytest.raises(ConflictError):
            service.revert_dictionary_to_revision(source, revision)
        row = conn.execute("SELECT content FROM dictionary_entries WHERE id=?", (entry,)).fetchone()
        assert row["content"] == "caller edit"  # nosec B101 - regression assertion
        raise RuntimeError("caller rollback")
    assert service.get_entry(entry)["replacement"] == "old"  # nosec B101 - regression assertion


def test_postgres_restore_conflict_with_hidden_entry_rolls_back(pg_restricted_backend):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError

    alice_db = CharactersRAGDB(":memory:", client_id="1", backend=pg_restricted_backend)
    bob_db = CharactersRAGDB(":memory:", client_id="2", backend=pg_restricted_backend)
    try:
        alice = ChatDictionaryService(alice_db)
        bob = ChatDictionaryService(bob_db)
        source = alice.create_dictionary("first owner's dictionary")
        first = alice.add_entry(source, "word", "original")
        revision = alice.list_dictionary_versions(source)[0][0]["revision"]
        saved = alice.get_dictionary_version(source, revision)["entries"]
        other = bob.create_dictionary("second owner's dictionary")
        hidden = bob.add_entry(other, "foreign", "second owner's text")
        assert alice.get_entry(hidden) is None  # nosec B101 - restricted-role visibility precondition
        _replace_archived_entries(alice, source, revision, [{**saved[0], "id": hidden}])
        with pytest.raises(ConflictError):
            alice.revert_dictionary_to_revision(source, revision)
        assert alice.get_entry(first)["replacement"] == "original"  # nosec B101 - restore rolled back
        assert bob.get_entry(hidden)["replacement"] == "second owner's text"  # nosec B101 - other owner retained its content
    finally:
        alice_db.close_connection()
        bob_db.close_connection()
