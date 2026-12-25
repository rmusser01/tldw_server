"""Check passive history, native restore and multi-original upload across both databases."""

from uuid import uuid4

import pytest

from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import BookmarkConflict
from tldw_Server_API.app.core.DB_Management import research_studio_exchange as studio
from tldw_Server_API.app.core.Sync_Contracts.research_studio import validate_record
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import migrated_runtime  # noqa: F401 -- Register the imported fixture for pytest discovery.
from tldw_Server_API.tests.Sync.test_research_chat_exchange import DEVICE
from tldw_Server_API.tests.Sync.test_research_chat_exchange import library as library
from tldw_Server_API.tests.Sync.test_research_studio_exchange import _native, _record
from tldw_Server_API.tests.Sync.test_research_studio_file_exchange import (
    CHUNK,
    NATIVE,
    _audio,
    _descriptor,
    _part,
    _wav,
)
from tldw_Server_API.tests.Sync.test_research_studio_file_exchange import http as http

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]


def test_prior_snapshots_have_same_validation_and_kind():
    record = _record(str(uuid4()))
    first = dict(record["artifact"], content="First")
    valid = dict(record, history=[first])
    assert validate_record(valid) == valid
    for bad in (
        [],
        None,
        [first, first],
        [record["artifact"]],
        [dict(first, artifact_type="report")],
        [dict(first, history=[first])],
        [dict(first, data={"deckId": 2})],
    ):
        with pytest.raises(ValueError):
            validate_record(dict(record, history=bad))
    with pytest.raises(ValueError):
        validate_record(dict(valid, deleted=True, artifact=None))


def test_upload_manifest_rejects_duplicates_and_excess_total_bytes():
    from tldw_Server_API.app.core.DB_Management import research_studio_files as transfer
    from tldw_Server_API.app.core.Sync_Contracts.research_studio_files import MAX_FILE_BYTES

    first, second, third = [{**_descriptor(_wav(size)), "size_bytes": MAX_FILE_BYTES} for size in (2, 4, 6)]
    assert transfer.manifest_files({"originals": [first, second]}) == [first, second]
    for invalid in ([first], [first, first], [first, second, third], [first, None]):
        with pytest.raises(ValueError):
            transfer.manifest_files({"originals": invalid})
    with pytest.raises(ValueError):
        transfer.manifest_files({"originals": [first, second]}, "slides")


def test_history_is_owner_version_pinned_and_restore_creates_a_new_revision(http):
    card = http.post(NATIVE, json=_native()).raise_for_status().json()
    path = NATIVE + "/" + card["id"]
    history = path + "/studio-history"
    http.put(path, json={"version": 1, "content": "Next"}).raise_for_status()
    assert http.get(history + "?version=1").status_code == 409
    visible = http.get(history + "?version=2").raise_for_status().json()
    assert visible["artifact_id"] == card["id"] and visible["workspace_id"] == "real" and visible["version"] == 2
    assert [s["content"] for s in visible["versions"]] == ["Text", "Next"]
    assert "version_metadata" not in visible["versions"][0]
    restore = history + "/1/restore"
    assert http.post(restore + "?version=1").status_code == 409
    assert http.post(restore.replace("real", "other") + "?version=2").status_code == 404
    recovered = http.post(restore + "?version=2").raise_for_status().json()
    assert recovered["version"] == 3 and recovered["content"] == "Text"
    assert http.post(restore + "?version=2").status_code == 409
    assert [v["content"] for v in http.get(history + "?version=3").json()["versions"]] == ["Text", "Next", "Text"]


def test_multiple_file_uploads_replay_only_the_same_manifest_and_chunks(library):
    db, epoch, ws = library
    studio.selection(db, *DEVICE, enable_epoch=epoch)
    studio.selection(db, *DEVICE, enable_epoch=epoch, files=True)
    scope = {"dataset_id": "home", "device_id": "phone", "owner_epoch": epoch}
    uid, nonce = str(uuid4()), str(uuid4())
    old, new = _wav(CHUNK), _wav(32)
    record = _audio(ws, new)
    record["history"] = [_audio(ws, old)["artifact"], dict(record["artifact"], title="Earlier script")]
    manifest = {"originals": [_descriptor(new), _descriptor(old)]}
    parts = [
        dict(_part(scope, uid, nonce, ws, body, idx), index=i, descriptor=manifest)
        for i, (body, idx) in enumerate([(new, 0), (old, 0), (old, 1)])
    ]
    write = (db, *DEVICE, epoch, uid, nonce, None, record)
    for part in parts[:2]:
        studio.upload(db, **part)
    with pytest.raises(BookmarkConflict):
        studio.put(*write, files=True)
    assert not db.workspace_store.list_workspace_artifacts("real")
    studio.upload(db, **parts[2])
    result = studio.put(*write, files=True)
    assert result["record"] == record
    for part in parts:
        studio.upload(db, **part)
    assert studio.put(*write, files=True) == result
    query = dict(scope, workspace_id=ws, id=uid, head=result["head"])
    chunks = [studio.download(db, **query, index=i) for i in range(3)]
    assert chunks[0] == new and chunks[1] + chunks[2] == old
    with pytest.raises((BookmarkConflict, ValueError)):
        studio.download(db, **query, index=3)
    with pytest.raises(BookmarkConflict):
        studio.upload(db, **dict(parts[0], descriptor=_descriptor(new)))


@pytest.mark.parametrize(
    ("kind", "fields", "invalid"),
    [
        ("timeline", {}, {"events": [{"id": "opaque"}]}),
        ("mindmap", {"mermaid": "mindmap\n  root((Stone))"}, {"mermaid": {"url": "private"}}),
        (
            "data_table",
            {"table": {"headers": ["Sample", "Colour"], "rows": [["Stone", "Black"]]}},
            {"table": {"headers": ["One"], "rows": [["One", "Two"]]}},
        ),
    ],
)
def test_complete_text_history_is_passive_and_kind_specific(kind, fields, invalid):
    record = _record(str(uuid4()))
    item = record["artifact"]
    item.update(artifact_type=kind, data=fields)
    record["history"] = [{**item, "title": "Earlier"}]
    assert validate_record(record) == record
    for bad in (invalid, {"mermaid": "mindmap"} if kind != "mindmap" else {"table": {}}, {"taskId": 2}):
        record["history"][0]["data"] = bad
        with pytest.raises(ValueError):
            validate_record(record)
