"""Validate the same Studio snapshot in both products."""

from uuid import uuid4

import pytest


def sample(**changes):
    return dict(
        {
            "artifact_type": "summary",
            "title": "Survey",
            "content": "Granite 🪨\n",
            "content_type": "text/markdown",
            "preview_text": None,
            "summary": None,
            "source_ids": [],
            "metadata": {},
            "data": {},
        },
        **changes,
    )


def test_source_roundtrip_rebinds_association_and_per_question_media():
    from tldw_Server_API.app.core.Sync_Contracts.research_studio import translate, validate_record

    workspace, source, media = [str(uuid4()) for _ in range(3)]
    question = {
        "question": "Rock?",
        "options": ["Granite", "Shale"],
        "answer": "Granite",
        "sourceMediaId": 5,
        "explanation": "Grains",
    }
    native = sample(
        artifact_type="quiz",
        source_ids=["local"],
        data={"questions": [question], "sourceMediaIds": [5]},
        metadata={
            "sourceDetails": [{"title": "Survey"}],
            "sourceCoverage": {
                "selectedSourceIds": ["local"],
                "usableSources": [{"sourceId": "local", "mediaId": 5}],
                "skippedSources": [],
                "truncatedSources": [],
                "minimumUsableSourcesMet": True,
            },
        },
    )
    wire = translate(native, {"local": (5, source, media)}, to_wire=True)
    assert wire["data"]["questions"][0]["sourceMediaId"] == media
    assert wire["metadata"]["sourceCoverage"]["selectedSourceIds"] == [source]
    validate_record({"v": 1, "workspace_id": workspace, "deleted": False, "artifact": wire})
    assert translate(wire, {"local": (5, source, media)}, to_wire=False) == native
    peer = translate(wire, {"remote": (29, source, media)}, to_wire=False)
    assert peer["source_ids"] == ["remote"] and peer["data"]["questions"][0]["sourceMediaId"] == 29
    assert peer["metadata"]["sourceCoverage"]["usableSources"] == [{"sourceId": "remote", "mediaId": 29}]
    with pytest.raises(ValueError):
        translate(wire, {"remote": (29, str(uuid4()), media)}, to_wire=False)
    with pytest.raises(ValueError):
        translate(wire, {"remote": (29, source, str(uuid4()))}, to_wire=False)


@pytest.mark.parametrize(
    "changes",
    [
        {"artifact_type": "audio_overview"},
        {"content": ""},
        {"content": "x" * 4194304},
        {"data": {"questions": []}},
        {"artifact_type": "flashcards", "data": {"flashcards": [{"front": "a"}]}},
        {"artifact_type": "quiz", "data": {"questions": [{"question": "?", "answer": "a", "options": "ab"}]}},
        {"metadata": {"credentials": "no"}},
        {"data": {"sourceMediaIds": [7]}},
        {"source_ids": [{"id": "1", "media_id": "2"}]},
        {"content_type": "text/html"},
        {"owner_id": "other"},
    ],
)
def test_invalid_output_cannot_travel(changes):
    from tldw_Server_API.app.core.Sync_Contracts.research_studio import validate_record

    workspace = str(uuid4())
    valid = {"v": 1, "workspace_id": workspace, "deleted": False, "artifact": sample()}
    assert validate_record(valid) == valid
    assert validate_record(dict(valid, deleted=True, artifact=None))["deleted"]
    for bad in (dict(valid, deleted=True), dict(valid, v=True), dict(valid, artifact=sample(**changes))):
        with pytest.raises(ValueError):
            validate_record(bad)


def test_native_study_and_review_authority_stay_at_home():
    from tldw_Server_API.app.core.DB_Management.research_studio_projection import capture, restore

    workspace = str(uuid4())
    cards = [{"front": "?", "back": "answer"}]
    client = {
        "schemaVersion": 1,
        "id": "orig",
        "serverId": 57,
        "data": {"flashcards": cards, "deckId": 3, "claimVerification": {"internal": "private"}},
    }
    row = dict(sample(artifact_type="flashcards"), version_metadata={"workspaceClient": client}, review_state="draft")
    wire = capture(None, None, workspace, row)
    assert wire["artifact"] == sample(artifact_type="flashcards", data={"flashcards": cards})
    wire["artifact"]["content"] = "Updated"
    result = restore(None, None, wire, native_id="orig", previous=row)
    updated = result["version_metadata"]["workspaceClient"]
    assert updated["serverId"] == 57 and updated["data"] == {"flashcards": cards, "deckId": 3}
    assert capture(None, None, workspace, {**row, **result}) == wire
    with pytest.raises(ValueError):
        restore(None, None, wire, native_id="orig", previous={**row, "review_state": "accepted"})
    for bad in (
        {"redaction": {"redacted": True}},
        {"version_metadata": {"workspaceClient": {**client, "schemaVersion": True}}},
        {"source_lineage": {"sources": [{}]}},
    ):
        with pytest.raises(ValueError):
            capture(None, None, workspace, {**row, **bad})


def test_source_comparison_keeps_server_tags_private_and_checks_exact_pair(monkeypatch):
    from tldw_Server_API.app.core.DB_Management import research_studio_projection as projection

    workspace, assoc, media = [str(uuid4()) for _ in range(3)]
    monkeypatch.setattr(projection, "_sources", lambda *_: {"source": (18, assoc, media)})
    data = {"workspaceTag": "private", "sourceCount": 1}
    client = {"schemaVersion": 1, "data": data}
    lineage = {"sourceId": "source", "mediaId": 18, "title": "Sample"}
    native = {
        **sample(artifact_type="compare_sources"),
        "version_metadata": {"workspaceClient": client},
        "source_lineage": {"sources": [lineage]},
    }
    record = projection.capture(None, None, workspace, native)
    assert record["artifact"]["data"] == {}
    assert record["artifact"]["source_ids"] == [{"id": assoc, "media_id": media}]
    edit = projection.restore(None, None, record, native_id="orig", previous=native)
    assert edit["version_metadata"]["workspaceClient"]["data"] == data
    lineage["mediaId"] = 19
    with pytest.raises(ValueError):
        projection.capture(None, None, workspace, native)
