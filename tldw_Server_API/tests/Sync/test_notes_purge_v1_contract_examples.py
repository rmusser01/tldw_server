"""Check the proposed cross-repository fixtures and ordinary Notes' wire boundary."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.schemas.sync_v2_models import SyncV2Envelope
from tldw_Server_API.app.core.Sync.v2.models import SYNC_V2_SUPPORTED_OPERATIONS

FIXTURE = Path(__file__).resolve().parents[3] / "Docs/API/fixtures/notes-purge-v1.json"


def test_permanent_purge_cannot_be_submitted_as_a_reversible_note_operation() -> None:
    """A purge request must never pass through the ordinary envelope writer."""
    assert set(SYNC_V2_SUPPORTED_OPERATIONS["notes.note"]) == {"upsert", "tombstone"}
    with pytest.raises(ValidationError) as error:
        SyncV2Envelope.model_validate(
            {
                "client_envelope_id": "synthetic-envelope",
                "dataset_id": "dataset-1",
                "domain": "notes.note",
                "object_id": "synthetic-note",
                "operation": "purge",
                "payload_hash": "sha256:synthetic",
                "payload": {"title": "Fixture", "content": ""},
            }
        )
    assert any(entry["loc"] == ("operation",) for entry in error.value.errors())


def test_shared_purge_examples_bind_one_scoped_consent_barrier_and_owner_receipt() -> None:
    """Pin the public examples to the same identity and content-free receipt fields."""
    corpus = json.loads(FIXTURE.read_text())
    examples = corpus["examples"]
    assert corpus["capability"] == "notes.purge.v1"
    plan = examples["preview"]["response"]
    commit = examples["commit"]
    assert (commit["body"]["plan_id"], commit["body"]["consent_id"]) == (plan["plan_id"], plan["consent_id"])
    barrier = commit["response"]["barrier"]
    assert set(barrier) == {"scope", "purge_id", "barrier_sequence", "items"}
    assert barrier["scope"] == plan["scope"] == examples["ack"]["body"]["scope"]
    assert barrier["items"] == [
        {"note_id": item["note_id"], "incarnation_id": item["incarnation_id"]} for item in plan["items"]
    ]
    assert examples["barriers"]["response"]["barriers"] == [barrier]
    assert examples["ack"]["body"]["barrier_sequence"] == barrier["barrier_sequence"]
    assert examples["status"]["response"]["backups"] == plan["backups"]


def test_shared_vectors_are_addressable_and_commit_refusals_are_atomic() -> None:
    """Cross-repo runners can select a case by stable ID and resolve every HTTP example."""
    corpus = json.loads(FIXTURE.read_text())
    cases = corpus["cases"]
    assert len({case["id"] for case in cases}) == len(cases)
    for case in cases:
        if "request" in case["given"]:
            assert case["given"]["request"] in corpus["examples"], case["id"]
        expected = case["expect"]
        if case["action"] == "commit" and expected["http"] >= 400:
            assert (expected["new_barriers"], expected["rows_erased"]) == (0, 0), case["id"]
