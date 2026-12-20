"""Workspace source indexing is an exact, resource-only Jobs command."""

from dataclasses import replace
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core import workspace_vector_contract as vector
from tldw_Server_API.app.core.Jobs import resource_policy
from tldw_Server_API.app.core.Jobs.operations.contracts import CreateJobCommand, ExpiredLeasePolicy
from tldw_Server_API.app.core.Jobs.resource_contracts import (
    ResourceAdmissionRequest,
    ResourceScope,
    settings_fingerprint,
)

USE_SHARED_JOBS_POSTGRES = True
PREDECESSOR = "e17a75ed-2e3f-411c-9774-f6c1d71653fb"
PAYLOAD: dict[str, Any] = {
    "version": 1,
    "owner_user_id": "1",
    "workspace_id": "w1",
    "source_id": "s1",
    "media_uuid": "fe842189-6dac-4572-a987-f4263f0a8495",
    "binding_revision": "b" * 64,
    "offer_revision": "a" * 64,
    "deployment_id": "d" * 64,
    "action": "initial",
    "predecessor_uuid": None,
    "generation": None,
    "media_generation": 101,
}


def test_workspace_index_requires_exclusive_resource() -> None:
    """Ordinary creation must never be able to start a paid attempt."""
    job_type = "workspace_source_reindex"
    assert resource_policy.resource_requirement_for("media_ingest", job_type) == "workspace-vector-index"
    with pytest.raises(ValueError, match="resource_admission_required"):
        resource_policy.reject_resource_required("media_ingest", job_type)


@pytest.mark.parametrize("suffix", [".v1", ".v2", ".v0", ".v01", ".v1.extra"])
def test_version_alias_cannot_bypass_registration(suffix: str) -> None:
    with pytest.raises(ValueError, match="unsupported"):
        resource_policy.resource_requirement_for(vector.DOMAIN, vector.JOB_TYPE + suffix)
    with pytest.raises(ValueError, match="resource_admission_required"):
        resource_policy.reject_resource_required(vector.DOMAIN, vector.JOB_TYPE + suffix)


@pytest.mark.parametrize("missing", PAYLOAD)
def test_every_field_is_required_even_when_nullable(missing: str) -> None:
    with pytest.raises(ValueError):
        vector.validate_vector_payload({k: v for k, v in PAYLOAD.items() if k != missing})


@pytest.mark.parametrize(
    "changes",
    [
        {"version": True}, {"version": 1.0}, {"version": 2}, {"token": {}},
        {"owner_user_id": 1}, {"owner_user_id": "01"}, {"owner_user_id": "0"},
        {"owner_user_id": "\u0661"}, {"owner_user_id": str(2**63)},
        {"workspace_id": ""}, {"workspace_id": " w"}, {"workspace_id": "w" * 129},
        {"source_id": "s\x00"}, {"source_id": False}, {"source_id": "s" * 129},
        {"media_uuid": PAYLOAD["media_uuid"].upper()}, {"media_uuid": 1},
        {"binding_revision": "B" * 64}, {"offer_revision": "0" * 63}, {"deployment_id": "z" * 64},
        {"action": "recheck"}, {"action": "retry"}, {"action": "rebuild", "generation": 9},
        {"action": "rebuild", "predecessor_uuid": PREDECESSOR},
        {"action": "retry", "predecessor_uuid": PREDECESSOR, "generation": 9},
        {"predecessor_uuid": "invalid"}, {"generation": True}, {"generation": 0},
        {"media_generation": True}, {"media_generation": 1.0}, {"media_generation": -1},
        {"media_generation": 2**63},
    ],
)
def test_invalid_payload_cannot_get_a_request_key(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        vector.vector_request_key(PAYLOAD | changes)


@pytest.mark.parametrize(
    ("action", "predecessor", "generation"),
    [
        ("initial", None, None),
        ("initial", PREDECESSOR, None),
        ("initial", PREDECESSOR, 9),
        ("retry", PREDECESSOR, None),
        ("rebuild", PREDECESSOR, 9),
    ],
)
def test_identity_includes_exact_consent_not_reservation(
    action: str, predecessor: str | None, generation: int | None
) -> None:
    payload = dict(PAYLOAD, action=action, predecessor_uuid=predecessor, generation=generation)
    settings = {k: v for k, v in payload.items() if k != "media_generation"}
    assert vector.canonical_vector_settings(payload) == settings
    reordered = dict(reversed(payload.items()), media_generation=102)
    assert vector.vector_request_key(reordered) == settings_fingerprint(settings)


@pytest.mark.parametrize(
    "changes",
    [
        {"queue": "default"}, {"queue": "workspace-vector-v1-"}, {"job_type": "other"},
        {"domain": "other"}, {"idempotency_key": "ordinary"}, {"owner_user_id": "2"},
        {"max_retries": 3}, {"max_retries": True}, {"max_retries": 0},
        {"expired_lease_policy": ExpiredLeasePolicy.REQUEUE_NO_ATTEMPT},
        {"payload": dict(PAYLOAD, version=2)},
    ],
)
def test_command_requires_reserved_route_exact_scope_and_bounded_lease(changes: dict[str, Any]) -> None:
    command, request = _command_and_request()
    with pytest.raises(ValueError):
        resource_policy.validate_resource_command(replace(command, **changes), request)


def _command_and_request() -> tuple[CreateJobCommand, ResourceAdmissionRequest]:
    """Build the command without worker, manager or database dependencies."""
    command = CreateJobCommand(
        vector.DOMAIN, vector.vector_queue("default"), vector.JOB_TYPE, PAYLOAD, "1", max_retries=1
    )
    request = ResourceAdmissionRequest(
        ResourceScope(vector.DOMAIN, "1", vector.RESOURCE),
        vector.canonical_vector_settings(PAYLOAD),
        vector.vector_request_key(PAYLOAD),
    )
    return command, request


def test_replay_across_routes_checks_both_full_settings_and_key() -> None:
    command, request = _command_and_request()
    moved = replace(command, queue=vector.vector_queue("other"), payload=dict(PAYLOAD, media_generation=102))
    assert resource_policy.validate_resource_command(moved, request) == (moved, request)
    for invalid in (
        replace(request, request_key=None),
        replace(request, request_key="0" * 64),
        replace(request, canonical_settings=dict(request.canonical_settings, generation=1)),
        replace(request, canonical_settings=dict(request.canonical_settings, version=True)),
    ):
        with pytest.raises(ValueError):
            resource_policy.validate_resource_command(command, invalid)


def test_claims_keeps_its_own_settings_and_retry_defaults_off_reserved_routes() -> None:
    settings = {"version": 1, "method": "exact", "min_size": 2, "algorithm_version": 1}
    payload = dict(settings, owner_user_id="1", similarity_threshold=None)
    command = CreateJobCommand("claims", "default", "claims_rebuild_clusters", payload, "1")
    request = ResourceAdmissionRequest(ResourceScope("claims", "1", "cluster-rebuild"), settings)
    assert resource_policy.validate_resource_command(command, request) == (command, request)
    with pytest.raises(ValueError, match="reserved"):
        resource_policy.validate_resource_command(replace(command, queue=vector.vector_queue("default")), request)


@given(st.from_regex(r"q[a-z0-9_.-]{0,43}", fullmatch=True))
def test_queue_round_trip_and_exclusivity(base: str) -> None:
    queue = vector.vector_queue(base)
    assert queue == "workspace-vector-v1-" + base
    assert vector.is_vector_queue(queue)
    with pytest.raises(ValueError):
        resource_policy.reject_reserved_queue(queue)
    resource_policy.reject_reserved_queue(base)


@pytest.mark.parametrize("base", ["", " a", "a ", "a/b", "a,b", "a" * 45, "workspace-vector-v1-default"])
def test_invalid_base_cannot_escape_reservation(base: str) -> None:
    with pytest.raises(ValueError):
        vector.vector_queue(base)
    malformed = vector.QUEUE_PREFIX + base
    assert vector.is_vector_queue(malformed)
    with pytest.raises(ValueError):
        resource_policy.reject_reserved_queue(malformed)
    command, request = _command_and_request()
    with pytest.raises(ValueError):
        resource_policy.validate_resource_command(replace(command, queue=malformed), request)


def test_queue_resolution_is_opt_in_and_must_match_producer(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "WORKSPACE_VECTOR_INDEX_ENABLED", "MEDIA_INGEST_JOBS_QUEUE", "MEDIA_INGEST_JOBS_DEFAULT_QUEUE",
        "JOBS_ALLOWED_QUEUES_MEDIA_INGEST", "JOBS_ALLOWED_QUEUES",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("JOBS_ALLOWED_QUEUES", vector.vector_queue("default"))
    with pytest.raises(ValueError):
        vector.resolve_vector_queue()
    monkeypatch.setenv("WORKSPACE_VECTOR_INDEX_ENABLED", "true")
    assert vector.resolve_vector_queue() == vector.vector_queue("default")
    monkeypatch.setenv("MEDIA_INGEST_JOBS_DEFAULT_QUEUE", "custom")
    monkeypatch.setenv("JOBS_ALLOWED_QUEUES_MEDIA_INGEST", "workspace-vector-v1-custom")
    with pytest.raises(ValueError):
        vector.resolve_vector_queue()
    monkeypatch.setenv("JOBS_ALLOWED_QUEUES_MEDIA_INGEST", "custom")
    with pytest.raises(ValueError):
        vector.resolve_vector_queue()
    monkeypatch.setenv("JOBS_ALLOWED_QUEUES_MEDIA_INGEST", "custom,workspace-vector-v1-custom")
    assert vector.resolve_vector_queue("custom") == vector.vector_queue("custom")
    monkeypatch.setenv("MEDIA_INGEST_JOBS_QUEUE", "default")
    assert vector.resolve_vector_queue() == vector.vector_queue("default")
    with pytest.raises(ValueError):
        vector.resolve_vector_queue("custom")
