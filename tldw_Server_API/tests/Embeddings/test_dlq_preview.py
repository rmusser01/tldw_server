"""DLQ listing regressions for legacy envelopes, worker fields and busy queues."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.endpoints import embeddings_v5_production_enhanced as api
from tldw_Server_API.app.api.v1.utils import embeddings_dlq, embeddings_requests
from tldw_Server_API.app.core.Embeddings import dlq_crypto
from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis
from tldw_Server_API.app.main import app

STREAM = "embeddings:embedding:dlq"
URL = "/api/v1/embeddings/dlq"
pytestmark = pytest.mark.unit


@pytest.fixture
def envelope(monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_DLQ_ENCRYPTION_KEY", "fixture-only")
    return dlq_crypto.encrypt_payload_if_configured({"job_id": "job-7"})


@pytest.mark.parametrize("encoding", ["payload", "payload_enc", "worker"])
def test_http_preview_projects_diagnostics_only(encoding, admin_user, redis_client, monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_DLQ_ENCRYPTION_KEY", "fixture-only")
    secret = str(uuid4())
    payload = {
        "Authorization": secret,
        "plain": secret,
        "provider_api_key": secret,
        "nested": [{"headers": {"X-Api-Key": secret}}],
        "metadata": {"nested": {"nested": {"nested": {"nested": {"nested": {"token": secret}}}}}},
        "media_id": "42",
    }
    fields = {
        "job_id": "job-7",
        "failed_at": "1750000000",
        "failed_stage": "embedding",
        "retry_count": "3",
        "error": "Bearer " + secret,
        "private_context": secret,
    }
    if encoding == "worker":
        fields.update(api_key=secret, headers=json.dumps(payload), media_id="42")
    elif encoding == "payload_enc":
        fields[encoding] = dlq_crypto.encrypt_payload_if_configured(payload)
    else:
        fields[encoding] = json.dumps(payload)
    entry = redis_client.run(redis_client.xadd(STREAM, fields))
    redis_client.run(
        redis_client.hset(
            f"dlqstate:{STREAM}:{entry}", mapping={"state": "quarantined", "operator_note": "token=" + secret}
        )
    )
    response = TestClient(app).get(URL)
    assert response.status_code == 200
    assert secret not in response.text
    row = response.json()["items"][0]
    assert row["job_id"] == "job-7" and row["entry_id"] == entry
    assert row["failed_at"] == "1750000000" and row["dlq_state"] == "quarantined"
    assert row["fields"]["failed_stage"] == "embedding" and row["fields"]["retry_count"] == "3"
    assert not {"payload", "payload_enc", "headers", "private_context"}.intersection(row["fields"])
    source = row["fields"] if encoding == "worker" else row["payload"]
    assert source["media_id"] == "42"
    if encoding != "worker":
        assert source["metadata"]["nested"]["nested"]["nested"]["nested"]["nested"] == "***REDACTED***"
    assert redis_client.run(redis_client.xrange(STREAM))[0][1] == fields


def test_filtered_cursor_passes_scan_budget_and_never_repeats_rows(admin_user, redis_client):
    async def seed():
        pipe = redis_client.pipeline()
        for i in range(1003):
            pipe.xadd(STREAM, {"job_id": "target" if i < 3 else "other"})
        return await pipe.execute()

    ids = redis_client.run(seed())
    client = TestClient(app)
    params = {"job_id": "target", "count": 2}
    first = client.get(URL, params=params).json()
    assert first["count"] == 0 and first["next_cursor"]
    second = client.get(URL, params={**params, "cursor": first["next_cursor"]}).json()
    assert [item["entry_id"] for item in second["items"]] == [ids[2], ids[1]]
    third = client.get(URL, params={**params, "cursor": second["next_cursor"]}).json()
    assert [item["entry_id"] for item in third["items"]] == [ids[0]]
    assert third["next_cursor"] is None
    for invalid in ("bad", f"{2**64}-1"):
        assert client.get(URL, params={"cursor": invalid}).status_code == 422


@pytest.fixture
def queue(monkeypatch):
    client = InMemoryAsyncRedis()

    async def get_client():
        return client

    monkeypatch.setattr(embeddings_requests, "_get_redis_client", get_client)
    return client


async def _list():
    return await api.list_dlq_items(stage="embedding", count=50, job_id="target", _current_user=None)


@pytest.mark.asyncio
async def test_filter_precedes_kdf_and_pipelines_only_matches(queue, envelope, monkeypatch):
    calls = []
    state_batches = []
    original = queue.pipeline

    def pipeline(*args, **kwargs):
        pipe = original(*args, **kwargs)
        state_batches.append(pipe)
        return pipe

    monkeypatch.setattr(queue, "pipeline", pipeline)
    monkeypatch.setattr(hashlib, "scrypt", lambda *a, **kw: calls.append(1) or bytes(32))
    ids = [await queue.xadd(STREAM, {"job_id": "target"}) for _ in range(50)]
    await queue.hset(f"dlqstate:{STREAM}:{ids[0]}", mapping={"state": "quarantined"})
    for _ in range(51):
        await queue.xadd(STREAM, {"job_id": "other", "payload_enc": envelope})
    page = await _list()
    assert calls == []
    assert [item["entry_id"] for item in page["items"]] == ids[::-1]
    assert page["items"][-1]["dlq_state"] == "quarantined"
    assert len(state_batches) == 1


@pytest.mark.parametrize("case", ["profile", "algorithm", "bool", "oversize", "salt", "parameters"])
def test_invalid_envelope_rejected_before_kdf(case, envelope, monkeypatch):
    obj = json.loads(envelope)
    if case == "profile":
        obj["kdf_params"]["n"] *= 2
    elif case == "algorithm":
        obj["kdf"] = "other"
    elif case == "bool":
        obj["kdf_params"]["p"] = True
    elif case == "oversize":
        obj["ct"] = "A" * (1024 * 1024)
    elif case == "salt":
        obj["salt"] = "invalid!"
    else:
        obj["kdf_params"] = []
    monkeypatch.setattr(hashlib, "scrypt", lambda *a, **kw: pytest.fail("unexpected scrypt"))
    monkeypatch.setattr(dlq_crypto, "_derive_key_from_passphrase_legacy", lambda *_: pytest.fail("unexpected SHA"))
    assert dlq_crypto.decrypt_payload_if_present(json.dumps(obj)) is None


@pytest.mark.asyncio
async def test_kdf_is_bounded_across_simultaneous_lists_and_leaves_loop_responsive(queue, envelope, monkeypatch):
    await queue.xadd(STREAM, {"job_id": "target", "payload_enc": envelope})
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    release = threading.Event()
    started = asyncio.Event()
    lock = threading.Lock()
    workers = set()
    calls = []

    def derive(*args, **kwargs):
        ident = threading.get_ident()
        with lock:
            workers.add(ident)
            calls.append(ident)
        loop.call_soon_threadsafe(started.set)
        if ident != loop_thread:
            assert release.wait(5)
        return bytes(32)

    monkeypatch.setattr(hashlib, "scrypt", derive)
    tasks = [asyncio.create_task(_list()) for _ in range(6)]
    try:
        await asyncio.wait_for(started.wait(), 3)
        progressed = not any(task.done() for task in tasks)
    finally:
        release.set()
        pages = await asyncio.gather(*tasks)
    assert progressed and loop_thread not in workers
    assert len(calls) == 6 and 1 <= len(workers) <= 2
    assert all(page["items"][0]["payload"] is None for page in pages)


@pytest.mark.asyncio
async def test_malformed_record_cannot_suppress_valid_diagnostics(queue, envelope):
    await queue.xadd(STREAM, {"job_id": "target", "payload_enc": envelope})
    for raw in ("[1]", "{}", "{", " " * (1024 * 1024) + "{}"):
        await queue.xadd(STREAM, {"job_id": "target", "payload": raw})
    await queue.xadd(
        STREAM, {"job_id": "target", "error": "TimeoutError: internal text", "payload_enc": '{"kdf":"invalid"}'}
    )
    page = await _list()
    assert page["items"][0]["error"] == "TimeoutError"
    assert [item["payload"] for item in page["items"]] == [None, None, None, {}, None, {"job_id": "job-7"}]


@pytest.mark.asyncio
async def test_missing_profile_parameters_keep_legacy_default_and_no_expensive_fallback(queue, envelope, monkeypatch):
    legacy = json.loads(envelope)
    legacy.pop("kdf_params")
    await queue.xadd(STREAM, {"job_id": "target", "payload_enc": json.dumps(legacy)})
    assert (await _list())["items"][0]["payload"] == {"job_id": "job-7"}

    def unavailable(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(hashlib, "scrypt", unavailable)
    monkeypatch.setattr(dlq_crypto, "_derive_key_from_passphrase_legacy", lambda *_: pytest.fail("weaker retry"))
    assert (await _list())["items"][0]["payload"] is None


@pytest.mark.asyncio
@settings(max_examples=40, deadline=None)
@given(st.lists(st.booleans(), max_size=240), st.integers(1, 50), st.booleans())
async def test_pagination_returns_each_selected_id_once(flags, size, filtered):
    client = InMemoryAsyncRedis()
    expected = []
    for match in flags:
        entry_id = await client.xadd(STREAM, {"job_id": "target" if match else "other"})
        if match or not filtered:
            expected.append(entry_id)
    selected = []
    cursor = None
    for _ in range(len(flags) + 1):
        page, cursor = await embeddings_dlq.matching_entries(
            client, STREAM, "target" if filtered else None, size, cursor
        )
        assert len(page) <= size
        selected.extend(entry_id for entry_id, fields in page)
        if cursor is None:
            break
    assert cursor is None
    assert selected == expected[::-1]


@pytest.mark.asyncio
async def test_bad_sidecar_type_does_not_suppress_sibling_quarantine_state(queue):
    good_id = await queue.xadd(STREAM, {"job_id": "target"})
    bad_id = await queue.xadd(STREAM, {"job_id": "target"})
    await queue.hset(f"dlqstate:{STREAM}:{good_id}", mapping={"state": "quarantined"})
    await queue.set(f"dlqstate:{STREAM}:{bad_id}", "not-a-hash")
    page = await _list()
    by_id = {item["entry_id"]: item["dlq_state"] for item in page["items"]}
    assert by_id[good_id] == "quarantined"
    assert by_id[bad_id] is None


def test_redact_obj_preserves_none_and_finite_floats_and_handles_non_string_keys():
    redacted = api._redact_obj(
        {
            "retry_count": None,
            "failed_at": 1750000000.5,
            "status_code": float("nan"),
            123: "ignored",
        }
    )
    assert redacted == {
        "retry_count": None,
        "failed_at": 1750000000.5,
        "status_code": "***REDACTED***",
    }


@pytest.mark.parametrize("field", ["salt", "ct", "nonce"])
def test_non_string_crypto_fields_rejected_before_kdf(field, envelope, monkeypatch):
    obj = json.loads(envelope)
    obj[field] = ["not-a-string"]
    monkeypatch.setattr(hashlib, "scrypt", lambda *a, **kw: pytest.fail("unexpected scrypt"))
    assert dlq_crypto.decrypt_payload_if_present(json.dumps(obj)) is None
    assert dlq_crypto.decrypt_payload_if_present(json.dumps({"alg": "none", "b64": 12345})) is None
