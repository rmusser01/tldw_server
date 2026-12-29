"""Selected-durable orchestration checks with real SQLite, not native UAT."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from starlette.requests import Request
from starlette.responses import StreamingResponse

from tldw_Server_API.app.api.v1.endpoints import chat as endpoint
from tldw_Server_API.app.api.v1.schemas.chat_request_schemas import ChatCompletionRequest
from tldw_Server_API.app.api.v1.schemas.history_selection_schemas import HistoryAdmissionReferenceV1, HistorySelectionV1
from tldw_Server_API.app.core.Chat import chat_service, completion_admission, completion_execution
from tldw_Server_API.app.core.Chat import completion_stream_response as stream_response
from tldw_Server_API.app.core.Chat import moderation_pipeline, streaming_pipeline
from tldw_Server_API.app.core.Chat.history_selection import resolve_history_selection, snapshot_to_wire
from tldw_Server_API.app.core.Chat.streaming_utils import StopStreamWithError, create_streaming_response_with_timeout
from tldw_Server_API.app.core.exceptions import SanitizedProviderStreamError

pytestmark = pytest.mark.unit
DIGEST = "a" * 64


@pytest.mark.asyncio
@pytest.mark.parametrize(("reported", "enabled"), [(True, True), (False, True), (True, False), (None, True)])
async def test_rejected_nonstream_projection_settles_logged_usage_once(monkeypatch, reported, enabled):
    """Projection failure must not refund a completed provider invocation."""
    from tldw_Server_API.app.core.Billing import enforcement
    from tldw_Server_API.app.core.Chat import completion_pipeline, response_processor

    logged = AsyncMock()
    monkeypatch.setattr(completion_pipeline._usage_tracker, "log_llm_usage", logged)
    monkeypatch.setattr(chat_service, "_estimate_tokens_from_messages", lambda _: 7)
    monkeypatch.setattr(enforcement, "enforcement_enabled", lambda: enabled)
    monkeypatch.setattr(completion_execution, "_queued_execution_enabled", lambda _: False)
    state = MagicMock(
        selected_durable=True, selected_provider="mock", model="mock",
        _rg_handle_id="reserved", rg_finalized=False, _billing_enforcer_entered=True,
    )
    commit = AsyncMock(side_effect=None if reported else RuntimeError("commit failed"))
    state.request.app.state.rg_governor.commit = commit
    state._billing_enforcer.settle_actual = AsyncMock()
    reply = {"choices": [{"message": {"role": "assistant", "content": "text", "tool_calls": [{}]}}]}
    if reported:
        reply["usage"] = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
    elif reported is None:
        reply["usage"] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    async def collect(**kwargs):
        call = SimpleNamespace(**kwargs)
        call.llm_response = reply
        call.request = None
        call.cleaned_args = {}
        call.llm_start_time = 0
        await response_processor.collect_non_stream_reply(call)

    monkeypatch.setattr(chat_service, "execute_non_stream_call", collect)
    with pytest.raises(HTTPException) as rejected:
        await asyncio.wait_for(completion_execution._run_chat_non_stream_branch(state, None, "chat"), 2)
    assert rejected.value.status_code == 409
    assert rejected.value.detail == {"code": "unsupported_history_result_projection"}
    logged.assert_awaited_once()
    total = logged.await_args.kwargs["total_tokens"]
    assert total == (13 if reported else 8)
    if not reported:
        assert logged.await_args.kwargs["estimated"] is True
    commit.assert_awaited_once_with("reserved", actuals={"tokens": total})
    assert state.rg_finalized is True
    if enabled:
        state._billing_enforcer.settle_actual.assert_awaited_once_with(total)
    else:
        state._billing_enforcer.settle_actual.assert_not_awaited()


def selected_request(db, cid, uid, cursor=None, **fields):
    snapshot = snapshot_to_wire(
        db.get_conversation_history_snapshot(cid, owner_client_id=db.client_id, owner_key="owner")
    )
    selection = resolve_history_selection(
        snapshot,
        {
            "owner_key": "owner",
            "conversation_id": cid,
            "interpretation": {"kind": "parent_graph_v1"},
            "cursor": cursor or {"kind": "empty"},
            "selection_revision": 1,
        },
        "send",
        DIGEST,
    )["selection"]
    request = ChatCompletionRequest(
        model="gpt-4o-mini",
        api_provider="openai",
        stream=False,
        conversation_id=cid,
        save_to_db=True,
        messages=[
            {"role": "system", "content": " frozen evidence "},
            {"role": "user", "content": " original {{char}} "},
        ],
        **fields,
    )
    # Internal service tests do not wait for the independently owned public schema.
    request.tldw_turn = SimpleNamespace(
        user_message_id=uid,
        history_v1=SimpleNamespace(kind="selection", selection=HistorySelectionV1.model_validate(selection)),
        result_v1=SimpleNamespace(sources=()),
    )
    return request


async def build(db, request):
    conversation = db.get_conversation_by_id(request.conversation_id)
    runtime = {
        "history_owner_key": "owner",
        "history_owner_client_id": db.client_id,
        "history_scope": {key: conversation[key] for key in ("scope_type", "workspace_id")},
    }
    result = await chat_service.build_context_and_messages(
        db, request, asyncio.get_running_loop(), MagicMock(), True, request.conversation_id, AsyncMock(), runtime
    )
    return result, runtime


@pytest.mark.asyncio
async def test_single_input_admission_keeps_selected_sibling_and_literal_text(populated_chacha_db, monkeypatch):
    db = populated_chacha_db
    cid = db.add_conversation({"title": "Selected durable"})
    root = str(uuid4())
    empty = selected_request(db, cid, root).tldw_turn.history_v1.selection.model_dump(mode="json")
    accepted = db.append_selected_history_input(
        cid,
        empty,
        {"id": root, "sender": "user", "content": "earlier {{char}}"},
        owner_client_id=db.client_id,
        owner_key="owner",
    )
    reference = {
        key: accepted[key]
        for key in (
            "version",
            "owner_key",
            "conversation_id",
            "input_message_id",
            "input_message_revision",
            "selection_digest",
        )
    }

    def answer(text):
        return db.settle_history_admission(
            cid,
            reference,
            {"id": str(uuid4()), "sender": "assistant", "content": text, "parent_message_id": root},
            owner_client_id=db.client_id,
            owner_key="owner",
        )

    selected = answer("chosen {{user}}")
    answer("unselected")
    uid = str(uuid4())
    request = selected_request(db, cid, uid, {"kind": "after_message", "message_id": selected})

    def forbidden(*args, **kwargs):
        raise AssertionError("selected durable must not use legacy or plural admission")

    monkeypatch.setattr(db.message_store, "insert_or_validate_user_turn", forbidden)
    monkeypatch.setattr(db, "append_selected_history_inputs", forbidden)
    result, runtime = await build(db, request)
    assert result[4] == [
        {"role": "system", "content": " frozen evidence "},
        {"role": "user", "content": "earlier {{char}}"},
        {"role": "assistant", "content": "chosen {{user}}"},
        {"role": "user", "content": " original {{char}} "},
    ]
    assert db.get_message_by_id(uid)["parent_message_id"] == selected
    assert runtime["tldw_history_admission_v1"]["input_message_id"] == uid
    rows, _ = db.read_history_recovery_messages(
        cid,
        owner_client_id=db.client_id,
        owner_key="owner",
        scope={"scope_type": "global", "workspace_id": None},
        message_id=uid,
    )
    assert rows[0]["tldw_history_recovery_v1"]["status"] == "input_verified"


@pytest.mark.asyncio
async def test_empty_selection_replay_keeps_one_user(populated_chacha_db):
    db = populated_chacha_db
    cid = db.add_conversation({"title": "Replay"})
    uid = str(uuid4())
    request = selected_request(db, cid, uid)
    first, first_runtime = await build(db, request)
    second, second_runtime = await build(db, request)
    assert first[4] == second[4]
    assert db.count_messages_for_conversation(cid) == 1
    assert db.get_message_by_id(uid)["parent_message_id"] is None
    assert first_runtime["tldw_history_admission_v1"] == second_runtime["tldw_history_admission_v1"]


@pytest.mark.asyncio
async def test_before_first_selection_appends_a_null_parent(populated_chacha_db):
    db = populated_chacha_db
    cid = db.add_conversation({"title": "Before first"})
    root = str(uuid4())
    await build(db, selected_request(db, cid, root))
    uid = str(uuid4())
    request = selected_request(db, cid, uid, {"kind": "before_message", "message_id": root})
    result, _ = await build(db, request)
    assert db.get_message_by_id(uid)["parent_message_id"] is None
    assert result[4] == [
        {"role": "system", "content": " frozen evidence "},
        {"role": "user", "content": " original {{char}} "},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("drift", [None, "text", "metadata"])
async def test_accepted_retry_revalidates_admitted_path_not_latest_leaf(populated_chacha_db, drift):
    db = populated_chacha_db
    cid = db.add_conversation({"title": "Accepted retry"})
    root = str(uuid4())
    first = selected_request(db, cid, root)
    await build(db, first)
    uid = str(uuid4())
    request = selected_request(db, cid, uid, {"kind": "after_message", "message_id": root})
    original, runtime = await build(db, request)
    admitted = runtime["tldw_history_admission_v1"]
    reference = {
        key: admitted[key]
        for key in (
            "version",
            "owner_key",
            "conversation_id",
            "input_message_id",
            "input_message_revision",
            "selection_digest",
        )
    }
    request.tldw_turn.history_v1 = SimpleNamespace(
        kind="admission",
        request_context_digest="b" * 64,
        admission=HistoryAdmissionReferenceV1.model_validate(reference),
    )
    request.model = "explicit-retry-model"
    await build(db, selected_request(db, cid, str(uuid4()), {"kind": "after_message", "message_id": root}))
    if drift == "text":
        db.update_message(root, {"content": "edited retained input"}, 1)
    elif drift == "metadata":
        db.add_message_metadata(root, extra={"sender_role": "user", "changed": True})
    count = db.count_messages_for_conversation(cid)
    if drift:
        with pytest.raises(HTTPException) as rejected:
            await build(db, request)
        assert rejected.value.status_code == 409
    else:
        retried, retried_runtime = await build(db, request)
        assert retried[4] == original[4]
        assert retried_runtime["tldw_history_admission_v1"] == admitted
    assert db.count_messages_for_conversation(cid) == count


@pytest.mark.asyncio
async def test_inherited_persona_default_cannot_become_neutral_context(populated_chacha_db):
    db = populated_chacha_db
    db.workspace_store.upsert_workspace("persona-default", "Persona default")
    workspace = db.workspace_store.get_workspace("persona-default")
    db.workspace_store.update_workspace(
        "persona-default",
        {
            "assistant_defaults_json": {
                "assistant_kind": "persona",
                "assistant_id": str(uuid4()),
                "persona_memory_mode": "none",
            }
        },
        workspace["version"],
    )
    cid = db.add_conversation(
        {"title": "Unbound inherited persona", "scope_type": "workspace", "workspace_id": "persona-default"}
    )
    with pytest.raises(HTTPException) as rejected:
        await build(db, selected_request(db, cid, str(uuid4())))
    assert rejected.value.status_code == 409
    assert rejected.value.detail["code"] == "unsupported_history_context_inherited_assistant"
    assert db.count_messages_for_conversation(cid) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("sampling", [None, 0.7])
async def test_bound_sampling_must_be_explicit_and_equal_before_append(populated_chacha_db, sampling):
    from tldw_Server_API.app.core.Character_Chat.character_conversation_factory import create_character_conversation

    db = populated_chacha_db
    cid = create_character_conversation(
        db,
        conversation_data={"character_id": 1, "title": "Frozen sampling"},
        prompt_preset_id="st_default",
        provider="openai",
        model="gpt-4o-mini",
        sampling={"temperature": 0.23},
    )
    fields = {} if sampling is None else {"temperature": sampling}
    request = selected_request(db, cid, str(uuid4()), **fields)
    before = request.temperature
    with pytest.raises(HTTPException) as rejected:
        await build(db, request)
    assert rejected.value.status_code == 409
    assert request.temperature == before
    assert db.count_messages_for_conversation(cid) == 0


@pytest.mark.asyncio
async def test_wire_verifier_reads_body_not_model_defaults():
    verify = getattr(endpoint, "_verify_selected_durable_wire", None)
    assert callable(verify), "raw body digest admission fence is missing"
    body = {
        "model": "local",
        "api_provider": "openai",
        "stream": False,
        "optional": None,
        "tldw_turn": {
            "user_message_id": str(uuid4()),
            "result_v1": {"version": 1, "sources": []},
            "history_v1": {"kind": "admission", "request_context_digest": DIGEST},
        },
    }

    async def receive():
        return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}

    request = Request({"type": "http", "method": "POST", "path": "/", "headers": []}, receive)
    data = SimpleNamespace(
        tldw_turn=SimpleNamespace(history_v1=SimpleNamespace(kind="admission", request_context_digest=DIGEST))
    )
    with pytest.raises(HTTPException) as rejected:
        await verify(request, data)
    assert rejected.value.status_code == 409
    assert rejected.value.detail["code"] == "request_context_digest_mismatch"


@pytest.mark.asyncio
async def test_admission_serializes_the_full_envelope_but_estimates_only_inference(monkeypatch):
    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": "question"}],
        "tldw_turn": {"result_v1": {"sources": [{"pageContent": "persist only"}]}},
        "tldw_history_selection_v1": None,
    }
    state = SimpleNamespace(
        validation_request_data=SimpleNamespace(model_dump=lambda: payload),
        metrics=MagicMock(),
        enforce_image_size=False,
        max_image_bytes=None,
    )
    validate_size = MagicMock()
    monkeypatch.setattr(completion_admission, "validate_request_payload", AsyncMock(return_value=(True, "")))
    monkeypatch.setattr(completion_admission, "validate_request_size", validate_size)
    await completion_admission._revalidate_injected_request(state)
    (serialized,), kwargs = validate_size.call_args
    assert not kwargs
    assert json.loads(serialized) == payload
    assert json.loads(state.request_json) == {
        "model": "local",
        "messages": payload["messages"],
        "tldw_history_selection_v1": None,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("asgi_disconnect", [False, True])
@pytest.mark.parametrize(("selected", "usage_claimed"), [(False, False), (True, False), (True, True)])
async def test_admission_only_disconnect_closes_the_already_primed_source(monkeypatch, asgi_disconnect, selected, usage_claimed):
    lifecycle = []

    async def upstream():
        try:
            yield "data: upstream\n\n"
            await asyncio.Event().wait()
        finally:
            lifecycle.append("upstream_close")

    async def close_runtime():
        lifecycle.append("runtime_close")

    source = upstream()
    primed = await anext(source)
    runtime = SimpleNamespace(close=close_runtime)
    governor = SimpleNamespace(commit=AsyncMock())
    state = SimpleNamespace(
        stream_response=StreamingResponse(source),
        persona_debug_requested=False,
        persona_alias_used=False,
        credential_runtime=runtime,
        primed_chunks=(primed,),
        stream_error_state={},
        trusted_terminal_local_response=False,
        history_admission={"input_message_id": "selected-user"},
        analyzed_source_sha256=None,
        selected_durable=selected,
        final_conversation_id="chat",
        continuation_runtime={},
        _rg_handle_id="owned-reservation",
        rg_finalized=usage_claimed,
        request=SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(rg_governor=governor))),
    )
    deps = SimpleNamespace()
    monkeypatch.setattr(completion_execution, "_prepare_chat_stream_branch", lambda *_: None)
    monkeypatch.setattr(completion_execution, "_prime_chat_stream_with_failover", AsyncMock())
    response = await completion_execution._run_chat_stream_branch(state, deps, "chat.completions")
    body = response.body_iterator
    try:
        if asgi_disconnect:
            async def send(message):
                if message["type"] == "http.response.body":
                    assert b"tldw_history_admission_v1" in message["body"]
                    raise OSError("client disconnected")

            with pytest.raises(OSError, match="client disconnected"):
                await response.stream_response(send)
        else:
            assert "tldw_history_admission_v1" in await anext(body)
            await body.aclose()
        assert lifecycle == ["upstream_close", "runtime_close"]
        if selected and not usage_claimed:
            governor.commit.assert_awaited_once_with("owned-reservation", actuals={"tokens": 0})
        else:
            governor.commit.assert_not_awaited()
    finally:
        await body.aclose()
        await source.aclose()


@pytest.mark.asyncio
async def test_selected_error_closes_upstream_before_runtime_with_usage_pending(monkeypatch):
    lifecycle = []
    finalizations = []
    recorded = []
    release_usage = asyncio.Event()
    usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}

    async def upstream():
        try:
            yield "data: " + json.dumps({
                "choices": [{"delta": {"content": "prefix"}}],
                "usage": usage,
            }) + "\n\n"
            yield 'data: {"error":{"code":"provider_unavailable"}}\n\n'
        finally:
            lifecycle.append("upstream_closed")

    async def close_runtime():
        lifecycle.append("runtime_closed")

    async def record_usage(*, stream_usage, **_):
        await release_usage.wait()
        recorded.append(stream_usage.usage)

    invoke_close = stream_response.invoke_stream_close_bounded

    async def observe_close(close, timeout):
        try:
            return await invoke_close(close, timeout)
        except asyncio.TimeoutError:
            lifecycle.append("close_timed_out")
            raise

    monkeypatch.setattr(chat_service, "_record_stream_usage", record_usage)
    monkeypatch.setattr(stream_response, "invoke_stream_close_bounded", observe_close)
    call = SimpleNamespace(
        native_persistence="selected_durable_text",
        stream_usage_recorded=False,
        stream_usage_done=None,
        request=None,
        selected_provider="openai",
        model="test-model",
        templated_llm_payload=[],
        final_conversation_id="chat",
        llm_start_time=0,
        usage_credential_source=None,
        rg_commit_cb=None,
        on_usage_claimed=lambda: lifecycle.append("usage_claimed"),
    )

    async def finalize(*, success, cancelled, error, stream_usage):
        finalizations.append((success, cancelled, error))
        await streaming_pipeline._publish_stream_usage(call, stream_usage, wait=not cancelled)

    source = upstream()
    stream = create_streaming_response_with_timeout(
        source, "chat", "test-model", finalize_callback=finalize, heartbeat_interval=0,
        selected_text_event_is_supported=chat_service._selected_durable_stream_event_is_text,
    )
    response = stream_response._attach_credential_runtime_cleanup(
        StreamingResponse(stream), SimpleNamespace(close=close_runtime),
    )
    body = response.body_iterator
    try:
        async for frame in body:
            if '"provider_unavailable"' in frame:
                assert lifecycle == ["upstream_closed"]
                break
        else:
            pytest.fail("missing terminal provider error")
        await body.aclose()
        assert finalizations == [(False, False, True)]
        assert lifecycle == ["upstream_closed", "usage_claimed", "runtime_closed"]
        assert call.stream_usage_done is not None and not call.stream_usage_done.done()
        assert not recorded
    finally:
        release_usage.set()
        await body.aclose()
        await source.aclose()
        if call.stream_usage_done is not None:
            await asyncio.wait_for(asyncio.shield(call.stream_usage_done), timeout=5)
    assert recorded == [usage]


@pytest.mark.asyncio
@pytest.mark.parametrize("selected", [False, True], ids=["ordinary", "selected"])
async def test_close_on_flushed_provider_prefix_keeps_error_status(selected):
    held = ""
    finalizations = []

    def holdback(text):
        nonlocal held
        held += text
        return ""

    async def flush():
        nonlocal held
        prefix, held = held, ""
        return prefix

    holdback.flush = flush

    async def upstream():
        yield 'data: {"choices":[{"delta":{"content":"buffered prefix"}}]}\n\n'
        raise RuntimeError("provider read failed")

    async def finalize(*, success, cancelled, error):
        finalizations.append((success, cancelled, error))

    stream = create_streaming_response_with_timeout(
        upstream(), "chat", "test-model", text_transform=holdback,
        finalize_callback=finalize, heartbeat_interval=0,
        selected_text_event_is_supported=chat_service._selected_durable_stream_event_is_text if selected else None,
    )
    try:
        async for frame in stream:
            assert '"provider_unavailable"' not in frame
            if '"buffered prefix"' in frame:
                break
        else:
            pytest.fail("buffered provider prefix was not delivered")
    finally:
        await stream.aclose()
    assert finalizations == [(False, False, True)]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["block", "redact"])
async def test_late_selected_output_moderation_requires_durable_audit(monkeypatch, action):
    moderation = SimpleNamespace(
        get_effective_policy=lambda *_args, **_kwargs: SimpleNamespace(enabled=True, output_enabled=True),
        evaluate_action_with_match=lambda *_: (action, "safe text", None),
        check_text=lambda *_: (True, None),
        redact_text=lambda *_: "safe text",
    )
    audit = SimpleNamespace(log_event=AsyncMock(), flush=AsyncMock(side_effect=OSError("audit disk unavailable")))
    call = SimpleNamespace(
        native_persistence="selected_durable_text",
        moderation_getter=lambda: moderation,
        self_monitoring_service=None,
        request=None,
        client_id="owner",
        final_conversation_id="chat",
        metrics=MagicMock(),
        audit_service=audit,
        audit_context=object(),
        stream_mod_state={
            "block_logged": False, "block_capture_logged": False,
            "redact_logged": False, "redact_capture_logged": False,
        },
        mandatory_moderation_audit_tasks=[],
    )
    monkeypatch.setattr(chat_service, "_capture_moderation_review_item_safely_async", AsyncMock())
    text, blocked = await moderation_pipeline._apply_stream_output_policies(
        call, "answer", enforce_resolved_action=True
    )
    assert (text, blocked) == ((None, True) if action == "block" else ("safe text", False))
    with pytest.raises(StopStreamWithError) as error:
        await streaming_pipeline._await_mandatory_moderation_audits(call)
    assert error.value.error_type == "audit_persistence_failure"
    audit.log_event.assert_awaited_once()
    audit.flush.assert_awaited_once_with(raise_on_failure=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", [None, "metadata", "unverified"])
async def test_normalized_settlement_requires_committed_verified_result(populated_chacha_db, monkeypatch, fault):
    settle = getattr(endpoint, "_settle_selected_durable_result", None)
    assert callable(settle), "normalized bounded result settlement is missing"
    db = populated_chacha_db
    cid = db.add_conversation({"title": "Settlement"})
    uid = str(uuid4())
    _, runtime = await build(db, selected_request(db, cid, uid))
    admission = runtime["tldw_history_admission_v1"]
    reference = {
        key: admission[key]
        for key in (
            "version",
            "owner_key",
            "conversation_id",
            "input_message_id",
            "input_message_revision",
            "selection_digest",
        )
    }
    sources = [{"name": "Paper", "type": "pdf", "mode": "rag", "url": "", "pageContent": "evidence", "metadata": {}}]
    metadata = {"version": 1, "request_context_digest": DIGEST, "sources": sources}
    if fault == "metadata":

        def fail(*args, **kwargs):
            raise RuntimeError("metadata fault")

        monkeypatch.setattr(db.message_store, "_add_message_metadata_with_conn", fail)
    elif fault == "unverified":
        original = db.message_store.read_history_recovery_messages

        def unverified(*args, **kwargs):
            rows, total = original(*args, **kwargs)
            rows[0]["tldw_history_recovery_v1"] = {"version": 1, "status": "unverified", "code": "live_state_mismatch"}
            return rows, total

        monkeypatch.setattr(db.message_store, "read_history_recovery_messages", unverified)
    call = settle(
        db,
        cid,
        {"role": "assistant", "name": "ignored display name", "content": " exact answer "},
        reference=reference,
        owner_client_id=db.client_id,
        owner_key="owner",
        scope={"scope_type": "global", "workspace_id": None},
        result_metadata=metadata,
        runtime=runtime,
    )
    if fault:
        with pytest.raises((HTTPException, RuntimeError)):
            await call
        assert "tldw_history_result_v1" not in runtime
        assert db.count_messages_for_conversation(cid) == (1 if fault == "metadata" else 2)
    else:
        result_id = await call
        receipt = runtime["tldw_history_result_v1"]
        assert receipt["result_message_id"] == result_id
        assert receipt["admission"] == reference
        assert receipt["sources"] == sources
        assert db.get_message_by_id(result_id)["content"] == " exact answer "
        assert db.get_message_metadata(result_id)["extra"] == {
            "sender_role": "assistant",
            "history_result_v1": metadata,
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("invalid", [False, True])
async def test_raw_stream_qualification_preserves_text_and_closes_source(asynchronous, invalid):
    chunks = [
        'data: {"choices":[{"delta":{"role":"assistant","content":"Hello"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":" world"}}]}\n\n',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
        "data: [DONE]\n\n",
    ]
    if invalid:
        chunks[1] = 'data: {"choices":[{"delta":{"content":[{"type":"text","text":"world"}]}}]}\n\n'
    closed = []

    async def async_source():
        try:
            for chunk in chunks:
                yield chunk
        finally:
            closed.append(True)

    def sync_source():
        try:
            yield from chunks
        finally:
            closed.append(True)

    stream_state = {}
    qualified = chat_service._validated_selected_durable_stream(
        async_source() if asynchronous else sync_source(), stream_state=stream_state
    )

    async def collect():
        return [chunk async for chunk in qualified] if asynchronous else list(qualified)

    if invalid:
        with pytest.raises(SanitizedProviderStreamError) as rejected:
            await collect()
        assert rejected.value.code == "provider_unavailable"
        assert stream_state == {"selected_durable_projection_rejected": True}
        assert rejected.value.allow_non_stream_fallback is False
    else:
        assert await collect() == chunks
        assert stream_state == {}
    assert closed == [True]
