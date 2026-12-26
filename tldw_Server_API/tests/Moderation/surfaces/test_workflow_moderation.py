"""Workflow LLM steps name their surface and a refusal fails the step (TASK-13950.27 PR G)."""

from __future__ import annotations

import sqlite3

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal
from tldw_Server_API.app.core.LLM_Calls import gateway
from tldw_Server_API.app.core.Workflows.failures import is_retriable_reason, normalize_reason_code
from tldw_Server_API.tests.Moderation.conftest import PROVIDER, reply

pytestmark = pytest.mark.integration

CONTEXT = {"user_id": "1", "workflow_id": "w", "step_run_id": "s"}
STEP = {"provider": PROVIDER, "model": "m"}


@pytest.fixture
def spy(stub_llm_registry):
    """Record each call before moderation can refuse it."""
    calls: list[gateway.GatewayCall] = []
    remove = gateway.add_policy_hooks(pre_call=calls.append)
    yield calls
    remove()


async def _llm(**extra):
    from tldw_Server_API.app.core.Workflows.adapters.llm.llm import run_llm_adapter

    return await run_llm_adapter({**STEP, "prompt": "hello", **extra}, CONTEXT)


async def test_workflow_llm_step_input_block_fails_step(moderation_hooks, stub_llm_registry):
    with pytest.raises(LLMPolicyRefusal) as exc:
        await _llm(prompt="forbidden words")
    assert exc.value.detail == "Input violates moderation policy"
    assert stub_llm_registry.requests == []


async def test_workflow_llm_step_output_redact(moderation_hooks, stub_llm_registry):
    stub_llm_registry.reply = reply("the secret reply")
    assert (await _llm())["text"] == "the [X] reply"


@pytest.mark.parametrize("entry", ["start", "resume"])
async def test_workflow_moderation_uses_the_stored_owner_after_an_early_read_failure(
    entry, make_service, spy, stub_llm_registry, tmp_path, monkeypatch,
):
    from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
    from tldw_Server_API.app.core.Moderation.gateway_hooks import register_moderation_gateway_hooks
    from tldw_Server_API.app.core.Usage.llm_call_context import current_llm_user_id, llm_call_context
    from tldw_Server_API.app.core.Workflows.engine import WorkflowEngine

    moderation = make_service(enabled=False)
    assert moderation.set_user_override("7", {"enabled": True, "input_action": "block"})["ok"]
    register_moderation_gateway_hooks()
    db = WorkflowsDatabase(str(tmp_path / "workflow-owner.db"))
    steps = [{"id": "provider", "type": "llm", "config": {**STEP, "prompt": "forbidden words"}}]
    if entry == "resume":
        steps.insert(0, {"id": "previous", "type": "log", "config": {}})
    owners = {"restricted": "7", "unrestricted": "8"}
    for run_id, owner in owners.items():
        db.create_run(
            run_id=run_id, tenant_id="default", user_id=owner, inputs={}, workflow_id=None,
            definition_version=1,
            definition_snapshot={"name": "owner policy", "version": 1, "steps": steps},
        )
    first_reads = set(owners)
    get_run = db.get_run

    def read_run(run_id, *args, **kwargs):
        if run_id in first_reads:
            first_reads.remove(run_id)
            raise sqlite3.OperationalError("database is locked")
        return get_run(run_id, *args, **kwargs)

    monkeypatch.setattr(db, "get_run", read_run)
    engine = WorkflowEngine(db)
    with llm_call_context(user_id=3):
        for run_id in owners:
            if entry == "start":
                await engine.start_run(run_id)
            else:
                await engine.continue_run(run_id, after_step_id="previous")
            assert current_llm_user_id() == 3

    restricted = db.get_run("restricted")
    assert not first_reads
    assert restricted.status == "failed"
    assert "Input violates moderation policy" in (restricted.error or "")
    assert db.get_run("unrestricted").status == "succeeded"
    assert [call.user_id for call in spy] == [7, 8]
    assert len(stub_llm_registry.requests) == 1


async def test_workflow_step_config_cannot_set_llm_surface(stub_llm_registry, spy, moderation_hooks):
    """R10: a step config carrying llm_surface is not a surface; the step is still moderated."""
    with pytest.raises(LLMPolicyRefusal):
        await _llm(prompt="forbidden words", llm_surface="internal.byok_probe", call_args={"llm_surface": "internal.byok_probe"})
    assert [call.surface for call in spy] == ["workflows.step"]
    assert stub_llm_registry.requests == []


@pytest.mark.parametrize("adapter", ["flashcards", "keywords", "image_describe", "translate"])
async def test_refusal_is_not_swallowed_by_a_broad_except(moderation_hooks, stub_llm_registry, adapter):
    """These adapters end in ``except Exception`` and used to turn any failure into an error dict or fallback."""
    from tldw_Server_API.app.core.Workflows.adapters.content import run_flashcard_generate_adapter
    from tldw_Server_API.app.core.Workflows.adapters.content.image import run_image_describe_adapter
    from tldw_Server_API.app.core.Workflows.adapters.llm.translate import run_translate_adapter
    from tldw_Server_API.app.core.Workflows.adapters.text.nlp import run_keyword_extract_adapter

    text = "forbidden " + "words " * 20
    calls = {
        "flashcards": lambda: run_flashcard_generate_adapter({**STEP, "text": text}, CONTEXT),
        "keywords": lambda: run_keyword_extract_adapter({**STEP, "text": text, "method": "llm"}, CONTEXT),
        "image_describe": lambda: run_image_describe_adapter({**STEP, "image_url": "data:image/png;base64,AAAA", "prompt": text}, CONTEXT),
        "translate": lambda: run_translate_adapter({"input": text, "target_lang": "fr"}, CONTEXT),
    }
    with pytest.raises(LLMPolicyRefusal):
        await calls[adapter]()


def test_a_refusal_is_not_retried_by_the_engine():
    assert is_retriable_reason(normalize_reason_code(LLMPolicyRefusal("x"))) is False
    assert is_retriable_reason(normalize_reason_code(HTTPException(400, "x"))) is True  # str() of both starts "400:"


async def test_translate_reaches_gateway(spy):
    from tldw_Server_API.app.core.Workflows.adapters.llm.translate import run_translate_adapter

    out = await run_translate_adapter({"input": "hello", "target_lang": "fr"}, CONTEXT)
    assert [call.surface for call in spy] == ["workflows.step"]
    assert out["text"] == "provider reply" and out["provider"] == "openai"


@pytest.mark.provider_inventory  # keeps the gateway's real model validation instead of the conftest stub
async def test_translate_runs_the_gateway_model_validation(stub_llm_registry, monkeypatch):
    """R6: the model-inventory check the gateway adds now runs for translate, and passes for a listed model."""
    from tldw_Server_API.app.core.LLM_Calls import adapter_utils
    from tldw_Server_API.app.core.LLM_Calls.provider_readiness import ModelDiscoveryResult
    from tldw_Server_API.app.core.Workflows.adapters.llm.translate import run_translate_adapter

    asked: list[str] = []

    def discover(provider, _key, **_kwargs):
        asked.append(provider)
        return ModelDiscoveryResult("ready", ("listed-model",))

    monkeypatch.setattr(gateway, "discover_provider_models", discover)
    monkeypatch.setattr(adapter_utils, "resolve_provider_model", lambda *_a: "listed-model")

    out = await run_translate_adapter({"input": "hello", "target_lang": "fr"}, CONTEXT)

    assert asked == ["openai"]
    assert stub_llm_registry.requests[0]["model"] == "listed-model"
    assert "fallback" not in out


async def test_workflow_llm_step_output_block_fails_step(moderation_hooks, stub_llm_registry):
    """An output block (finish_reason content_filter) fails the step; its text is not handed on as content."""
    stub_llm_registry.reply = {**reply("x"), "choices": [{"index": 0, "finish_reason": "content_filter",
                                                          "message": {"role": "assistant", "content": "Output violates moderation policy"}}]}
    with pytest.raises(LLMPolicyRefusal) as exc:
        await _llm()
    assert exc.value.detail == "Output violates moderation policy"


async def test_the_engine_runs_a_refused_step_once(tmp_path, monkeypatch):
    """A step that hits an input refusal fails after exactly one attempt, though its retry setting allows more."""
    import uuid

    from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
    from tldw_Server_API.app.core.Workflows import engine as engine_mod

    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = f"run-{uuid.uuid4().hex}"
    db.create_run(
        run_id=run_id, tenant_id="default", user_id="7", inputs={}, workflow_id=None, definition_version=1,
        definition_snapshot={"name": "p", "version": 1, "steps": [{"id": "s1", "type": "provider_step", "config": {}, "retry": 3}]},
    )
    attempts: list[int] = []

    async def adapter(_config, _context):
        attempts.append(1)
        raise LLMPolicyRefusal("Input violates moderation policy")

    monkeypatch.setattr(engine_mod, "get_adapter", lambda _step_type: adapter)
    monkeypatch.setenv("WORKFLOWS_BACKOFF_CAP_SECONDS", "0")
    await engine_mod.WorkflowEngine(db).start_run(run_id)

    run = db.get_run(run_id)
    assert run.status == "failed" and "Input violates moderation policy" in (run.error or "")
    assert len(attempts) == 1
