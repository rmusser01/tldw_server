"""Media planner batch cost and provenance regressions."""

from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ConfigDict, PrivateAttr

from tldw_Server_API.app.core.Chunking.auto_boundary_assistant import AutoChunkBoundaryAssistantResult
from tldw_Server_API.app.core.Ingestion_Media_Processing import chunking_options as plans

pytestmark = pytest.mark.unit


class Form(BaseModel):
    model_config = ConfigDict(extra="allow")
    _calls: int = PrivateAttr(default=0)

    def model_dump(self, **kwargs):
        self._calls += 1
        return super().model_dump(**kwargs)


class Raw(dict):
    def model_dump(self):
        raise AssertionError("mapping serialized")


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"perform_chunking": "false"},
        {"chunk_method": "propositions"},
        {"chunking_mode": "auto"},
        {"code_mode": "python"},
    ],
)
def test_one_serialization_and_equivalent_inputs(overrides):
    values = {
        "perform_chunking": "true",
        "chunk_method": "sentences",
        "chunk_size": 800,
        "chunk_overlap": 100,
        "media_type": "document",
        "urls": [f"https://example.org/{i}.txt" for i in range(2000)],
        **overrides,
    }

    def resolve(form):
        if "code_mode" in overrides:
            with pytest.raises(ValueError, match="code_mode"):
                plans.resolve_chunking_options_and_plan(form)
            return None
        return plans.resolve_chunking_options_and_plan(form)

    form = Form(**values)
    assert resolve(form) == resolve(Raw(values)) == resolve(SimpleNamespace(**values))
    assert form._calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback", [True, False])
@pytest.mark.parametrize("second_name", ["second.md", "second.txt"])
async def test_shared_recommendation_keeps_each_source_profile(fallback, second_name):
    calls = []

    class Assistant:
        async def refine(self, request):
            calls.append(request.source_name)
            if fallback:
                return AutoChunkBoundaryAssistantResult.fallback(reason="ai_assist_timeout", rationale="Timed out")
            return AutoChunkBoundaryAssistantResult.success(
                chunk_options={**request.chunk_options, "max_size": 840},
                derived_views=("topic_sections",),
                rationale="first.md has headings",
                provider="local",
                model="test",
            )

    form = Form(perform_chunking=True, chunking_mode="auto", auto_chunking_use_llm=True, urls=["first.md", second_name])
    first = {"input_ref": "first.md", "content": "# Title\n\nParagraph"}
    second = {"input_ref": second_name, "content": "- alpha\n- bravo\n- charlie"}
    options, plan = await plans.async_resolve_chunking_for_result(
        form, first, media_type="document", boundary_assistant=Assistant()
    )
    next_options, next_plan = await plans.async_resolve_chunking_for_result(
        form,
        second,
        media_type="document",
        boundary_assistant=Assistant(),
        allow_llm_assist=False,
        default_chunk_options=options,
        default_chunking_plan=plan,
    )
    plans.attach_chunking_plan_to_result(second, next_plan)
    assert calls == ["first.md"]
    assert next_options == options
    assert plan["profile"]["source_name"] == "first.md"
    assert plan["profile"]["has_headings"] is True
    profile = second["metadata"]["chunking_plan"]["profile"]
    assert profile["source_name"] == second_name
    assert profile["text_length"] == len(second["content"])
    assert profile["has_headings"] is False
    assert profile["has_lists"] is True
    assert next_plan["used_llm"] is not fallback
    assert next_plan["fallback_reason"] == plan["fallback_reason"]
    assert "batch" in next_plan["rationale"].lower()
    assert "first.md" not in next_plan["rationale"]
    assert form._calls == 2


@pytest.mark.asyncio
async def test_reused_manual_plan_is_unchanged():
    plan = {"profile": {"source_name": "template"}}
    assert await plans.async_resolve_chunking_for_result(
        {"chunking_mode": "manual"}, {"input_ref": "second.md"}, default_chunking_plan=plan, allow_llm_assist=False
    ) == (None, plan)


def test_non_mapping_serializer_uses_attributes_once():
    class SequenceForm(Form):
        def model_dump(self, **kwargs):
            self._calls += 1
            return ["serialized"]

    form = SequenceForm(perform_chunking=True, chunk_method="words")
    options, _ = plans.resolve_chunking_options_and_plan(form)
    assert options["method"] == "words"
    assert form._calls == 1


@pytest.mark.asyncio
async def test_unknown_source_does_not_recycle_first_batch_url():
    _, plan = await plans.async_resolve_chunking_for_result(
        {"chunking_mode": "auto", "urls": ["https://example.org/first.txt"]},
        {"content": "Untitled"},
        default_chunking_plan={"profile": {"source_name": "first.txt"}},
        allow_llm_assist=False,
    )
    assert plan["profile"]["source_name"] is None
    assert plan["profile"]["text_length"] == 8
