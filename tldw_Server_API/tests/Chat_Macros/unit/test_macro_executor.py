from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.Chat_Macros.branch_runner import BranchPromptResult
from tldw_Server_API.app.core.Chat_Macros.context_snapshot import (
    MacroContextSnapshot,
    build_macro_context_snapshot,
    snapshot_from_mapping,
)
from tldw_Server_API.app.core.Chat_Macros.exceptions import MacroValidationError
from tldw_Server_API.app.core.Chat_Macros.executor import ChatMacroExecutor, MacroExecutorSettings
from tldw_Server_API.app.core.Chat_Macros.models import MacroDefinition
from tldw_Server_API.app.core.Chat_Macros.output_profiles import MacroOutputProfile
from tldw_Server_API.app.core.Chat_Macros.parser import load_macro_definition, parse_macro_args
from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.unit


BUILTIN_WRAPUP_PATH = (
    Path(__file__).parents[3]
    / "app"
    / "core"
    / "Chat_Macros"
    / "builtin"
    / "wrapup"
    / "MACRO.yaml"
)


class RecordingBranchRunner:
    def __init__(
        self,
        *,
        fail_first_for: tuple[str, ...] = (),
        always_fail_for: tuple[str, ...] = (),
        delay_seconds: float = 0.0,
    ) -> None:
        self.fail_first_for = fail_first_for
        self.always_fail_for = always_fail_for
        self.delay_seconds = delay_seconds
        self.prompts: list[str] = []
        self.attempts: dict[str, int] = {}
        self.active = 0
        self.max_active = 0

    async def run_branch(
        self,
        *,
        prompt: str,
        snapshot: MacroContextSnapshot,
        model_selection: dict[str, Any],
        execution_context: Any | None = None,
    ) -> BranchPromptResult:
        self.prompts.append(prompt)
        self.attempts[prompt] = self.attempts.get(prompt, 0) + 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.delay_seconds:
                await asyncio.sleep(self.delay_seconds)
            if any(marker in prompt for marker in self.always_fail_for):
                raise RuntimeError(f"failed: {prompt}")
            if any(marker in prompt for marker in self.fail_first_for) and self.attempts[prompt] == 1:
                raise RuntimeError(f"transient: {prompt}")
            return BranchPromptResult(
                text=f"output for {prompt}",
                citations=[{"source_id": "s1"}],
                usage={"prompt_tokens": 3, "completion_tokens": 5},
            )
        finally:
            self.active -= 1


class CancelOnFirstBranchRunner:
    def __init__(self, repo: ChatMacroRepository, run_id: str) -> None:
        self.repo = repo
        self.run_id = run_id
        self.prompts: list[str] = []

    async def run_branch(
        self,
        *,
        prompt: str,
        snapshot: MacroContextSnapshot,
        model_selection: dict[str, Any],
        execution_context: Any | None = None,
    ) -> BranchPromptResult:
        self.prompts.append(prompt)
        if len(self.prompts) == 1:
            self.repo.request_cancel(self.run_id)
        await asyncio.sleep(0.01)
        return BranchPromptResult(text=f"output for {prompt}")


class SecretFailingBranchRunner:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def run_branch(
        self,
        *,
        prompt: str,
        snapshot: MacroContextSnapshot,
        model_selection: dict[str, Any],
        execution_context: Any | None = None,
    ) -> BranchPromptResult:
        self.prompts.append(prompt)
        raise RuntimeError("provider failed with api_key=sk-live-secret token=super-secret")


class CancelAndFailFirstAttemptRunner:
    def __init__(self, repo: ChatMacroRepository, run_id: str) -> None:
        self.repo = repo
        self.run_id = run_id
        self.attempts = 0

    async def run_branch(
        self,
        *,
        prompt: str,
        snapshot: MacroContextSnapshot,
        model_selection: dict[str, Any],
        execution_context: Any | None = None,
    ) -> BranchPromptResult:
        self.attempts += 1
        if self.attempts == 1:
            self.repo.request_cancel(self.run_id)
            raise RuntimeError("cancel after failed provider attempt")
        return BranchPromptResult(text=f"unexpected retry output for {prompt}")


@pytest.fixture()
def raw_db(tmp_path):
    db = CharactersRAGDB(str(tmp_path / "macros.db"), client_id="macro_executor_test")
    try:
        yield db
    finally:
        db.close_connection()


@pytest.fixture()
def repo(raw_db):
    return ChatMacroRepository(raw_db)


@pytest.fixture()
def wrapup_definition() -> MacroDefinition:
    return load_macro_definition(BUILTIN_WRAPUP_PATH.read_text())


def _create_run(
    repo: ChatMacroRepository,
    definition: MacroDefinition,
    *,
    normalized_args: dict[str, Any] | None = None,
    context_snapshot: dict[str, Any] | None = None,
    model_selection: dict[str, Any] | None = None,
    output_profile: str = "default",
):
    return repo.create_run(
        user_id="1",
        macro_name=definition.name,
        macro_command=definition.command,
        macro_source="builtin",
        macro_version=definition.builtin_version,
        macro_digest="test-digest",
        normalized_args=normalized_args or {},
        status="pending",
        surface="chat",
        conversation_id="conv-1",
        workspace_id="workspace-1",
        acp_session_id=(context_snapshot or {}).get("acp_session_id"),
        output_profile=output_profile,
        context_snapshot=context_snapshot or _snapshot_dict(),
        model_selection=model_selection or {"api_provider": "openai", "model": "gpt-test"},
    )


def _snapshot_dict(**overrides: Any) -> dict[str, Any]:
    data = {
        "conversation_id": "conv-1",
        "workspace_id": "workspace-1",
        "acp_session_id": None,
        "messages": [{"id": "m1", "role": "user", "excerpt": "Please wrap this up."}],
        "selected_message_ids": ["m1"],
        "selected_source_ids": {"rag": ["rag-1"], "media": ["media-1"]},
        "model_selection": {"api_provider": "openai", "model": "gpt-test"},
        "output_profile": "default",
        "token_estimate": 120,
        "acp": {},
    }
    data.update(overrides)
    return data


def _executor(
    repo: ChatMacroRepository,
    definition: MacroDefinition,
    runner: RecordingBranchRunner,
    **kwargs: Any,
) -> ChatMacroExecutor:
    return ChatMacroExecutor(
        repository=repo,
        macro_loader=lambda _run: definition,
        branch_runner=runner,
        **kwargs,
    )


def test_context_snapshot_bounds_messages_and_redacts_secrets():
    snapshot = build_macro_context_snapshot(
        chat_db=None,
        conversation_id="conv-1",
        workspace_id="workspace-1",
        acp_session_id="acp-1",
        request_messages=[
            {"id": "m1", "role": "user", "content": f"{'A' * 40} api_key=sk-live-secret"},
            {"id": "m2", "role": "assistant", "content": [{"type": "text", "text": "B" * 80}]},
        ],
        model_selection={"api_provider": "openai", "model": "gpt-test", "api_key": "sk-secret"},
        output_profile="compact",
        request_metadata={
            "selected_message_ids": ["m1"],
            "selected_rag_ids": ["rag-1"],
            "selected_media_ids": ["media-1"],
            "token": "secret-token",
            "nested": {"password": "secret-password", "safe": "kept"},
        },
        max_excerpt_chars=24,
    )
    payload = snapshot.model_dump(mode="json")

    assert payload["conversation_id"] == "conv-1"
    assert payload["workspace_id"] == "workspace-1"
    assert payload["acp_session_id"] == "acp-1"
    assert payload["selected_message_ids"] == ["m1"]
    assert payload["selected_source_ids"] == {"rag": ["rag-1"], "media": ["media-1"]}
    assert payload["model_selection"] == {"api_provider": "openai", "model": "gpt-test"}
    assert payload["output_profile"] == "compact"
    assert len(payload["messages"][0]["excerpt"]) <= 24
    assert "sk-live-secret" not in str(payload)
    assert "secret-token" not in str(payload)
    assert "secret-password" not in str(payload)


def test_snapshot_from_mapping_redacts_stored_message_excerpts():
    snapshot = snapshot_from_mapping(
        {
            "conversation_id": "conv-1",
            "messages": [
                {"id": "m1", "role": "user", "excerpt": "Bearer abc123 and password=hunter2"}
            ],
            "selected_message_ids": ["m1"],
            "selected_source_ids": {},
            "model_selection": {"model": "gpt-test"},
            "output_profile": "default",
            "token_estimate": 1,
        }
    )
    payload = snapshot.model_dump(mode="json")

    assert "abc123" not in str(payload)
    assert "hunter2" not in str(payload)
    assert "[redacted]" in str(payload)


def test_snapshot_from_mapping_redacts_selected_id_values():
    snapshot = snapshot_from_mapping(
        {
            "conversation_id": "conv-1",
            "messages": [],
            "selected_message_ids": ["m1", "Bearer abc123"],
            "selected_source_ids": {
                "rag": ["rag-1", "api_key=sk-live-secret"],
                "media": ["token=stored-secret"],
            },
            "model_selection": {"model": "gpt-test"},
            "output_profile": "default",
            "token_estimate": 1,
        }
    )
    payload = snapshot.model_dump(mode="json")

    assert "abc123" not in str(payload)
    assert "sk-live-secret" not in str(payload)
    assert "stored-secret" not in str(payload)
    assert "[redacted]" in str(payload)


@pytest.mark.parametrize(
    "secret",
    [
        "Basic dXNlcjpwYXNzd29yZA==",
        "AKIAIOSFODNN7EXAMPLE",
        "ghp_abcdefghijklmnopqrstuvwxyz0123456789",
        "gho_abcdefghijklmnopqrstuvwxyz0123456789",
        "ghs_abcdefghijklmnopqrstuvwxyz0123456789",
        "github_pat_11AA0_example_token_value",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signature",
    ],
)
def test_snapshot_redacts_common_provider_credentials(secret: str) -> None:
    snapshot = build_macro_context_snapshot(
        chat_db=None,
        conversation_id="conv-1",
        workspace_id=None,
        acp_session_id=None,
        request_messages=[],
        model_selection={},
        output_profile="default",
        request_metadata={"acp": {"safe": [[f"provider failed with {secret}"]]}},
    )

    payload = str(snapshot.model_dump(mode="json"))
    assert secret not in payload
    assert "[redacted]" in payload


def test_snapshot_sanitization_limits_recursive_sequences() -> None:
    nested: object = "token=stored-secret"
    for _ in range(30):
        nested = [nested]

    snapshot = build_macro_context_snapshot(
        chat_db=None,
        conversation_id="conv-1",
        workspace_id=None,
        acp_session_id=None,
        request_messages=[],
        model_selection={},
        output_profile="default",
        request_metadata={"acp": {"nested": nested}},
    )

    payload = str(snapshot.model_dump(mode="json"))
    assert "stored-secret" not in payload
    assert "[truncated]" in payload


def test_builtin_wrapup_supports_include_branches_but_rejects_unimplemented_sync(
    wrapup_definition,
):
    args = parse_macro_args("--include-branches", wrapup_definition.args)

    assert args["include_branches"] is True
    with pytest.raises(MacroValidationError, match="unknown macro argument"):
        parse_macro_args("--sync", wrapup_definition.args)


@pytest.mark.asyncio
async def test_executor_fails_early_when_model_unavailable_and_does_not_start_branches(repo, wrapup_definition):
    runner = RecordingBranchRunner()
    run = _create_run(repo, wrapup_definition)
    executor = _executor(
        repo,
        wrapup_definition,
        runner,
        model_available=lambda _selection: False,
    )

    saved = await executor.execute_run(run.run_id)

    assert saved.status == "failed"
    assert saved.error_code == "model_unavailable"
    assert runner.prompts == []


@pytest.mark.asyncio
async def test_executor_fails_early_when_token_cap_is_exceeded(repo, wrapup_definition):
    runner = RecordingBranchRunner()
    run = _create_run(repo, wrapup_definition, context_snapshot=_snapshot_dict(token_estimate=10_000))
    executor = _executor(
        repo,
        wrapup_definition,
        runner,
        settings=MacroExecutorSettings(max_total_estimated_tokens=100),
    )

    saved = await executor.execute_run(run.run_id)

    assert saved.status == "failed"
    assert saved.error_code == "token_cap_exceeded"
    assert runner.prompts == []


@pytest.mark.asyncio
async def test_token_cap_counts_snapshot_context_for_each_branch(repo, wrapup_definition):
    runner = RecordingBranchRunner()
    run = _create_run(
        repo,
        wrapup_definition,
        context_snapshot=_snapshot_dict(token_estimate=30),
    )
    executor = _executor(
        repo,
        wrapup_definition,
        runner,
        settings=MacroExecutorSettings(max_total_estimated_tokens=100),
    )

    saved = await executor.execute_run(run.run_id)

    assert saved.status == "failed"
    assert saved.error_code == "token_cap_exceeded"
    assert runner.prompts == []


@pytest.mark.asyncio
async def test_executor_fails_early_when_branch_cap_is_exceeded(repo, wrapup_definition):
    runner = RecordingBranchRunner()
    run = _create_run(
        repo,
        wrapup_definition,
        normalized_args={"question": ["extra 1", "extra 2", "extra 3"]},
    )
    executor = _executor(
        repo,
        wrapup_definition,
        runner,
        settings=MacroExecutorSettings(max_branches=4),
    )

    saved = await executor.execute_run(run.run_id)

    assert saved.status == "failed"
    assert saved.error_code == "branch_limit_exceeded"
    assert runner.prompts == []


@pytest.mark.asyncio
async def test_empty_branch_plan_fails_before_execution(repo, wrapup_definition):
    definition = wrapup_definition.model_copy(deep=True)
    definition.steps = []
    runner = RecordingBranchRunner()
    run = _create_run(repo, definition)
    executor = _executor(repo, definition, runner)

    saved = await executor.execute_run(run.run_id)

    assert saved.status == "failed"
    assert saved.error_code == "no_branches_planned"
    assert runner.prompts == []


@pytest.mark.asyncio
async def test_executor_does_not_start_branches_for_pre_cancelled_run(repo, wrapup_definition):
    runner = RecordingBranchRunner()
    run = _create_run(repo, wrapup_definition)
    repo.request_cancel(run.run_id)
    executor = _executor(repo, wrapup_definition, runner)

    saved = await executor.execute_run(run.run_id)

    assert saved.status == "cancelled"
    assert runner.prompts == []


@pytest.mark.asyncio
async def test_executor_does_not_restart_terminal_run(repo, wrapup_definition):
    runner = RecordingBranchRunner()
    run = _create_run(repo, wrapup_definition)
    repo.update_run_status(run.run_id, status="completed")
    executor = _executor(repo, wrapup_definition, runner)

    saved = await executor.execute_run(run.run_id)

    assert saved.status == "completed"
    assert runner.prompts == []
    assert repo.list_branches(run.run_id) == []


@pytest.mark.asyncio
async def test_terminal_run_retry_skips_loader_and_snapshot_planning(repo, wrapup_definition):
    runner = RecordingBranchRunner()
    run = _create_run(repo, wrapup_definition)
    repo.update_run_status(run.run_id, status="completed")

    def fail_loader(_run):
        raise AssertionError("terminal retries must not load macro definitions")

    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=fail_loader,
        branch_runner=runner,
    )

    saved = await executor.execute_run(run.run_id)

    assert saved.status == "completed"
    assert runner.prompts == []


@pytest.mark.asyncio
async def test_completed_unposted_run_retries_post_back_without_replanning(repo, wrapup_definition):
    posted: list[str] = []
    post_keys: list[str] = []
    runner = RecordingBranchRunner()
    run = _create_run(repo, wrapup_definition)
    repo.store_final_output(
        run.run_id,
        final_output="stored final output",
        final_output_format="markdown",
    )
    repo.update_run_status(run.run_id, status="completed")

    def fail_loader(_run):
        raise AssertionError("post-only retries must not load macro definitions")

    async def post_back(*, run_id: str, final_output: str, post_idempotency_key: str) -> str:
        posted.append(final_output)
        post_keys.append(post_idempotency_key)
        return "msg-final"

    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=fail_loader,
        branch_runner=runner,
        post_back=post_back,
    )

    saved = await executor.execute_run(run.run_id)

    assert posted == ["stored final output"]
    assert post_keys == [f"chat_macro:{run.run_id}:final"]
    assert saved.status == "completed"
    assert saved.final_message_id == "msg-final"
    assert runner.prompts == []


@pytest.mark.asyncio
async def test_completed_posted_run_rechecks_idempotent_postback_for_metadata_repair(
    repo,
    wrapup_definition,
):
    posted: list[str] = []
    runner = RecordingBranchRunner()
    run = _create_run(repo, wrapup_definition)
    repo.store_final_output(
        run.run_id,
        final_output="stored final output",
        final_output_format="markdown",
    )
    repo.update_run_status(run.run_id, status="completed")
    repo.mark_final_posted(
        run.run_id,
        final_message_id="msg-final",
        post_idempotency_key=f"chat_macro:{run.run_id}:final",
    )

    async def post_back(*, run_id: str, final_output: str, post_idempotency_key: str) -> str:
        posted.append(final_output)
        return "msg-final"

    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=lambda _run: wrapup_definition,
        branch_runner=runner,
        post_back=post_back,
    )

    saved = await executor.execute_run(run.run_id)

    assert posted == ["stored final output"]
    assert saved.final_message_id == "msg-final"
    assert runner.prompts == []


@pytest.mark.asyncio
async def test_wrapup_dev_handoff_preset_selects_handoff_branches(repo, wrapup_definition):
    runner = RecordingBranchRunner()
    run = _create_run(repo, wrapup_definition, normalized_args={"preset": "dev_handoff"})
    executor = _executor(repo, wrapup_definition, runner)

    await executor.execute_run(run.run_id)

    step_ids = {branch.step_id for branch in repo.list_branches(run.run_id)}
    assert step_ids == {"summary", "changes", "verification", "risks", "next_steps"}


@pytest.mark.asyncio
async def test_repeated_custom_questions_append_custom_branches(repo, wrapup_definition):
    runner = RecordingBranchRunner()
    run = _create_run(
        repo,
        wrapup_definition,
        normalized_args={"question": ["What changed?", "What is next?"]},
    )
    executor = _executor(repo, wrapup_definition, runner)

    await executor.execute_run(run.run_id)

    branches = repo.list_branches(run.run_id)
    custom_branches = {branch.step_id: branch for branch in branches if branch.step_id.startswith("custom_")}
    assert set(custom_branches) == {"custom_1", "custom_2"}
    assert custom_branches["custom_1"].label == "Custom 1"
    assert custom_branches["custom_2"].label == "Custom 2"
    assert any("What changed?" in prompt for prompt in runner.prompts)


@pytest.mark.asyncio
async def test_include_branches_adds_appendix_only_when_profile_allows(repo, wrapup_definition):
    runner = RecordingBranchRunner()
    settings = MacroExecutorSettings(
        output_profiles={
            "default": MacroOutputProfile(name="default", include_branch_outputs=False),
            "verbose": MacroOutputProfile(name="verbose", include_branch_outputs=True),
        },
    )
    default_run = _create_run(
        repo,
        wrapup_definition,
        normalized_args={"include_branches": True},
        output_profile="default",
    )
    verbose_run = _create_run(
        repo,
        wrapup_definition,
        normalized_args={"include_branches": True},
        output_profile="verbose",
    )
    executor = _executor(repo, wrapup_definition, runner, settings=settings)

    default_saved = await executor.execute_run(default_run.run_id)
    verbose_saved = await executor.execute_run(verbose_run.run_id)

    assert "## Branch Outputs" not in default_saved.final_output
    assert "## Branch Outputs" in verbose_saved.final_output


@pytest.mark.asyncio
async def test_sync_mode_runs_only_under_configured_thresholds(repo, wrapup_definition):
    runner = RecordingBranchRunner()
    settings = MacroExecutorSettings(sync_max_branches=4, sync_max_estimated_tokens=2_000)
    sync_run = _create_run(
        repo,
        wrapup_definition,
        normalized_args={"sync": True},
        context_snapshot=_snapshot_dict(token_estimate=200),
    )
    large_run = _create_run(
        repo,
        wrapup_definition,
        normalized_args={"sync": True},
        context_snapshot=_snapshot_dict(token_estimate=900),
    )
    executor = _executor(repo, wrapup_definition, runner, settings=settings)

    saved_sync = await executor.execute_run(sync_run.run_id)
    saved_large = await executor.execute_run(large_run.run_id)

    assert saved_sync.status == "completed"
    assert saved_large.status == "failed"
    assert saved_large.error_code == "sync_limit_exceeded"


@pytest.mark.asyncio
async def test_branches_run_up_to_max_concurrency(repo, wrapup_definition):
    runner = RecordingBranchRunner(delay_seconds=0.01)
    run = _create_run(repo, wrapup_definition)
    executor = _executor(
        repo,
        wrapup_definition,
        runner,
        settings=MacroExecutorSettings(max_concurrency=2),
    )

    await executor.execute_run(run.run_id)

    assert runner.max_active == 2


@pytest.mark.asyncio
async def test_cancel_requested_while_queued_prevents_later_branches(repo, wrapup_definition):
    run = _create_run(repo, wrapup_definition)
    runner = CancelOnFirstBranchRunner(repo, run.run_id)
    executor = _executor(
        repo,
        wrapup_definition,
        runner,
        settings=MacroExecutorSettings(max_concurrency=1),
    )

    saved = await executor.execute_run(run.run_id)
    branches = repo.list_branches(run.run_id)

    assert saved.status == "cancelled"
    assert len(runner.prompts) == 1
    assert any(branch.status == "completed" for branch in branches)
    assert any(branch.status == "cancelled" for branch in branches)


@pytest.mark.asyncio
async def test_failed_branch_retries_once_and_partial_failure_is_rendered(repo, wrapup_definition):
    runner = RecordingBranchRunner(
        fail_first_for=("Extract decisions",),
        always_fail_for=("Extract action items",),
    )
    run = _create_run(repo, wrapup_definition)
    executor = _executor(repo, wrapup_definition, runner)

    saved = await executor.execute_run(run.run_id)
    branches = {branch.step_id: branch for branch in repo.list_branches(run.run_id)}

    decisions_prompt = next(prompt for prompt in runner.prompts if "Extract decisions" in prompt)
    action_prompt = next(prompt for prompt in runner.prompts if "Extract action items" in prompt)
    assert runner.attempts[decisions_prompt] == 2
    assert runner.attempts[action_prompt] == 2
    assert branches["decisions"].status == "completed"
    assert branches["action_items"].status == "failed"
    assert "## Failed Branches" in saved.final_output
    assert "Action items" in saved.final_output


@pytest.mark.asyncio
async def test_moderation_refused_branch_fails_without_retry(repo, wrapup_definition):
    """TASK-13950.27: a refusal is deterministic, so the branch fails once with its own code."""
    from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal

    class Refusing(RecordingBranchRunner):
        async def run_branch(self, **kwargs):
            self.prompts.append(kwargs["prompt"])
            self.attempts[kwargs["prompt"]] = self.attempts.get(kwargs["prompt"], 0) + 1
            raise LLMPolicyRefusal("Input violates moderation policy")

    runner = Refusing()
    run = _create_run(repo, wrapup_definition)
    await _executor(repo, wrapup_definition, runner).execute_run(run.run_id)
    branches = repo.list_branches(run.run_id)
    assert branches and all(b.status == "failed" and b.error_code == "llm_policy_refused" for b in branches)
    assert set(runner.attempts.values()) == {1}


@pytest.mark.asyncio
async def test_failed_branch_waits_before_retry(
    repo,
    wrapup_definition,
    monkeypatch: pytest.MonkeyPatch,
):
    definition = wrapup_definition.model_copy(deep=True)
    definition.steps = definition.steps[:1]
    prompt = definition.steps[0].prompt or ""
    runner = RecordingBranchRunner(fail_first_for=(prompt,))
    delays: list[float] = []

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", record_sleep)
    run = _create_run(repo, definition)
    executor = _executor(repo, definition, runner)

    saved = await executor.execute_run(run.run_id)

    assert saved.status == "completed"
    assert delays == [0.25]


@pytest.mark.asyncio
async def test_branch_persistence_failure_marks_run_failed(
    repo,
    wrapup_definition,
    monkeypatch: pytest.MonkeyPatch,
):
    run = _create_run(repo, wrapup_definition)
    executor = _executor(repo, wrapup_definition, RecordingBranchRunner())

    def fail_upsert(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(repo, "upsert_branch", fail_upsert)

    saved = await executor.execute_run(run.run_id)

    assert saved.status == "failed"
    assert saved.error_code == "branch_persistence_failed"


@pytest.mark.asyncio
async def test_repository_access_is_offloaded_from_event_loop_thread(
    repo,
    wrapup_definition,
    monkeypatch: pytest.MonkeyPatch,
):
    event_loop_thread = threading.get_ident()
    repository_threads: list[int] = []
    run = _create_run(repo, wrapup_definition)
    original_get_run = repo.get_run

    def recording_get_run(run_id: str):
        repository_threads.append(threading.get_ident())
        return original_get_run(run_id)

    monkeypatch.setattr(repo, "get_run", recording_get_run)
    executor = _executor(repo, wrapup_definition, RecordingBranchRunner())

    saved = await executor.execute_run(run.run_id)

    assert saved.status == "completed"
    assert repository_threads
    assert all(thread_id != event_loop_thread for thread_id in repository_threads)


@pytest.mark.asyncio
async def test_cancel_after_failed_branch_attempt_prevents_retry(repo, wrapup_definition):
    run = _create_run(repo, wrapup_definition)
    runner = CancelAndFailFirstAttemptRunner(repo, run.run_id)
    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=lambda _run: wrapup_definition,
        branch_runner=runner,
        settings=MacroExecutorSettings(max_concurrency=1),
    )

    saved = await executor.execute_run(run.run_id)

    assert runner.attempts == 1
    assert saved.status == "cancelled"


@pytest.mark.asyncio
async def test_all_branches_failed_stores_failure_report(repo, wrapup_definition):
    runner = RecordingBranchRunner(always_fail_for=("Summarize", "Extract", "Identify"))
    run = _create_run(repo, wrapup_definition)
    executor = _executor(repo, wrapup_definition, runner)

    saved = await executor.execute_run(run.run_id)

    assert saved.status == "failed"
    assert "All branch prompts failed" in saved.final_output
    assert "## Summary" not in saved.final_output


@pytest.mark.asyncio
async def test_branch_timeout_is_enforced_and_recorded(
    repo: ChatMacroRepository,
    wrapup_definition: MacroDefinition,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeouts: list[float | None] = []

    async def fake_wait_for(awaitable: Any, timeout: float | None) -> Any:
        timeouts.append(timeout)
        awaitable.close()
        raise TimeoutError

    monkeypatch.setattr(asyncio, "wait_for", fake_wait_for)
    wrapup_definition.execution.timeout_seconds = 1
    run = _create_run(repo, wrapup_definition)
    executor = _executor(repo, wrapup_definition, RecordingBranchRunner())

    saved = await executor.execute_run(run.run_id)
    branches = repo.list_branches(run.run_id)

    assert saved.status == "failed"
    assert timeouts and set(timeouts) == {1}
    assert all(branch.error_code == "timeout" for branch in branches)


@pytest.mark.asyncio
async def test_branch_failure_errors_are_redacted_before_persistence(repo, wrapup_definition):
    runner = SecretFailingBranchRunner()
    run = _create_run(repo, wrapup_definition)
    executor = _executor(repo, wrapup_definition, runner)

    saved = await executor.execute_run(run.run_id)
    branches = repo.list_branches(run.run_id)
    persisted = str([branch.error_message for branch in branches]) + str(saved.final_output)

    assert saved.status == "failed"
    assert "sk-live-secret" not in persisted
    assert "super-secret" not in persisted
    assert "[redacted]" in persisted


@pytest.mark.asyncio
async def test_merge_failure_preserves_successful_branch_outputs_in_run_detail(repo, wrapup_definition):
    async def fail_merge(**_kwargs: Any) -> str:
        raise RuntimeError("merge unavailable")

    runner = RecordingBranchRunner()
    run = _create_run(repo, wrapup_definition)
    executor = _executor(repo, wrapup_definition, runner, merge_runner=fail_merge)

    saved = await executor.execute_run(run.run_id)
    branches = repo.list_branches(run.run_id)

    assert saved.status == "failed"
    assert "Merge failed" in saved.final_output
    assert all(branch.output_text for branch in branches)


@pytest.mark.asyncio
async def test_cancel_requested_during_merge_failure_wins_over_merge_failed(repo, wrapup_definition):
    runner = RecordingBranchRunner()
    run = _create_run(repo, wrapup_definition)

    async def cancel_then_fail_merge(**_kwargs: Any) -> str:
        repo.request_cancel(run.run_id)
        raise RuntimeError("merge unavailable")

    executor = _executor(repo, wrapup_definition, runner, merge_runner=cancel_then_fail_merge)

    saved = await executor.execute_run(run.run_id)

    assert saved.status == "cancelled"
    assert saved.error_code == "cancelled"
    assert saved.final_output == "Macro run cancelled."


@pytest.mark.asyncio
async def test_final_output_is_stored_before_post_back(repo, wrapup_definition):
    observed = {}

    async def post_back(*, run_id: str, final_output: str, post_idempotency_key: str) -> str:
        assert post_idempotency_key == f"chat_macro:{run_id}:final"
        observed["stored_before_post"] = repo.get_run(run_id).final_output == final_output
        return "msg-final"

    runner = RecordingBranchRunner()
    run = _create_run(repo, wrapup_definition)
    executor = _executor(repo, wrapup_definition, runner, post_back=post_back)

    saved = await executor.execute_run(run.run_id)

    assert observed["stored_before_post"] is True
    assert saved.final_message_id == "msg-final"


@pytest.mark.asyncio
async def test_cancel_after_final_output_storage_suppresses_post_back(repo, wrapup_definition, monkeypatch):
    posted: list[str] = []
    run = _create_run(repo, wrapup_definition)
    original_store_final_output = repo.store_final_output

    def cancel_after_store(*args: Any, **kwargs: Any):
        saved = original_store_final_output(*args, **kwargs)
        repo.request_cancel(run.run_id)
        return saved

    async def post_back(*, run_id: str, final_output: str, post_idempotency_key: str) -> str:
        assert post_idempotency_key == f"chat_macro:{run_id}:final"
        posted.append(final_output)
        return "msg-final"

    monkeypatch.setattr(repo, "store_final_output", cancel_after_store)
    runner = RecordingBranchRunner()
    executor = _executor(repo, wrapup_definition, runner, post_back=post_back)

    saved = await executor.execute_run(run.run_id)
    persisted = repo.get_run(run.run_id)

    assert saved.status == "cancelled"
    assert posted == []
    assert persisted.final_message_id is None


@pytest.mark.asyncio
async def test_required_acp_branch_is_failed_when_acp_is_unavailable(repo):
    raw = """
schema_version: 1
name: acp_required
command: acp_required
execution:
  branch_strategy: auto
steps:
  - id: forked
    type: branch_prompt
    label: Forked
    output: forked
    branch_strategy: acp_fork
    prompt: Must fork.
  - id: merge
    type: merge
    consumes: [forked]
    output: final
"""
    definition = load_macro_definition(raw)
    runner = RecordingBranchRunner()
    run = _create_run(repo, definition, context_snapshot=_snapshot_dict(acp_session_id=None, acp={}))
    executor = _executor(repo, definition, runner)

    saved = await executor.execute_run(run.run_id)
    branch = repo.list_branches(run.run_id)[0]

    assert runner.prompts == []
    assert branch.status == "failed"
    assert branch.error_code == "acp_unavailable"
    assert branch.usage["branch_strategy"]["required_failed"] is True
    assert saved.status == "failed"


class _FakeACPBranchRunner:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.contexts: list[Any] = []

    async def run_branch(
        self,
        *,
        prompt: str,
        snapshot: MacroContextSnapshot,
        model_selection: dict[str, Any],
        execution_context: Any | None = None,
    ) -> BranchPromptResult:
        del prompt, snapshot, model_selection
        self.contexts.append(execution_context)
        item = self._outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _acp_macro(strategy: str = "auto", *, retries: int = 1) -> MacroDefinition:
    return load_macro_definition(
        f"""
schema_version: 1
name: acp_macro
command: acp_macro
execution:
  branch_strategy: {strategy}
  retries_per_branch: {retries}
steps:
  - id: summary
    type: branch_prompt
    label: Summary
    output: summary
    prompt: Summarize.
  - id: merge
    type: merge
    consumes: [summary]
    output: final
"""
    )


def _verified_cut(session_id: str = "parent-1") -> dict[str, Any]:
    return {"session_id": session_id, "message_index": 1, "fingerprint": "a" * 64}


@pytest.mark.asyncio
async def test_executor_routes_eligible_auto_to_acp_runner_and_advances_retained_head(repo) -> None:
    definition = _acp_macro("auto")
    native = RecordingBranchRunner()
    acp_runner = _FakeACPBranchRunner(
        [
            BranchPromptResult(
                text="ACP summary.",
                status="completed",
                acp_child_session_id="child-1",
                acp_root_session_id="child-1",
                acp_latest_session_id="child-1",
                acp_generation=1,
                acp_history_revision=1,
                acp_history_status="saved",
                acp_runtime_status="stopped",
                acp_active_receipt_id="rcpt-prompt-1",
                acp_cleanup_receipt_id="rcpt-stop-1",
                acp_history_expires_at="2026-10-27T12:00:00+00:00",
            )
        ]
    )
    run = _create_run(
        repo,
        definition,
        context_snapshot=_snapshot_dict(
            acp_session_id="parent-1",
            source_cut=_verified_cut(),
            retention_intent=True,
            retention_source="explicit",
        ),
    )
    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=lambda _run: definition,
        branch_runner=native,
        acp_branch_runner=acp_runner,
        acp_runtime_eligible=True,
    )

    saved = await executor.execute_run(run.run_id)
    branch = repo.list_branches(run.run_id)[0]

    assert saved.status == "completed"
    assert "ACP summary." in (saved.final_output or "")
    assert native.prompts == []
    assert len(acp_runner.contexts) == 1
    assert acp_runner.contexts[0].retain_history is True
    assert acp_runner.contexts[0].retention_source == "explicit"
    assert branch.execution_strategy == "acp_fork"
    assert branch.retained is True
    assert branch.retention_intent is True
    assert branch.retention_source == "explicit"
    assert branch.acp_root_session_id == "child-1"
    assert branch.acp_latest_session_id == "child-1"
    assert branch.acp_generation == 1
    assert branch.acp_history_revision == 1
    assert branch.acp_history_status == "saved"
    assert branch.acp_runtime_status == "stopped"
    assert branch.acp_active_receipt_id == "rcpt-prompt-1"
    assert branch.acp_cleanup_receipt_id == "rcpt-stop-1"
    assert branch.acp_history_expires_at == "2026-10-27T12:00:00+00:00"


@pytest.mark.asyncio
async def test_executor_acp_retries_only_after_stop_and_never_falls_back_native(repo) -> None:
    definition = _acp_macro("auto", retries=2)
    native = RecordingBranchRunner()
    acp_runner = _FakeACPBranchRunner(
        [
            BranchPromptResult(
                status="failed",
                error_code="branch_failed",
                error_message="stopped cleanly",
                acp_generation=1,
                acp_runtime_status="stopped",
                acp_history_status="unavailable",
                acp_cleanup_receipt_id="stop-1",
                retry_disposition="retryable_after_stop",
            ),
            BranchPromptResult(
                text="Second attempt ok.",
                status="completed",
                acp_child_session_id="child-2",
                acp_root_session_id="child-2",
                acp_latest_session_id="child-2",
                acp_generation=2,
                acp_history_revision=1,
                acp_history_status="saved",
                acp_runtime_status="stopped",
                acp_active_receipt_id="prompt-2",
                acp_cleanup_receipt_id="stop-2",
            ),
        ]
    )
    run = _create_run(
        repo,
        definition,
        context_snapshot=_snapshot_dict(
            acp_session_id="parent-1",
            source_cut=_verified_cut(),
            retention_intent=True,
            retention_source="user",
        ),
    )
    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=lambda _run: definition,
        branch_runner=native,
        acp_branch_runner=acp_runner,
        acp_runtime_eligible=True,
    )

    saved = await executor.execute_run(run.run_id)
    assert saved.status == "completed"
    assert native.prompts == []
    assert len(acp_runner.contexts) == 2
    assert acp_runner.contexts[0].create_key != acp_runner.contexts[1].create_key
    assert acp_runner.contexts[0].prompt_key != acp_runner.contexts[1].prompt_key
    assert acp_runner.contexts[0].attempt == 1
    assert acp_runner.contexts[1].attempt == 2
    branch = repo.list_branches(run.run_id)[0]
    assert branch.acp_generation == 2
    assert branch.acp_latest_session_id == "child-2"
    assert branch.acp_history_status == "saved"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "expected_code"),
    [
        (
            BranchPromptResult(
                status="failed",
                error_code="recovery_required",
                acp_runtime_status="unknown",
                acp_history_status="unavailable",
                acp_cleanup_receipt_id="stop-unk",
                retry_disposition="recovery_required",
            ),
            "recovery_required",
        ),
        (
            BranchPromptResult(
                status="failed",
                error_code="retention_capacity_exceeded",
                acp_runtime_status="stopped",
                acp_history_status="none",
                retry_disposition="non_retryable",
            ),
            "retention_capacity_exceeded",
        ),
        (TimeoutError(), "timeout"),
    ],
)
async def test_executor_never_duplicates_or_falls_back_native_on_recovery_capacity_or_timeout(
    repo,
    outcome: Any,
    expected_code: str,
) -> None:
    definition = _acp_macro("auto", retries=2)
    native = RecordingBranchRunner()
    acp_runner = _FakeACPBranchRunner([outcome])
    run = _create_run(
        repo,
        definition,
        context_snapshot=_snapshot_dict(
            acp_session_id="parent-1",
            source_cut=_verified_cut(),
            retention_intent=False,
            retention_source="temporary",
        ),
    )
    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=lambda _run: definition,
        branch_runner=native,
        acp_branch_runner=acp_runner,
        acp_runtime_eligible=True,
    )

    saved = await executor.execute_run(run.run_id)
    branch = repo.list_branches(run.run_id)[0]
    assert saved.status == "failed"
    assert native.prompts == []
    assert len(acp_runner.contexts) == 1
    assert branch.error_code == expected_code


@pytest.mark.asyncio
async def test_executor_honors_frozen_retention_when_macro_and_user_defaults_change(repo) -> None:
    # Macro and user defaults were later changed to True, but queued run froze explicit/temporary False.
    edited_macro = load_macro_definition(
        """
schema_version: 1
name: acp_macro
command: acp_macro
execution:
  branch_strategy: auto
  retain_scratch_branches: true
steps:
  - id: summary
    type: branch_prompt
    label: Summary
    output: summary
    prompt: Summarize.
  - id: merge
    type: merge
    consumes: [summary]
    output: final
"""
    )
    native = RecordingBranchRunner()
    acp_runner = _FakeACPBranchRunner(
        [
            BranchPromptResult(
                text="Temp ok.",
                status="completed",
                acp_generation=1,
                acp_history_status="none",
                acp_runtime_status="stopped",
                acp_cleanup_receipt_id="stop-t1",
            )
        ]
    )
    run = _create_run(
        repo,
        edited_macro,
        context_snapshot=_snapshot_dict(
            acp_session_id="parent-1",
            source_cut=_verified_cut(),
            retention_intent=False,
            retention_source="temporary",
        ),
    )
    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=lambda _run: edited_macro,
        branch_runner=native,
        acp_branch_runner=acp_runner,
        acp_runtime_eligible=True,
        user_retain_preference=True,
    )

    await executor.execute_run(run.run_id)
    branch = repo.list_branches(run.run_id)[0]
    assert acp_runner.contexts[0].retain_history is False
    assert acp_runner.contexts[0].retention_source == "temporary"
    assert branch.retention_intent is False
    assert branch.retention_source == "temporary"
    assert branch.retained is False


@pytest.mark.asyncio
async def test_executor_prelaunch_auto_fallback_when_runtime_ineligible(repo) -> None:
    definition = _acp_macro("auto")
    native = RecordingBranchRunner()
    acp_runner = _FakeACPBranchRunner([])
    run = _create_run(
        repo,
        definition,
        context_snapshot=_snapshot_dict(
            acp_session_id="parent-1",
            source_cut=_verified_cut(),
            retention_intent=False,
            retention_source="temporary",
        ),
    )
    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=lambda _run: definition,
        branch_runner=native,
        acp_branch_runner=acp_runner,
        acp_runtime_eligible=False,
    )

    saved = await executor.execute_run(run.run_id)
    branch = repo.list_branches(run.run_id)[0]
    assert saved.status == "completed"
    assert len(native.prompts) == 1
    assert acp_runner.contexts == []
    assert branch.execution_strategy == "chat_native"
    assert branch.fallback_reason == "runtime_unavailable"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason",
    ["retention_capacity_exceeded", "runtime_capacity_exceeded", "history_expired", "history_not_restorable"],
)
async def test_executor_auto_fails_closed_on_denials_when_runtime_ineligible(repo, reason: str) -> None:
    definition = _acp_macro("auto")
    native = RecordingBranchRunner()
    run = _create_run(
        repo,
        definition,
        context_snapshot=_snapshot_dict(
            acp_session_id="parent-1",
            acp={"forkable": True, "resumable": True, "source_cut_error": reason},
            retention_intent=False,
            retention_source="temporary",
        ),
    )
    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=lambda _run: definition,
        branch_runner=native,
        acp_branch_runner=None,
        acp_runtime_eligible=False,
    )

    saved = await executor.execute_run(run.run_id)
    branch = repo.list_branches(run.run_id)[0]
    assert saved.status == "failed"
    assert native.prompts == []
    assert branch.error_code == reason
    assert branch.usage["branch_strategy"]["required_failed"] is True


@pytest.mark.asyncio
async def test_executor_failed_prelaunch_retry_preserves_prior_retained_head_coherently(repo) -> None:
    definition = _acp_macro("auto", retries=2)
    native = RecordingBranchRunner()
    reconciled: list[tuple[Any, int]] = []

    class _ReconcilingFakeRunner(_FakeACPBranchRunner):
        def reconcile_branch_receipts(self, branch: Any, generation: int) -> int:
            reconciled.append((branch, generation))
            return 1

    acp_runner = _ReconcilingFakeRunner(
        [
            BranchPromptResult(
                status="failed",
                error_code="branch_failed",
                acp_child_session_id="child-1",
                acp_root_session_id="child-1",
                acp_latest_session_id="child-1",
                acp_generation=1,
                acp_history_revision=0,
                acp_history_status="unavailable",
                acp_runtime_status="stopped",
                acp_active_receipt_id="rcpt-1",
                acp_cleanup_receipt_id="stop-1",
                retry_disposition="retryable_after_stop",
            ),
            BranchPromptResult(
                status="failed",
                error_code="runtime_not_created",
                acp_generation=2,
                acp_history_status="none",
                acp_runtime_status="stopped",
                acp_cleanup_receipt_id="create-2",
                retry_disposition="non_retryable",
            ),
        ]
    )
    run = _create_run(
        repo,
        definition,
        context_snapshot=_snapshot_dict(
            acp_session_id="parent-1",
            source_cut=_verified_cut(),
            retention_intent=True,
            retention_source="explicit",
        ),
    )
    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=lambda _run: definition,
        branch_runner=native,
        acp_branch_runner=acp_runner,
        acp_runtime_eligible=True,
    )

    saved = await executor.execute_run(run.run_id)
    branch = repo.list_branches(run.run_id)[0]
    assert saved.status == "failed"
    assert branch.acp_latest_session_id == "child-1"
    # Must NOT produce chimera (child-1, "none").
    assert branch.acp_history_status == "unavailable"
    assert branch.acp_generation == 2
    assert [gen for _, gen in reconciled] == [1, 2]


@pytest.mark.asyncio
async def test_executor_stale_cas_loss_returns_newer_branch_without_overwriting(repo) -> None:
    definition = _acp_macro("auto", retries=0)
    native = RecordingBranchRunner()

    class _ConcurrentAdvanceRunner:
        async def run_branch(
            self,
            *,
            prompt: str,
            snapshot: MacroContextSnapshot,
            model_selection: dict[str, Any],
            execution_context: Any | None = None,
        ) -> BranchPromptResult:
            del prompt, snapshot, model_selection
            assert execution_context is not None
            # Simulate a newer writer advancing the branch before this stale writer commits.
            repo.advance_acp_head(
                execution_context.branch.run_id,
                execution_context.branch.branch_id,
                0,
                0,
                "newer-sess",
                "newer-rcpt",
                new_generation=5,
            )
            repo.upsert_branch(
                execution_context.branch.run_id,
                branch_id=execution_context.branch.branch_id,
                step_id="summary",
                status="completed",
                output_text="Newer output",
                acp_latest_session_id="newer-sess",
                acp_generation=5,
                acp_history_revision=1,
                acp_history_status="saved",
                acp_runtime_status="stopped",
                acp_cleanup_receipt_id="newer-stop",
                execution_strategy="acp_fork",
                retained=True,
            )
            return BranchPromptResult(
                text="Stale output",
                status="completed",
                acp_child_session_id="stale-child",
                acp_root_session_id="stale-child",
                acp_latest_session_id="stale-child",
                acp_generation=1,
                acp_history_revision=1,
                acp_history_status="saved",
                acp_runtime_status="stopped",
                acp_active_receipt_id="stale-rcpt",
                acp_cleanup_receipt_id="stale-stop",
            )

    run = _create_run(
        repo,
        definition,
        context_snapshot=_snapshot_dict(
            acp_session_id="parent-1",
            source_cut=_verified_cut(),
            retention_intent=True,
            retention_source="explicit",
        ),
    )
    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=lambda _run: definition,
        branch_runner=native,
        acp_branch_runner=_ConcurrentAdvanceRunner(),
        acp_runtime_eligible=True,
    )

    await executor.execute_run(run.run_id)
    branch = repo.list_branches(run.run_id)[0]
    assert branch.output_text == "Newer output"
    assert branch.acp_latest_session_id == "newer-sess"
    assert branch.acp_generation == 5
    assert branch.acp_cleanup_receipt_id == "newer-stop"


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_user_id", ["-1", str(1 << 63)])
async def test_executor_rejects_negative_or_overflow_owner_id_before_running_row(
    repo,
    bad_user_id: str,
) -> None:
    definition = _acp_macro("auto")
    run = repo.create_run(
        user_id=bad_user_id,
        macro_name=definition.name,
        macro_command=definition.command,
        normalized_args={},
        context_snapshot=_snapshot_dict(
            acp_session_id="parent-1",
            source_cut=_verified_cut(),
            retention_intent=False,
            retention_source="temporary",
        ),
    )
    seen_statuses: list[str] = []
    original_upsert = repo.upsert_branch

    def tracking_upsert(*args: Any, **kwargs: Any):
        seen_statuses.append(str(kwargs.get("status")))
        return original_upsert(*args, **kwargs)

    repo.upsert_branch = tracking_upsert  # type: ignore[method-assign]  # spy on upsert status order
    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=lambda _run: definition,
        branch_runner=RecordingBranchRunner(),
        acp_branch_runner=_FakeACPBranchRunner([]),
        acp_runtime_eligible=True,
    )

    saved = await executor.execute_run(run.run_id)
    branch = repo.list_branches(run.run_id)[0]
    assert saved.status == "failed"
    assert branch.error_code == "invalid_owner_id"
    assert "running" not in seen_statuses


@pytest.mark.asyncio
async def test_executor_timeout_inspects_durable_attempt_state_without_stale_refs(repo) -> None:
    definition = _acp_macro("auto", retries=1)

    class _InspectableTimeoutRunner:
        def __init__(self) -> None:
            self.calls = 0

        async def run_branch(
            self,
            *,
            prompt: str,
            snapshot: MacroContextSnapshot,
            model_selection: dict[str, Any],
            execution_context: Any | None = None,
        ) -> BranchPromptResult:
            del prompt, snapshot, model_selection, execution_context
            self.calls += 1
            if self.calls == 1:
                return BranchPromptResult(
                    status="failed",
                    error_code="branch_failed",
                    acp_child_session_id="child-1",
                    acp_root_session_id="child-1",
                    acp_latest_session_id="child-1",
                    acp_generation=1,
                    acp_history_status="unavailable",
                    acp_runtime_status="stopped",
                    acp_cleanup_receipt_id="stop-1",
                    retry_disposition="retryable_after_stop",
                )
            raise TimeoutError()

        def inspect_attempt_state(self, execution_context: Any) -> BranchPromptResult:
            return BranchPromptResult(
                status="failed",
                error_code="timeout",
                acp_child_session_id="child-2",
                acp_root_session_id="child-1",
                acp_latest_session_id="child-2",
                acp_generation=execution_context.attempt,
                acp_history_status="unavailable",
                acp_runtime_status="unknown",
                acp_active_receipt_id="prompt-2",
                acp_cleanup_receipt_id="stop-2",
                cleanup_error_code="recovery_required",
                retry_disposition="recovery_required",
            )

    run = _create_run(
        repo,
        definition,
        context_snapshot=_snapshot_dict(
            acp_session_id="parent-1",
            source_cut=_verified_cut(),
            retention_intent=True,
            retention_source="explicit",
        ),
    )
    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=lambda _run: definition,
        branch_runner=RecordingBranchRunner(),
        acp_branch_runner=_InspectableTimeoutRunner(),
        acp_runtime_eligible=True,
    )

    saved = await executor.execute_run(run.run_id)
    branch = repo.list_branches(run.run_id)[0]
    assert saved.status == "failed"
    assert branch.error_code == "timeout"
    assert branch.acp_child_session_id == "child-1"
    assert branch.acp_root_session_id == "child-1"
    assert branch.acp_latest_session_id == "child-2"
    assert branch.acp_generation == 2
    assert branch.acp_runtime_status == "unknown"
    assert branch.acp_cleanup_receipt_id == "stop-2"
    assert branch.usage["cleanup_error_code"] == "recovery_required"


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_mode", ["failed", "timeout", "exception", "cancel", "temporary_completed", "post_cas"])
async def test_executor_stale_worker_cannot_overwrite_newer_generation_and_reconciles_cas_loss(
    repo,
    stale_mode: str,
) -> None:
    retain_history = stale_mode != "temporary_completed"
    definition = _acp_macro("auto", retries=0)
    reconciled: list[tuple[str, int]] = []

    def _seed_newer(run_id: str, branch_id: str) -> None:
        repo.advance_acp_head(
            run_id,
            branch_id,
            0,
            0,
            "newer-sess",
            "newer-rcpt",
            new_generation=2,
        )
        repo.upsert_branch(
            run_id,
            branch_id=branch_id,
            step_id="summary",
            status="completed",
            output_text="Newer committed output",
            attempt_count=1,
            acp_latest_session_id="newer-sess",
            acp_generation=2,
            acp_history_revision=1,
            acp_history_status="saved",
            acp_runtime_status="stopped",
            acp_active_receipt_id="newer-rcpt",
            acp_cleanup_receipt_id="newer-stop",
            execution_strategy="acp_fork",
            retained=True,
        )

    class _StaleWorkerRunner:
        async def run_branch(
            self,
            *,
            prompt: str,
            snapshot: MacroContextSnapshot,
            model_selection: dict[str, Any],
            execution_context: Any | None = None,
        ) -> BranchPromptResult:
            del prompt, snapshot, model_selection
            assert execution_context is not None
            run_id = execution_context.branch.run_id
            branch_id = execution_context.branch.branch_id
            if stale_mode != "post_cas":
                _seed_newer(run_id, branch_id)
            if stale_mode == "timeout":
                raise TimeoutError()
            if stale_mode == "exception":
                raise RuntimeError("stale boom")
            if stale_mode == "cancel":
                raise asyncio.CancelledError()
            if stale_mode == "failed":
                return BranchPromptResult(
                    status="failed",
                    error_code="branch_failed",
                    acp_generation=1,
                    acp_history_status="unavailable",
                    acp_runtime_status="stopped",
                    acp_cleanup_receipt_id="stale-stop",
                )
            return BranchPromptResult(
                text="Stale completed output",
                status="completed",
                acp_child_session_id=None if not retain_history else "stale-sess",
                acp_root_session_id=None if not retain_history else "stale-sess",
                acp_latest_session_id=None if not retain_history else "stale-sess",
                acp_generation=1,
                acp_history_revision=1,
                acp_history_status="none" if not retain_history else "saved",
                acp_runtime_status="stopped",
                acp_active_receipt_id="stale-rcpt",
                acp_cleanup_receipt_id="stale-stop",
            )

        def inspect_attempt_state(self, execution_context: Any) -> BranchPromptResult:
            del execution_context
            return BranchPromptResult(
                status="failed",
                error_code="timeout",
                acp_generation=1,
                acp_history_status="unavailable",
                acp_runtime_status="stopped",
                acp_cleanup_receipt_id="stale-stop",
            )

        def reconcile_branch_receipts(self, branch: Any, generation: int) -> int:
            reconciled.append((branch.branch_id, generation))
            return 1

    orig_advance = repo.advance_acp_head

    def _raced_advance(*args: Any, **kwargs: Any) -> bool:
        ok = orig_advance(*args, **kwargs)
        if stale_mode == "post_cas" and ok:
            # Worker 2 advances gen 1 -> 2 right after Worker 1 won 0 -> 1 and before upsert_branch.
            run_id, branch_id = args[0], args[1]
            orig_advance(run_id, branch_id, 1, 1, "newer-sess", "newer-rcpt", new_generation=2)
            repo.upsert_branch(
                run_id,
                branch_id=branch_id,
                step_id="summary",
                status="completed",
                output_text="Newer committed output",
                attempt_count=1,
                acp_latest_session_id="newer-sess",
                acp_generation=2,
                acp_history_revision=2,
                acp_history_status="saved",
                acp_runtime_status="stopped",
                acp_active_receipt_id="newer-rcpt",
                acp_cleanup_receipt_id="newer-stop",
                execution_strategy="acp_fork",
                retained=True,
            )
        return ok

    if stale_mode == "post_cas":
        repo.advance_acp_head = _raced_advance  # type: ignore[method-assign]  # simulate post-CAS concurrent writer

    run = _create_run(
        repo,
        definition,
        context_snapshot=_snapshot_dict(
            acp_session_id="parent-1",
            source_cut=_verified_cut(),
            retention_intent=retain_history,
            retention_source="explicit" if retain_history else "temporary",
        ),
    )
    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=lambda _run: definition,
        branch_runner=RecordingBranchRunner(),
        acp_branch_runner=_StaleWorkerRunner(),
        acp_runtime_eligible=True,
    )

    if stale_mode == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await executor._run_acp_branch_with_retries(
                run_id=run.run_id,
                user_id="7",
                step=definition.steps[0],
                snapshot=MacroContextSnapshot.model_validate(run.context_snapshot),
                model_selection={},
                macro=definition,
                strategy_metadata={"requested": "auto"},
                retain_history=True,
                retention_source="explicit",
            )
    else:
        await executor.execute_run(run.run_id)

    branch = repo.list_branches(run.run_id)[0]
    assert branch.status == "completed"
    assert branch.output_text == "Newer committed output"
    assert branch.acp_generation == 2
    assert branch.acp_latest_session_id == "newer-sess"
    assert branch.acp_active_receipt_id == "newer-rcpt"
    assert branch.acp_cleanup_receipt_id == "newer-stop"
    assert branch.acp_history_status == "saved"
    assert branch.acp_runtime_status == "stopped"
    assert branch.retained is True
    assert [gen for _, gen in reconciled] == [1]


@pytest.mark.asyncio
async def test_executor_initial_running_upsert_returns_already_advanced_branch_without_running(repo) -> None:
    definition = _acp_macro("auto", retries=0)
    run = _create_run(
        repo,
        definition,
        context_snapshot=_snapshot_dict(
            acp_session_id="parent-1",
            source_cut=_verified_cut(),
            retention_intent=True,
            retention_source="explicit",
        ),
    )
    repo.upsert_branch(
        run.run_id,
        branch_id="already-gen-2",
        step_id="summary",
        status="completed",
        output_text="Already done",
        acp_latest_session_id="sess-2",
        acp_generation=2,
        acp_history_revision=1,
        acp_history_status="saved",
        acp_runtime_status="stopped",
        execution_strategy="acp_fork",
        retained=True,
    )
    runner = _FakeACPBranchRunner([])
    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=lambda _run: definition,
        branch_runner=RecordingBranchRunner(),
        acp_branch_runner=runner,
        acp_runtime_eligible=True,
    )
    await executor.execute_run(run.run_id)
    assert runner.contexts == []
    branch = repo.list_branches(run.run_id)[0]
    assert branch.acp_generation == 2
    assert branch.status == "completed"
    assert branch.output_text == "Already done"


@pytest.mark.asyncio
async def test_executor_cancel_between_acp_retries_preserves_attempt_count_and_retained(repo) -> None:
    definition = _acp_macro("auto", retries=1)
    run = _create_run(
        repo,
        definition,
        context_snapshot=_snapshot_dict(
            acp_session_id="parent-1",
            source_cut=_verified_cut(),
            retention_intent=True,
            retention_source="explicit",
        ),
    )

    class _FailThenCancelRunner:
        async def run_branch(
            self,
            *,
            prompt: str,
            snapshot: MacroContextSnapshot,
            model_selection: dict[str, Any],
            execution_context: Any | None = None,
        ) -> BranchPromptResult:
            del prompt, snapshot, model_selection
            assert execution_context is not None
            repo.request_cancel(execution_context.branch.run_id)
            return BranchPromptResult(
                status="failed",
                error_code="branch_failed",
                acp_generation=1,
                acp_history_status="unavailable",
                acp_runtime_status="stopped",
                acp_cleanup_receipt_id="stop-1",
                retry_disposition="retryable_after_stop",
            )

    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=lambda _run: definition,
        branch_runner=RecordingBranchRunner(),
        acp_branch_runner=_FailThenCancelRunner(),
        acp_runtime_eligible=True,
    )

    await executor.execute_run(run.run_id)
    branch = repo.list_branches(run.run_id)[0]
    assert branch.status == "cancelled"
    assert branch.attempt_count == 1
    assert branch.retained is True
    assert branch.acp_generation == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("retries", [1, 0])
async def test_executor_resumes_non_terminal_running_acp_branch_or_terminalizes(repo, retries: int) -> None:
    definition = _acp_macro("auto", retries=retries)
    run = _create_run(
        repo,
        definition,
        context_snapshot=_snapshot_dict(
            acp_session_id="parent-1",
            source_cut=_verified_cut(),
            retention_intent=True,
            retention_source="explicit",
        ),
    )
    repo.upsert_branch(
        run.run_id,
        branch_id="resume-1",
        step_id="summary",
        status="running",
        attempt_count=1,
        acp_child_session_id="child-1",
        acp_root_session_id="child-1",
        acp_latest_session_id="child-1",
        acp_generation=1,
        acp_history_revision=0,
        acp_history_status="unavailable",
        acp_runtime_status="stopped",
        execution_strategy="acp_fork",
        retained=True,
    )
    attempts_seen: list[int] = []
    inspected_attempts: list[int] = []

    class _ResumeRunner:
        async def run_branch(
            self,
            *,
            prompt: str,
            snapshot: MacroContextSnapshot,
            model_selection: dict[str, Any],
            execution_context: Any | None = None,
        ) -> BranchPromptResult:
            del prompt, snapshot, model_selection
            assert execution_context is not None
            attempts_seen.append(execution_context.attempt)
            return BranchPromptResult(
                text="Attempt 2 succeeded",
                status="completed",
                acp_child_session_id="child-2",
                acp_root_session_id="child-1",
                acp_latest_session_id="child-2",
                acp_generation=2,
                acp_history_revision=1,
                acp_history_status="saved",
                acp_runtime_status="stopped",
                acp_active_receipt_id="rcpt-2",
                acp_cleanup_receipt_id="stop-2",
            )

        def inspect_attempt_state(self, execution_context: Any) -> BranchPromptResult:
            inspected_attempts.append(execution_context.attempt)
            return BranchPromptResult(
                status="failed",
                error_code="timeout",
                error_message="Attempt 1 timed out.",
                acp_child_session_id="child-1",
                acp_root_session_id="child-1",
                acp_latest_session_id="child-1",
                acp_generation=1,
                acp_history_revision=0,
                acp_history_status="unavailable",
                acp_runtime_status="stopped",
                acp_active_receipt_id="prompt-1",
                acp_cleanup_receipt_id="stop-1",
                retry_disposition="recovery_required",
            )

    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=lambda _run: definition,
        branch_runner=RecordingBranchRunner(),
        acp_branch_runner=_ResumeRunner(),
        acp_runtime_eligible=True,
    )

    saved = await executor.execute_run(run.run_id)
    branch = repo.list_branches(run.run_id)[0]
    if retries == 1:
        assert attempts_seen == [2]
        assert branch.status == "completed"
        assert branch.output_text == "Attempt 2 succeeded"
        assert branch.acp_generation == 2
        assert branch.attempt_count == 2
        assert saved.status == "completed"
    else:
        assert attempts_seen == []
        assert inspected_attempts == [1]
        assert branch.status == "failed"
        assert branch.error_code == "timeout"
        assert branch.attempt_count == 1
        assert branch.acp_generation == 1
        assert saved.status == "failed"


@pytest.mark.asyncio
async def test_executor_stale_worker_losing_to_running_newer_branch_does_not_finalize_run(repo) -> None:
    definition = _acp_macro("auto", retries=0)
    run = _create_run(
        repo,
        definition,
        context_snapshot=_snapshot_dict(
            acp_session_id="parent-1",
            source_cut=_verified_cut(),
            retention_intent=True,
            retention_source="explicit",
        ),
    )

    class _LoseToRunningRunner:
        async def run_branch(
            self,
            *,
            prompt: str,
            snapshot: MacroContextSnapshot,
            model_selection: dict[str, Any],
            execution_context: Any | None = None,
        ) -> BranchPromptResult:
            del prompt, snapshot, model_selection
            assert execution_context is not None
            repo.advance_acp_head(
                execution_context.branch.run_id,
                execution_context.branch.branch_id,
                0,
                0,
                "live-gen2-sess",
                "live-gen2-rcpt",
                new_generation=2,
            )
            return BranchPromptResult(
                status="failed",
                error_code="branch_failed",
                acp_generation=1,
                acp_history_status="unavailable",
                acp_runtime_status="stopped",
                acp_cleanup_receipt_id="stale-stop-1",
            )

    executor = ChatMacroExecutor(
        repository=repo,
        macro_loader=lambda _run: definition,
        branch_runner=RecordingBranchRunner(),
        acp_branch_runner=_LoseToRunningRunner(),
        acp_runtime_eligible=True,
    )

    saved = await executor.execute_run(run.run_id)
    assert saved.status == "running"
    assert saved.final_output is None
    reloaded = repo.get_run(run.run_id)
    assert reloaded is not None
    assert reloaded.status == "running"
    assert reloaded.final_output is None
    branch = repo.list_branches(run.run_id)[0]
    assert branch.status == "running"
    assert branch.acp_generation == 2
