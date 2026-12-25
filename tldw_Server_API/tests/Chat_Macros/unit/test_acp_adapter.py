from __future__ import annotations

import pytest

from tldw_Server_API.app.core.Chat_Macros.acp_adapter import (
    resolve_acp_branch_capability,
    select_branch_strategy,
)
from tldw_Server_API.app.core.Chat_Macros.context_snapshot import MacroContextSnapshot

pytestmark = pytest.mark.unit


def test_resolve_acp_branch_capability_records_resumable_session_metadata():
    snapshot = MacroContextSnapshot(
        conversation_id="conv-1",
        workspace_id="workspace-1",
        acp_session_id="acp-1",
        messages=[],
        selected_message_ids=[],
        selected_source_ids={},
        model_selection={},
        output_profile="default",
        token_estimate=0,
        acp={"forkable": True, "resumable": True, "lineage_id": "root"},
    )

    capability = resolve_acp_branch_capability(snapshot)

    assert capability.available is True
    assert capability.resumable is True
    assert capability.session_id == "acp-1"
    assert capability.metadata["lineage_id"] == "root"


def test_auto_strategy_falls_back_to_chat_native_without_acp_session():
    snapshot = MacroContextSnapshot(
        conversation_id="conv-1",
        workspace_id=None,
        acp_session_id=None,
        messages=[],
        selected_message_ids=[],
        selected_source_ids={},
        model_selection={},
        output_profile="default",
        token_estimate=0,
        acp={},
    )
    capability = resolve_acp_branch_capability(snapshot)

    decision = select_branch_strategy(
        step_strategy=None,
        macro_strategy="auto",
        capability=capability,
    )

    assert decision.strategy == "chat_native"
    assert decision.fallback is True
    assert decision.required_failed is False
    assert decision.metadata["reason"] == "acp_unavailable"


def test_required_acp_fork_strategy_fails_when_unavailable():
    snapshot = MacroContextSnapshot(
        conversation_id="conv-1",
        workspace_id=None,
        acp_session_id=None,
        messages=[],
        selected_message_ids=[],
        selected_source_ids={},
        model_selection={},
        output_profile="default",
        token_estimate=0,
        acp={},
    )
    capability = resolve_acp_branch_capability(snapshot)

    decision = select_branch_strategy(
        step_strategy="acp_fork",
        macro_strategy="auto",
        capability=capability,
    )

    assert decision.strategy == "failed"
    assert decision.required_failed is True
    assert decision.error_code == "acp_unavailable"


def test_acp_capability_distinguishes_not_resumable_and_not_forkable() -> None:
    not_resumable = resolve_acp_branch_capability(
        MacroContextSnapshot(
            acp_session_id="session-1",
            acp={"forkable": True, "resumable": False},
        )
    )
    not_forkable = resolve_acp_branch_capability(
        MacroContextSnapshot(
            acp_session_id="session-2",
            acp={"forkable": False, "resumable": True},
        )
    )

    assert not_resumable.reason == "acp_not_resumable"
    assert not_forkable.reason == "acp_not_forkable"
    decision = select_branch_strategy(
        step_strategy="acp_fork",
        macro_strategy="auto",
        capability=not_forkable,
    )
    assert decision.required_failed is True
    assert decision.metadata["reason"] == "acp_not_forkable"


def test_auto_strategy_selects_acp_fork_when_eligible_and_verified() -> None:
    snapshot = MacroContextSnapshot(
        acp_session_id="acp-1",
        acp={"forkable": False, "resumable": False},
        source_cut={"session_id": "acp-1", "message_index": 1, "fingerprint": "abc123"},
    )
    capability = resolve_acp_branch_capability(
        snapshot,
        runtime_eligible=True,
        require_source_cut=True,
    )

    assert capability.available is True
    decision = select_branch_strategy(
        step_strategy=None,
        macro_strategy="auto",
        capability=capability,
    )
    assert decision.strategy == "acp_fork"
    assert decision.fallback is False
    assert decision.required_failed is False


def test_browser_forkable_hint_cannot_override_runtime_ineligible_or_source_cut_error() -> None:
    snapshot = MacroContextSnapshot(
        acp_session_id="acp-1",
        acp={"forkable": True, "resumable": True},
        source_cut={"session_id": "acp-1", "message_index": 1, "fingerprint": "abc123"},
    )
    ineligible = resolve_acp_branch_capability(snapshot, runtime_eligible=False)
    assert ineligible.available is False
    assert ineligible.reason == "runtime_unavailable"

    auto_fallback = select_branch_strategy(
        step_strategy=None,
        macro_strategy="auto",
        capability=ineligible,
    )
    assert auto_fallback.strategy == "chat_native"
    assert auto_fallback.fallback is True
    assert auto_fallback.metadata["reason"] == "runtime_unavailable"

    required_fail = select_branch_strategy(
        step_strategy="acp_fork",
        macro_strategy="auto",
        capability=ineligible,
    )
    assert required_fail.strategy == "failed"
    assert required_fail.required_failed is True
    assert required_fail.error_code == "runtime_unavailable"

    cut_error_snapshot = MacroContextSnapshot(
        acp_session_id="acp-1",
        acp={"forkable": True, "resumable": True, "source_cut_error": "history_expired"},
    )
    cut_error_cap = resolve_acp_branch_capability(cut_error_snapshot, runtime_eligible=True)
    assert cut_error_cap.available is False
    assert cut_error_cap.reason == "history_expired"

    # Privacy/storage denials must NOT allow auto to bypass into chat_native.
    auto_denied = select_branch_strategy(
        step_strategy=None,
        macro_strategy="auto",
        capability=cut_error_cap,
    )
    assert auto_denied.strategy == "failed"
    assert auto_denied.required_failed is True
    assert auto_denied.error_code == "history_expired"

    missing_cut_cap = resolve_acp_branch_capability(
        MacroContextSnapshot(acp_session_id="acp-1", acp={"forkable": True, "resumable": True}),
        runtime_eligible=True,
        require_source_cut=True,
    )
    assert missing_cut_cap.available is False
    assert missing_cut_cap.reason == "source_cut_unavailable"

    # Even without require_source_cut=True, explicit runtime_eligible=True must ignore browser hints.
    no_cut_explicit_eligible = resolve_acp_branch_capability(
        MacroContextSnapshot(acp_session_id="acp-1", acp={"forkable": True, "resumable": True}),
        runtime_eligible=True,
    )
    assert no_cut_explicit_eligible.available is False


@pytest.mark.parametrize(
    "reason",
    ["retention_capacity_exceeded", "runtime_capacity_exceeded", "history_expired", "history_not_restorable"],
)
def test_auto_strategy_cannot_bypass_privacy_or_storage_denials(reason: str) -> None:
    cap = resolve_acp_branch_capability(
        MacroContextSnapshot(
            acp_session_id="acp-1",
            acp={"forkable": True, "resumable": True, "source_cut_error": reason},
        ),
        runtime_eligible=True,
    )
    decision = select_branch_strategy(
        step_strategy=None,
        macro_strategy="auto",
        capability=cap,
    )
    assert decision.strategy == "failed"
    assert decision.required_failed is True
    assert decision.error_code == reason


@pytest.mark.parametrize(
    "reason",
    ["retention_capacity_exceeded", "runtime_capacity_exceeded", "history_expired", "history_not_restorable"],
)
def test_auto_strategy_cannot_bypass_denials_even_when_runtime_ineligible(reason: str) -> None:
    cap = resolve_acp_branch_capability(
        MacroContextSnapshot(
            acp_session_id="acp-1",
            acp={"forkable": True, "resumable": True, "source_cut_error": reason},
        ),
        runtime_eligible=False,
    )
    assert cap.available is False
    assert cap.reason == reason
    decision = select_branch_strategy(
        step_strategy=None,
        macro_strategy="auto",
        capability=cap,
    )
    assert decision.strategy == "failed"
    assert decision.required_failed is True
    assert decision.error_code == reason


def test_normalize_admission_acp_session_id_validates_type_length_and_blank() -> None:
    from tldw_Server_API.app.core.Chat_Macros.acp_adapter import normalize_admission_acp_session_id
    from tldw_Server_API.app.core.Chat_Macros.exceptions import MacroValidationError

    assert normalize_admission_acp_session_id(None) is None
    assert normalize_admission_acp_session_id("") is None
    assert normalize_admission_acp_session_id("   \t  ") is None
    assert normalize_admission_acp_session_id("  acp-123  ") == "acp-123"
    with pytest.raises(MacroValidationError, match="string"):
        normalize_admission_acp_session_id(123)
    with pytest.raises(MacroValidationError, match="string"):
        normalize_admission_acp_session_id({"bad": 1})
    with pytest.raises(MacroValidationError, match="length"):
        normalize_admission_acp_session_id("a" * 129)
