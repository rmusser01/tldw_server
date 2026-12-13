"""Persona tool-policy projection for a saved Workspace conversation."""

from dataclasses import replace

import pytest

from tldw_Server_API.app.core.DB_Management.chacha.conversation_store import ConversationScopeRevision
from tldw_Server_API.app.core.MCP_unified.modules.registry import WorkspaceToolDefinitionRevision
from tldw_Server_API.app.core.Persona.policy_evaluator import WorkspaceToolDecision, evaluate_workspace_tool_constraints
from tldw_Server_API.app.core.Workspaces.conversation_tool_admission import (
    ConversationToolDisableRead,
    capture_conversation_tool_disables,
)

pytestmark = pytest.mark.unit

_SCOPE = ConversationScopeRevision("101", "chat-a", "workspace", "workspace-a", "1" * 32, 4)
_DEFINITIONS = {
    "media.search": WorkspaceToolDefinitionRevision("2" * 32, "a" * 64),
    "notes.search": WorkspaceToolDefinitionRevision("3" * 32, "b" * 64),
}
_READ = ConversationToolDisableRead(_SCOPE, "preference-1", frozenset({"notes.search"}))
_ALLOW = WorkspaceToolDecision("allow")


def _capture(
    *,
    observed=_READ,
    current=_READ,
    scope=_SCOPE,
    observed_definitions=_DEFINITIONS,
    current_definitions=_DEFINITIONS,
):
    return capture_conversation_tool_disables(
        scope=scope,
        observed=observed,
        current=current,
        observed_definitions=observed_definitions,
        current_definitions=current_definitions,
    )


@pytest.mark.parametrize("baseline", ["allow", "conditional"])
def test_disabled_tool_cannot_survive_current_projection(baseline):
    captured = _capture(current=replace(_READ, scope=replace(_SCOPE)))
    assert captured is not None
    decision = evaluate_workspace_tool_constraints(
        tool_names=("media.search",),
        baseline=baseline,
        baseline_requires_confirmation=False,
        baseline_max_calls_per_turn=2,
        calls_this_turn=0,
        profile_policy={"approval_mode": "ask_every_time"},
        persona_policy_rules=(),
    )
    posture = "ask" if baseline == "allow" else "conditional"
    assert decision == WorkspaceToolDecision(posture, 2, True)
    result = captured.project(
        scope=_SCOPE,
        definitions=_DEFINITIONS,
        decisions={"media.search": decision, "notes.search": _ALLOW},
    )
    assert result == {"media.search": decision}


def test_verified_absence_preserves_current_non_denied_decisions():
    absent = replace(_READ, revision="verified-absence", disabled_names=frozenset())
    captured = _capture(observed=absent, current=absent)
    assert captured is not None
    ask = WorkspaceToolDecision("ask", 2, True)
    assert captured.project(
        scope=_SCOPE, definitions=_DEFINITIONS, decisions={"notes.search": ask, "media.search": WorkspaceToolDecision("deny")},
    ) == {"notes.search": ask}


def test_no_remaining_tool_is_explicit_empty_not_refusal():
    captured = _capture()
    assert captured is not None
    assert captured.project(scope=_SCOPE, definitions=_DEFINITIONS, decisions={"notes.search": _ALLOW}) == {}


def test_verified_empty_catalog_and_empty_decisions_are_explicitly_empty():
    captured = _capture(observed_definitions={}, current_definitions={})
    assert captured is not None
    assert captured.project(scope=_SCOPE, definitions={}, decisions={}) == {}


@pytest.mark.parametrize(
    "changes",
    [
        {"observed": None},
        {"current": None},
        {"observed_definitions": None},
        {"current_definitions": None},
        {"scope": None},
        {"current": replace(_READ, revision="after-reset")},
        {"current": replace(_READ, disabled_names=frozenset())},
        {"current_definitions": {"notes.search": _DEFINITIONS["notes.search"]}},
    ],
    ids=["no-first-read", "no-recheck", "no-first-catalog", "no-catalog-recheck", "no-scope",
         "new-revision-same-value", "same-revision-new-value", "removed-definition"],
)
def test_unavailable_or_changed_capture_refuses(changes):
    assert _capture(**changes) is None


@pytest.mark.parametrize(
    "scope",
    [
        replace(_SCOPE, owner_id="202"),
        replace(_SCOPE, conversation_id="chat-b"),
        replace(_SCOPE, source_incarnation_id="a" * 32),
        replace(_SCOPE, workspace_id="workspace-b"),
        replace(_SCOPE, scope_epoch=5),
    ],
    ids=["foreign-owner", "other-chat", "recreated-chat", "workspace-move", "move-away-and-back"],
)
def test_read_and_projection_cannot_cross_scope(scope):
    other = replace(_READ, scope=scope)
    assert _capture(observed=other, current=other) is None
    assert _capture(current=other) is None
    captured = _capture()
    assert captured is not None
    assert captured.project(scope=scope, definitions=_DEFINITIONS, decisions={}) is None


def test_global_and_malformed_scopes_cannot_be_used_even_if_reads_agree():
    for scope in (replace(_SCOPE, scope_type="global", workspace_id=None), replace(_SCOPE, scope_epoch=True)):
        read = replace(_READ, scope=scope)
        assert _capture(scope=scope, observed=read, current=read) is None


class _InvalidScopeTag:
    def __eq__(self, other: object) -> bool:
        raise AssertionError("validate the scope tag's type before comparing it")


@pytest.mark.parametrize("step", ["capture", "project"])
def test_malformed_scope_tag_is_refused_before_comparison(step):
    scope = replace(_SCOPE, scope_type=_InvalidScopeTag())
    if step == "capture":
        read = replace(_READ, scope=scope)
        assert _capture(scope=scope, observed=read, current=read) is None
    else:
        captured = _capture()
        assert captured is not None
        assert captured.project(scope=scope, definitions=_DEFINITIONS, decisions={}) is None


@pytest.mark.parametrize(
    "malformed",
    [
        replace(_READ, revision=""),
        replace(_READ, revision=" reset "),
        replace(_READ, disabled_names={"notes.search"}),
        replace(_READ, disabled_names=frozenset({"notes_search"})),
        replace(_READ, disabled_names=frozenset({"*"})),
    ],
    ids=["missing-witness", "padded-witness", "mutable", "unknown-alias", "pattern"],
)
def test_bad_preference_is_not_a_verified_empty_preference(malformed):
    assert _capture(observed=malformed, current=malformed) is None


@pytest.mark.parametrize(
    "changed",
    [
        replace(_DEFINITIONS["notes.search"], token="4" * 32),
        replace(_DEFINITIONS["notes.search"], definition_sha256="c" * 64),
    ],
    ids=["republished-same-content", "changed-definition"],
)
def test_catalog_replacement_refuses_capture_and_same_turn_projection(changed):
    old = dict(_DEFINITIONS)
    captured = _capture(observed_definitions=old, current_definitions=old)
    assert captured is not None
    old["notes.search"] = changed
    assert _capture(current_definitions=old) is None
    assert captured.project(scope=_SCOPE, definitions=old, decisions={}) is None
    assert captured.project(scope=_SCOPE, definitions=_DEFINITIONS, decisions={}) == {}


@pytest.mark.parametrize(
    "definitions",
    [
        {"notes_search": _DEFINITIONS["notes.search"]},
        {"notes.search": WorkspaceToolDefinitionRevision("", "b" * 64)},
        {"notes.search": WorkspaceToolDefinitionRevision("3" * 32, "not-a-digest")},
    ],
    ids=["unknown-alias", "bad-publication", "bad-digest"],
)
def test_invalid_published_catalog_cannot_be_captured(definitions):
    assert _capture(observed_definitions=definitions, current_definitions=definitions) is None


@pytest.mark.parametrize(
    "decisions",
    [
        None,
        {"notes_search": _ALLOW},
        {"notes.get": _ALLOW},
        {"media.search": WorkspaceToolDecision("allow", True)},
        {"media.search": WorkspaceToolDecision("ask")},
    ],
    ids=["no-policy", "unknown-alias", "unpublished-name", "bad-cap", "ask-without-confirmation"],
)
def test_unavailable_or_unverified_live_decisions_refuse(decisions):
    captured = _capture()
    assert captured is not None
    assert captured.project(scope=_SCOPE, definitions=_DEFINITIONS, decisions=decisions) is None


def test_same_turn_remembers_disable_without_caching_live_permissions():
    before = _capture()
    assert before is not None
    decisions = {"notes.search": _ALLOW, "media.search": _ALLOW}
    assert before.project(scope=_SCOPE, definitions=_DEFINITIONS, decisions=decisions) == {"media.search": _ALLOW}

    after_read = replace(_READ, revision="after-reset", disabled_names=frozenset())
    after = _capture(observed=after_read, current=after_read)
    assert after is not None
    decisions["media.search"] = WorkspaceToolDecision("deny")
    assert before.project(scope=_SCOPE, definitions=_DEFINITIONS, decisions=decisions) == {}
    assert after.project(scope=_SCOPE, definitions=_DEFINITIONS, decisions=decisions) == {"notes.search": _ALLOW}
