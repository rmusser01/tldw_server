"""Service-owned compilation and single-user moderation reads."""

import re
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import DEFAULT, Mock

import pytest

from tldw_Server_API.app.core.DB_Management.Guardian_DB import SupervisedPolicy
from tldw_Server_API.app.core.Moderation import moderation_service
from tldw_Server_API.app.core.Moderation.supervised_policy import GuardianModerationProxy, SupervisedPolicyEngine


@pytest.fixture
def service(monkeypatch, tmp_path):
    """Run with private files and one disabled surface."""
    (tmp_path / "block.txt").write_text("base -> block #scope\n")
    config = {
        "enabled": "true",
        "surface.rag.generation": "false",
        "blocklist_file": str(tmp_path / "block.txt"),
        "user_overrides_file": str(tmp_path / "users.json"),
        "runtime_overrides_file": str(tmp_path / "settings.json"),
        "categories_enabled": "scope",
    }
    monkeypatch.setattr(moderation_service, "load_and_log_configs", lambda: {"moderation": config})
    return moderation_service.ModerationService()


def _override(pattern: str) -> dict:
    return {"rules": [{"id": "rule", "pattern": pattern, "action": "warn", "phase": "input"}]}


@pytest.fixture
def compiled(service, monkeypatch):
    compiler = service._policy_compiler
    spy = Mock(wraps=compiler.compile_user_rule)
    monkeypatch.setattr(compiler, "compile_user_rule", spy)
    return spy


@pytest.mark.unit
def test_compile_once_across_surfaces_and_unrelated_writes(service, compiled):
    assert service.set_user_override("1", _override("one"))["ok"]
    initial = service.get_effective_policy("1", surface=None)
    assert initial.enabled
    assert not service.get_effective_policy("1", surface="rag.generation").enabled
    assert service.set_user_override("2", {**_override("two"), "enabled": True})["ok"]
    other = service.get_effective_policy("2", surface="rag.generation")
    assert other.enabled and other.block_patterns[-1].regex.pattern == "two"
    assert service.get_effective_policy("1", surface="chat.completions").to_dict() == initial.to_dict()
    assert compiled.call_count == 2
    assert service.set_user_override("1", {**_override("new"), "enabled": False})["ok"]
    current = service.get_effective_policy("1", surface=None)
    assert not current.enabled and current.block_patterns[-1].regex.pattern == "new"
    assert current.block_patterns[-1].phase == "input"
    assert current.block_patterns[-1].categories == {"*"}
    assert service.delete_user_override("1")["ok"]
    assert service.get_effective_policy("1", surface=None).to_dict()["block_patterns"] == ["base"]
    assert service.get_effective_policy("2", surface=None).enabled
    assert compiled.call_count == 3


@pytest.mark.unit
def test_settings_blocklist_and_file_reload_invalidate(service, compiled, tmp_path):
    assert service.set_user_override("child", _override("private"))["ok"]

    def read():
        return service.get_effective_policy("child", surface=None)

    previous = read()
    assert service.set_blocklist_lines(["second -> warn #next"])
    assert read().to_dict()["block_patterns"] == ["second", "private"]
    assert previous.to_dict()["block_patterns"] == ["base", "private"]
    service.update_settings(categories_enabled=["NEXT"])
    assert read().categories_enabled == {"next"}
    (tmp_path / "users.json").write_text(
        '{"child": {"enabled": false, "rules": [{"id":"x", "pattern":"disk", "action":"block"}]}}'
    )
    service.reload()
    assert not read().enabled
    assert read().to_dict()["block_patterns"] == ["second", "disk"]
    assert compiled.call_count == 4


@pytest.mark.unit
def test_guardian_and_caller_mutations_are_local(service, compiled, monkeypatch):
    assert service.set_user_override("child", {**_override("personal"), "enabled": False})["ok"]
    engine = SupervisedPolicyEngine(Mock())
    extra = SupervisedPolicy(id="1", relationship_id="g", pattern="guardian")
    monkeypatch.setattr(engine, "_get_compiled_policies", lambda *a, **kw: [(extra, re.compile(extra.pattern), None)])
    guardian = GuardianModerationProxy(service, engine, "child")
    overlay = guardian.get_effective_policy("child", surface=None)
    assert overlay.enabled and len(overlay.block_patterns) == 3
    overlay.block_patterns[0].categories.clear()
    overlay.block_patterns[1].categories.add("other")
    overlay.block_patterns[1].phase = "output"
    overlay.categories_enabled.clear()
    overlay.block_patterns.clear()
    plain = service.get_effective_policy("child", surface=None)
    assert not plain.enabled
    assert plain.categories_enabled == {"scope"}
    assert plain.block_patterns[0].categories == {"scope"}
    assert plain.block_patterns[1].categories == {"*"}
    assert plain.block_patterns[1].phase == "input"
    plain.enabled = True
    plain.block_patterns.pop()
    assert guardian.get_effective_policy("child", surface=None).to_dict()["block_patterns"] == [
        "base",
        "personal",
        "guardian",
    ]
    assert not service.get_effective_policy("child", surface=None).enabled
    assert compiled.call_count == 1


@pytest.mark.unit
def test_concurrent_lookup_and_replacement_do_not_publish_stale_rules(service, compiled):
    assert service.set_user_override("1", _override("old"))["ok"]
    started, release = threading.Event(), threading.Event()

    def hold_first_rule(*args, **kwargs):
        if not started.is_set():
            started.set()
            assert release.wait(5)
        return DEFAULT

    compiled.side_effect = hold_first_rule
    with ThreadPoolExecutor(max_workers=4) as workers:
        old = workers.submit(service.get_effective_policy, "1", surface=None)
        try:
            assert started.wait(5)
            writer = workers.submit(service.set_user_override, "1", _override("new"))
        finally:
            release.set()
        assert old.result().block_patterns[-1].regex.pattern == "old"
        assert writer.result()["ok"]
        reads = [workers.submit(service.get_effective_policy, "1", surface=None) for _ in range(8)]
        assert all(read.result().block_patterns[-1].regex.pattern == "new" for read in reads)
    assert compiled.call_count == 2


@pytest.mark.unit
def test_failed_write_and_detached_records_keep_compiled_policy(service, compiled, monkeypatch):
    override = {**_override("original"), "categories_enabled": ["scope"]}
    assert service.set_user_override("7", override)["ok"]
    policy = service.get_effective_policy("7", surface=None)
    override["categories_enabled"].append("other")
    view = service.list_user_overrides()
    view["7"]["rules"][0]["pattern"] = "changed"
    monkeypatch.setattr(service, "_persist_user_overrides", Mock(side_effect=OSError))
    assert not service.set_user_override("7", _override("new"))["ok"]
    assert not service.delete_user_override("7")["ok"]
    assert service.get_effective_policy("7", surface=None).to_dict() == policy.to_dict()
    assert service.get_user_override(7)["categories_enabled"] == ["scope"]
    assert compiled.call_count == 1


@pytest.mark.unit
def test_guardian_overlay_without_user_override_detaches_global_categories(service, monkeypatch):
    engine = SupervisedPolicyEngine(Mock())
    extra = SupervisedPolicy(id="1", relationship_id="g", pattern="guardian")
    monkeypatch.setattr(engine, "_get_compiled_policies", lambda *a, **kw: [(extra, re.compile(extra.pattern), None)])
    guardian = GuardianModerationProxy(service, engine, "child")
    overlay = guardian.get_effective_policy("child", surface=None)
    overlay.block_patterns[0].categories.clear()
    overlay.categories_enabled.clear()
    plain = service.get_effective_policy(None, surface=None)
    assert plain.categories_enabled == {"scope"}
    assert plain.block_patterns[0].categories == {"scope"}


@pytest.mark.unit
def test_lookup_does_not_walk_global_rules_until_read(service, monkeypatch):
    copies = Mock(wraps=moderation_service.copy_overlay_rules)
    monkeypatch.setattr(moderation_service, "copy_overlay_rules", copies)
    service._user_overrides_path = None
    saved = service.set_user_override("7", _override("personal"))
    assert saved["ok"] and not saved["persisted"]
    saved["override"]["rules"].clear()
    assert service.get_user_override("7")["rules"]
    for _ in range(3):
        policy = service.get_effective_policy("7", surface=None)
        assert policy.input_enabled
    copies.assert_not_called()
    assert policy.to_dict()["block_patterns"] == ["base", "personal"]
    copies.assert_called_once()


@pytest.mark.unit
def test_replacing_lazy_rules_does_not_modify_the_template(service):
    """The inherited writable list can be replaced without changing another lookup."""
    assert service.set_user_override("7", _override("personal"))["ok"]
    policy = service.get_effective_policy("7", surface=None)
    policy.block_patterns = []
    assert policy.block_patterns == []
    assert service.get_effective_policy("7", surface=None).to_dict()["block_patterns"] == ["base", "personal"]


@pytest.mark.unit
def test_cached_user_override_survives_peer_edits_without_stale_rules(service, compiled):
    """Refreshing another user's settings must also observe remote changes to a cached user."""
    assert service.set_user_override("1", _override("old"))["ok"]
    held = service.get_effective_policy("1", surface=None)
    peer = moderation_service.ModerationService()
    assert peer.set_user_override("1", _override("peer"))["ok"]
    assert service.set_user_override("2", _override("second"))["ok"]
    assert service.get_effective_policy("1", surface=None).block_patterns[-1].regex.pattern == "peer"
    assert held.block_patterns[-1].regex.pattern == "old"
    assert peer.set_user_override("1", _override("latest"))["ok"]
    assert service.get_effective_policy("1", surface=None).block_patterns[-1].regex.pattern == "latest"
    assert service.get_effective_policy("1", surface=None).block_patterns[-1].regex.pattern == "latest"
    assert compiled.call_count == 3
