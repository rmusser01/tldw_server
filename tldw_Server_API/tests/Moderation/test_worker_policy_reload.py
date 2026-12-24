"""Standalone moderation policy candidate contracts."""

import builtins
import json
import os
from collections import Counter
from configparser import ConfigParser
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Moderation import moderation_service as ms
from tldw_Server_API.app.core.Moderation.policy_compiler import PolicyCompiler


def test_candidate_config_read_failure_and_recovery(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Moderation.worker_policy import ReloadFailure, WorkerLoader

    def unreadable():
        raise PermissionError("private-config-path")

    monkeypatch.setattr(ms, "load_and_log_configs", lambda: {})
    monkeypatch.setattr(ms, "load_comprehensive_config", unreadable)
    monkeypatch.setattr(ms, "_moderation_service", None)
    for key in ("BLOCKLIST", "USER_OVERRIDES", "RUNTIME_OVERRIDES"):
        monkeypatch.setenv(f"MODERATION_{key}_FILE", str(tmp_path / key))
    loader = WorkerLoader()
    with pytest.raises(ReloadFailure) as failure:
        loader.load(None)
    assert (failure.value.kind, failure.value.reason) == ("config", "unreadable")
    assert "private-config-path" not in str(failure.value)
    assert not ms.ModerationService().get_effective_policy(None, surface=None).enabled

    parser = ConfigParser()
    monkeypatch.setattr(ms, "load_comprehensive_config", lambda: parser)
    assert not WorkerLoader().load(None).policy.enabled
    parser["Moderation"] = {"enabled": "true"}
    assert loader.load(None, force=True).policy.enabled
    assert ms._moderation_service is None


def test_candidate_lazy_and_reads_once(make_service, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Moderation.worker_policy import WorkerLoader

    api = make_service(max_scan_chars=1234)
    api.update_settings(pii_enabled=False, persist=True)
    assert api.set_user_override("7", {"enabled": False})["persisted"]
    monkeypatch.setattr(ms, "_moderation_service", None)
    reads = Counter()
    original = builtins.open

    def track(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path).parent == tmp_path:
            reads[Path(path).name] += 1
        return original(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", track)
    with monkeypatch.context() as m:
        m.setattr(ms, "load_and_log_configs", lambda: pytest.fail("eager config"))
        loader = WorkerLoader()
    evaluator = ms.ModerationService.for_worker()
    assert evaluator._evaluation_limits().max_scan_chars == 1234
    assert not reads
    first = loader.load(None)
    assert loader.load(first) is first
    assert evaluator.evaluate_action("forbidden", first.policy, "input")[0] == "block"
    assert evaluator.redact_text("secret", first.policy, "output") == "[X]"
    assert ms._moderation_service is None
    assert reads == {"bl.txt": 1, "uo.json": 1, "ro.json": 1}
    assert loader.load(first, force=True) is not first
    assert reads == {"bl.txt": 2, "uo.json": 2, "ro.json": 2}


def test_candidate_legacy_multiset(make_service, tmp_path):
    from tldw_Server_API.app.core.Moderation.worker_policy import ReloadFailure, WorkerLoader

    make_service()
    loader = WorkerLoader()
    path = tmp_path / "bl.txt"
    bad = " old -> invalid "
    path.write_text(f"# comment\n\n{bad}\n{bad}\n")
    first = loader.load(None)
    assert first.rejects == {bad: 2}
    path.write_text(f"valid -> block\n{bad}\n")
    second = loader.load(first)
    assert second.rejects == {bad: 1}
    assert second.policy.block_patterns
    for text in (f"{bad}\n{bad}", "new -> invalid", bad.strip()):
        path.write_text(text)
        with pytest.raises(ReloadFailure):
            loader.load(second)
    path.write_text("")
    cleared = loader.load(second)
    assert not cleared.rejects and not cleared.policy.block_patterns
    path.write_text(bad)
    with pytest.raises(ReloadFailure):
        loader.load(cleared)


def test_candidate_observes_all_before_cold_failure(make_service, tmp_path):
    from tldw_Server_API.app.core.Moderation.worker_policy import ReloadFailure, WorkerLoader

    make_service()
    loader = WorkerLoader()
    user, runtime = tmp_path / "uo.json", tmp_path / "ro.json"
    user.write_text("{")
    runtime.write_text("{}")
    with pytest.raises(ReloadFailure) as failure:
        loader.load(None)
    assert (failure.value.kind, failure.value.reason) == ("user_overrides", "invalid")
    user.unlink()
    runtime.unlink()
    for path in (user, runtime):
        with pytest.raises(ReloadFailure) as failure:
            loader.load(None)
        assert failure.value.reason == "missing"
        path.write_text("{}")
    assert loader.load(None).policy.enabled


@pytest.mark.parametrize(
    "name,data",
    [
        ("uo.json", []),
        ("uo.json", {"7": []}),
        ("uo.json", {"7": {"enabled": "maybe"}}),
        ("uo.json", {"7": {"input_action": "pass"}}),
        ("uo.json", {"7": {"rules": {}}}),
        ("uo.json", {"7": {"rules": [{"id": "x", "pattern": "[", "is_regex": True, "action": "block"}]}}),
        ("uo.json", {"7": {"rules": [{"id": "x", "pattern": [], "action": "warn"}]}}),
        ("uo.json", {"7": {"redact_replacement": 1}}),
        ("uo.json", {"7": {"categories_enabled": [1]}}),
        ("ro.json", None),
        ("ro.json", {"pii_enabled": "maybe"}),
        ("ro.json", {"categories_enabled": {}}),
    ],
)
def test_candidate_invalid_shapes(make_service, tmp_path, name, data):
    from tldw_Server_API.app.core.Moderation.worker_policy import ReloadFailure, WorkerLoader

    make_service()
    (tmp_path / name).write_text(json.dumps(data))
    with pytest.raises(ReloadFailure) as failure:
        WorkerLoader().load(None)
    assert failure.value.reason == "invalid"


def test_candidate_real_writers_and_baseline(make_service, tmp_path):
    from tldw_Server_API.app.api.v1.schemas.moderation_schemas import ModerationUserOverride
    from tldw_Server_API.app.core.Moderation.worker_policy import ReloadFailure, WorkerLoader

    api = make_service(pii_enabled=False, **{"surface.rag.generation": False})
    assert api.set_blocklist_lines(["new -> block"])
    api.update_settings(pii_enabled=True, categories_enabled=["PII"], persist=True)
    override = ModerationUserOverride(enabled=True, rules=[{"id": "q", "pattern": "phrase", "action": "warn"}])
    assert api.set_user_override("7", override.model_dump(exclude_none=True))["persisted"]
    loader = WorkerLoader()
    first = loader.load(None)
    assert not first.get_effective_policy(None, surface="rag.generation").enabled
    assert (
        first.get_effective_policy("7", surface="rag.generation").to_dict()
        == api.get_effective_policy("7", surface="rag.generation").to_dict()
    )
    assert len(first.policy.block_patterns) > 1
    original = api.get_settings()
    original_overrides = api.list_user_overrides()
    assert original_overrides == first.overrides
    (tmp_path / "ro.json").write_text("{}")
    (tmp_path / "uo.json").write_text("{}")
    second = loader.load(first)
    assert len(second.policy.block_patterns) == 1
    assert not second.policy.categories_enabled and not second.overrides
    (tmp_path / "bl.txt").write_bytes(b"\xff")
    with pytest.raises(ReloadFailure):
        loader.load(second)
    assert api.get_settings() == original
    # The API observes the committed override replacement independently of
    # the rejected blocklist. The previous worker snapshot must stay intact.
    assert api.list_user_overrides() == second.overrides == {}
    assert first.overrides == original_overrides
    assert first.get_effective_policy("7", surface="rag.generation").enabled
    assert not api.get_effective_policy("7", surface="rag.generation").enabled


def test_candidate_historical_values(make_service, tmp_path):
    from tldw_Server_API.app.core.Moderation.worker_policy import WorkerLoader

    api = make_service()
    (tmp_path / "ro.json").write_text('{"pii_enabled":"off","categories_enabled":"A, B","extra":1}')
    (tmp_path / "uo.json").write_text(
        '{"7":{"enabled":"yes","output_enabled":0,"categories_enabled":"C,D","extra":{},'
        '"rules":[{"id":"r","pattern":"abc","is_regex":"no","action":"WARN"}]}}'
    )
    api.reload()
    snapshot = WorkerLoader().load(None)
    assert snapshot.policy.categories_enabled == {"a", "b"}
    assert (
        snapshot.get_effective_policy("7", surface=None).to_dict()
        == api.get_effective_policy("7", surface=None).to_dict()
    )


def test_candidate_stat_error_and_replacement(make_service, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Moderation.worker_policy import ReloadFailure, WorkerLoader

    make_service()
    loader = WorkerLoader()
    original_stat = os.stat

    def denied(path, *args, **kwargs):
        if str(path) == str(tmp_path / "uo.json"):
            raise PermissionError("private")
        return original_stat(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(os, "stat", denied)
        with pytest.raises(ReloadFailure) as failure:
            loader.load(None)
        assert failure.value.reason == "unreadable" and "private" not in str(failure.value)
    original_compile = PolicyCompiler.compile_global

    def replace_during_compile(self, data):
        new = tmp_path / "replacement"
        new.write_text("changed")
        new.replace(tmp_path / "bl.txt")
        return original_compile(self, data)

    monkeypatch.setattr(PolicyCompiler, "compile_global", replace_during_compile)
    with pytest.raises(ReloadFailure) as failure:
        loader.load(None)
    assert failure.value.reason == "unstable"


def test_candidate_read_failure_and_deletion(make_service, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Moderation.worker_policy import ReloadFailure, WorkerLoader

    make_service()
    loader = WorkerLoader()
    first = loader.load(None)
    path = tmp_path / "ro.json"
    path.write_text('{"pii_enabled":false}')
    second = loader.load(first)
    original = builtins.open

    def denied(filename, *args, **kwargs):
        if filename == str(path):
            raise PermissionError("private")
        return original(filename, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(builtins, "open", denied)
        with pytest.raises(ReloadFailure) as failure:
            loader.load(second, force=True)
        assert (failure.value.kind, failure.value.reason) == ("runtime_overrides", "unreadable")
    path.unlink()
    with pytest.raises(ReloadFailure) as failure:
        loader.load(second)
    assert failure.value.reason == "missing"
    path.write_text("{}")
    assert not loader.load(second).runtime


def test_candidate_snapshot_collections_are_isolated(make_service, tmp_path):
    from tldw_Server_API.app.core.Moderation.worker_policy import WorkerLoader

    make_service()
    (tmp_path / "uo.json").write_text('{"7":{"enabled":false}}')
    (tmp_path / "ro.json").write_text('{"categories_enabled":["one"]}')
    snapshot = WorkerLoader().load(None)
    snapshot.overrides["7"]["enabled"] = True
    snapshot.runtime["categories_enabled"].clear()
    snapshot.get_effective_policy(None, surface=None).block_patterns.clear()
    assert not snapshot.get_effective_policy("7", surface=None).enabled
    assert snapshot.runtime["categories_enabled"] == {"one"}
    assert snapshot.policy.block_patterns
