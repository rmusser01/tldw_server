"""Query budgets and effective group selection during cold rule compilation."""

import sqlite3
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management import Guardian_DB
from tldw_Server_API.app.core.DB_Management.Guardian_DB import GuardianDB
from tldw_Server_API.app.core.Moderation.supervised_policy import SupervisedPolicyEngine
from tldw_Server_API.app.core.Monitoring.self_monitoring_service import SelfMonitoringService


@pytest.fixture(params=["guardian", "self"])
def mode(request: pytest.FixtureRequest) -> str:
    return request.param


def _add_rules(db: GuardianDB, mode: str, group_ids: list[str | None]) -> list[str]:
    """Link rules to the same subject through the normal database APIs."""
    if mode == "guardian":
        rel = db.create_relationship("guardian", "subject")
        db.accept_relationship(rel.id)
        return [db.create_policy(rel.id, pattern="match", governance_policy_id=group_id).id for group_id in group_ids]
    return [
        db.create_self_monitoring_rule("subject", "rule", patterns=["match"], governance_policy_id=group_id).id
        for group_id in group_ids
    ]


def _compile(db: GuardianDB, mode: str, chat_type: str = "regular") -> dict[str, str | None]:
    """Collect the effective links from a new engine to exclude cache hits."""
    if mode == "guardian":
        policies = SupervisedPolicyEngine(db)._get_compiled_policies("subject", chat_type)
        return {p.id: gp.id if gp else None for p, _, gp in policies}
    rules = SelfMonitoringService(db)._get_compiled_rules("subject", chat_type)
    return {r.id: gp.id if gp else None for r, _, _, gp in rules}


@pytest.mark.parametrize("count", [1, 100])
def test_shared_group_read_once(tmp_path: Path, mode: str, count: int, monkeypatch: pytest.MonkeyPatch) -> None:
    db = GuardianDB(str(tmp_path / "rules.db"))
    group = db.create_governance_policy("subject", "shared", policy_mode=mode)
    ids = _add_rules(db, mode, [group.id] * count)
    connect = db._connect
    statements: list[str] = []
    opens = 0

    def traced_connect() -> sqlite3.Connection:
        nonlocal opens
        opens += 1
        conn = connect()
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(db, "_connect", traced_connect)
    assert _compile(db, mode) == dict.fromkeys(ids, group.id)
    reads = [sql for sql in statements if "from governance_policies" in sql.lower()]
    assert (len(reads), opens) == (1, 2)


def test_group_filters_are_independent(tmp_path: Path, mode: str) -> None:
    db = GuardianDB(str(tmp_path / "rules.db"))
    active = db.create_governance_policy("subject", "active", policy_mode=mode)
    disabled = db.create_governance_policy("subject", "off", policy_mode=mode, enabled=False)
    scoped = db.create_governance_policy("subject", "scoped", policy_mode=mode, scope_chat_types="character")
    ids = _add_rules(db, mode, [active.id, disabled.id, scoped.id, None, active.id])
    expected = {ids[0]: active.id, ids[3]: None, ids[4]: active.id}
    assert _compile(db, mode) == expected
    assert _compile(db, mode, "character") == {**expected, ids[2]: scoped.id}


def test_group_lookup_stays_local(tmp_path: Path, mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    databases = [GuardianDB(str(tmp_path / f"{i}.db")) for i in range(2)]
    with monkeypatch.context() as patch:
        patch.setattr(Guardian_DB, "_new_id", lambda: "same-id")
        for i, db in enumerate(databases):
            db.create_governance_policy("subject", "group", policy_mode=mode, enabled=i == 0)
    first, second = databases
    ids = _add_rules(first, mode, ["same-id"])
    _add_rules(second, mode, ["same-id"])
    assert _compile(first, mode) == {ids[0]: "same-id"}
    assert _compile(second, mode) == {}


def test_missing_links_and_large_group_sets(tmp_path: Path) -> None:
    db = GuardianDB(str(tmp_path / "groups.db"))
    group = db.create_governance_policy("subject", "last")
    ids = [f"missing-{i}" for i in range(500)]
    assert db.get_governance_policies_by_id([None, *ids, group.id, group.id]) == {group.id: group}


def test_unlinked_rules_need_no_group_connection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = GuardianDB(str(tmp_path / "groups.db"))
    monkeypatch.setattr(db, "_connect", lambda: pytest.fail("unexpected connection"))
    assert db.get_governance_policies_by_id([None, ""]) == {}


def test_dangling_group_preserves_standalone_rule(tmp_path: Path, mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A legacy link can outlive its group. An unrelated disabled group still applies."""
    db = GuardianDB(str(tmp_path / "rules.db"))
    disabled = db.create_governance_policy("subject", "off", policy_mode=mode, enabled=False)
    ids = _add_rules(db, mode, [None, disabled.id])
    if mode == "guardian":
        policies = db.list_active_policies_for_dependent("subject")
        next(p for p in policies if p.id == ids[0]).governance_policy_id = "missing"
        monkeypatch.setattr(db, "list_active_policies_for_dependent", lambda *_: policies)
    else:
        rules = db.list_self_monitoring_rules("subject", enabled_only=True)
        next(r for r in rules if r.id == ids[0]).governance_policy_id = "missing"
        monkeypatch.setattr(db, "list_self_monitoring_rules", lambda *a, **kw: rules)
    assert _compile(db, mode) == {ids[0]: None}
