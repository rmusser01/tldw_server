"""Measure navigation reads and range semantics against the SQLite VN repository."""

from collections.abc import Iterator
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.DB_Management import VNPlay_DB
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.VN_Play import branch_navigation as navigation
from tldw_Server_API.app.core.VN_Play.service import VNPlayService


@pytest.fixture
def story() -> Iterator[tuple[VNPlayService, int]]:
    db = CharactersRAGDB(":memory:", client_id="branch-aggregate")
    try:
        repo = VNPlay_DB.VNPlayRepository.initialized(db)
        session = repo.create_session(
            owner_user_id=42, mode="story", title="Tree", primary_character_id=1, vn_asset_pack_id=1
        )
        yield VNPlayService(repo=repo, owner_user_id=42), session["id"]
    finally:
        db.close_connection()


def _chain(repo, session_id, depth):
    path = []
    ids = []
    for index in range(depth):
        path.append({"choice_id": str(index), "scene_version": index})
        row = repo.create_branch(session_id=session_id, owner_user_id=42, branch_path=path)
        ids.append(row["id"])
    return ids


@pytest.mark.parametrize(("depth", "size"), [(4, 100), (40, 6000)])
def test_tagged_navigation_reads_one_summary_per_branch(story, monkeypatch, depth, size):
    service, session_id = story
    repo = service.repo
    ids = _chain(repo, session_id, depth)
    # Events begin before each branch's selection. IDs deliberately run opposite to sequence numbers.
    with repo.db.transaction() as conn:
        conn.executemany(
            """
            INSERT INTO vn_play_events
            (id, session_id, owner_user_id, sequence_number, event_type, branch_node_id, event_payload_json)
            VALUES (?, ?, 42, ?, ?, ?, ?)
            """,
            (
                (
                    size + 1 - seq,
                    session_id,
                    seq,
                    "choice_selected" if depth < seq <= 2 * depth else "model_turn",
                    ids[(seq - 1) % depth],
                    '{"text":"This payload must stay in SQLite."}',
                )
                for seq in range(1, size + 1)
            ),
        )
    repo.set_scene_state(session_id=session_id, owner_user_id=42, active_branch_node_id=ids[-1], last_event_id=1)
    decoded = Mock(wraps=VNPlay_DB._decode_event)
    ordered = Mock(wraps=navigation._ordered_events)
    monkeypatch.setattr(VNPlay_DB, "_decode_event", decoded)
    monkeypatch.setattr(navigation, "_ordered_events", ordered)

    result = service.get_branch_navigation(session_id)
    assert decoded.call_count == 0
    assert ordered.call_count == 0
    assert result["warnings"] == []
    assert [step["branch_id"] for step in result["active_path"]] == ids
    root = result["branches"][0]
    assert root["choice_selected_event_id"] == size - depth
    assert root["event_range"] == {
        "start_event_id": size - depth,
        "start_sequence_number": depth + 1,
        "latest_event_id": depth,
        "latest_sequence_number": size - depth + 1,
    }
    assert root["subtree_event_range"]["latest_event_id"] == 1

    tagged, prefix, capped = repo.branch_navigation_events(session_id, replay_limit=5)
    assert len(tagged) == depth
    assert not prefix and not capped
    assert all("event_payload_json" not in row and "event_payload" not in row for row in tagged)
    assert sum(row["event_count"] for row in tagged) == size
    direct, warnings = navigation._direct_ranges(prefix, tagged_ranges=tagged, replay_capped=capped, replay_limit=5)
    index = navigation._build_branch_index(service.list_branches(session_id))
    subtree = navigation._subtree_ranges(index, direct)
    assert not warnings
    assert [direct[node].count for node in ids] == [size // depth] * depth
    assert [subtree[node].count for node in ids] == [size - i * (size // depth) for i in range(depth)]


def test_legacy_replay_is_bounded_and_preserves_late_tags(story):
    service, session_id = story
    repo = service.repo
    parent, child = _chain(repo, session_id, 2)
    rows = [
        ("choice_selected", None, {"branch_node_id": parent}),
        ("model_turn", None, {"text": "not needed"}),
        ("session_restored", child, {"scene_state_snapshot": {"active_branch_node_id": child}}),
        ("model_turn", None, {}),
        ("choice_selected", None, {}),
        ("model_turn", None, {}),
        ("model_turn", None, {}),
        ("choice_selected", child, {"branch_node_id": child}),
        ("model_turn", child, {}),
    ]
    events = [
        repo.append_event(
            session_id=session_id, owner_user_id=42, event_type=kind, event_payload=payload, branch_node_id=branch
        )
        for kind, branch, payload in rows
    ]
    branches = service.list_branches(session_id)
    arguments = {"session": {"id": session_id, "mode": "story"}, "branches": branches, "scene_state": None}
    tagged, prefix, capped = repo.branch_navigation_events(session_id, replay_limit=6)
    assert capped
    assert len(prefix) <= 6
    assert all(row["sequence_number"] <= 6 for row in prefix)
    assert not any(row.get("event_payload_json") for row in prefix if row["event_type"] == "model_turn")
    result = navigation.build_branch_navigation(**arguments, events=prefix, tagged_ranges=tagged, replay_capped=capped)
    assert result == navigation.build_branch_navigation(**arguments, events=events[::-1], replay_limit=6)
    assert [warning["code"] for warning in result["warnings"]] == [
        "branch_interval_replay_limit_exceeded",
        "branch_interval_replay_ambiguous",
    ]
    direct, _ = navigation._direct_ranges(prefix, tagged_ranges=tagged, replay_capped=capped, replay_limit=6)
    subtree = navigation._subtree_ranges(navigation._build_branch_index(branches), direct)
    assert (direct[parent].count, direct[child].count, subtree[parent].count) == (2, 4, 6)
    assert result["branches"][0]["event_range"]["latest_event_id"] == events[1]["id"]
    assert result["branches"][1]["event_range"]["start_event_id"] == events[7]["id"]
    assert result["branches"][0]["subtree_event_range"]["latest_event_id"] == events[8]["id"]
