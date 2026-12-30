"""Contract checks for the evaluation harness."""

from collections import Counter

import pytest
from tools.ux_eval.engine import choices, compare, summarize, validate_origin
from tools.ux_eval.watchlists import Fixture, cases


def test_coverage():
    """Three different people per requested goal."""
    runs = cases()
    assert len({(r.key, r.person) for r in runs}) == 96
    assert Counter(r.key for r in runs) == {
        f"{prefix}{i}": 3 for prefix, n in zip("BARX", [6, 7, 7, 12]) for i in range(1, n + 1)
    }


@pytest.mark.parametrize(
    "url", ["http://example.org", "http://127.0.0.1.evil:123", "http://x@127.0.0.1:9", "http://127.0.0.1:8/api"]
)
def test_remote_rejected(url):
    """Only a bare loopback development origin is accepted."""
    with pytest.raises(ValueError):
        validate_origin(url)


def test_scope_and_freshness():
    """A completed button press and a partial set are insufficient."""
    task = next(r for r in cases() if r.key == "R6")
    f = Fixture(task)
    assert f.grade()["result"] != "verified"
    f.write("outputs", {"run_id": 404, "item_ids": list(range(1, 201))})
    assert f.grade()["result"] == "mismatch"
    g = Fixture(task)
    g.write("outputs", {"run_id": 404, "item_ids": list(range(1, 501))})
    assert g.grade()["result"] == "verified"
    assert not Fixture(task).writes


def test_bounded():
    """Previously unsuccessful actions cannot loop forever."""
    assert choices(["Open", "Close"], ["Open", "Open"]) == ["Close"]


def test_compare():
    """Incomplete pairs cannot masquerade as regressions."""
    a = {"session": "A1-N", "result": "unverified", "steps": 2, "prediction": "done"}
    b = dict(a, result="verified")
    assert summarize([a])["unconfirmed_claims"] == 1
    assert compare([a], [b])["gained"] == ["A1-N"]
    with pytest.raises(ValueError):
        compare([a], [])
    with pytest.raises(ValueError):
        summarize([a, a])


@pytest.mark.parametrize(
    ("key", "path", "request_data"),
    [
        ("A1", "42/content-alert-rules", {"pattern": "Cedar", "name": "Cedar releases", "enabled": True}),
        ("X9", "runs/404/briefing/retry", {"stage": "generate_audio"}),
        ("R1", "outputs", {"item_ids": list(range(1, 13)), "run_id": 404}),
        ("R5", "outputs", {"item_ids": [1, 2, 3], "run_id": 404}),
    ],
)
def test_checkpoints(key, path, request_data):
    """A duplicate request must not count as a clean single submission."""
    fixture = Fixture(next(c for c in cases() if c.key == key))
    fixture.write(path, request_data)
    assert fixture.grade()["result"] == "verified"
    fixture.write(path, request_data)
    assert fixture.grade()["result"] == "mismatch"


def test_briefing_activation():
    """A saved disabled job is only a draft. Match local recurrence and source."""
    f = Fixture(cases()[0])
    feed = f.write("sources", {"url": "https://example.com/feed.xml"})
    job = f.write(
        "jobs",
        {
            "schedule_expr": "0 7 * * *",
            "scope": {"sources": [feed["id"]]},
            "active": False,
            "output_prefs": {"briefing_pipeline": {"delivery": {"reports": {"enabled": True}}}},
        },
    )
    assert f.grade()["result"] == "unverified"
    f.write(f"jobs/{job['id']}", {"active": True}, "PATCH")
    assert f.grade()["result"] == "verified"
    f.write(f"jobs/{job['id']}", {"timezone": "UTC"}, "PATCH")
    assert f.grade()["result"] == "mismatch"


def test_offline_boundary():
    """Only the app and its scripts can reach the local origin."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    from tools.ux_eval.engine import intercept

    origin = "http://127.0.0.1:18496"
    fixture = Fixture(cases()[0])
    for method, url, expected in [
        ("GET", origin + "/watchlists", "continue_"),
        ("GET", origin + "/_next/static/a.js", "continue_"),
        ("POST", origin + "/watchlists", "abort"),
        ("GET", origin + "/api/v1/watchlists", "fulfill"),
        ("GET", "https://example.com/watchlists", "abort"),
    ]:
        route = Mock(request=SimpleNamespace(method=method, url=url, post_data=None))
        intercept(route, origin, fixture)
        assert [call[0] for call in route.mock_calls] == [expected]


def test_evidence_integrity():
    """Reject missing images, out-of-menu actions and mixed protocols."""
    from tools.ux_eval.report import validate_trace

    row = {"session": "A1-D", "protocol": "a", "trace": [{"action": "Save", "menu": ["Save"]}], "steps": 1}
    validate_trace(row, "a", True)
    for protocol, exists in [("b", True), ("a", False)]:
        with pytest.raises(ValueError):
            validate_trace(row, protocol, exists)
    row["trace"][0]["action"] = "Guess"
    with pytest.raises(ValueError):
        validate_trace(row, "a", True)


def test_paired_diagnostics():
    """Check for introduced scope errors and restrict action deltas to confirmed pairs."""
    from tools.ux_eval.report import paired

    a = {
        "session": "R6-L",
        "protocol": "a",
        "result": "verified",
        "steps": 8,
        "prediction": "done",
        "violations": {},
        "errors": [],
    }
    b = {**a, "session": "R1-I"}
    after = [{**a, "result": "mismatch", "steps": 4, "violations": {"label": 1}}, {**b, "steps": 6}]
    result = paired([a, b], after)
    assert result["lost"] == result["new_mismatches"] == result["new_axe_rules"] == ["R6-L"]
    assert result["paired_verified_action_delta"] == {"R1-I": -2}
    with pytest.raises(ValueError):
        paired([a], [{**a, "protocol": "b"}])


def test_setup_must_match():
    """A clean browser without the initial selection is not a valid R1 start."""
    from tools.ux_eval.report import check_start

    case = next(c for c in cases() if c.key == "R1")
    check_start(case, {"initial_checked": 12, "items": 14, "queued": 2})
    with pytest.raises(ValueError):
        check_start(case, {"initial_checked": 0, "items": 14, "queued": 2})


def test_duplicate_submissions():
    """Ignore repeated navigation. Count equal POST bodies once per extra submission."""
    from tools.ux_eval.report import duplicate_submissions

    write = {"method": "POST", "path": "jobs/303/run", "payload": {}}
    assert duplicate_submissions([write, write, {**write, "payload": {"mode": "preview"}}]) == 1
    assert duplicate_submissions([{**write, "method": "PATCH"}] * 2) == 0


def test_goal_rollup():
    """Distinguish first choice uncertainty from actions which never made a request."""
    from tools.ux_eval.report import goal_rollup

    first = {"session": "A1-D", "goal": "Track Cedar", "trace": [{"action": "Create rule"}], "writes": []}
    second = {**first, "session": "A1-N", "writes": [{"method": "POST", "path": "42/content-alert-rules"}]}
    assert goal_rollup([first, second]) == ["| A1 | Track Cedar | Create rule ×2 | POST 42/content-alert-rules ×1 |"]
