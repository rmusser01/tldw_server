"""What the batch queue may never do, checked on its source (TASK-15790; spec section 7).

The batch module is the only queue code that writes refs, and the only code anywhere that holds the
merge queue App's token. These guards pin both: the App token is used in one function for one write,
a fast-forward of dev that is never forced, and every other ref write is to a `queue/` branch.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from Helper_Scripts.ci import merge_queue as mq
from Helper_Scripts.ci import merge_queue_batch as mb

pytestmark = pytest.mark.unit

SCRIPT = Path(mb.__file__)
SOURCE = SCRIPT.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def _functions() -> dict[str, ast.FunctionDef]:
    return {node.name: node for node in ast.walk(TREE) if isinstance(node, ast.FunctionDef)}


def _segment(fn: ast.FunctionDef) -> str:
    return ast.get_source_segment(SOURCE, fn) or ""


def test_the_batch_queue_never_merges_a_pr_arms_auto_merge_or_runs_git():
    for forbidden in ("enablePullRequestAutoMerge", "mergePullRequest", "/merge\"", "/merge'", "git push",
                      "createCommitOnBranch", "updateRef", "--admin", "\"pr\", \"merge\""):
        assert forbidden not in SOURCE, forbidden
    # The REST merges API (`/merges`) merges a commit into a branch; the PR merge endpoint is
    # `pulls/<n>/merge`, which must never appear.
    assert not re.search(r"pulls/[^\"']*/merge", SOURCE)
    assert re.findall(r"/merges", SOURCE) == ["/merges"], "one call site of the merges API"


def test_gh_is_the_only_program_and_there_is_one_process_call_without_a_shell():
    calls = [
        node for node in ast.walk(TREE)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name) and node.func.value.id in ("subprocess", "os")
        and node.func.attr in ("run", "Popen", "call", "check_call", "check_output", "system", "popen", "execv")
    ]
    assert len(calls) == 1
    argv = calls[0].args[0]
    assert isinstance(argv, ast.List) and isinstance(argv.elts[0], ast.Constant) and argv.elts[0].value == "gh"
    assert not any(keyword.arg == "shell" for keyword in calls[0].keywords)


def test_the_app_token_is_read_in_main_and_used_only_by_land():
    functions = _functions()
    readers = {name for name, fn in functions.items() if "LAND_TOKEN_ENV" in _segment(fn)}
    assert readers == {"main"}
    assert "BatchGh(token=token)" in _segment(functions["main"])
    # main hands the App-token client to land, and to nothing else.
    assert _segment(functions["main"]).count("token=token") == 1
    assert "land(gh, BatchGh(token=token)" in _segment(functions["main"])


def test_land_makes_exactly_one_write_a_never_forced_fast_forward_of_dev():
    body = _segment(_functions()["land"])
    writes = re.findall(r"land_api\.(\w+)\(", body)
    assert writes == ["rest_json"]
    assert 'f"repos/{mq.REPO}/git/refs/heads/{mq.BASE}", {"sha": candidate, "force": False}' in body
    assert "verify_landing(gh, candidate, now)" in body
    assert body.index("verify_landing") < body.index("land_api.rest_json"), "verified before the write"


def test_no_other_code_names_the_dev_ref_for_a_write():
    for name, fn in _functions().items():
        if name == "land":
            continue
        segment = _segment(fn)
        assert "git/refs/heads/{mq.BASE}" not in segment, name
        assert '"force": False' not in segment, name


def test_every_other_ref_write_is_a_queue_branch():
    functions = _functions()
    writers = {name for name, fn in functions.items() if "git/refs" in _segment(fn)}
    assert writers == {"set_branch", "_delete_branch", "claim_build", "land"}
    assert 'if not branch.startswith("queue/"):' in _segment(functions["set_branch"])
    assert "if not branch.startswith((BUILD_PREFIX, LOCK_PREFIX)):" in _segment(functions["_delete_branch"])
    assert 'lock = f"{LOCK_PREFIX}' in _segment(functions["claim_build"])
    assert mb.LOCK_PREFIX.startswith("queue/") and mb.BUILD_PREFIX.startswith("queue/")
    with pytest.raises(ValueError):
        mb.set_branch(None, "dev", "a" * 40)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        mb._delete_branch(None, mb.BATCH_BRANCH, print)  # type: ignore[arg-type]


def test_dispatches_are_only_the_license_batch_mode_and_the_kick_both_on_dev():
    functions = _functions()
    callers = {name for name, fn in functions.items() if "mq.dispatch(" in _segment(fn)}
    assert callers == {"dispatch_license", "watch_kick"}
    assert 'mq.dispatch(gh, mq.LICENSE.workflow, mq.BASE, {"pr": str(number), "head": candidate, "batch": "true"})' \
        in _segment(functions["dispatch_license"])
    assert 'mq.dispatch(\n        gh, mq.KICK_WORKFLOW, mq.BASE, {"queue_kick": "true", "wait_run": f"watch-{run_id or 0}"})' \
        in _segment(functions["watch_kick"])


def test_only_queue_held_gate_runs_on_the_recorded_candidate_are_approved():
    gate = sorted(mq.GATE_WORKFLOWS)[0]
    held = {"path": f".github/workflows/{gate}", "event": "pull_request", "conclusion": "action_required",
            "status": "completed", "triggering_actor": {"login": mq.QUEUE_ACTOR},
            "head_repository": {"full_name": mq.REPO}, "head_branch": mb.BATCH_BRANCH, "head_sha": "c" * 40}
    assert mb._candidate_held(held, "c" * 40)
    for change in ({"head_sha": "e" * 40}, {"head_branch": "feat/x"}, {"event": "workflow_dispatch"},
                   {"triggering_actor": {"login": "someone"}}, {"head_repository": {"full_name": "fork/x"}},
                   {"path": ".github/workflows/not-a-gate.yml"}):
        assert not mb._candidate_held({**held, **change}, "c" * 40), change


def test_merge_queue_py_keeps_its_own_guards_and_reaches_the_batch_module_only_through_the_switch():
    source = Path(mq.__file__).read_text(encoding="utf-8")
    for forbidden in ("/git/refs", "mergePullRequest", "git push", "rest_json", "MQ_LAND_TOKEN"):
        assert forbidden not in source, forbidden
    assert source.count("merge_queue_batch.advance(") == 1
    assert source.count("merge_queue_batch.watch_from_env(") == 1
    assert "    if batch_mode:\n        from Helper_Scripts.ci import merge_queue_batch" in source
    assert "        if batch.strip():\n            from Helper_Scripts.ci import merge_queue_batch" in source
