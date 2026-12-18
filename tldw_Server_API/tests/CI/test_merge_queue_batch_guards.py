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
    assert writers == {"create_branch", "delete_branch", "land"}
    for name in ("create_branch", "delete_branch"):
        assert "branch = _queue_branch(branch)" in _segment(functions[name]), name
    assert 'if not branch.startswith("queue/"):' in _segment(functions["_queue_branch"])
    assert 'lock = f"{LOCK_PREFIX}' in _segment(functions["claim_build"])
    assert all(prefix.startswith("queue/") for prefix in (mb.LOCK_PREFIX, mb.BUILD_PREFIX, mb.BATCH_BRANCH))
    for writer in (mb.create_branch, mb.delete_branch):
        with pytest.raises(ValueError):
            writer(None, "dev", *(["a" * 40] if writer is mb.create_branch else []))  # type: ignore[arg-type]
    # queue/batch is created and deleted, never moved: no PATCH of any branch but land's.
    assert SOURCE.count('"PATCH", f"repos/{mq.REPO}/git/refs') == 1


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



# --- one module copy (review I1) -------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # runpy notes the module is already imported: the point
@pytest.mark.parametrize("module", ["Helper_Scripts.ci.merge_queue", "Helper_Scripts.ci.merge_queue_batch"])
def test_python_dash_m_runs_main_in_the_importable_module(monkeypatch, module):
    """`python -m` executes the file as __main__, a second copy of the module. Its __main__ block must
    hand over to the copy everyone else imports, or `_configure_server_ci_gate` would update globals the
    batch code never reads."""
    import importlib
    import runpy

    target = importlib.import_module(module)
    monkeypatch.setattr(target, "main", lambda: 7)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module(module, run_name="__main__")
    assert exit_info.value.code == 7


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_configured_contexts_are_the_ones_the_batch_code_judges(monkeypatch):
    """The same check end to end: after `python -m Helper_Scripts.ci.merge_queue` configures a context from
    dev's rules, merge_queue_batch sees it."""
    import runpy

    seen = {}

    def fake_main():
        mq.CONTEXTS += (mq.SERVER_CI,)
        mq.ALL_CONTEXTS += (mq.SERVER_CI.name,)
        seen["batch"] = mb.mq.ALL_CONTEXTS
        return 0

    for attribute in ("CONTEXTS", "ALL_CONTEXTS"):
        monkeypatch.setattr(mq, attribute, getattr(mq, attribute))
    monkeypatch.setattr(mq, "main", fake_main)
    with pytest.raises(SystemExit):
        runpy.run_module("Helper_Scripts.ci.merge_queue", run_name="__main__")
    assert mq.SERVER_CI.name in seen["batch"]


# --- batch_trees runs git and nothing else -------------------------------------------------------------


def test_batch_trees_runs_only_git_in_one_place_without_a_shell():
    from Helper_Scripts.ci import batch_trees

    tree = ast.parse(Path(batch_trees.__file__).read_text(encoding="utf-8"))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name) and node.func.value.id in ("subprocess", "os")
        and node.func.attr in ("run", "Popen", "call", "check_call", "check_output", "system", "popen", "execv")
    ]
    assert len(calls) == 1
    argv = calls[0].args[0]
    assert isinstance(argv, ast.List) and isinstance(argv.elts[0], ast.Constant) and argv.elts[0].value == "git"
    assert not any(keyword.arg == "shell" for keyword in calls[0].keywords)


def test_verify_landing_ends_with_the_tree_check():
    body = _segment(_functions()["verify_landing"])
    assert "tree_problems(manifest, merges)" in body
    assert "batch_trees.candidate_problems(" in _segment(_functions()["tree_problems"])
