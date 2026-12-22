"""The port script moves a branch's ci.yml shard path edits into full_suite_shards.yml (spec 2026-12-21).

Every repo here is built in tmp_path: commit A holds the fixture ci.yml, and ``dev`` then runs the
migration on it. Feature branches start from A, as branches cut before the cutover do.
"""

from __future__ import annotations

import subprocess  # nosec B404 - builds throwaway git repositories in tmp_path.
from pathlib import Path

import pytest
from Helper_Scripts.ci.full_suite_shards import DEFAULT_SHARDS_FILE, migrate_text
from Helper_Scripts.ci.port_shard_edits import Deltas, edit_data_text, port

FIXTURE = (Path(__file__).parent / "fixtures" / "full_suite_shards_ci.yml").read_text(encoding="utf-8")
CI = ".github/workflows/ci.yml"
ANCHORED = "              tldw_Server_API/tests/Shared/test_one.py::TestOne\n"
NEW_DIR = "tldw_Server_API/tests/NewDir"


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)  # nosec B603 B607
    return proc.stdout.strip()


def _commit(repo: Path, files: dict[str, str | bytes], message: str) -> str:
    for name, content in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _cutover(repo: Path) -> None:
    _git(repo, "checkout", "-q", "dev")
    new_ci, data = migrate_text((repo / CI).read_text(encoding="utf-8"))
    _commit(repo, {CI: new_ci, DEFAULT_SHARDS_FILE: data}, "cutover")


def _repo(tmp_path: Path) -> Path:
    """Commit A on dev (fixture ci.yml and two covered test files), plus branch ``feature`` at A."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "dev")
    for key, value in (("user.name", "t"), ("user.email", "t@example.invalid"), ("commit.gpgsign", "false")):
        _git(repo, "config", key, value)
    _commit(repo, {
        CI: FIXTURE,
        "tldw_Server_API/tests/Common/test_common.py": "",
        "tldw_Server_API/tests/Native/test_native.py": "",
    }, "A")
    _git(repo, "branch", "feature")
    return repo


def _on_feature(repo: Path) -> None:
    _git(repo, "checkout", "-q", "feature")


def _ci_with(extra: str = f"              {NEW_DIR}\n", text: str = FIXTURE) -> str:
    """The fixture with ``extra`` added to the anchored ``common`` paths, which every job runs."""
    return text.replace(ANCHORED, ANCHORED + extra, 1)


def _assert_ported(repo: Path, result, orig: str) -> None:
    assert (result.status, result.reasons) == ("ported", [])
    assert _git(repo, "rev-parse", "feature") == orig == result.original_sha
    assert _git(repo, "log", "--format=%H", f"dev..{result.port_branch}", "--", ".github/workflows") == ""
    merged = subprocess.run(  # nosec B603 B607
        ["git", "merge-tree", "--write-tree", "--name-only", "--no-messages", "dev", "feature"],
        cwd=repo, capture_output=True, text=True,
    ).stdout.split("\n")[0]
    outside = ["--", ".", f":!{CI}", f":!{DEFAULT_SHARDS_FILE}"]
    assert _git(repo, "diff", "--name-only", merged, result.port_branch, *outside) == ""


def _data_on(repo: Path, rev: str) -> str:
    return _git(repo, "show", f"{rev}:{DEFAULT_SHARDS_FILE}")


def test_port_moves_an_added_path_into_the_data_file(tmp_path) -> None:
    repo = _repo(tmp_path)
    _cutover(repo)
    _on_feature(repo)
    orig = _commit(repo, {
        CI: _ci_with(),
        f"{NEW_DIR}/test_new.py": "",
        f"{NEW_DIR}/fixture.bin": b"\x00\x01binary\x00",
    }, "add NewDir")
    result = port(repo, "feature", base="dev")
    _assert_ported(repo, result, orig)
    data = _data_on(repo, result.port_branch)
    assert f"      - tldw_Server_API/tests/Shared/test_one.py::TestOne\n      - {NEW_DIR}\n" in data
    assert _git(repo, "cat-file", "-p", f"{result.port_branch}:{NEW_DIR}/fixture.bin") == "\x00\x01binary\x00"


def test_port_drops_a_commit_that_only_touched_ci_yml(tmp_path) -> None:
    repo = _repo(tmp_path)
    _cutover(repo)
    _on_feature(repo)
    _commit(repo, {f"{NEW_DIR}/test_new.py": ""}, "test file")
    orig = _commit(repo, {CI: _ci_with()}, "shard it")
    result = port(repo, "feature", base="dev")
    _assert_ported(repo, result, orig)
    assert _git(repo, "log", "--format=%s", f"dev..{result.port_branch}").split("\n") == [
        "Move shard selections to full_suite_shards.yml", "test file"]


def test_port_with_a_clean_dev_merge_is_ported(tmp_path) -> None:
    repo = _repo(tmp_path)
    _commit(repo, {"README.md": "dev change\n"}, "C on dev")
    _on_feature(repo)
    _commit(repo, {CI: _ci_with(), f"{NEW_DIR}/test_new.py": ""}, "add NewDir")
    _git(repo, "merge", "-q", "--no-edit", "dev")
    orig = _git(repo, "rev-parse", "HEAD")
    _cutover(repo)
    _assert_ported(repo, port(repo, "feature", base="dev"), orig)


def test_port_with_a_hand_resolved_merge_is_manual(tmp_path) -> None:
    repo = _repo(tmp_path)
    shared = "tldw_Server_API/tests/Common/test_common.py"
    _commit(repo, {shared: "dev = 1\n"}, "C on dev")
    _on_feature(repo)
    _commit(repo, {CI: _ci_with(), shared: "feature = 1\n"}, "feature edit")
    subprocess.run(["git", "merge", "-q", "dev"], cwd=repo, capture_output=True)  # nosec B603 B607
    _commit(repo, {shared: "resolved = 1\n"}, "resolve by hand")
    _cutover(repo)
    result = port(repo, "feature", base="dev")
    assert result.status == "manual"
    assert any("conflict in" in reason for reason in result.reasons), result.reasons


def _evil_merge(tmp_path: Path) -> tuple[Path, str]:
    repo = _repo(tmp_path)
    _commit(repo, {"README.md": "dev change\n"}, "C on dev")
    _on_feature(repo)
    _commit(repo, {CI: _ci_with(), f"{NEW_DIR}/test_new.py": ""}, "add NewDir")
    _git(repo, "merge", "-q", "--no-commit", "dev")
    orig = _commit(repo, {"tldw_Server_API/tests/Common/test_common.py": "slipped in = 1\n"}, "merge dev")
    _cutover(repo)
    return repo, orig


def test_port_with_an_evil_merge_is_manual(tmp_path) -> None:
    repo, _ = _evil_merge(tmp_path)
    result = port(repo, "feature", base="dev")
    assert result.status == "manual"
    assert any("replay differs from merge" in reason for reason in result.reasons), result.reasons


def test_original_branch_and_worktrees_untouched(tmp_path) -> None:
    repo, orig = _evil_merge(tmp_path)
    assert port(repo, "feature", base="dev").status == "manual"
    assert _git(repo, "rev-parse", "feature") == orig
    assert len(_git(repo, "worktree", "list").splitlines()) == 1
    assert _git(repo, "branch", "--list", "port/*") == ""


def test_net_zero_ci_edit_is_still_ported(tmp_path) -> None:
    repo = _repo(tmp_path)
    _cutover(repo)
    _on_feature(repo)
    _commit(repo, {CI: _ci_with(), "tldw_Server_API/tests/Common/test_extra.py": ""}, "add")
    orig = _commit(repo, {CI: FIXTURE}, "take it back")
    result = port(repo, "feature", base="dev")
    _assert_ported(repo, result, orig)
    assert _data_on(repo, result.port_branch) == _data_on(repo, "dev")


def test_other_workflow_file_edit_is_manual(tmp_path) -> None:
    repo = _repo(tmp_path)
    _cutover(repo)
    _on_feature(repo)
    _commit(repo, {CI: _ci_with(), ".github/workflows/other.yml": "name: other\n"}, "two workflows")
    result = port(repo, "feature", base="dev")
    assert result.status == "manual"
    assert any("other than ci.yml" in reason for reason in result.reasons), result.reasons


def test_delta_already_on_dev_is_skipped(tmp_path) -> None:
    repo = _repo(tmp_path)
    _cutover(repo)
    data = (repo / DEFAULT_SHARDS_FILE).read_text(encoding="utf-8")
    item = "      - tldw_Server_API/tests/Shared/test_one.py::TestOne\n"
    _commit(repo, {DEFAULT_SHARDS_FILE: data.replace(item, item + f"      - {NEW_DIR}\n", 1)}, "dev has it")
    _on_feature(repo)
    orig = _commit(repo, {CI: _ci_with(), f"{NEW_DIR}/test_new.py": ""}, "add NewDir")
    result = port(repo, "feature", base="dev")
    _assert_ported(repo, result, orig)
    assert _data_on(repo, result.port_branch).count(f"- {NEW_DIR}\n") == 1


def test_delta_on_a_paths_by_job_shard_is_manual(tmp_path) -> None:
    repo = _repo(tmp_path)
    _cutover(repo)
    _on_feature(repo)
    text = FIXTURE.replace("              tldw_Server_API/tests/Acp\n",
                           f"              tldw_Server_API/tests/Acp\n              {NEW_DIR}\n")
    text = text.replace("              tldw_Server_API/tests/Acp/test_three.py\n",
                        f"              tldw_Server_API/tests/Acp/test_three.py\n              {NEW_DIR}\n")
    _commit(repo, {CI: text}, "acp gains a path in every job")
    result = port(repo, "feature", base="dev")
    assert result.status == "manual"
    assert any("acp-like: has paths_by_job" in reason for reason in result.reasons), result.reasons


def test_partial_job_add_is_manual(tmp_path) -> None:
    repo = _repo(tmp_path)
    _cutover(repo)
    _on_feature(repo)
    only_a = "              tldw_Server_API/tests/Docs              tldw_Server_API/tests/performance\n"
    _commit(repo, {CI: FIXTURE.replace(only_a, only_a + f"              {NEW_DIR}\n")}, "job-a only")
    result = port(repo, "feature", base="dev")
    assert result.status == "manual"
    assert result.reasons == ["docs-two: changed in only some of the jobs that run it"]


def test_non_path_ci_change_is_manual(tmp_path) -> None:
    repo = _repo(tmp_path)
    _cutover(repo)
    _on_feature(repo)
    _commit(repo, {CI: _ci_with().replace("      - name: Lint\n", "      - name: Lint harder\n")}, "edit")
    result = port(repo, "feature", base="dev")
    assert result.status == "manual"
    assert result.reasons == ["ci.yml changes more than shard paths"]


def test_untouched_ci_yml_is_nothing(tmp_path) -> None:
    repo = _repo(tmp_path)
    _cutover(repo)
    _on_feature(repo)
    orig = _commit(repo, {"tldw_Server_API/tests/Common/test_more.py": ""}, "covered already")
    assert port(repo, "feature", base="dev") == ("nothing", [], None, orig)


def _move_on_dev(repo: Path, item: str, to: str) -> None:
    """On dev, move the data-file line ``item`` from its shard to the end of shard ``to``'s paths."""
    data = (repo / DEFAULT_SHARDS_FILE).read_text(encoding="utf-8").replace(item, "", 1)
    head = f"  {to}:\n    paths:\n"
    start = data.index(head) + len(head)
    end = start
    while data.startswith("      - ", end):
        end = data.index("\n", end) + 1
    _commit(repo, {DEFAULT_SHARDS_FILE: data[:end] + item + data[end:]}, f"move to {to} on dev")


def test_remove_of_an_argument_dev_moved_is_manual(tmp_path) -> None:
    repo = _repo(tmp_path)
    _cutover(repo)
    _move_on_dev(repo, "      - tldw_Server_API/tests/Shared/test_one.py::TestOne\n", "repeat-shard")
    _on_feature(repo)
    _commit(repo, {CI: FIXTURE.replace(ANCHORED, "", 1)}, "stop selecting TestOne")
    result = port(repo, "feature", base="dev")
    assert result.status == "manual"
    assert result.reasons == [
        "common: tldw_Server_API/tests/Shared/test_one.py::TestOne moved to repeat-shard on dev; port by hand"]


def test_add_of_an_argument_dev_selects_elsewhere_is_manual(tmp_path) -> None:
    repo = _repo(tmp_path)
    _cutover(repo)
    data = (repo / DEFAULT_SHARDS_FILE).read_text(encoding="utf-8")
    repeat = "      - tldw_Server_API/tests/Repeat\n"
    _commit(repo, {DEFAULT_SHARDS_FILE: data.replace(repeat, repeat + f"      - {NEW_DIR}\n", 1)}, "dev")
    _on_feature(repo)
    _commit(repo, {CI: _ci_with(), f"{NEW_DIR}/test_new.py": ""}, "add NewDir")
    result = port(repo, "feature", base="dev")
    assert result.status == "manual"
    assert result.reasons == [f"common: {NEW_DIR} is already selected by repeat-shard on dev; port by hand"]


def test_ci_edit_only_in_a_merge_commit_is_manual(tmp_path) -> None:
    repo = _repo(tmp_path)
    _commit(repo, {"README.md": "dev change\n"}, "C on dev")
    _on_feature(repo)
    _commit(repo, {f"{NEW_DIR}/test_new.py": ""}, "test file")
    _git(repo, "merge", "-q", "--no-commit", "dev")
    _commit(repo, {CI: _ci_with()}, "merge dev, shard NewDir in the merge")
    _cutover(repo)
    result = port(repo, "feature", base="dev")
    assert (result.status, result.reasons) == ("manual", ["ci.yml changes only in a merge commit; port by hand"])


def test_edit_data_text_adds_after_a_last_line_without_newline() -> None:
    text = "version: 1\nshards:\n  s1:\n    paths:\n      - x"
    assert edit_data_text(text, Deltas(adds={"s1": ["w"]})) == text + "\n      - w\n"


def test_edit_data_text_refuses_items_not_indented_six_spaces() -> None:
    text = "version: 1\nshards:\n  s1:\n    paths:\n        - x\n"
    with pytest.raises(ValueError, match="indented six spaces"):
        edit_data_text(text, Deltas(removes={"s1": ["x"]}))


def test_edit_data_text_keeps_comments_and_crlf() -> None:
    text = (
        "version: 1\r\njobs:\r\n  - job-a\r\nshards:\r\n  # about s1\r\n  s1:\r\n    paths:\r\n"
        "      - x\r\n      - y  # why y\r\n  s2:\r\n    paths:\r\n      - z\r\n"
    )
    edited = edit_data_text(text, Deltas(adds={"s1": ["w"]}, removes={"s1": ["x"]}))
    y_line = "      - y  # why y\r\n"
    assert edited == text.replace("      - x\r\n", "").replace(y_line, y_line + "      - w\r\n")
    assert edit_data_text(edited, Deltas(adds={"s1": ["w"]}, removes={"s1": ["x"]})) == edited


def test_edit_data_text_refuses_a_missing_shard() -> None:
    with pytest.raises(ValueError, match="nope: no such shard"):
        edit_data_text("version: 1\nshards:\n  s1:\n    paths:\n      - x\n", Deltas(adds={"nope": ["w"]}))
