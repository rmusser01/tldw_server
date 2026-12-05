"""Exercise the actual descriptor fixture with owned ordinary files only.

Only the two fixed named checked-in bodies execute; their modules, application,
PIL, SDKs and conftest are not imported. This is trusted test code, not an
untrusted-code sandbox. The temporary global close tracker deliberately records
successful real closes so cleanup never reuses a released descriptor number.
No concurrency is introduced or qualified by these controls.
"""

import ast
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "tldw_Server_API/tests/Visual_Identities/test_visual_identity_storage.py"
STORAGE = ROOT / "tldw_Server_API/app/core/Visual_Identities/storage.py"
CASE = "test_same_dir_temp_write_closes_fd_when_fdopen_fails"


def _function(path: Path, name: str) -> ast.FunctionDef:
    matches = [
        node
        for node in ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    assert len(matches) == 1
    assert not matches[0].decorator_list
    assert not matches[0].args.defaults and not any(matches[0].args.kw_defaults)
    return matches[0]


def _compile(node: ast.FunctionDef, path: Path, namespace: dict):
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    body = ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[]))
    exec(compile(body, str(path), "exec"), namespace)
    return namespace[node.name]


@contextmanager
def _case(tmp_path: Path, mutation: str | None = None):
    raw_close = os.close
    raw_mkstemp = tempfile.mkstemp
    owned: set[int] = set()
    paths: list[Path] = []
    target_fds: list[int] = []

    def create(**kwargs):
        fd, path = raw_mkstemp(**kwargs)
        assert fd not in owned
        owned.add(fd)
        paths.append(Path(path))
        return fd, path

    def tracked_close(fd: int) -> None:
        # Other owners' closes delegate unchanged and are not counted here.
        raw_close(fd)
        owned.discard(fd)

    try:
        noise_fd, _ = create(prefix="noise-", dir=tmp_path)
        reserve_fd = create(prefix="reserve-", dir=tmp_path)[0] if mutation == "wrong-descriptor" else None

        def mkstemp(**kwargs):
            fd, path = create(**kwargs)
            assert fd != noise_fd and fd != reserve_fd
            target_fds.append(fd)
            # Both descriptors are live: an unrelated stdlib consumer closes its
            # own descriptor between target creation and the forced fdopen error.
            os.close(noise_fd)
            return fd, path

        helper = _function(STORAGE, "_write_same_dir_temp_file")
        handler = helper.body[2].handlers[0]
        assert ast.unparse(handler.body[0]) == "os.close(fd)"
        assert ast.unparse(handler.body[1]) == "temp_path.unlink(missing_ok=True)"
        if mutation == "missing-close":
            del handler.body[0]
        elif mutation == "wrong-descriptor":
            handler.body[0].value.args[0] = ast.Name(id="reserve_fd", ctx=ast.Load())
        elif mutation == "leaked-tempfile":
            del handler.body[1]
        else:
            assert mutation is None

        storage = SimpleNamespace(Path=Path, os=os, tempfile=SimpleNamespace(mkstemp=mkstemp), reserve_fd=reserve_fd)
        write = _compile(helper, STORAGE, storage.__dict__)
        assert write.__globals__ is storage.__dict__
        original = _function(SOURCE, CASE)
        assertions = {ast.unparse(node.test): node.lineno for node in original.body if isinstance(node, ast.Assert)}
        body = _compile(
            original,
            SOURCE,
            {"Path": Path, "pytest": pytest, "SimpleNamespace": SimpleNamespace, "_storage_module": lambda: storage},
        )
        with pytest.MonkeyPatch.context() as tracker:
            tracker.setattr(os, "close", tracked_close)
            yield SimpleNamespace(body=body, assertions=assertions, target_fds=target_fds, owned=owned)
    finally:
        # Only descriptors not successfully released remain armed; no stale FD
        # number is probed or closed again, even when an intentional mutant fails.
        for fd in tuple(owned):
            raw_close(fd)
            owned.remove(fd)
        for path in paths:
            path.unlink(missing_ok=True)


def _fails_at(case, tmp_path: Path, expression: str) -> None:
    with pytest.MonkeyPatch.context() as monkeypatch:
        with pytest.raises(AssertionError) as failure:
            case.body(tmp_path, monkeypatch)
    traceback = failure.value.__traceback__
    while traceback.tb_next is not None:
        traceback = traceback.tb_next
    assert traceback.tb_frame.f_code is case.body.__code__
    assert traceback.tb_lineno == case.assertions[expression]


def test_actual_body_ignores_one_distinct_ordinary_close(tmp_path: Path) -> None:
    with _case(tmp_path) as case:
        with pytest.MonkeyPatch.context() as monkeypatch:
            case.body(tmp_path, monkeypatch)
        assert len(case.target_fds) == 1
        assert not case.owned


def test_actual_body_rejects_missing_owned_close(tmp_path: Path) -> None:
    with _case(tmp_path, "missing-close") as case:
        _fails_at(case, tmp_path, "len(closed_fds) == 1")


def test_actual_body_rejects_wrong_still_live_descriptor(tmp_path: Path) -> None:
    with _case(tmp_path, "wrong-descriptor") as case:
        _fails_at(case, tmp_path, "closed_fds == opened_fds")


def test_actual_body_rejects_leaked_tempfile(tmp_path: Path) -> None:
    with _case(tmp_path, "leaked-tempfile") as case:
        _fails_at(case, tmp_path, "list(tmp_path.glob(f'.{target_path.name}.*.tmp')) == []")
