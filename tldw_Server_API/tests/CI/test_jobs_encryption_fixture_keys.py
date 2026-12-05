"""Pure key/setup controls; no application, crypto SDK or database imports.

Only fixed, named checked-in AST bodies execute in inert owned namespaces. The
setup prefix stops at a constructor sentinel, so opaque probe results qualify
guard behavior only. Neither an AES implementation nor an installed module is
fabricated. Real encryption assertions remain the original Jobs tests' work.
"""

from __future__ import annotations

import ast
import base64
import binascii
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "tldw_Server_API/tests/Jobs/test_jobs_manager.py"
CRYPTO = ROOT / "tldw_Server_API/app/core/Security/crypto.py"
CASES = (
    "test_acquire_decrypts_payload",
    "test_rotate_encryption_keys_respects_filters_sqlite",
)


def _function(path: Path, name: str) -> ast.FunctionDef:
    matches = [
        node
        for node in ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    assert len(matches) == 1 and not matches[0].decorator_list
    return matches[0]


def _execute(nodes: list, path: Path, namespace: dict) -> None:
    namespace["__builtins__"] = {
        "AssertionError": AssertionError,
        "TypeError": TypeError,
        "ValueError": ValueError,
        "len": len,
    }
    body = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(body, str(path), "exec"), namespace)


def _keys(name: str) -> dict[str, str]:
    assert name in CASES
    wanted = {"key"} if name == CASES[0] else {"old_key", "new_key"}
    assignments = [
        node
        for node in _function(SOURCE, name).body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in wanted
    ]
    assert {node.targets[0].id for node in assignments} == wanted
    namespace = {"base64": base64}
    _execute(assignments, SOURCE, namespace)
    return {name: namespace[name] for name in wanted}


def _decoders():
    namespace = {
        "base64": base64,
        "binascii": binascii,
        "os": os,
        "logger": SimpleNamespace(error=lambda message: None),
    }
    catches = [
        node
        for node in ast.parse(CRYPTO.read_text(encoding="utf-8")).body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "_B64_DECODE_EXCEPTIONS"
    ]
    assert len(catches) == 1
    _execute(
        [catches[0], _function(CRYPTO, "_get_key_from_env_var"), _function(CRYPTO, "_decode_key_b64")],
        CRYPTO,
        namespace,
    )
    return namespace["_get_key_from_env_var"], namespace["_decode_key_b64"]


class _BeforeDatabase(Exception):
    """The selected setup reached its first database constructor."""


def _setup(name: str, *, available: bool, result=None, error: Exception | None = None):
    assert name in CASES
    original = _function(SOURCE, name)
    boundaries = [
        index
        for index, node in enumerate(original.body)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "JobManager"
    ]
    assert len(boundaries) == 1
    original.body = original.body[: boundaries[0] + 1]
    imports = [node for node in original.body if isinstance(node, ast.ImportFrom)]
    assert len(imports) == 1
    imported = ast.unparse(imports[0])
    assert imported in (
        "from tldw_Server_API.app.core.Security.crypto import encrypt_json_blob",
        "from tldw_Server_API.app.core.Security import crypto",
    )
    original.body.remove(imports[0])  # only this exact app import is projected
    probe_calls, constructor_calls = [], []
    database = object()

    def probe(payload):
        assert payload == {"probe": True}
        probe_calls.append(payload)
        if error is not None:
            raise error
        return result

    def before_database(path):
        assert path is database
        constructor_calls.append(path)
        raise _BeforeDatabase

    namespace = {
        "base64": base64,
        "pytest": pytest,
        "JobManager": before_database,
    }
    if imported == "from tldw_Server_API.app.core.Security import crypto":
        namespace["crypto"] = SimpleNamespace(_HAS_CRYPTO=available, encrypt_json_blob=probe)
    else:
        namespace["encrypt_json_blob"] = probe  # legacy binding for the genuine RED
    _execute([original], SOURCE, namespace)
    return SimpleNamespace(
        body=namespace[name],
        database=database,
        probe_calls=probe_calls,
        constructor_calls=constructor_calls,
    )


@pytest.mark.parametrize(
    "name,variable,expected",
    [(CASES[0], "key", b"A" * 32), (CASES[1], "old_key", b"A" * 32), (CASES[1], "new_key", b"B" * 32)],
)
def test_fixture_keys_pass_both_actual_strict_decoders(name, variable, expected, monkeypatch):
    environment, explicit = _decoders()
    key = _keys(name)[variable]
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", key)
    assert environment("WORKFLOWS_ARTIFACT_ENC_KEY") == expected
    assert explicit(key) == expected


def test_rotation_fixture_uses_distinct_decoded_keys():
    _, explicit = _decoders()
    keys = _keys(CASES[1])
    assert explicit(keys["old_key"]) != explicit(keys["new_key"])


@pytest.mark.parametrize("decoder", ["environment", "explicit"])
@pytest.mark.parametrize(
    "key", ["%%%", base64.b64encode(b"a" * 31).decode("ascii"), base64.b64encode(b"a" * 33).decode("ascii")]
)
def test_actual_strict_decoders_refuse_malformed_or_wrong_length_keys(decoder, key, monkeypatch):
    environment, explicit = _decoders()
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", key)
    actual = environment("WORKFLOWS_ARTIFACT_ENC_KEY") if decoder == "environment" else explicit(key)
    assert actual is None


@pytest.mark.parametrize("name", CASES)
def test_declared_unavailable_backend_skips_without_probing(name, monkeypatch):
    case = _setup(name, available=False)
    with pytest.raises(pytest.skip.Exception, match="Crypto backend unavailable; skipping encryption test"):
        case.body(case.database, monkeypatch)
    assert case.probe_calls == []
    assert case.constructor_calls == []


@pytest.mark.parametrize("name", CASES)
def test_available_backend_none_probe_fails_instead_of_skipping(name, monkeypatch):
    case = _setup(name, available=True)
    with pytest.raises(AssertionError, match="Encryption probe failed with a valid fixture key"):
        try:
            case.body(case.database, monkeypatch)
        except pytest.skip.Exception:
            pytest.fail("available backend probe returned None but setup skipped", pytrace=False)
    assert case.probe_calls == [{"probe": True}]
    assert case.constructor_calls == []


@pytest.mark.parametrize("name", CASES)
def test_available_backend_probe_exception_propagates_unchanged(name, monkeypatch):
    error = ValueError("owned probe failure")
    case = _setup(name, available=True, error=error)
    with pytest.raises(ValueError) as failure:
        case.body(case.database, monkeypatch)
    assert failure.value is error
    assert case.probe_calls == [{"probe": True}]
    assert case.constructor_calls == []


@pytest.mark.parametrize("name", CASES)
def test_opaque_positive_probe_reaches_only_constructor_sentinel(name, monkeypatch):
    case = _setup(name, available=True, result=object())
    with pytest.raises(_BeforeDatabase):
        case.body(case.database, monkeypatch)
    assert case.probe_calls == [{"probe": True}]
    assert case.constructor_calls == [case.database]


@pytest.mark.parametrize("name", CASES)
def test_setup_environment_changes_are_scoped(name, monkeypatch):
    names = ("JOBS_ENCRYPT_SECURE", "JOBS_ENCRYPT", "WORKFLOWS_ARTIFACT_ENC_KEY")
    for variable in names:
        monkeypatch.setenv(variable, "outer-owned-value")
    case = _setup(name, available=True, result=object())
    with pytest.MonkeyPatch.context() as scoped:
        with pytest.raises(_BeforeDatabase):
            case.body(case.database, scoped)
    assert all(os.getenv(variable) == "outer-owned-value" for variable in names)
