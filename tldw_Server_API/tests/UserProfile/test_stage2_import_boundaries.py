"""Executable Task17 architecture boundaries; no runtime imports or new scanner."""

from __future__ import annotations

import ast
import importlib.util
import textwrap
from collections import defaultdict

import pytest

from tldw_Server_API.tests.UserProfile.test_profile_write_boundaries import (
    APP_ROOT,
    REPO_ROOT,
    _assert_inventory,
    _assignment_targets,
    _nodes_in_scope_and_parents,
    _parse_operations,
    _qualified_scope,
    _resolve_strings,
    _scan_python_source,
)

ROOT = "tldw_Server_API.app.core.UserProfiles"
DOMAIN = "tldw_Server_API/app/core/UserProfiles/"
BULK = "tldw_Server_API/app/services/admin_profiles_service.py"
FACADE = DOMAIN + "update_service.py"
REMOVED_MODULES = frozenset(f"{ROOT}.{name}" for name in ("command_service", "planner", "effects"))
REMOVED_NAMES = frozenset({"apply_with_connection", "PreparedProfileUpdate", "LegacyProfileCommandResult"})
READ_NAMES = frozenset({"ProfileReadRequest", "ProfileContractMode"})
CONFIG_WRITERS = frozenset(
    {
        ("tldw_Server_API/app/core/Evaluations/rate_limit_config_repo.py", "RateLimitConfigRepository.reserve"),
        ("tldw_Server_API/app/core/Evaluations/rate_limit_config_repo.py", "RateLimitConfigRepository.apply"),
        (
            "tldw_Server_API/app/core/DB_Management/evaluation_rate_limit_config_schema.py",
            "provision_config_generations",
        ),
    }
)
PHASES = frozenset({"precheck", "planning", "entry", "body", "commit"})
LABEL_VALUES = {
    "phase": PHASES,
    "effect": frozenset({"set_evaluation_limits", "invalidate_storage_quota_cache"}),
}


def _boundary_errors(source: str, path: str) -> list[str]:
    tree = ast.parse(source, filename=path)
    grouped, parents = _nodes_in_scope_and_parents(tree)
    errors = []
    package = path.removesuffix(".py").replace("/", ".").rpartition(".")[0]
    importers = {"__import__", "import_module"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in {"importlib", "builtins"}:
            importers.update(alias.asname or alias.name for alias in node.names if alias.name in importers)

    def fail(node, reason):
        errors.append(f"{path}:{node.lineno} {_qualified_scope(node, parents)}: {reason}")

    def check_import(node, module, name=None):
        if name in REMOVED_NAMES or f"{module}.{name}" in REMOVED_MODULES:
            fail(node, "obsolete single-update import")
        imported_path = f"{module}.{name}" if name is not None else module
        if path.startswith(DOMAIN) and (
            module == "fastapi" or imported_path.startswith(("fastapi.", "tldw_Server_API.app.api"))
        ):
            fail(node, "domain framework import")
        if module in REMOVED_MODULES:
            fail(node, "obsolete flat module")
        if module == ROOT + ".contracts" and name not in READ_NAMES:
            fail(node, "obsolete flat update contract")
        if module == ROOT + ".update_service" and name not in {
            "ProfileUpdateScope",
            "UpdateResult",
            "_validate_value",
            "_can_edit",
        }:
            if (path, _qualified_scope(node, parents)) != (BULK, "bulk_update_user_profiles"):
                fail(node, "bulk facade outside exact bulk function")

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = importlib.util.resolve_name("." * node.level + module, package)
            for alias in node.names:
                check_import(node, module, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                check_import(node, alias.name)
        name = getattr(node, "id", None) or getattr(node, "attr", None)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            name = node.name
        if name in REMOVED_NAMES:
            fail(node, "obsolete single-update contract")
        if name == "UserProfileUpdateService" and path != FACADE:
            if (path, _qualified_scope(node, parents)) != (BULK, "bulk_update_user_profiles"):
                fail(node, "bulk facade outside exact bulk function")
    module_assignments = defaultdict(list)
    for node in grouped.get(tree, []):
        for name, value in _assignment_targets(node):
            module_assignments[name].append(value)
    for scope, nodes in grouped.items():
        assignments = defaultdict(list)
        for node in nodes:
            for name, value in _assignment_targets(node):
                assignments[name].append(value)
        for node in nodes:
            if not isinstance(node, ast.Call):
                continue
            called = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if called in importers and node.args:
                for module in _resolve_strings(node.args[0], assignments, module_assignments):
                    if module.startswith("."):
                        module = importlib.util.resolve_name(module, package)
                    check_import(node, module)
            if called in {"getattr", "__getattribute__"}:
                for arg in node.args:
                    if _resolve_strings(arg, assignments, module_assignments) & (
                        REMOVED_NAMES | {"UserProfileUpdateService"}
                    ):
                        fail(node, "indirect transitional contract")
        if path.startswith(DOMAIN) and isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            positional = scope.args.posonlyargs + scope.args.args
            required = positional[: len(positional) - len(scope.args.defaults)]
            required += [arg for arg, default in zip(scope.args.kwonlyargs, scope.args.kw_defaults) if default is None]
            if any(arg.arg in {"conn", "db_conn", "connection"} for arg in required):
                for node in nodes:
                    if isinstance(node, ast.Attribute) and node.attr in {
                        "acquire",
                        "transaction",
                        "get_connection",
                        "connect",
                    }:
                        fail(node, "connection-aware method references pool acquisition")
                    elif isinstance(node, ast.Call):
                        called = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
                        if called in {"acquire", "transaction", "get_connection", "get_db_pool", "connect"}:
                            fail(node, "connection-aware method acquires connection")
        # Reuse the write gate's SQL resolver, including static aliases/scripts.
        for node in nodes:
            if not isinstance(node, ast.Call) or not node.args:
                continue
            if getattr(node.func, "attr", "") not in {"execute", "executescript", "executemany", "execute_many"}:
                continue
            for sql in _resolve_strings(node.args[0], assignments, module_assignments):
                for _, table, _ in _parse_operations(sql, is_script=True):
                    if table in {"user_rate_limits", "user_rate_limit_config_generations"}:
                        if (path, _qualified_scope(scope, parents)) not in CONFIG_WRITERS:
                            fail(node, "unapproved evaluations config DML")
    return errors


def _metric_errors(source: str, path: str = "") -> list[str]:
    """Only closed labels may reach the pipeline's observation sink."""
    tree = ast.parse(source)
    grouped, parents = _nodes_in_scope_and_parents(tree)
    errors = []
    record_names = {"record"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            record_names.update(alias.asname or alias.name for alias in node.names if alias.name == "record")
        for name, value in _assignment_targets(node):
            if name == "phase":
                values = _resolve_strings(value, {}, {})
                if not values or not values <= PHASES:
                    errors.append("unbounded phase assignment")
    for scope, nodes in grouped.items():
        assignments = defaultdict(list)
        for node in nodes:
            for name, value in _assignment_targets(node):
                assignments[name].append(value)
        for node in nodes:
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name == "_observe_failure":
                values = _resolve_strings(node.args[1], assignments, assignments)
                if not values or not values <= PHASES:
                    errors.append("unbounded observation phase")
            label_args = [kw.value for kw in node.keywords if kw.arg == "labels"]
            if name in record_names:
                labels = node.args[2] if len(node.args) == 3 else None
            elif name in {"increment", "observe", "labels", "MetricDefinition"} and label_args:
                labels = label_args[0]
                scope_name = _qualified_scope(scope, parents)
                if path == DOMAIN + "pipeline/composition.py":
                    if (
                        scope_name == "_production_observer.observe"
                        and isinstance(labels, ast.Name)
                        and labels.id == "labels"
                    ):
                        continue  # Exact sink forwarding; emission sites are checked below.
                    if name == "MetricDefinition" and isinstance(labels, ast.Name) and labels.id == "labels":
                        definitions = assignments.get("definitions", [])
                        if (
                            len(definitions) == 1
                            and isinstance(definitions[0], ast.Dict)
                            and all(
                                isinstance(value, ast.List)
                                and all(
                                    isinstance(item, ast.Constant) and item.value in {"code", "phase", "effect"}
                                    for item in value.elts
                                )
                                for value in definitions[0].values
                            )
                        ):
                            continue
            elif name == "labels":
                labels = ast.Dict(
                    keys=[ast.Constant(kw.arg) for kw in node.keywords], values=[kw.value for kw in node.keywords]
                )
            else:
                continue
            if not isinstance(labels, ast.Dict):
                errors.append("dynamic metric labels")
                continue
            for key, value in zip(labels.keys, labels.values):
                label = key.value if isinstance(key, ast.Constant) else None
                values = _resolve_strings(value, assignments, assignments)
                bounded = bool(values) and values <= LABEL_VALUES.get(label, frozenset())
                if label == "phase" and isinstance(value, ast.Name) and value.id == "phase":
                    bounded = getattr(scope, "name", "") == "_observe_failure"
                if label == "code":
                    candidates = assignments.get(value.id, []) if isinstance(value, ast.Name) else [value]
                    bounded = bool(candidates) and all(
                        isinstance(item, ast.Attribute)
                        and item.attr == "value"
                        and isinstance(item.value, ast.Attribute)
                        and item.value.attr == "failure_code"
                        and isinstance(item.value.value, ast.Name)
                        and item.value.value.id in {"result", "plan"}
                        for item in candidates
                    )
                if not bounded:
                    errors.append(f"unbounded metric label {label}")
    return errors


def test_runtime_import_connection_and_config_boundaries():
    errors = []
    for path in sorted(APP_ROOT.rglob("*.py")):
        errors.extend(_boundary_errors(path.read_text(encoding="utf-8"), path.relative_to(REPO_ROOT).as_posix()))
    assert not errors, "\n".join(errors)


def test_only_read_contracts_remain_in_flat_contracts():
    tree = ast.parse((REPO_ROOT / DOMAIN / "contracts.py").read_text())
    assert {node.name for node in tree.body if isinstance(node, ast.ClassDef)} == READ_NAMES
    assert not any((REPO_ROOT / DOMAIN / f"{name}.py").exists() for name in ("command_service", "planner", "effects"))


def test_no_tests_import_removed_runtime_contracts():
    errors = []
    for path in sorted((REPO_ROOT / "tldw_Server_API/tests").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for alias in node.names:
                    if (
                        module in REMOVED_MODULES
                        or f"{module}.{alias.name}" in REMOVED_MODULES
                        or (module == ROOT + ".contracts" and alias.name not in READ_NAMES)
                        or (module == ROOT + ".response_mappers" and alias.name in REMOVED_NAMES)
                    ):
                        errors.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert not errors, "Obsolete test imports: " + ", ".join(errors)


def test_pipeline_metrics_have_closed_labels():
    errors = []
    for path in sorted((REPO_ROOT / DOMAIN / "pipeline").glob("*.py")):
        errors.extend(
            f"{path.name}: {error}"
            for error in _metric_errors(path.read_text(), path.relative_to(REPO_ROOT).as_posix())
        )
    assert not errors, "\n".join(errors)


@pytest.mark.parametrize(
    "source",
    [
        "from fastapi import status as codes",
        "from tldw_Server_API.app.api.v1 import schemas",
        "from tldw_Server_API.app import api as transport",
        "from .command_service import ProfileCommandService as C",
        "from tldw_Server_API.app.core.UserProfiles import planner as old",
        "from .response_mappers import LegacyProfileCommandResult as Old",
        "from .contracts import ProfileUpdateCommand as C",
        "from .update_service import UserProfileUpdateService as C",
        "import tldw_Server_API.app.core.UserProfiles.update_service as facade",
        "from importlib import import_module as load\nm = load('tldw_Server_API.app.core.UserProfiles.' + 'planner')",
        "def update(service):\n    return service.apply_with_connection()",
        "def update(service):\n    return getattr(service, 'PreparedProfileUpdate')",
        "class LegacyProfileCommandResult: pass",
        "async def update(conn, pool):\n    async with pool.acquire() as second: pass",
        "async def update(conn, pool):\n    take = pool.acquire\n    async with take() as second: pass",
        "async def update(*, db_conn, pool):\n    async with pool.transaction() as second: pass",
        "async def update(conn):\n    sql = 'UPDATE user_rate_limits SET tier=?'\n    conn.execute(sql)",
        "async def update(conn):\n    conn.executescript('DELETE FROM user_rate_limit_config_generations;')",
    ],
)
def test_boundary_negative_controls(source):
    errors = _boundary_errors(source, DOMAIN + "probe.py")
    assert errors, source


def test_bulk_exception_is_function_and_path_exact():
    source = "from tldw_Server_API.app.core.UserProfiles.update_service import UserProfileUpdateService as Bulk"
    assert _boundary_errors(source, BULK)
    nested = "async def bulk_update_user_profiles():\n" + textwrap.indent(source, "    ")
    assert _boundary_errors(nested, BULK) == []
    assert _boundary_errors(nested.replace("bulk_update_user_profiles", "update_user_profile"), BULK)
    assert _boundary_errors(nested, BULK.replace("admin_profiles", "other"))


@pytest.mark.parametrize(
    "source",
    [
        "record(sink, 'profile_rollback_total', {'user_id': '123'})",
        "record(sink, 'profile_rollback_total', {'code': str(error)})",
        "record(sink, 'profile_rollback_total', labels)",
        "record(sink, 'profile_rollback_total', {'effect': command.value})",
        "from .effects import record as emit\nemit(sink, 'profile_rollback_total', {'code': command.key})",
        "registry.increment('profile_rollback_total', labels={'user_id': str(user_id)})",
        "counter.labels(user_id=str(user_id))",
        "subject._observe_failure(result, command.key)",
        "def f():\n    phase = user_id\n    record(sink, 'profile_rollback_total', {'phase': phase})",
    ],
)
def test_metric_negative_controls(source):
    assert _metric_errors(source)


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE users SET email=? WHERE id=?",
        "INSERT INTO team_members (team_id, user_id, role) VALUES (?, ?, ?)",
        "DELETE FROM org_members WHERE user_id=?",
    ],
)
def test_caller_direct_sql_negative_controls(sql):
    path = REPO_ROOT / "tldw_Server_API/app/services/unapproved_profile_caller.py"
    writes = _scan_python_source(
        path=path, source=f"async def update(conn):\n    await conn.execute({sql!r})", repo_root=REPO_ROOT
    )
    with pytest.raises(AssertionError, match="unapproved_profile_caller.py.*update"):
        _assert_inventory(label="Unapproved caller", observed=writes, expected=())
