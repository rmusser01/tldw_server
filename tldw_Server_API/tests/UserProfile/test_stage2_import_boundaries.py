"""Executable Task17 architecture boundaries; no runtime imports or new scanner."""

from __future__ import annotations

import ast
import importlib.util
import textwrap
from collections import defaultdict

import pytest

from tldw_Server_API.tests.UserProfile import test_profile_write_boundaries as write_boundaries
from tldw_Server_API.tests.UserProfile.test_profile_write_boundaries import (
    APP_ROOT,
    REPO_ROOT,
    _assert_inventory,
    _assignment_targets,
    _nodes_in_scope_and_parents,
    _parse_operations,
    _qualified_scope,
    _query_arguments,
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


@pytest.mark.parametrize(
    ("owner_path", "owner_call", "poller_path", "poller"),
    [
        (
            "services/core_jobs_worker.py",
            "run_chatbooks_core_jobs_worker",
            "services/core_jobs_worker.py",
            "run_chatbooks_core_jobs_worker",
        ),
        (
            "services/chatbooks_jobs_worker.py",
            "poll_chatbooks",
            "core/Chatbooks/services/jobs_worker.py",
            "_run_chatbooks_jobs_worker",
        ),
    ],
)
def test_standalone_entrypoints_own_lifetime_and_pollers_are_passive(owner_path, owner_call, poller_path, poller):
    def awaits_name(scope, name):
        return any(
            isinstance(node, ast.Await)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == name
            for node in ast.walk(scope)
        )

    owner_tree = ast.parse((APP_ROOT / owner_path).read_text(encoding="utf-8"))
    owner_main = next(node for node in owner_tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "main")
    owner_scopes = [node for node in owner_main.body if isinstance(node, ast.AsyncWith)]
    assert len(owner_scopes) == 1
    scope = owner_scopes[0]
    assert isinstance(scope.items[0].context_expr, ast.Call)
    assert scope.items[0].context_expr.func.id == "standalone_profile_runtime"
    assert awaits_name(scope, owner_call)
    poller_tree = ast.parse((APP_ROOT / poller_path).read_text(encoding="utf-8"))
    functions = {node.name: node for node in poller_tree.body if isinstance(node, ast.AsyncFunctionDef)}
    passive = [functions[poller]]
    if owner_path != poller_path:
        module = "tldw_Server_API.app." + poller_path.removesuffix(".py").replace("/", ".")
        assert _import_identities(owner_tree.body, "tldw_Server_API.app.services")[owner_call] == f"{module}.main"
        assert awaits_name(functions["main"], poller)
        passive.append(functions["main"])

    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "require_initialized_profile_pipeline"
        for node in ast.walk(functions[poller])
    )
    passive_nodes = [node for entry in passive for node in ast.walk(entry)]
    imports = {alias.name for node in passive_nodes if isinstance(node, ast.ImportFrom) for alias in node.names}
    lifecycle_names = {
        "get_db_pool",
        "init_auth_services",
        "initialize_profile_pipeline",
        "standalone_profile_runtime",
    }
    assert not imports & lifecycle_names
    assert not any(
        isinstance(node, ast.Call)
        and (getattr(node.func, "id", None) or getattr(node.func, "attr", None)) in lifecycle_names
        for node in passive_nodes
    )
    composition_tree = ast.parse((APP_ROOT / "core/UserProfiles/pipeline/composition.py").read_text(encoding="utf-8"))
    assert not any(
        isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("tldw_Server_API.app.services")
        for node in ast.walk(composition_tree)
    )
    assert not any(
        isinstance(node, ast.AsyncFunctionDef) and node.name == "initialize_standalone_profile_pipeline"
        for node in composition_tree.body
    )


def _import_identities(nodes, package):
    identities = {}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                identities[alias.asname or alias.name.split(".")[0]] = (
                    alias.name if alias.asname else alias.name.split(".")[0]
                )
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = importlib.util.resolve_name("." * node.level + module, package)
            for alias in node.names:
                identities[alias.asname or alias.name] = f"{module}.{alias.name}"
    return identities


def _lexical_bindings(tree, grouped, parents, package):
    frames = {}
    for scope, nodes in grouped.items():
        frame = defaultdict(list)
        for name, identity in _import_identities(nodes, package).items():
            frame[name].append(identity)
        for node in nodes:
            for name, value in _assignment_targets(node):
                frame[name].append(value)
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = scope.args
            for arg in args.posonlyargs + args.args + args.kwonlyargs + [args.vararg, args.kwarg]:
                if arg is not None:
                    frame.setdefault(arg.arg, [])
        frames[scope] = frame
    for node, parent in parents.items():
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            while not isinstance(parent, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                parent = parents[parent]
            if parent in frames:
                frames[parent].setdefault(node.name, [])
    chains = {}
    for scope in grouped:
        chain = []
        current = scope
        while current is not None:
            if current is tree or isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
                chain.append(frames[current])
            current = parents.get(current)
        chains[scope] = tuple(chain)
    return chains


def _resolve_names(expression, bindings, seen=frozenset()):
    """Follow only dotted identities and ordinary assignment aliases, cycle-safe."""
    if isinstance(expression, ast.Attribute):
        return {f"{base}.{expression.attr}" for base in _resolve_names(expression.value, bindings, seen)}
    if not isinstance(expression, ast.Name):
        return set()
    name = expression.id
    for index, frame in enumerate(bindings):
        if name not in frame:
            continue
        key = (id(frame), name)
        if key in seen:
            return set()
        resolved = set()
        for value in frame[name]:
            if isinstance(value, str):
                resolved.add(value)
            else:
                # Captured aliases retain their defining scope, not the caller's shadows.
                resolved.update(_resolve_names(value, bindings[index:], seen | {key}))
        return resolved or {name}
    return {name}


def _boundary_errors(source: str, path: str) -> list[str]:
    tree = ast.parse(source, filename=path)
    grouped, parents = _nodes_in_scope_and_parents(tree)
    errors = []
    package = path.removesuffix(".py").replace("/", ".").rpartition(".")[0]
    bindings = _lexical_bindings(tree, grouped, parents, package)
    facade_classes = [
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "UserProfileUpdateService"
    ]

    def bulk_owner(node):
        if (path, _qualified_scope(node, parents)) == (BULK, "bulk_update_user_profiles"):
            return True
        if path != FACADE or len(facade_classes) != 1:
            return False
        current = node
        while current is not None:
            if current is facade_classes[0]:
                return True
            current = parents.get(current)
        return False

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
            if not bulk_owner(node):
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
        if name == "UserProfileUpdateService":
            if not bulk_owner(node) or (
                isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node not in facade_classes
            ):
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
            if isinstance(node, (ast.Name, ast.Attribute)):
                for identity in _resolve_names(node, bindings[scope]):
                    module, _, name = identity.rpartition(".")
                    if module:
                        # Importing the live read-contract module is valid; its members are checked.
                        if identity != ROOT + ".contracts":
                            check_import(node, module, name)
                        if identity in REMOVED_MODULES:
                            fail(node, "obsolete flat module alias")
            if not isinstance(node, ast.Call):
                continue
            called_names = {identity.rsplit(".", 1)[-1] for identity in _resolve_names(node.func, bindings[scope])}
            if called_names & {"__import__", "import_module"} and node.args:
                for module in _resolve_strings(node.args[0], assignments, module_assignments):
                    if module.startswith("."):
                        packages = (
                            _resolve_strings(node.args[1], assignments, module_assignments)
                            if len(node.args) > 1
                            else {package}
                        )
                        for import_package in packages:
                            check_import(node, importlib.util.resolve_name(module, import_package))
                        continue
                    check_import(node, module)
            if called_names & {"getattr", "__getattribute__"}:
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
            if not isinstance(node, ast.Call):
                continue
            called_names = {identity.rsplit(".", 1)[-1] for identity in _resolve_names(node.func, bindings[scope])}
            if not called_names & {"execute", "executescript", "executemany", "execute_many"}:
                continue
            for query in _query_arguments(node, call_name="execute"):
                for sql in _resolve_strings(query, assignments, module_assignments):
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
    package = path.removesuffix(".py").replace("/", ".").rpartition(".")[0] or ROOT + ".pipeline"
    bindings = _lexical_bindings(tree, grouped, parents, package)
    for node in ast.walk(tree):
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
            names = {identity.rsplit(".", 1)[-1] for identity in _resolve_names(node.func, bindings[scope])}
            if "_observe_failure" in names:
                values = _resolve_strings(node.args[1], assignments, assignments)
                if not values or not values <= PHASES:
                    errors.append("unbounded observation phase")
            label_args = [kw.value for kw in node.keywords if kw.arg == "labels"]
            if "record" in names:
                labels = node.args[2] if len(node.args) == 3 else None
            elif names & {"increment", "observe", "labels", "MetricDefinition"} and label_args:
                labels = label_args[0]
                scope_name = _qualified_scope(scope, parents)
                if path == DOMAIN + "pipeline/composition.py":
                    if (
                        scope_name == "_production_observer.observe"
                        and isinstance(labels, ast.Name)
                        and labels.id == "labels"
                    ):
                        continue  # Exact sink forwarding; emission sites are checked below.
                    if "MetricDefinition" in names and isinstance(labels, ast.Name) and labels.id == "labels":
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
            elif "labels" in names:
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


@pytest.mark.parametrize(
    "source",
    [
        "async def single_update(pool):\n    return UserProfileUpdateService(pool)",
        "def UserProfileUpdateService(pool): return pool",
        "class Other:\n    def UserProfileUpdateService(self): pass",
        "def single_update():\n    class UserProfileUpdateService: pass",
        "class UserProfileUpdateService:\n    class UserProfileUpdateService: pass",
    ],
)
def test_review_i1_facade_same_file_negative_controls(source):
    assert _boundary_errors(source, FACADE), source


def test_review_i1_facade_class_owned_positive_control():
    source = (
        "class UserProfileUpdateService:\n"
        "    @classmethod\n"
        "    def build(cls, pool): return UserProfileUpdateService(pool)\n"
    )
    assert _boundary_errors(source, FACADE) == []
    assert _boundary_errors((REPO_ROOT / FACADE).read_text(), FACADE) == []


@pytest.mark.parametrize(
    "source",
    [
        "from . import contracts as old\ncommand = old.ProfileUpdateCommand",
        "from importlib import import_module\nload = import_module\nload('" + ROOT + ".planner')",
        "import importlib as modules\nload = modules.import_module\nload('.effects', '" + ROOT + "')",
        "from tldw_Server_API import app as application\ntransport = application.api",
        "from tldw_Server_API.app.core import UserProfiles as profiles\nold = profiles.contracts\nC = old.ProfileUpdateCommand",
        "from . import update_service as facade\nBulk = facade.UserProfileUpdateService",
        "from importlib import import_module as module_loader\n"
        "def update():\n    load = module_loader\n    again = load\n    again('" + ROOT + ".command_service')",
    ],
)
def test_review_i2_qualified_assignment_import_negative_controls(source):
    assert _boundary_errors(source, DOMAIN + "probe.py"), source


@pytest.mark.parametrize(
    "source",
    [
        "from . import contracts as read\nRequest = read.ProfileReadRequest\nMode = read.ProfileContractMode",
        "from .pipeline import contracts as typed\nCommand = typed.ProfileUpdateCommand",
        "import importlib as modules\nload = modules.import_module\nload('" + ROOT + ".pipeline.planner')",
        "left = right\nright = left",
    ],
)
def test_review_i2_live_import_positive_controls(source):
    assert _boundary_errors(source, DOMAIN + "probe.py") == []


@pytest.mark.parametrize(
    "relative_path",
    [
        "core/AuthNZ/membership_writer.py",
        "core/AuthNZ/repos/orgs_teams_repo.py",
        "core/AuthNZ/federation/provisioning_service.py",
        "services/registration_service.py",
        "services/org_invite_service.py",
        "api/v1/endpoints/admin/admin_tenant_provisioning.py",
        "core/AuthNZ/tenant_provisioning.py",
    ],
)
@pytest.mark.parametrize(
    "source",
    [
        "from " + ROOT + ".pipeline import contracts as typed",
        "from tldw_Server_API.app.core import UserProfiles as profiles\nunit = profiles.pipeline.contracts",
        "import " + ROOT + ".pipeline as pipeline\nlayer = pipeline\nunit = layer.effects",
        "from importlib import import_module\nload = import_module\nload('" + ROOT + ".pipeline.executor')",
        "def outer():\n    from importlib import import_module as load\n"
        "    def inner():\n        load('" + ROOT + ".pipeline.planner')",
        "def outer():\n    from importlib import import_module as load\n    captured = load\n"
        "    def inner(load):\n        captured('" + ROOT + ".pipeline.planner')",
    ],
)
def test_review_i2_actual_cold_import_negative_controls(monkeypatch, relative_path, source):
    path = APP_ROOT / relative_path
    original_read_text = type(path).read_text

    def controlled_read_text(candidate, *args, **kwargs):
        if candidate == path:
            return source
        return original_read_text(candidate, *args, **kwargs)

    monkeypatch.setattr(type(path), "read_text", controlled_read_text)
    with pytest.raises(AssertionError, match="Work Package 3 imports leaked into Task 8") as error:
        write_boundaries.test_task8_membership_paths_do_not_import_work_package3_pipeline()
    assert path.relative_to(REPO_ROOT).as_posix() in str(error.value)


@pytest.mark.parametrize("table", ["user_rate_limits", "user_rate_limit_config_generations"])
@pytest.mark.parametrize(
    "body",
    [
        "await conn.execute(query=SQL)",
        "await conn.execute(sql=SQL)",
        "await conn.execute(statement=SQL)",
        "write = conn.execute\nawait write(SQL)",
        "write = conn.execute\nagain = write\nawait again(query=SQL)",
        "write = conn.executemany\nawait write(sql=SQL)",
        "write = conn.execute_many\nawait write(statement=SQL)",
        "write = conn.executescript\nawait write(SQL)",
    ],
)
def test_review_i3_config_execute_negative_controls(table, body):
    sql = {
        "user_rate_limits": "UPDATE user_rate_limits SET tier=?",
        "user_rate_limit_config_generations": "DELETE FROM user_rate_limit_config_generations",
    }[table]
    source = "async def update(conn):\n" + textwrap.indent(body.replace("SQL", repr(sql)), "    ")
    assert any("unapproved evaluations config DML" in error for error in _boundary_errors(source, DOMAIN + "probe.py"))


@pytest.mark.parametrize("path, owner", sorted(CONFIG_WRITERS))
def test_review_i3_config_exact_owner_positive_controls(path, owner):
    method = owner.rsplit(".", 1)[-1]
    body = "    write = conn.execute\n    await write(query='DELETE FROM user_rate_limit_config_generations')"
    source = "async def " + method + "(conn):\n" + body
    if "." in owner:
        source = "class " + owner.split(".")[0] + ":\n" + textwrap.indent(source, "    ")
    assert _boundary_errors(source, path) == []
    assert _boundary_errors(source.replace("def " + method, "def unapproved"), path)


@pytest.mark.parametrize(
    "source",
    [
        "emit = record\nemit(sink, 'profile_rollback_total', {'user_id': str(user_id)})",
        "emit = registry.increment\nemit('profile_rollback_total', labels={'user_id': str(user_id)})",
        "from .effects import record as helper\nemit = helper\n"
        "def update():\n    again = emit\n    again(sink, 'profile_rollback_total', {'code': str(error)})",
        "emit = registry.observe\nagain = emit\nagain('profile_effect_total', labels={'effect': command.value})",
        "emit = counter.labels\nemit(user_id=str(user_id))",
    ],
)
def test_review_i4_metric_assignment_negative_controls(source):
    assert _metric_errors(source), source


@pytest.mark.parametrize(
    "source",
    [
        "emit = record\nemit(sink, 'profile_rollback_total', {'phase': 'body'})",
        "emit = registry.increment\nemit('profile_rollback_total', labels={'phase': 'commit'})",
    ],
)
def test_review_i4_metric_assignment_positive_controls(source):
    assert _metric_errors(source) == []


@pytest.mark.parametrize(
    "source",
    [
        "def outer():\n"
        "    from importlib import import_module as load\n"
        "    def inner():\n"
        "        load('tldw_Server_API.app.core.UserProfiles.planner')",
        "def outer():\n    from importlib import import_module as loader\n    load = loader\n"
        "    def inner():\n        load('" + ROOT + ".planner')",
        "def outer():\n    from importlib import import_module as load\n    captured = load\n"
        "    def inner(load):\n        captured('" + ROOT + ".planner')",
        "def outer():\n    import importlib as modules\n"
        "    def middle():\n        load = modules.import_module\n"
        "        def inner():\n            load('" + ROOT + ".planner')",
    ],
)
def test_round2_import_closure_regressions(source):
    errors = _boundary_errors(source, DOMAIN + "probe.py")
    assert any("outer." in error and "obsolete flat module" in error for error in errors), errors


@pytest.mark.parametrize(
    "source",
    [
        "def outer():\n"
        "    from .effects import record as emit\n"
        "    def inner():\n"
        "        emit(sink, 'profile_rollback_total', {'user_id': str(user_id)})",
        "def outer():\n    from .effects import record as helper\n    emit = helper\n"
        "    def inner():\n        emit(sink, 'profile_rollback_total', {'user_id': str(user_id)})",
        "def outer():\n    from .effects import record as emit\n    captured = emit\n"
        "    def inner(emit):\n        captured(sink, 'profile_rollback_total', {'user_id': str(user_id)})",
        "def outer():\n    emit = registry.increment\n"
        "    def middle():\n        again = emit\n"
        "        def inner():\n            again('profile_rollback_total', labels={'user_id': str(user_id)})",
    ],
)
def test_round2_metric_closure_regressions(source):
    assert "unbounded metric label user_id" in _metric_errors(source)


@pytest.mark.parametrize(
    "source",
    [
        "def outer():\n    from importlib import import_module as load\n"
        "    def inner():\n        load('" + ROOT + ".pipeline.planner')",
        "from importlib import import_module as load\n"
        "def outer():\n    def inner(load):\n        load('" + ROOT + ".planner')",
        "def outer():\n    from importlib import import_module as load\n"
        "    def inner():\n        load = callback\n        load('" + ROOT + ".planner')",
        "from importlib import import_module as load\n"
        "def outer():\n    def load(value): pass\n"
        "    def inner():\n        load('" + ROOT + ".planner')",
    ],
)
def test_round2_import_lexical_positive_controls(source):
    assert _boundary_errors(source, DOMAIN + "probe.py") == []


@pytest.mark.parametrize(
    "source",
    [
        "def outer():\n    from .effects import record as emit\n"
        "    def inner():\n        emit(sink, 'profile_rollback_total', {'phase': 'body'})",
        "from .effects import record as emit\n"
        "def outer():\n    def inner(emit):\n        emit(sink, 'profile_rollback_total', {'user_id': str(user_id)})",
        "def outer():\n    from .effects import record as emit\n"
        "    def inner():\n        emit = callback\n        emit(sink, 'profile_rollback_total', {'user_id': str(user_id)})",
        "from .effects import record as emit\n"
        "def outer():\n    def emit(*args): pass\n"
        "    def inner():\n        emit(sink, 'profile_rollback_total', {'user_id': str(user_id)})",
    ],
)
def test_round2_metric_lexical_positive_controls(source):
    assert _metric_errors(source) == []
