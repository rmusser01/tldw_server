"""Ratchet: the CharactersRAGDB surface does not grow (TASK-13950.8).

CharactersRAGDB (core/DB_Management/ChaChaNotes_DB.py) is a ~46,000-line class that the
chacha/ store extraction is meant to shrink. Three counts are frozen in
charactersragdb_surface_baseline.json, each a ceiling ``{"count": int, "reason": ...}``:

  * methods: ``def``s anywhere in the class body (including inside ``if``/``try``
    blocks, excluding the typing-only stubs under ``if TYPE_CHECKING:``), plus every
    other binding onto the class from module code in ChaChaNotes_DB.py
    (``CharactersRAGDB.x = f`` or ``setattr(CharactersRAGDB, ...)`` with a value that is
    not a delegation).
  * delegated_methods: bindings onto the class whose value is a ``_delegate_store_method``
    call, directly or through a module-level wrapper that returns one (for example
    ``_delegate_conversation_store_method``). A binding inside a ``for`` loop over a
    literal tuple or list counts once per element.
  * private_member_reaches: in every module under core/DB_Management/chacha/, an
    attribute ``_x`` (single leading underscore, not a dunder) read, written or deleted
    on the db object, where the db object is a name ``db`` or ``ctx`` or any attribute
    named ``db``, ``_db``, ``ctx`` or ``_ctx`` (R14: ``self._ctx.db._x`` must not hide a reach); plus
    ``getattr``/``setattr``/``hasattr``/``delattr`` on the db object with a literal ``"_x"``;
    plus, in a store class whose ``__getattr__`` forwards to ``self._db``, every
    ``self._x`` the class does not define itself (a ``def``, a class attribute or a
    ``self._x = ...`` assignment), since that lookup lands on the db.

The counter fails closed: a ``_delegate_store_method`` call it cannot attribute to a
binding, or a binding in a loop it cannot size, raises instead of being skipped. So does
any module other than ChaChaNotes_DB.py that binds an attribute onto the class (by name,
import alias or ``ChaChaNotes_DB.CharactersRAGDB``; assignment, ``del``, ``setattr`` or
``delattr``) or references ``_delegate_store_method`` at all. Only modules whose source
mentions either name are walked.

Known limits: a class-body alias (``get_all = list_all``) is not counted as a method, and
the private-reach matcher keys on those names, so an alias with any
other name (``d = self._ctx.db; d._x``) is not counted.

Growth fails: move the method into its chacha/ store and call the store, or use the
db's public API instead of a private member. If growth is unavoidable, raise the count
with a "reason" (reviewed in the PR; see _ceilings.py). A count below its ceiling passes;
lock the gain in with
``python -m tldw_Server_API.tests.lint.test_charactersragdb_surface_ratchet --tighten``.
A failing count is followed by where it comes from: per chacha/ file for reaches (the
``__getattr__``-forwarded channel listed apart), per store for delegations, and class body
vs module-level bindings for methods.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterable, Iterator
from functools import cache
from pathlib import Path
from typing import TypeGuard

import pytest

from tldw_Server_API.tests.lint import _ceilings
from tldw_Server_API.tests.lint._ast_cache import REPO_ROOT, parse_tree

pytestmark = pytest.mark.unit

CLASS = "CharactersRAGDB"
DELEGATE = "_delegate_store_method"
DB_MODULE = Path("core/DB_Management/ChaChaNotes_DB.py")
STORE_DIR = Path("core/DB_Management/chacha")
TYPE_CHECKING = frozenset({"TYPE_CHECKING", "typing.TYPE_CHECKING"})

SURFACE = _ceilings.Ratchet(
    baseline=Path(__file__).resolve().with_name("charactersragdb_surface_baseline.json"),
    command="python -m tldw_Server_API.tests.lint.test_charactersragdb_surface_ratchet",
    fix=(
        "Put new persistence code in its chacha/ store and call the store; reach the db "
        "through its public API, not a private member."
    ),
    stale="The baseline lists a count this ratchet no longer measures.",
)


# --- The counter --------------------------------------------------------------------------------


def _blocks(statement: ast.stmt) -> Iterator[list[ast.stmt]]:
    """The statement lists nested directly in a compound statement."""
    for field in ("body", "orelse", "finalbody"):
        yield getattr(statement, field, [])
    for part in [*getattr(statement, "handlers", []), *getattr(statement, "cases", [])]:
        yield part.body


def _is_call_to(node: ast.AST | None, names: Iterable[str]) -> TypeGuard[ast.Call]:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names


def _is_class(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id == CLASS


def _the_class(tree: ast.Module) -> ast.ClassDef:
    found = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == CLASS]
    if len(found) != 1:
        raise ValueError(f"expected one class {CLASS} in {DB_MODULE}, found {len(found)}")
    return found[0]


def _class_body_defs(statements: list[ast.stmt]) -> int:
    count = 0
    for statement in statements:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            count += 1
        elif isinstance(statement, ast.If) and ast.unparse(statement.test) in TYPE_CHECKING:
            count += _class_body_defs(statement.orelse)  # the body is typing-only stubs
        elif not isinstance(statement, ast.ClassDef):
            count += sum(_class_body_defs(block) for block in _blocks(statement))
    return count


def _bound_value(statement: ast.stmt) -> ast.expr | None:
    """The value ``statement`` binds onto the class: ``C.x = v``, ``C.x: T = v`` or ``setattr(C, name, v)``."""
    if isinstance(statement, ast.Assign) and any(
        isinstance(target, ast.Attribute) and _is_class(target.value) for target in statement.targets
    ):
        return statement.value
    if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Attribute):
        return statement.value if _is_class(statement.target.value) else None
    call = statement.value if isinstance(statement, ast.Expr) else None
    if _is_call_to(call, {"setattr"}) and len(call.args) == 3 and _is_class(call.args[0]):
        return call.args[2]
    return None


def _store_of(call: ast.Call, wrappers: dict[str, str]) -> str:
    """The store a delegate call forwards to: its literal first argument, or the wrapper's store."""
    name = call.func.id if isinstance(call.func, ast.Name) else ""
    first = call.args[0] if call.args else None
    if name == DELEGATE and isinstance(first, ast.Constant) and isinstance(first.value, str):
        return first.value
    return wrappers.get(name, name)


def _bound_names(statement: ast.stmt, loops: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    """The attribute name(s) ``statement`` binds onto the class; a loop variable gives its elements."""
    if isinstance(statement, ast.Assign):
        return tuple(t.attr for t in statement.targets if isinstance(t, ast.Attribute) and _is_class(t.value))
    if isinstance(statement, ast.AnnAssign):
        return (statement.target.attr,)  # type: ignore[union-attr]  # _bound_value checked its shape
    name = statement.value.args[1]  # type: ignore[attr-defined]  # a setattr(C, name, v) Expr
    if isinstance(name, ast.Constant) and isinstance(name.value, str):
        return (name.value,)
    if isinstance(name, ast.Name) and name.id in loops:
        return loops[name.id]
    raise ValueError(f"{DB_MODULE}:{statement.lineno}: cannot name the attribute this binding sets")


def delegated_names(tree: ast.Module) -> dict[str, str]:
    """Every delegated attribute name -> the store attribute it forwards to. Fails closed like ``_bindings``."""
    return _scan(tree)[2]


def _bindings(tree: ast.Module) -> tuple[Counter[str], int]:
    """(delegated bindings per store, other bindings) onto the class from module code. Fails closed."""
    return _scan(tree)[:2]


def _scan(tree: ast.Module) -> tuple[Counter[str], int, dict[str, str]]:
    wrappers = {
        fn.name: _store_of(s.value, {})
        for fn in tree.body
        if isinstance(fn, ast.FunctionDef)
        for s in fn.body
        if isinstance(s, ast.Return) and _is_call_to(s.value, {DELEGATE})
    }
    delegates = {DELEGATE, *wrappers}
    counted: set[int] = set()
    delegated: Counter[str] = Counter()
    names: dict[str, str] = {}
    other = 0

    def visit(statements: list[ast.stmt], times: int | None, loops: dict[str, tuple[str, ...]]) -> None:
        nonlocal other
        for statement in statements:
            if isinstance(statement, (ast.FunctionDef, ast.ClassDef)) and statement.name in {*delegates, CLASS}:
                continue  # definitions, not bindings; the class body is counted as methods
            value = _bound_value(statement)
            if value is not None:
                if times is None:
                    raise ValueError(f"{DB_MODULE}:{statement.lineno}: cannot size the loop around this binding")
                if _is_call_to(value, delegates):
                    store = _store_of(value, wrappers)
                    delegated[store] += times
                    names.update(dict.fromkeys(_bound_names(statement, loops), store))
                else:
                    other += times
                counted.add(id(value))
            if isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
                items = getattr(statement, "iter", None)
                size = None
                if isinstance(items, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Constant) for e in items.elts):
                    size = len(items.elts)
                inner = loops
                if size is not None and isinstance(statement.target, ast.Name):
                    inner = {**loops, statement.target.id: tuple(e.value for e in items.elts)}
                visit(statement.body, None if size is None or times is None else times * size, inner)
                visit(statement.orelse, times, loops)
            else:
                for block in _blocks(statement):
                    visit(block, times, loops)

    visit(tree.body, 1, {})
    defining = [fn for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.name in delegates]
    definitions = {id(node) for fn in defining for node in ast.walk(fn)}
    for node in ast.walk(tree):
        if _is_call_to(node, delegates) and id(node) not in counted | definitions:
            raise ValueError(f"{DB_MODULE}:{node.lineno}: cannot attribute this {DELEGATE} call to a {CLASS} binding")
    return delegated, other, names


DB_NAMES = frozenset({"db", "ctx"})
DB_ATTRS = frozenset({"db", "_db", "ctx", "_ctx"})
# The stores that take the ChaChaContext reach no private DB member at all (R14).
ZERO_REACH_STORES = (
    "core/DB_Management/chacha/conversation_store.py",
    "core/DB_Management/chacha/message_store.py",
    "core/DB_Management/chacha/note_store.py",
    "core/DB_Management/chacha/keyword_store.py",
)


def _is_db(node: ast.AST) -> bool:
    """How chacha/ code names the CharactersRAGDB it wraps, or the context in front of it (R14)."""
    if isinstance(node, ast.Name):
        return node.id in DB_NAMES
    return isinstance(node, ast.Attribute) and node.attr in DB_ATTRS


def _is_self(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id == "self"


def _private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _forwarded_reaches(cls: ast.ClassDef) -> int:
    """``self._x`` the class does not define, in a class whose ``__getattr__`` forwards to the db."""
    forwards = any(
        isinstance(fn, ast.FunctionDef)
        and fn.name == "__getattr__"
        and any(_is_call_to(node, {"getattr"}) and node.args and _is_db(node.args[0]) for node in ast.walk(fn))
        for fn in cls.body
    )
    if not forwards:
        return 0
    if cls.bases:
        raise ValueError(f"{cls.name} forwards to the db but has bases this counter cannot resolve")
    on_self = [n for n in ast.walk(cls) if isinstance(n, ast.Attribute) and _is_self(n.value)]
    defined = {n.attr for n in on_self if isinstance(n.ctx, ast.Store)}
    defined |= {s.name for s in cls.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    for s in cls.body:
        targets = s.targets if isinstance(s, ast.Assign) else [s.target] if isinstance(s, ast.AnnAssign) else []
        defined |= {t.id for t in targets if isinstance(t, ast.Name)}
    return sum(1 for n in on_self if _private(n.attr) and n.attr not in defined)


def _reaches_privately(node: ast.AST) -> bool:
    """``<db>._x``, or ``getattr(<db>, "_x", ...)`` and its set/has/del siblings."""
    if isinstance(node, ast.Attribute):
        return _private(node.attr) and _is_db(node.value)
    if not _is_call_to(node, {"getattr", "setattr", "hasattr", "delattr"}) or len(node.args) < 2:
        return False
    target, name = node.args[:2]
    return _is_db(target) and isinstance(name, ast.Constant) and isinstance(name.value, str) and _private(name.value)


def _private_reaches(tree: ast.Module, label: str) -> Counter[str]:
    """Reaches in one module: direct ones under ``label``, forwarded ones under their class."""
    found: Counter[str] = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            if forwarded := _forwarded_reaches(node):
                found[f"{label} via {node.name}.__getattr__"] += forwarded
        elif _reaches_privately(node):
            found[label] += 1
    return found


def _mentions(source: bytes) -> bool:
    return CLASS.encode() in source or DELEGATE.encode() in source


def _outside_bindings(path: Path, tree: ast.Module) -> list[str]:
    """Where a module other than DB_MODULE binds onto the class or references the delegate."""
    names = {CLASS} | {
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name == CLASS and alias.asname
    }

    def is_class(node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return node.id in names
        return isinstance(node, ast.Attribute) and node.attr == CLASS

    found = []
    for node in ast.walk(tree):
        delegate = (
            (isinstance(node, ast.Name) and node.id == DELEGATE)
            or (isinstance(node, ast.Attribute) and node.attr == DELEGATE)
            or (isinstance(node, ast.alias) and node.name == DELEGATE)
        )
        stored = isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)) and is_class(node.value)
        called = _is_call_to(node, {"setattr", "delattr"}) and bool(node.args) and is_class(node.args[0])
        if delegate or stored or called:
            found.append(f"{path}:{getattr(node, 'lineno', '?')}")
    return found


@cache
def sources(repo_root: Path) -> dict[str, Counter[str]]:
    """Each count, split by where it comes from. Cached per root, like the parse it reads."""
    app = (repo_root / "tldw_Server_API" / "app").resolve()
    trees = parse_tree(app)
    db_tree = trees[app / DB_MODULE]
    outside = [
        where
        for path, tree in trees.items()
        if path != app / DB_MODULE and _mentions(path.read_bytes())
        for where in _outside_bindings(path, tree)
    ]
    if outside:
        raise ValueError(
            f"{CLASS} is bound onto, or {DELEGATE} referenced, outside {DB_MODULE}, where this ratchet "
            f"cannot count it. Register store methods in {DB_MODULE}:\n  " + "\n  ".join(outside)
        )
    delegated, other = _bindings(db_tree)
    reaches: Counter[str] = Counter()
    for path, tree in trees.items():
        if path.is_relative_to(app / STORE_DIR):
            reaches += _private_reaches(tree, path.relative_to(app).as_posix())
    methods = Counter({f"{DB_MODULE.as_posix()} class body": _class_body_defs(_the_class(db_tree).body)})
    methods[f"{DB_MODULE.as_posix()} module-level bindings"] += other
    return {"methods": methods, "delegated_methods": delegated, "private_member_reaches": reaches}


def measure(repo_root: Path = REPO_ROOT) -> dict[str, dict[str, int]]:
    return {key: {"count": found.total()} for key, found in sources(repo_root).items()}


def surface_problems(repo_root: Path, baseline: _ceilings.Baseline) -> list[str]:
    """The ratchet's failures; each grown count is followed by its sources, largest first."""
    found = sources(repo_root)
    problems = []
    for problem in _ceilings.violations(SURFACE, measure(repo_root), baseline):
        where = found.get(problem.split(":", 1)[0], Counter())
        if where:
            ranked = sorted(where.items(), key=lambda item: (-item[1], item[0]))
            problem += "\n    By source: " + ", ".join(f"{label} {count}" for label, count in ranked)
        problems.append(problem)
    return problems


# --- Self-tests: each seeds a tree under a fresh tmp root and runs the real scan ---------------

_DB = '''
from typing import TYPE_CHECKING


class CharactersRAGDB:
    _shared = 1
    if TYPE_CHECKING:
        def add_note(self): ...
    def __init__(self): ...
    def get(self): ...
    @property
    def size(self): ...
    @size.setter
    def size(self, value): ...


def _delegate_store_method(store_attr, method_name):
    def _delegated(self, *args, **kwargs):
        return getattr(getattr(self, store_attr), method_name)(*args, **kwargs)
    return _delegated


def _delegate_note_store_method(method_name):
    return _delegate_store_method("note_store", method_name)


for _name in ("add_note", "get_note"):
    setattr(CharactersRAGDB, _name, _delegate_note_store_method(_name))

CharactersRAGDB.count_notes = _delegate_store_method("note_store", "count_notes")
CharactersRAGDB.get = _patched_get
'''

_STORE = '''
class NoteStore:
    def __init__(self, db):
        self._db = db
        self._cache = {}

    def read(self):
        self._db._execute()
        self._db.public()
        self._db.__class__
        self._cache.clear()
        getattr(self._db, "_flag", 0)
        db = self._db
        return db._backend


class ForwardingStore:
    def __init__(self, db):
        self._db = db

    def __getattr__(self, name):
        return getattr(self._db, name)

    @staticmethod
    def _own(): ...

    def write(self):
        self._own()
        self._prepare()
        return self.backend_type
'''

_SEEDED = {"methods": {"count": 5}, "delegated_methods": {"count": 3}, "private_member_reaches": {"count": 4}}


def _measure_seeded(
    root: Path, db: str = _DB, store: str = _STORE, other: str = ""
) -> dict[str, dict[str, int]]:
    app = root / "tldw_Server_API" / "app"
    seeded = {DB_MODULE: db, STORE_DIR / "note_store.py": store, Path("core/Other/elsewhere.py"): other}
    for relative, source in seeded.items():
        (app / relative).parent.mkdir(parents=True, exist_ok=True)
        (app / relative).write_text(source, encoding="utf-8")
    return measure(root)


def _baseline(counts: dict[str, dict[str, int]]) -> dict:
    return {key: {**value, "reason": None} for key, value in counts.items()}


def test_the_counter_counts_each_seeded_shape(tmp_path: Path) -> None:
    assert _measure_seeded(tmp_path) == _SEEDED


def test_a_new_delegate_registration_fails(tmp_path: Path) -> None:
    grown = _DB.replace('("add_note", "get_note")', '("add_note", "get_note", "list_notes")')

    (problem,) = _ceilings.violations(SURFACE, _measure_seeded(tmp_path, db=grown), _baseline(_SEEDED))

    assert problem.startswith("delegated_methods: count 4 > ceiling 3"), problem
    assert '"delegated_methods": {"count": 4, "reason": "<why' in problem


def test_delegated_names_lists_each_bound_name() -> None:
    assert delegated_names(ast.parse(_DB)) == {
        "add_note": "note_store",
        "get_note": "note_store",
        "count_notes": "note_store",
    }


def test_delegated_names_fails_closed_on_an_unnameable_binding() -> None:
    unnamed = _DB + 'setattr(CharactersRAGDB, make_name(), _delegate_store_method("note_store", "x"))\n'
    with pytest.raises(ValueError, match="cannot name"):
        delegated_names(ast.parse(unnamed))


@pytest.mark.parametrize(
    "registration",
    [
        'setattr(CharactersRAGDB, "list_notes", _delegate_store_method("note_store", "list_notes"))',
        'CharactersRAGDB.list_notes = _delegate_note_store_method("list_notes")',
        'def _install():\n    setattr(CharactersRAGDB, "list_notes", _delegate_note_store_method("list_notes"))',
    ],
)
def test_every_registration_shape_counts(tmp_path: Path, registration: str) -> None:
    assert _measure_seeded(tmp_path, db=_DB + registration + "\n")["delegated_methods"] == {"count": 4}


@pytest.mark.parametrize(
    "unsized",
    [
        'held = _delegate_store_method("note_store", "list_notes")',
        'for _name in NAMES:\n    setattr(CharactersRAGDB, _name, _delegate_note_store_method(_name))',
    ],
)
def test_a_registration_the_counter_cannot_size_fails_closed(tmp_path: Path, unsized: str) -> None:
    with pytest.raises(ValueError, match="cannot"):
        _measure_seeded(tmp_path, db=_DB + unsized + "\n")


def test_a_new_method_fails_but_a_typing_stub_does_not(tmp_path: Path) -> None:
    stub = _DB.replace("        def add_note(self): ...", "        def add_note(self): ...\n        def x(self): ...")
    method = _DB.replace("    def get(self): ...", "    def get(self): ...\n    def new(self): ...")

    assert _measure_seeded(tmp_path / "stub", db=stub) == _SEEDED
    (problem,) = _ceilings.violations(SURFACE, _measure_seeded(tmp_path / "method", db=method), _baseline(_SEEDED))
    assert problem.startswith("methods: count 6 > ceiling 5"), problem


def test_a_class_body_import_is_not_a_method(tmp_path: Path) -> None:
    imported = _DB.replace("    _shared = 1\n", "    _shared = 1\n    from m import X\n")
    assert imported != _DB
    assert _measure_seeded(tmp_path, db=imported) == _SEEDED


@pytest.mark.parametrize(
    "reach",
    ["self._db._new()", "db._new", 'hasattr(self._db, "_new")', "self._db._new = 1"],
)
def test_a_new_private_reach_fails(tmp_path: Path, reach: str) -> None:
    store = _STORE.replace("        return db._backend", f"        {reach}\n        return db._backend")

    (problem,) = _ceilings.violations(SURFACE, _measure_seeded(tmp_path, store=store), _baseline(_SEEDED))

    assert problem.startswith("private_member_reaches: count 5 > ceiling 4"), problem


@pytest.mark.parametrize(
    "reach", ["self._ctx.db._x", "ctx.db._x", "self._ctx._db", "self.db._x", "ctx._x"]
)
def test_a_reach_through_a_context_or_db_attribute_counts(tmp_path: Path, reach: str) -> None:
    store = _STORE.replace("        return db._backend", f"        {reach}\n        return db._backend")

    assert _measure_seeded(tmp_path, store=store)["private_member_reaches"] == {"count": 5}


@pytest.mark.parametrize("call", ["self._ctx.db.public()", "self._ctx.map_table('t')"])
def test_a_public_call_through_the_context_adds_nothing(tmp_path: Path, call: str) -> None:
    store = _STORE.replace("        return db._backend", f"        {call}\n        return db._backend")

    assert _measure_seeded(tmp_path, store=store)["private_member_reaches"] == {"count": 4}


def test_an_alias_of_the_db_is_a_known_limit(tmp_path: Path) -> None:
    """M4: an alias under another name is not counted, as the module docstring says."""
    store = _STORE.replace("        return db._backend", "        d = self._ctx.db\n        d._x\n        return db._backend")

    assert _measure_seeded(tmp_path, store=store)["private_member_reaches"] == {"count": 4}


def test_a_reach_through_a_forwarding_getattr_fails(tmp_path: Path) -> None:
    store = _STORE.replace("        self._prepare()", "        self._prepare()\n        self._commit()")

    assert _measure_seeded(tmp_path, store=store)["private_member_reaches"] == {"count": 5}


_IMPORT = "from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB\n"


@pytest.mark.parametrize(
    "outside",
    [
        _IMPORT + "CharactersRAGDB.extra = len",
        _IMPORT + 'setattr(CharactersRAGDB, "extra", len)',
        _IMPORT.replace("CharactersRAGDB\n", "CharactersRAGDB as DB\n") + "DB.extra: object = len",
        "from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB\nChaChaNotes_DB.CharactersRAGDB.extra = len",
        "from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import _delegate_store_method",
    ],
)
def test_a_binding_outside_chachanotes_db_fails_closed(tmp_path: Path, outside: str) -> None:
    with pytest.raises(ValueError, match="outside"):
        _measure_seeded(tmp_path, other=outside + "\n")


def test_using_the_class_outside_chachanotes_db_is_not_a_binding(tmp_path: Path) -> None:
    use = _IMPORT + "def read(db: CharactersRAGDB) -> object:\n    return CharactersRAGDB.get, db.extra\n"

    assert _measure_seeded(tmp_path, other=use) == _SEEDED


def test_a_failure_says_where_the_count_grew(tmp_path: Path) -> None:
    store = _STORE.replace("        self._prepare()", "        self._prepare()\n        self._commit()")
    _measure_seeded(tmp_path, store=store)

    (problem,) = surface_problems(tmp_path, _baseline(_SEEDED))

    assert problem.startswith("private_member_reaches: count 5 > ceiling 4")
    where = problem.split("By source: ", 1)[1]
    assert where == (
        "core/DB_Management/chacha/note_store.py 3, "
        "core/DB_Management/chacha/note_store.py via ForwardingStore.__getattr__ 2"
    )


def test_shrinking_passes_without_a_baseline_edit(tmp_path: Path) -> None:
    shrunk = _DB.replace("CharactersRAGDB.get = _patched_get\n", "")

    assert _ceilings.violations(SURFACE, _measure_seeded(tmp_path, db=shrunk), _baseline(_SEEDED)) == []


# --- The ratchet --------------------------------------------------------------------------------


def test_charactersragdb_surface_does_not_grow() -> None:
    baseline = _ceilings.load(SURFACE.baseline)

    problems = surface_problems(REPO_ROOT, baseline)

    assert not problems, "\n".join(problems)
    _ceilings.warn_if_tightenable(SURFACE, measure(), baseline)


def test_zero_reach_stores_stay_at_zero() -> None:
    reaches = sources(REPO_ROOT)["private_member_reaches"]

    found = {key: n for key, n in reaches.items() if key.startswith(ZERO_REACH_STORES)}

    assert not found, f"these stores must reach no private DB member; use the ChaChaContext: {found}"


def test_the_context_reaches_only_pinned_db_members() -> None:
    from tldw_Server_API.app.core.DB_Management.chacha.context import PINNED_DB_PRIVATES

    tree = ast.parse((REPO_ROOT / "tldw_Server_API/app/core/DB_Management/chacha/context.py").read_text(encoding="utf-8"))
    reached = {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute) and _private(node.attr) and _is_db(node.value)
    }
    reached |= {
        node.args[1].value
        for node in ast.walk(tree)
        if _reaches_privately(node) and isinstance(node, ast.Call)
    }

    assert reached == set(PINNED_DB_PRIVATES)
    # R29: the three class attributes tests patch, and the two call-throughs (the step runner, the connection state).
    # ``_runtime_schema_version`` is public now.
    assert set(PINNED_DB_PRIVATES) == {
        "_CURRENT_SCHEMA_VERSION", "_SCHEMA_NAME", "_POSTGRES_SCHEMA_VERSION", "_run_sqlite_linear_migration_step",
        "_connection_state",
    }


def test_raised_surface_ceilings_carry_a_new_reason() -> None:
    problems = _ceilings.reasonless_bumps(SURFACE, measure())
    assert not problems, "\n".join(problems)


def test_typed_store_aliases_match_runtime_delegation() -> None:
    """Each type-only forwarding signature must point at its real store method."""
    tree = ast.parse((REPO_ROOT / "tldw_Server_API/app" / DB_MODULE).read_text(encoding="utf-8"))
    stores = delegated_names(tree)
    typed: dict[str, str] = {}
    for block in _the_class(tree).body:
        if not isinstance(block, ast.If) or ast.unparse(block.test) not in TYPE_CHECKING:
            continue
        for stmt in block.body:
            if not isinstance(stmt, ast.Assign) or not _is_call_to(stmt.value, {"_store_signature"}):
                continue
            name = ast.unparse(stmt.targets[0])
            store = "".join(word.title() for word in stores[name].split("_"))
            typed[name] = ast.unparse(stmt.value.args[0])
            assert typed[name] == f"{store}.{name}"
    assert "get_conversation_settings" in typed
    assert "get_persona_profile" in typed


if __name__ == "__main__":
    raise SystemExit(_ceilings.main(SURFACE, measure))
