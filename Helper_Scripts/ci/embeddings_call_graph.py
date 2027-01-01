#!/usr/bin/env python3
"""Fail a synchronous embedding call made on an event loop (TASK-13950.222; design point 7, "Lint").

Question: which `async def` frames reach a sync embedding call (the engine's create_embedding /
create_embeddings_batch, and the runtime's *_blocking bridge functions), directly or through any chain of sync
functions, with no to_thread / run_in_executor between them? A blocking bridge call on a loop raises
`EmbeddingsBridgeError("on_event_loop")` at run time; this static scan catches it before merge.

Usage (run from the repository root, with `python -I`):
  embeddings_call_graph.py [REV]                scan the git objects of REV (default HEAD); review mode
  embeddings_call_graph.py --worktree           scan the working tree (CI mode)
  embeddings_call_graph.py --worktree --enforce exit 1 on any on-loop caller or any hand-off not on the allow-list
  embeddings_call_graph.py --worktree --enforce --only-if-changed BASE HEAD
                                                skip (exit 0, under a second) unless `git diff --name-only BASE HEAD`
                                                touches tldw_Server_API/app/**/*.py, this script, its allow-list or
                                                .github/workflows/backend-required.yml; a failing `git diff` runs the scan
  embeddings_call_graph.py --selftest           positive control: a fixture whose blocking calls on loop frames must
                                                be reported, and whose offloaded or handed-off ones must not
The allow-list is `embeddings_call_graph_allowlist.txt` next to this script (one "frame hands target how" per line, no
line numbers; a lambda is keyed `<lambda>`; `how` names the receiving helper, so an entry admits only that helper).
With --worktree, a sink in SYNC_SINKS / BLOCKING_SINKS that is not defined where the scan looks (renamed, or moved and
re-exported) exits 1, so the scan cannot pass vacuously. Review mode only warns: older revisions predate the sinks.

Resolution (static, by name):
  * `from m import f [as g]`, `import m [as a]`, relative and function-local imports; package re-exports;
  * `f()` -> module function / imported function / class constructor; `mod.f()`; `Cls.m()`;
  * `self.m()`/`cls.m()` with resolvable bases; `v.m()` where `v = Cls(...)`, `self.v = Cls(...)`, `V = Cls(...)`,
    `x = self.v`, a parameter or variable annotation, or a factory that returns a class / is annotated `-> Cls`;
  * sink aliases: a function returning a sink (or a tuple holding one), variables bound from it by assignment or
    unpacking, through further returns; a call through such a variable is a sink call;
  * callbacks: a function value or lambda handed to a call that resolves to a SYNC function is assumed called there;
  * generators: a call to a sync generator function is a call only where that frame iterates it (`for`, a
    comprehension, `yield from`, `list`/`tuple`/`next` of it). An async frame that only creates one hands it off
    (listed under HANDED OFF); a sync frame that only creates one keeps the edge (the safe side).
Offload (not on the loop): to_thread, run_in_executor, run_sync, submit, Thread, Process, add_task, run_in_threadpool,
await_bounded_sync_call, run_coroutine_threadsafe, apply_async, start_soon: only their function references and lambdas.
A call nested in an offload argument runs on the frame. `partial` is not an offload: `partial(f)()` calls f here.
LIMITS (not followed; over-reporting is the safe side): dynamic dispatch and getattr; sinks or callbacks stored on
`self.x` or in a dict/list and called later; factories whose return type is not a class; unannotated parameters
(`x.m()`); decorators that wrap; properties read through another object; descriptors; `__enter__`/`__iter__`/operator
protocols; a `partial` assigned to a variable and called later on the loop; a function value, lambda or generator
handed to an ASYNC helper (listed under HANDED OFF and pinned on the allow-list, so a new one fails). A sink bound by
attribute assignment (`create_embedding = rt.create_embedding_for_config_blocking`) is not resolved: bind seams by
import alias (`T/lint/test_embeddings_seam_bindings.py` pins the ones that exist).
"""
from __future__ import annotations

import ast
import gc
import os
import re
import subprocess  # nosec B404 - git with a fixed argv, no shell
import sys
from collections import defaultdict, deque
from pathlib import Path

WORKTREE = "--worktree" in sys.argv
_pos = [a for a in sys.argv[1:] if not a.startswith("--")]
REV = _pos[0] if _pos and not WORKTREE and "--only-if-changed" not in sys.argv else "HEAD"
ALLOWLIST = Path(__file__).with_name("embeddings_call_graph_allowlist.txt")
GATE_FILES = {
    "Helper_Scripts/ci/embeddings_call_graph.py",
    "Helper_Scripts/ci/embeddings_call_graph_allowlist.txt",
    ".github/workflows/backend-required.yml",
}
ROOT = "tldw_Server_API/app"
ENG = "tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create"
SYNC_SINKS = {f"{ENG}:create_embedding", f"{ENG}:create_embeddings_batch"}
RTM = "tldw_Server_API.app.core.Embeddings.provider_runtime"
# v2 (I1): the blocking bridge functions are sinks too, so the lint does not go vacuous once L lands
BLOCKING_SINKS = {f"{RTM}:{n}" for n in ("create_embeddings_batch_blocking", "create_embeddings_batch_for_config_blocking",
                                         "create_embedding_for_config_blocking")}
OFFLOAD = {"to_thread", "run_in_executor", "run_sync", "submit", "Thread", "Process", "add_task",
           "run_in_threadpool", "await_bounded_sync_call", "run_coroutine_threadsafe",
           "apply_async", "start_soon"}  # `partial` is not an offload: partial(f)() runs f where it is called


def git(*a: str, inp: bytes | None = None) -> bytes:
    return subprocess.run(["git", *a], input=inp, capture_output=True, check=True).stdout  # nosec B603 B607


def load_worktree() -> dict[str, str]:
    """Working-tree mode: {path: source text} for every .py under ROOT (paths relative to the repo root)."""
    out = {}
    for dp, dns, fns in os.walk(ROOT):
        dns[:] = [d for d in dns if d != "__pycache__"]
        for fn in fns:
            if fn.endswith(".py"):
                path = os.path.join(dp, fn).replace(os.sep, "/")
                out[path] = Path(path).read_text(encoding="utf-8", errors="replace")
    return out


def load() -> dict[str, str]:
    files = {}
    for ln in git("ls-tree", "-r", REV, "--", ROOT).decode().splitlines():
        meta, path = ln.split("\t", 1)
        if path.endswith(".py"):
            files[path] = meta.split()[2]
    return files


def blobs(files: dict[str, str]) -> dict[str, str]:
    raw = git("cat-file", "--batch", inp=("\n".join(files.values()) + "\n").encode())
    res, pos = {}, 0
    for p in files:
        nl = raw.index(b"\n", pos)
        size = int(raw[pos:nl].split()[2])
        res[p] = raw[nl + 1: nl + 1 + size].decode("utf-8", "replace")
        pos = nl + 1 + size + 1
    return res


def modname(path: str) -> tuple[str, bool]:
    m = path[:-3].replace("/", ".")
    if m.endswith(".__init__"):
        return m[: -len(".__init__")], True
    return m, False


class Mod:
    def __init__(self, path: str, src: str):
        self.path = path
        self.name, self.is_pkg = modname(path)
        self.tree = ast.parse(src)
        self.imports: dict[str, tuple[str, str | None]] = {}
        self.funcs: dict[str, Fn] = {}
        self.classes: dict[str, dict] = {}
        self.mvars: dict[str, ast.expr] = {}


class Fn:
    def __init__(self, mod: Mod, qual: str, node, cls: str | None):
        self.mod, self.qual, self.node, self.cls = mod, qual, node, cls
        self.key = f"{mod.name}:{qual}"
        self.is_async = isinstance(node, ast.AsyncFunctionDef)
        self.is_gen = not self.is_async and _has_yield(node)
        self.iterated: set[int] = set()  # ids of the Call nodes this frame iterates (for, comprehension, list(...))
        self.imports: dict[str, tuple[str, str | None]] = {}
        self.locals: dict[str, ast.expr] = {}
        self.nested: dict[str, str] = {}  # local name -> nested fn key
        self.selfattrs: list[tuple[str, bool, int]] = []  # self.<name> reads (a property read is a call)
        self.is_prop = any(
            (isinstance(d, ast.Name) and d.id in ("property", "cached_property"))
            or (isinstance(d, ast.Attribute) and d.attr in ("getter", "cached_property"))
            for d in getattr(node, "decorator_list", [])
        )
        self.selfalias: dict[str, str] = {}  # local name -> attribute of self it copies
        self.ann: dict[str, ast.expr] = {}  # parameter / variable annotations naming a class
        self.calls: list[tuple[object, bool, int]] = []  # (Call | nested key str, offloaded, line)
        self.refs: list[tuple[ast.expr, bool, int, object]] = []  # (ref, offloaded, line, enclosing Call)
        self.phand: list[tuple[ast.expr, str, int]] = []  # partial(f, ...) handed to a non-offload helper
        self.assigns: list[tuple[ast.expr, ast.expr]] = []  # (target, value) in this body
        self.returns: list[ast.expr] = []
        self.valias: dict[str, str] = {}  # local name -> other local name it copies (`cb = _inner`)


def _has_yield(node) -> bool:
    """True when this function's own body (not a nested def, class or lambda) yields: calling it runs nothing."""
    todo = list(ast.iter_child_nodes(node))
    while todo:
        n = todo.pop()
        if isinstance(n, (ast.Yield, ast.YieldFrom)):
            return True
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            todo.extend(ast.iter_child_nodes(n))
    return False


def resolve_from(mod: Mod, node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    parts = mod.name.split(".")
    base = parts if mod.is_pkg else parts[:-1]
    base = base[: len(base) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


def add_imports(mod: Mod, node, table):
    if isinstance(node, ast.Import):
        for a in node.names:
            if a.asname:
                table[a.asname] = (a.name, None)
            else:
                table[a.name.split(".")[0]] = (a.name.split(".")[0], None)
    elif isinstance(node, ast.ImportFrom):
        base = resolve_from(mod, node)
        for a in node.names:
            table[a.asname or a.name] = (base, a.name)


def callee_name(f) -> str | None:
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def ann_class(a):
    """Class expression inside an annotation: X, Optional[X], X | None, 'X'."""
    if isinstance(a, (ast.Name, ast.Attribute)):
        return a
    if isinstance(a, ast.Subscript):
        return ann_class(a.slice)
    if isinstance(a, ast.BinOp):
        return ann_class(a.left) if not (isinstance(a.left, ast.Constant) and a.left.value is None) else ann_class(a.right)
    if isinstance(a, ast.Constant) and isinstance(a.value, str):
        try:
            return ann_class(ast.parse(a.value, mode="eval").body)
        except SyntaxError:
            return None
    return None


def set_params(fn):
    args = fn.node.args
    for a in args.posonlyargs + args.args + args.kwonlyargs:
        if a.annotation is not None:
            c = ann_class(a.annotation)
            if c is not None:
                fn.ann[a.arg] = c


def collect(mod: Mod):
    def walk_body(body, cls, prefix):
        for st in body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = f"{prefix}{st.name}"
                dup = 2
                while qual in mod.funcs:  # a property's setter, or a redefinition: keep the first under its name
                    qual = f"{prefix}{st.name}#{dup}"
                    dup += 1
                fn = Fn(mod, qual, st, cls)
                set_params(fn)
                mod.funcs[fn.qual] = fn
                if cls:
                    mod.classes[cls]["methods"].add(st.name)
                scan_fn(fn, st.body)
            elif isinstance(st, ast.ClassDef):
                mod.classes[st.name] = {"bases": list(st.bases), "methods": set(), "attrs": {}}
                walk_body(st.body, st.name, f"{st.name}.")
            elif isinstance(st, (ast.Import, ast.ImportFrom)):
                add_imports(mod, st, mod.imports)
            elif isinstance(st, ast.Assign) and cls is None and prefix == "":
                if isinstance(st.value, ast.Call):
                    for t in st.targets:
                        if isinstance(t, ast.Name):
                            mod.mvars[t.id] = st.value.func
            else:
                for fld in ("body", "orelse", "finalbody"):
                    sub = getattr(st, fld, None)
                    if isinstance(sub, list):
                        walk_body(sub, cls, prefix)
                for h in getattr(st, "handlers", []) or []:
                    walk_body(h.body, cls, prefix)

    def scan_fn(fn: Fn, body):
        def visit(n, off):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sub = Fn(mod, f"{fn.qual}.<{n.name}>", n, fn.cls)
                sub.imports, sub.locals = fn.imports, fn.locals
                sub.ann = dict(fn.ann)
                set_params(sub)
                mod.funcs[sub.qual] = sub
                fn.nested[n.name] = sub.key
                scan_fn(sub, n.body)
                return
            if isinstance(n, ast.Lambda):
                fn.calls.append((lambda_fn(n), off, n.lineno))  # a lambda not handed to a call runs where it is used
                return
            if isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)) and isinstance(n.iter, ast.Call):
                fn.iterated.add(id(n.iter))
            if isinstance(n, ast.YieldFrom) and isinstance(n.value, ast.Call):
                fn.iterated.add(id(n.value))
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                add_imports(mod, n, fn.imports)
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                c = ann_class(n.annotation)
                if c is not None:
                    fn.ann[n.target.id] = c
            if (isinstance(n, ast.Assign) and isinstance(n.value, ast.Attribute)
                    and isinstance(n.value.value, ast.Name) and n.value.value.id == "self"):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        fn.selfalias[t.id] = n.value.attr
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    fn.assigns.append((t, n.value))
                    if isinstance(t, ast.Name) and isinstance(n.value, ast.Name):
                        fn.valias[t.id] = n.value.id
            if isinstance(n, ast.Return) and n.value is not None:
                fn.returns.append(n.value)
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        fn.locals[t.id] = n.value.func
                    elif (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                          and t.value.id == "self" and fn.cls):
                        mod.classes[fn.cls]["attrs"][t.attr] = (fn, n.value.func)
            if isinstance(n, (ast.With, ast.AsyncWith)):
                for it in n.items:
                    if isinstance(it.context_expr, ast.Call) and isinstance(it.optional_vars, ast.Name):
                        fn.locals[it.optional_vars.id] = it.context_expr.func
            if (isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load) and isinstance(n.value, ast.Name)
                    and n.value.id == "self" and fn.cls):
                fn.selfattrs.append((n.attr, off, n.lineno))
            if isinstance(n, ast.Call):
                fn.calls.append((n, off, n.lineno))
                is_off = callee_name(n.func) in OFFLOAD
                if (isinstance(n.func, ast.Name) and n.func.id in ("list", "tuple", "next") and n.args
                        and isinstance(n.args[0], ast.Call)):
                    fn.iterated.add(id(n.args[0]))
                if isinstance(n.func, ast.Call) and callee_name(n.func.func) == "partial" and n.func.args:
                    # partial(f, ...)() : f runs here, on this frame
                    fn.calls.append((ast.Call(func=n.func.args[0], args=[], keywords=[], lineno=n.lineno), off, n.lineno))
                visit(n.func, off)
                for a in list(n.args) + [k.value for k in n.keywords]:
                    if isinstance(a, (ast.Name, ast.Attribute)):
                        if callee_name(n.func) == "partial" and not (off or is_off):
                            fn.phand.append((a, "partial() (assigned or returned)", a.lineno))
                        else:
                            fn.refs.append((a, off or is_off, a.lineno, n))
                        continue
                    if isinstance(a, ast.Lambda):
                        # A reference, like a function name: offloaded, handed to an async helper, or a callback.
                        fn.refs.append((lambda_fn(a), off or is_off, a.lineno, n))
                        continue
                    if isinstance(a, ast.Call) and callee_name(a.func) == "partial":
                        # partial(f, ...) as an argument: f is a reference, offloaded only if this call offloads
                        visit(a.func, off)
                        for pa in list(a.args) + [k.value for k in a.keywords]:
                            if isinstance(pa, (ast.Name, ast.Attribute)):
                                if off or is_off:
                                    fn.refs.append((pa, True, pa.lineno, n))
                                else:
                                    fn.phand.append((pa, callee_name(n.func) or "?", pa.lineno))
                            else:
                                visit(pa, off)
                        continue
                    # any other expression is evaluated on THIS frame, even inside an offload argument
                    visit(a, off)
                return
            for ch in ast.iter_child_nodes(n):
                visit(ch, off)

        def lambda_fn(n: ast.Lambda) -> str:
            sub = Fn(mod, f"{fn.qual}.<lambda@{n.lineno}>", n, fn.cls)
            sub.imports, sub.locals = fn.imports, fn.locals
            mod.funcs[sub.qual] = sub
            scan_fn(sub, [ast.Expr(value=n.body)])
            return sub.key

        for st in body:
            visit(st, False)

    walk_body(mod.tree.body, None, "")


def main(srcs=None, report=True, allowed=None):
    real = srcs is None  # the app's sources, not the selftest's fixture
    if real:
        srcs = load_worktree() if WORKTREE else blobs(load())
    if not report:
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            return main(srcs, True, allowed)
    mods: dict[str, Mod] = {}
    for p, s in srcs.items():
        try:
            m = Mod(p, s)
            collect(m)
            mods[m.name] = m
        except SyntaxError:
            print(f"# syntax error, skipped: {p}", file=sys.stderr)
    allfn = {f.key: f for m in mods.values() for f in m.funcs.values()}
    missing = sorted((SYNC_SINKS | BLOCKING_SINKS) - allfn.keys())
    if real and missing:  # a sink renamed or moved (even if re-exported) would make every check below vacuous
        msg = (f"embeddings call graph: sink(s) not defined where the scan looks: {', '.join(missing)}. "
               "Point SYNC_SINKS / BLOCKING_SINKS at the module that defines them now.")
        if WORKTREE:
            sys.exit(msg)
        print(f"# warning: {msg}", file=sys.stderr)  # review mode: an older REV may predate the sinks

    def lookup(modn, name, depth=0):
        m = mods.get(modn)
        if not m or depth > 4:
            return None
        if name in m.imports and m.imports[name][1]:  # an import wins over a same-name fallback stub in `except ImportError`
            bm, bn = m.imports[name]
            got = lookup(bm, bn, depth + 1)
            if got:
                return got
        if name in m.funcs:
            return f"{modn}:{name}"
        if name in m.classes:
            return f"class:{modn}:{name}"
        return None

    def class_method(modn, cls, meth, depth=0):
        m = mods.get(modn)
        if not m or cls not in m.classes or depth > 5:
            return None
        if f"{cls}.{meth}" in m.funcs:
            return f"{modn}:{cls}.{meth}"
        for b in m.classes[cls]["bases"]:
            r = class_of(m, b, None)
            if r:
                got = class_method(r[0], r[1], meth, depth + 1)
                if got:
                    return got
        return None

    retmemo = {}

    def ret_class(key):
        """Class a function returns when it does `return Name` of a class (factory of classes)."""
        if key in retmemo:
            return retmemo[key]
        retmemo[key] = None
        f = allfn.get(key)
        if f is not None:
            for n in ast.walk(f.node):
                if isinstance(n, ast.Return) and isinstance(n.value, ast.Name):
                    c = class_of(f.mod, n.value, f, nofactory=True)
                    if c:
                        retmemo[key] = c
                        break
        return retmemo[key]

    instmemo = {}
    busy: set = set()

    def ret_inst(key):
        """Class of the object a factory returns: `-> Cls` annotation, or `return Cls(...)` / `return cls_var(...)`."""
        if key in instmemo:
            return instmemo[key]
        instmemo[key] = None
        f = allfn.get(key)
        if f is not None:
            c = None
            ra = getattr(f.node, "returns", None)
            if ra is not None and ann_class(ra) is not None:
                c = class_of(f.mod, ann_class(ra), f, nofactory=True)
            for v in f.returns:
                if c:
                    break
                if isinstance(v, ast.Call):
                    c = class_of(f.mod, v.func, f)
            instmemo[key] = c
        return instmemo[key]

    def class_of(m, e, fn, nofactory=False):
        tab = {**m.imports, **(fn.imports if fn else {})}
        if isinstance(e, ast.Name) and fn is not None and e.id in fn.ann and not nofactory:
            got = class_of(m, fn.ann[e.id], fn, nofactory=True)
            if got:
                return got
        if isinstance(e, ast.Name) and fn is not None and e.id in fn.locals and not nofactory:
            for t in resolve(fn, fn.locals[e.id]):  # `cls_var = factory()` then `cls_var(...)`
                got = ret_class(t)
                if got:
                    return got
        if isinstance(e, ast.Name):
            if e.id in tab and tab[e.id][1]:
                r = lookup(*tab[e.id])
                if r and r.startswith("class:"):
                    return tuple(r.split(":")[1:])
            if e.id in m.classes:
                return m.name, e.id
        elif isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name):
            if e.value.id in tab and tab[e.value.id][1] is None:
                r = lookup(tab[e.value.id][0], e.attr)
                if r and r.startswith("class:"):
                    return tuple(r.split(":")[1:])
        if fn is not None and not nofactory and isinstance(e, (ast.Name, ast.Attribute)) and (fn.key, id(e)) not in busy:
            busy.add((fn.key, id(e)))
            try:
                for t in resolve(fn, e):  # `x = make_manager(...)`: the factory's return type
                    got = ret_inst(t)
                    if got:
                        return got
            finally:
                busy.discard((fn.key, id(e)))
        return None

    def resolve(fn, f):
        m = fn.mod
        tab = {**m.imports, **fn.imports}
        out = []
        if isinstance(f, ast.Name):
            n = f.id
            if n in fn.nested:
                return [fn.nested[n]]
            if n in tab and tab[n][1]:
                r = lookup(*tab[n])
                if r:
                    out.append(r)
            if n in m.funcs:
                out.append(f"{m.name}:{n}")
            if n in m.classes:
                out.append(f"class:{m.name}:{n}")
        elif isinstance(f, ast.Attribute):
            v, a = f.value, f.attr
            if isinstance(v, ast.Name):
                if v.id in ("self", "cls") and fn.cls:
                    r = class_method(m.name, fn.cls, a)
                    if r:
                        out.append(r)
                elif v.id in tab and tab[v.id][1] is None:
                    r = lookup(tab[v.id][0], a)
                    if r:
                        out.append(r)
                elif v.id in tab:
                    r = lookup(*tab[v.id])
                    if r and r.startswith("class:"):
                        _, mm, cc = r.split(":")
                        g = class_method(mm, cc, a)
                        if g:
                            out.append(g)
                    elif r is None:
                        sub = lookup(f"{tab[v.id][0]}.{tab[v.id][1]}", a)  # `from pkg import mod`
                        if sub:
                            out.append(sub)
                if not out and v.id in m.classes:
                    g = class_method(m.name, v.id, a)
                    if g:
                        out.append(g)
                if not out and v.id in fn.selfalias and fn.cls:
                    got_attr = m.classes.get(fn.cls, {}).get("attrs", {}).get(fn.selfalias[v.id])
                    rc = class_of(m, got_attr[1], got_attr[0]) if got_attr else None
                    if rc:
                        g = class_method(rc[0], rc[1], a)
                        if g:
                            out.append(g)
                if not out:
                    ctor = fn.ann.get(v.id) or fn.locals.get(v.id) or m.mvars.get(v.id)
                    if ctor is not None:
                        rc = class_of(m, ctor, fn)
                        if rc:
                            g = class_method(rc[0], rc[1], a)
                            if g:
                                out.append(g)
            elif (isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name)
                  and v.value.id == "self" and fn.cls):
                got_attr = m.classes.get(fn.cls, {}).get("attrs", {}).get(v.attr)
                if got_attr is not None:
                    rc = class_of(m, got_attr[1], got_attr[0])
                    if rc:
                        g = class_method(rc[0], rc[1], a)
                        if g:
                            out.append(g)
            if not out and isinstance(v, ast.Attribute):  # pkg.mod.f()
                parts, cur = [], f
                while isinstance(cur, ast.Attribute):
                    parts.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name) and cur.id in tab:
                    base = tab[cur.id]
                    dotted = ".".join([base[0]] + ([base[1]] if base[1] else []) + list(reversed(parts[1:])))
                    r = lookup(dotted, parts[0])
                    if r:
                        out.append(r)
        res = []
        for r in out:
            if r.startswith("class:"):
                _, mm, cc = r.split(":")
                g = class_method(mm, cc, "__init__")
                if g:
                    res.append(g)
            else:
                res.append(r)
        return [r for r in res if r in allfn]

    edges = defaultdict(list)  # caller -> (callee, offloaded, line)  (calls only)
    offrefs = defaultdict(list)
    unresolved = []
    gen_handoffs = []  # (async frame, generator function, line): created on the loop, iterated elsewhere
    for fn in allfn.values():
        for node, off, line in fn.calls:
            if isinstance(node, str):
                edges[fn.key].append((node, off, line))
                continue
            tg = resolve(fn, node.func)
            for t in tg:
                if allfn[t].is_gen and id(node) not in fn.iterated:
                    if fn.is_async:
                        gen_handoffs.append((fn.key, t, line))  # created, not run: whoever iterates it runs it
                        continue
                edges[fn.key].append((t, off, line))
            if not tg and callee_name(node.func):
                unresolved.append((fn.key, callee_name(node.func), line, off))
        for attr, off, line in fn.selfattrs:  # property reads run the getter
            t = class_method(fn.mod.name, fn.cls, attr)
            if t and allfn[t].is_prop:
                edges[fn.key].append((t, off, line))
        for node, off, line, _outer in fn.refs:
            if off:
                for t in [node] if isinstance(node, str) else resolve(fn, node):
                    offrefs[fn.key].append((t, line))

    # ---- sink aliases (C2): a function that returns a sink (or a tuple holding one), variables bound from it ----
    SINKS = {k for k in (SYNC_SINKS | BLOCKING_SINKS) if k in allfn}

    def is_sink_name(fn, e):
        return isinstance(e, (ast.Name, ast.Attribute)) and any(t in SINKS for t in resolve(fn, e))

    rettaint: dict[str, object] = {}
    vtaint: dict[str, dict[str, object]] = defaultdict(dict)

    def ev(fn, e):
        if isinstance(e, ast.Name):
            k = fn.valias.get(e.id, e.id) if e.id not in vtaint[fn.key] else e.id
            if k in vtaint[fn.key]:
                return vtaint[fn.key][k]
        if is_sink_name(fn, e):
            return True
        if isinstance(e, ast.Call):
            for t in resolve(fn, e.func):
                if rettaint.get(t):
                    return rettaint[t]
            return None
        if isinstance(e, ast.Tuple):
            parts = tuple(ev(fn, x) for x in e.elts)
            return parts if any(parts) else None
        if isinstance(e, ast.IfExp):
            return ev(fn, e.body) or ev(fn, e.orelse)
        if isinstance(e, ast.BoolOp):
            for x in e.values:
                r = ev(fn, x)
                if r:
                    return r
        return None

    def bind(fn, tgt, val):
        if not val:
            return False
        ch = False
        if isinstance(tgt, ast.Name):
            if vtaint[fn.key].get(tgt.id) != val:
                vtaint[fn.key][tgt.id] = val
                ch = True
        elif isinstance(tgt, (ast.Tuple, ast.List)) and isinstance(val, tuple):
            for t2, v2 in zip(tgt.elts, val):
                ch |= bind(fn, t2, v2)
        return ch

    changed = True
    for _ in range(8):
        if not changed:
            break
        changed = False
        for fn in allfn.values():
            for tgt, val in fn.assigns:
                changed |= bind(fn, tgt, ev(fn, val))
            for rv in fn.returns:
                r = ev(fn, rv)
                if r and rettaint.get(fn.key) != r:
                    rettaint[fn.key] = r
                    changed = True
    for fn in allfn.values():  # a call through a sink-valued variable is a sink call
        for node, off, line in fn.calls:
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                v = vtaint[fn.key].get(node.func.id)
                if v is True:
                    for sk in sorted(SINKS)[:1]:  # which sink is not tracked per alias; any sink starts the chain
                        edges[fn.key].append((sk, off, line))
    # callbacks (a function handed to a call that is not an offload) are assumed to be called there
    handoffs = []
    for fn in allfn.values():
        for node, off, line, outer in fn.refs:
            if off:
                continue
            nm = node.id if isinstance(node, ast.Name) else None
            tg = [node] if isinstance(node, str) else resolve(fn, node)
            if nm and not tg and nm in fn.valias:
                tg = resolve(fn, ast.Name(id=fn.valias[nm]))
            if nm and not tg:
                src = fn.valias.get(nm, nm)
                if src in fn.nested:
                    tg = [fn.nested[src]]
            outer_t = [t for t in resolve(fn, outer.func) if t in allfn] if isinstance(outer, ast.Call) else []
            for t in tg:
                if t not in allfn:
                    continue
                if outer_t and all(allfn[o].is_async for o in outer_t):
                    handoffs.append((fn.key, t, line, outer_t[0]))  # handed to an async helper: listed for review
                else:
                    edges[fn.key].append((t, False, line))

    rev = defaultdict(list)
    for c, es in edges.items():
        for t, off, line in es:
            if not off:
                rev[t].append((c, line))
    reach, dq = {}, deque()
    for s in SINKS:
        reach[s] = ("<sink>", 0)
        dq.append(s)
    while dq:
        t = dq.popleft()
        for c, line in rev.get(t, []):
            if allfn[c].is_async or c in reach:
                continue
            reach[c] = (t, line)
            dq.append(c)

    def short(k):
        a, b = k.split(":", 1)
        return a.replace("tldw_Server_API.app.", "") + ":" + b

    def loc(k, line):
        return f"{allfn[k].mod.path.replace('tldw_Server_API/app/', '')}:{line}"

    def chain(k):
        out = []
        while reach[k][0] != "<sink>":
            nxt, line = reach[k]
            out.append(f"{short(k)} -> {short(nxt)}  @ {loc(k, line)}")
            k = nxt
        out.append(f"{short(k)} is the sink")
        return out

    print(f"# {'worktree' if WORKTREE else 'REV ' + REV}: {len(mods)} modules, {len(allfn)} functions, "
          f"{sum(len(v) for v in edges.values())} call edges, {len(reach)} sync functions reach the sink")
    print("\n## ON-LOOP: async def calls (no offload) a sync function that reaches create_embedding / create_embeddings_batch")
    seen = {}
    for c, es in sorted(edges.items()):
        if not allfn[c].is_async:
            continue
        for t, off, line in es:
            if not off and t in reach:
                seen.setdefault((c, t), line)
    for (c, t), line in seen.items():
        print(f"\n- {loc(c, line)}  async {short(c)}  ->  {short(t)}")
        for step in chain(t):
            print(f"    {step}")
    print(f"\nON-LOOP CALLERS (distinct async frame -> sync callee pairs): {len(seen)}")
    print(f"ON-LOOP DISTINCT ASYNC FRAMES: {len({c for c, _ in seen})}")

    if not WORKTREE:
        # Review mode: the eight on-loop chains at 1d5b48ab72 (TASK-13950.222 L2 Step 0); after L2 they report MISSING.
        controls = {
            "persona create :1215": ("characters_endpoint:create_character_exemplars_endpoint", "_sync_exemplar_embeddings_best_effort"),
            "persona update :1309": ("characters_endpoint:update_character_exemplar_endpoint", "_sync_exemplar_embeddings_best_effort"),
            "persona search :1405": ("characters_endpoint:search_character_exemplars_endpoint", "_search_character_exemplars_hybrid_best_effort"),
            "persona debug :1482": ("characters_endpoint:select_character_exemplars_debug_endpoint", ".<_embedding_callback>"),
            "chat persona :740": ("completion_preparation:_apply_chat_persona_guidance", ".<_embedding_callback>"),
            "Kanban GET :450": ("kanban_search:search_cards_get", "kanban_search:_execute_search"),
            "Kanban POST :489": ("kanban_search:search_cards_post", "kanban_search:_execute_search"),
            "Workflows query :459": ("run_semantic_cache_check_adapter", "_build_semantic_cache_query_embedding"),
        }
        print("\n## POSITIVE CONTROL (on-loop chains at 1d5b48ab72)")
        missing = 0
        for name, (a, b) in controls.items():
            ok = any(c.endswith(a) and t.endswith(b) for c, t in seen)
            missing += not ok
            print(f"- {'FOUND  ' if ok else 'MISSING'} {name}")
        print(f"POSITIVE CONTROL: {len(controls) - missing}/{len(controls)}")

    print("\n## OFFLOADED: async def hands a sync function that reaches the sink to to_thread/run_in_executor/...")
    offl = sorted({(c, t) for c, rs in offrefs.items() if allfn[c].is_async for t, _ in rs if t in reach})
    for c, t in offl:
        print(f"- {short(c)} offloads {short(t)}")
    print(f"OFFLOADED PAIRS: {len(offl)}")

    print("\n## REACHING SYNC FUNCTIONS (all)")
    for k in sorted(reach):
        print(f"- {short(k)}")

    print("\n## HANDED OFF (for review): a sink-reaching function or lambda passed as a value to an async helper, a sink-reaching"
          " generator an async frame creates but never iterates, or a function inside partial() to a non-offload helper")
    hrows = sorted({(short(c), short(t), loc(c, line), "to async helper " + short(o)) for c, t, line, o in handoffs if t in reach and allfn[c].is_async}
                   | {(short(c), short(t), loc(c, line), "as a generator it never iterates")
                      for c, t, line in gen_handoffs if t in reach}
                   | {(short(fn.key), short(t), loc(fn.key, line),
                       "in a partial() that is assigned or returned" if helper.startswith("partial()")
                       else "in a partial() handed to " + helper)
                      for fn in allfn.values() if fn.is_async
                      for node, helper, line in fn.phand for t in resolve(fn, node) if t in reach})
    for a, b, l, how in hrows:
        print(f"- {l}  {a} hands {b} {how}")
    print(f"HANDED OFF COUNT: {len(hrows)}")
    # pinned: a new entry means a new async helper may call a sink-reaching callback on the loop. The key holds how it
    # is handed on (the receiving helper), so an allow-listed hand-off admits only that helper (M1).
    hkeys = {re.sub(r"<lambda@\d+>", "<lambda>", f"{a} hands {b} {how}") for a, b, _l, how in hrows}
    if allowed is None:
        allowed = {ln.strip() for ln in ALLOWLIST.read_text().splitlines() if ln.strip() and not ln.startswith("#")} \
            if ALLOWLIST.exists() else set()
    new_h = sorted(hkeys - allowed)
    print(f"HANDED OFF NEW (not on the allow-list): {len(new_h)}")
    for k in new_h:
        print(f"- NEW  {k}")
    for k in sorted(allowed - hkeys):
        print(f"- stale allow-list entry (no longer reported): {k}")

    print("\n## UNRESOLVED: calls in async frames (no offload) whose method name equals a reaching function's name")
    names = defaultdict(set)
    for k in reach:
        names[k.split(":", 1)[1].split(".")[-1]].add(k)
    rows = sorted({(allfn[c].mod.path.replace("tldw_Server_API/app/", ""), line, c.split(":", 1)[1], nm)
                   for c, nm, line, off in unresolved
                   if allfn[c].is_async and not off and nm in names and not nm.startswith("__")})
    for p, line, q, nm in rows:
        print(f"- {p}:{line}  async {q}  .{nm}()  candidates: "
              f"{'; '.join(sorted(short(x) for x in names[nm]))[:160]}")
    print(f"UNRESOLVED REVIEW COUNT: {len(rows)}")
    return seen, reach, allfn, new_h, hkeys


FAKE_RT = "tldw_Server_API/app/core/Embeddings/provider_runtime.py"
FAKE = {
    FAKE_RT: "def create_embedding_for_config_blocking(t, c, m=None):\n    pass\n"
             "def create_embeddings_batch_blocking(t, p, m=None):\n    pass\n",
    "tldw_Server_API/app/core/fake_on_loop.py":
        "from tldw_Server_API.app.core.Embeddings.provider_runtime import create_embedding_for_config_blocking as emb\n"
        "import tldw_Server_API.app.core.Embeddings.provider_runtime as rt\n"
        "import asyncio, functools\n"
        "def helper():\n    return emb('x', {})\n"
        "async def bad_direct():\n    emb('x', {})\n"
        "async def bad_module_attr():\n    rt.create_embeddings_batch_blocking(['x'], 'p')\n"
        "async def bad_via_helper():\n    helper()\n"
        "async def bad_partial_called():\n    functools.partial(helper)()\n"
        "async def bad_nested_call_in_offload():\n    await asyncio.to_thread(print, helper())\n"
        "async def good_to_thread():\n    await asyncio.to_thread(helper)\n"
        "async def good_partial_offloaded():\n    await asyncio.to_thread(functools.partial(helper))\n"
        "async def good_executor():\n    await asyncio.get_running_loop().run_in_executor(None, helper)\n",
    "tldw_Server_API/app/core/fake_lambda_gen.py":
        "from tldw_Server_API.app.core.Embeddings.provider_runtime import create_embedding_for_config_blocking as emb\n"
        "def helper():\n    return emb('x', {})\n"
        "def gen():\n    yield helper()\n"
        "async def run_later(fn):\n    return fn\n"
        "async def good_lambda_to_async_helper():\n    await run_later(lambda: helper())\n"
        "async def bad_lambda_called_here():\n    (lambda: helper())()\n"
        "async def good_generator_handed_on():\n    stream = gen()\n    return stream\n"
        "async def bad_generator_iterated_here():\n    for _ in gen():\n        pass\n"
        # M1: one frame hands a lambda to an allowed helper and another to a helper that calls it on the loop
        "async def runs_it_on_the_loop(fn):\n    return fn()\n"
        "async def mixed_lambda_handoffs():\n    await run_later(lambda: helper())\n"
        "    await runs_it_on_the_loop(lambda: helper())\n",
    "tldw_Server_API/app/core/fake_seam.py":
        "from tldw_Server_API.app.core.Embeddings.provider_runtime import create_embedding_for_config_blocking as create_embedding\n"
        "class Manager:\n    def search(self, query):\n        return create_embedding(query, {})\n"
        "async def bad_import_alias_seam():\n    manager = Manager()\n    manager.search('x')\n",
    "tldw_Server_API/app/core/fake_alias.py":
        "from tldw_Server_API.app.core.Embeddings.provider_runtime import create_embedding_for_config_blocking\n"
        "def load():\n    try:\n        return create_embedding_for_config_blocking, 1\n    except ImportError:\n        return None, None\n"
        "def runtime():\n    fn, _ = load()\n    return fn, 2\n"
        "def use():\n    f, _ = runtime()\n    return f('x', {})\n"
        "async def bad_alias_chain():\n    use()\n",
}
_FG = "core.fake_lambda_gen"
# The selftest's allow-list: every fixture hand-off but mixed_lambda_handoffs's lambda to runs_it_on_the_loop.
FAKE_ALLOWED = {
    f"{_FG}:good_lambda_to_async_helper hands {_FG}:good_lambda_to_async_helper.<lambda> to async helper {_FG}:run_later",
    f"{_FG}:good_generator_handed_on hands {_FG}:gen as a generator it never iterates",
    f"{_FG}:mixed_lambda_handoffs hands {_FG}:mixed_lambda_handoffs.<lambda> to async helper {_FG}:run_later",
    "core.fake_on_loop:bad_partial_called hands core.fake_on_loop:helper in a partial() that is assigned or returned",
}
FAKE_NEW = [f"{_FG}:mixed_lambda_handoffs hands {_FG}:mixed_lambda_handoffs.<lambda> to async helper {_FG}:runs_it_on_the_loop"]


def selftest() -> None:
    """The lint's positive control: a blocking call placed on a loop frame must be reported (and offloaded ones must not)."""
    seen, _, allfn, new_h, handed = main(FAKE, report=False, allowed=FAKE_ALLOWED)
    frames = {c.split(":", 1)[1] for c, _ in seen}
    want = {"bad_direct", "bad_module_attr", "bad_via_helper", "bad_partial_called",
            "bad_nested_call_in_offload", "bad_alias_chain", "bad_lambda_called_here",
            "bad_generator_iterated_here", "bad_import_alias_seam"}
    handed_frames = {k.split(" hands ", 1)[0].split(":", 1)[1] for k in handed}
    want_handed = {"good_lambda_to_async_helper", "good_generator_handed_on"}
    # Explicit checks, not asserts: the control must hold under python -O too.
    if not want <= frames:
        sys.exit(f"SELFTEST FAILED: missing: {sorted(want - frames)}")
    if any(f.startswith("good_") for f in frames):
        sys.exit(f"SELFTEST FAILED: false positive: {sorted(frames)}")
    if not want_handed <= handed_frames:
        sys.exit(f"SELFTEST FAILED: not handed off: {sorted(want_handed - handed_frames)}")
    if new_h != FAKE_NEW:  # an allow-listed hand-off admits only its own helper (M1)
        sys.exit(f"SELFTEST FAILED: new hand-offs {new_h}, expected {FAKE_NEW}")
    print(f"SELFTEST OK: {len(want)} bad frames reported, 0 good frames reported, {len(want_handed)} hand-offs listed, "
          f"{len(FAKE_NEW)} new hand-off to an unlisted helper")


if __name__ == "__main__":
    gc.disable()  # the syntax trees stay in use to the end, so collecting only rescans them (half the run time)
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        selftest()
    else:
        if "--only-if-changed" in sys.argv:
            i = sys.argv.index("--only-if-changed")
            base, head = sys.argv[i + 1], sys.argv[i + 2]
            try:
                changed = git("diff", "--name-only", "--no-renames", base, head).decode().splitlines()
            except (OSError, subprocess.CalledProcessError) as exc:
                changed = None  # fail closed: an unreadable diff runs the scan
                print(f"embeddings call graph: git diff failed ({type(exc).__name__}); scanning", file=sys.stderr)
            if changed is not None and not any(
                (c.startswith(ROOT + "/") and c.endswith(".py")) or c in GATE_FILES for c in changed
            ):
                print("embeddings call graph: no app Python, scan file or backend-required.yml changed; skipped")
                sys.exit(0)
        seen, _reach, _allfn, new_h, _handed = main()
        if "--enforce" in sys.argv and (seen or new_h):
            print(f"FAIL: {len(seen)} async frame(s) call a sync embedding function on the event loop; "
                  f"{len(new_h)} new hand-off(s). Move the call off the loop (asyncio.to_thread) or use "
                  "create_embeddings_batch_async.", file=sys.stderr)
            sys.exit(1)
