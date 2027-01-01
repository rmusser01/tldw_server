import ast, builtins, json, subprocess, sys
rev, items = sys.argv[1], json.load(open(sys.argv[2]))
DEFS = (ast.FunctionDef, ast.AsyncFunctionDef)
def parse(path, at_rev):
    text = subprocess.run(["git", "show", f"{rev}:{path}"], capture_output=True, text=True, check=True).stdout if at_rev else open(path).read()
    return ast.parse(text)
def find(tree, qual):
    node = tree
    for part in qual.split("."):
        node = next(n for n in ast.walk(node) if isinstance(n, (*DEFS, ast.ClassDef)) and n.name == part)
    return node
def span(tree, a, b):
    for n in ast.walk(tree):
        for f in ("body", "orelse", "finalbody"):
            seq = getattr(n, f, None)
            if isinstance(seq, list) and any(getattr(s, "lineno", None) == a for s in seq):
                return [s for s in seq if s.lineno >= a and s.end_lineno <= b]
    sys.exit(f"no block holds a statement starting at line {a}")
def body(fn):
    b = fn.body
    doc = b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str)
    return b[1:] if doc else b
def bound_inside(nodes):
    out = set()
    for top in nodes:
        for n in ast.walk(top):
            if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load): out.add(n.id)
            elif isinstance(n, (*DEFS, ast.Lambda)):
                a = n.args; out |= {x.arg for x in [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg] if x}
                if not isinstance(n, ast.Lambda): out.add(n.name)
            elif isinstance(n, ast.ClassDef): out.add(n.name)
            elif isinstance(n, ast.ExceptHandler) and n.name: out.add(n.name)
            elif isinstance(n, (ast.Import, ast.ImportFrom)): out |= {(x.asname or x.name).split(".")[0] for x in n.names}
    return out
def binding(tree, name):
    for top in tree.body:
        for n in ([top] if not isinstance(top, (ast.If, ast.Try)) else ast.walk(top)):
            if isinstance(n, ast.ImportFrom):
                for x in n.names:
                    if (x.asname or x.name) == name: return ("from", n.module, x.name)
            elif isinstance(n, ast.Import):
                for x in n.names:
                    if (x.asname or x.name.split(".")[0]) == name: return ("import", x.name if x.asname else name)
            elif isinstance(n, (*DEFS, ast.ClassDef)) and n.name == name: return ("local",)
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                ts = n.targets if isinstance(n, ast.Assign) else [n.target]
                if any(isinstance(y, ast.Name) and y.id == name for t in ts for y in ast.walk(t)): return ("local",)
    return None
class Norm(ast.NodeTransformer):
    def __init__(self, sub, lit, loop): self.sub, self.lit, self.loop, self.depth = sub, lit, loop, 0
    def visit_Name(self, n):
        if n.id not in self.sub: return n
        e = ast.parse(self.sub[n.id], mode="eval").body
        e.ctx = n.ctx
        return e
    def visit_Constant(self, n):
        return ast.Name(self.lit[n.value], ast.Load()) if isinstance(n.value, str) and n.value in self.lit else n
    def visit_AnnAssign(self, n):
        self.generic_visit(n)
        return ast.Assign([n.target], n.value) if n.value is not None and not isinstance(n.target, ast.Name) else n
    def _nest(self, n):
        self.depth += 1; self.generic_visit(n); self.depth -= 1; return n
    visit_For = visit_AsyncFor = visit_While = visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _nest
    def visit_Continue(self, n): return ast.Return(ast.Constant(False)) if self.loop and not self.depth else n
    def visit_Break(self, n): return ast.Return(ast.Constant(True)) if self.loop and not self.depth else n
bad = 0
for it in items:
    errs, sub, lit = [], it.get("sub", {}), it.get("lit", {})
    base, dst_tree = parse(it["src"], True), parse(it["dst"], False)
    head_src = parse(it["src"], False)
    head = find(dst_tree, it["fn"])
    if it.get("handlers"):
        k = None if it["handlers"] is True else it["handlers"]
        old = next(s for s in ast.walk(base) if isinstance(s, ast.Try) and s.lineno == it["at"][0]).handlers[:k]
        new = next(s for s in ast.walk(head) if isinstance(s, ast.Try)).handlers[:k]
    else:
        old_fn = None if isinstance(it["at"], list) else find(base, it["at"])
        old = span(base, *it["at"]) if old_fn is None else body(old_fn)
        h, t = it.get("skip", [0, 0])
        new = body(head)[h: len(body(head)) - t]
        if it.get("try_body"):
            ps = {a.arg for a in [*head.args.posonlyargs, *head.args.args, *head.args.kwonlyargs]}
            w = new[0] if len(new) == 1 else None
            if isinstance(w, ast.Try) and not w.handlers and not w.orelse and w.finalbody and all(isinstance(d, ast.Delete) and all(isinstance(x, ast.Name) and x.id in ps for x in d.targets) for d in w.finalbody): new = w.body
            else: errs.append("TRYBODY the destination body is not one Try with no handlers whose finally only deletes parameters")
        if old_fn is not None:
            pre = it.get("prepend", [])
            got = [a.arg for a in head.args.args[: len(pre)]]
            if got != pre: errs.append(f"SIG prepend {got} != {pre}")
            na = ast.arguments(posonlyargs=head.args.posonlyargs, args=head.args.args[len(pre):], vararg=head.args.vararg, kwonlyargs=head.args.kwonlyargs, kw_defaults=head.args.kw_defaults, kwarg=head.args.kwarg, defaults=head.args.defaults)
            for what, a, b in (("type", type(old_fn).__name__, type(head).__name__), ("args", ast.dump(old_fn.args), ast.dump(na)),
                               ("decorators", [ast.dump(d) for d in old_fn.decorator_list], [ast.dump(d) for d in head.decorator_list]),
                               ("returns", ast.dump(old_fn.returns) if old_fn.returns else None, ast.dump(head.returns) if head.returns else None)):
                if a != b: errs.append(f"SIG {what}")
    clash = set(sub) & bound_inside(old)
    if clash: errs.append(f"SCOPE sub names bound in a nested scope: {sorted(clash)}")
    keep = lambda s, k: Norm(sub if k else {}, lit if k else {}, it.get("loop", False) and k).visit(s)
    if [ast.dump(keep(s, True)) for s in old] != [ast.dump(keep(s, False)) for s in new]: errs.append("BODY differs")
    dotted = it["dst"].removesuffix(".py").replace("/", ".")
    local = bound_inside([head]) | {a.arg for a in [*head.args.args, *head.args.kwonlyargs]} | set(lit.values()) | {"logger"}
    for name in sorted({n.id for s in new for n in ast.walk(s) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - local):
        if hasattr(builtins, name): continue
        b_src, b_dst, b_head = binding(base, name), binding(dst_tree, name), binding(head_src, name)
        ok = (b_src == b_dst and (b_src not in (("local",), None) or it["src"] == it["dst"])) \
            or (b_dst == ("local",) and b_head in (("from", dotted, name), None)) \
            or (b_src == ("local",) and b_dst is not None and b_dst[0] == "from" and b_head == b_dst)
        if not ok: errs.append(f"BIND {name}: base {b_src}, dst {b_dst}, head src {b_head}")
    bad += bool(errs)
    print(("OK   " if not errs else "DIFF ") + f'{it["src"]}:{it["at"]} -> {it["dst"]}:{it["fn"]}' + "".join(f"\n     {e}" for e in errs))
sys.exit(1 if bad else 0)
