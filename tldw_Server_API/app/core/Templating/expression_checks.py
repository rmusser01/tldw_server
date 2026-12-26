"""Expression-only syntax shared by dictionary validation and rendering."""

from collections.abc import Iterator, Set

from jinja2 import Environment, nodes

_DISALLOWED_NODE_TYPES = (
    nodes.For,
    nodes.If,
    nodes.Macro,
    nodes.Block,
    nodes.Import,
    nodes.FromImport,
    nodes.Include,
    nodes.Assign,
    nodes.AssignBlock,
    nodes.CallBlock,
    nodes.FilterBlock,
    nodes.Extends,
    nodes.With,
    nodes.ScopedEvalContextModifier,
    nodes.Mul,
    nodes.Pow,
)

_MATCH_METHODS = frozenset({"end", "group", "groupdict", "groups", "start"})


class ForbiddenBlockTag(ValueError):
    """The source contains a statement delimiter, including a raw block."""


def parse_expression(source: str, env: Environment) -> nodes.Template:
    """Check raw delimiters before Jinja can discard them and parse once."""
    if "{%" in source:
        raise ForbiddenBlockTag("Forbidden construct in template: BlockTag")
    return env.parse(source)


def expression_violations(tree: nodes.Template, allowed_functions: Set[str]) -> Iterator[tuple[str, str]]:
    """Yield violations in traversal order for the caller's allowed functions."""
    for node in tree.find_all(nodes.Node):
        if isinstance(node, _DISALLOWED_NODE_TYPES):
            yield "construct", type(node).__name__
        if not isinstance(node, nodes.Call):
            continue
        target = node.node
        if isinstance(target, nodes.Name):
            if target.name not in allowed_functions:
                yield "function", target.name
        elif isinstance(target, nodes.Getattr):
            root = target.node
            while isinstance(root, (nodes.Getattr, nodes.Getitem)):
                root = root.node
            if not isinstance(root, nodes.Name) or root.name != "match" or target.attr not in _MATCH_METHODS:
                yield "method call", target.attr
        else:
            yield "callable", type(target).__name__
