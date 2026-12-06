"""Identify Python module headers and top-level definitions for source-preserving chunking."""

from __future__ import annotations

import ast
from collections.abc import Iterator

from loguru import logger

from ._code_spans import CodeBlock, SourceCodeStrategy

_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _start_line(node: ast.stmt, lines: list[str]) -> int:
    """Include every decorator, including a parenthesized expression on a later line."""
    if isinstance(node, _DEFINITIONS) and node.decorator_list:
        line = node.decorator_list[0].lineno - 1
        while line and not lines[line].lstrip().startswith("@"):
            line -= 1
        return line
    return node.lineno - 1


class PythonASTCodeChunkingStrategy(SourceCodeStrategy):
    """Keep top-level definitions grouped, with bounded source windows on parse failure."""

    ast_mode = True

    def __init__(self, language: str = "python"):
        super().__init__(language="python")

    def _symbol_blocks(self, text: str, lines: list[str], language: str) -> Iterator[CodeBlock]:
        try:
            tree = ast.parse(text)
        except (SyntaxError, TypeError, ValueError, RecursionError) as exc:
            logger.warning("Python AST parse failed; chunking the module as source: {}", exc)
            return

        header_end = len(lines)
        for index, node in enumerate(tree.body):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if (
                index == 0
                and isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue  # The module docstring belongs with the import header.
            header_end = _start_line(node, lines)
            break
        if header_end:
            yield CodeBlock(0, header_end, "imports")
        for node in tree.body:
            if isinstance(node, _DEFINITIONS):
                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                yield CodeBlock(_start_line(node, lines), node.end_lineno or node.lineno, kind, node.name)
