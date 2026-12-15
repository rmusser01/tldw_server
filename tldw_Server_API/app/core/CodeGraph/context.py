"""Bounded source-context assembly for native CodeGraph tools."""

from __future__ import annotations

import re
from dataclasses import dataclass
from io import TextIOWrapper
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.CodeGraph.models import CodeGraphNode, codegraph_node_to_dict
from tldw_Server_API.app.core.CodeGraph.python_source import python_source_encoding

_SNIPPET_CONTEXT_LINES = 3
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


@dataclass
class _ContextBudget:
    """Account for every occurrence of source text in the response."""

    remaining: int
    truncated: bool = False

    def take(self, text: str) -> str:
        """Take only the prefix that fits, counting Unicode characters."""
        if len(text) > self.remaining:
            text = text[: self.remaining]
            self.truncated = True
        self.remaining -= len(text)
        return text

    def metadata(self, value: Any) -> Any:
        """Bound nested extractor values without modifying repository results."""
        if isinstance(value, str):
            return self.take(value)
        if isinstance(value, dict):
            return {key: self.metadata(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.metadata(item) for item in value]
        return value

    def fields(self, record: dict[str, Any], *keys: str) -> None:
        """Charge selected fields in a response-owned copy."""
        for key in keys:
            if key in record:
                record[key] = self.metadata(record[key])

    def relationship(self, edge: dict[str, Any]) -> dict[str, Any]:
        """Account for both endpoint copies, keeping the stable graph IDs intact."""
        result = dict(edge)
        self.fields(result, "file_path", "metadata")
        for side in ("source", "target"):
            if isinstance(edge.get(side), dict):
                endpoint = dict(edge[side])
                self.fields(endpoint, "name", "qualified_name", "file_path", "signature", "docstring", "metadata")
                result[side] = endpoint
        return result


class CodeGraphContextBuilder:
    """Build a compact, workspace-bounded source context payload."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        max_context_chars: int,
        max_file_size_bytes: int,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.max_context_chars = max(0, int(max_context_chars))
        self.max_file_size_bytes = max(0, int(max_file_size_bytes))

    def build(
        self,
        *,
        task: str,
        nodes: tuple[CodeGraphNode, ...],
        relationships: tuple[dict[str, Any], ...],
        max_files: int,
        include_code: bool,
    ) -> dict[str, Any]:
        """Return task-oriented nodes, relationships, files, and source snippets."""
        grouped = _group_nodes_by_file(nodes, max_files=max(1, int(max_files)))
        files: list[dict[str, Any]] = []
        budget = _ContextBudget(self.max_context_chars)
        symbols = [codegraph_node_to_dict(node) for node in nodes]
        for symbol in symbols:
            budget.fields(symbol, "name", "qualified_name", "file_path")
        skipped_files = 0

        for file_path, file_nodes in grouped:
            resolved = self._resolve_workspace_file(file_path)
            if resolved is None:
                skipped_files += 1
                continue

            file_context: dict[str, Any] = {
                "path": budget.take(file_path),
                "language": _dominant_language(file_nodes),
                "exists": resolved.exists(),
                "snippets": [],
                "errors": [],
            }
            if not resolved.exists():
                file_context["errors"].append("source file not found")
                files.append(file_context)
                continue

            if not resolved.is_file():
                file_context["errors"].append("source path is not a file")
                files.append(file_context)
                continue

            try:
                size = resolved.stat().st_size
            except OSError as exc:
                file_context["errors"].append(f"source file stat failed: {exc.strerror or exc.__class__.__name__}")
                files.append(file_context)
                continue

            if size > self.max_file_size_bytes:
                file_context["errors"].append("source file exceeds max_file_size_bytes")
                files.append(file_context)
                continue

            if include_code and not budget.truncated:
                try:
                    with resolved.open("rb") as raw:
                        python = file_context["language"] == "python"
                        encoding = python_source_encoding(raw, for_context=True) if python else "utf-8"
                        with TextIOWrapper(raw, encoding=encoding, errors="strict" if python else "replace") as stream:
                            file_context["snippets"] = _read_snippets(stream, file_nodes, budget, python=python)
                except (SyntaxError, LookupError, ValueError) as exc:
                    # Codec errors can embed source text, including an entire declaration.
                    file_context["errors"].append(f"source file decoding failed: {type(exc).__name__}")
                except OSError as exc:
                    file_context["errors"].append(f"source file read failed: {exc.strerror or exc.__class__.__name__}")
            files.append(file_context)

        for symbol in symbols:
            budget.fields(symbol, "signature", "docstring", "metadata")
        edges = [budget.relationship(edge) for edge in relationships]

        return {
            "task": task,
            "nodes": symbols,
            "relationships": edges,
            "files": files,
            "truncation": {
                "max_context_chars": self.max_context_chars,
                "used_chars": self.max_context_chars - budget.remaining,
                "truncated": budget.truncated,
                "skipped_files": skipped_files,
            },
        }

    def _resolve_workspace_file(self, file_path: str) -> Path | None:
        candidate = Path(file_path)
        if candidate.is_absolute() or ".." in candidate.parts:
            return None
        resolved = (self.workspace_root / candidate).resolve(strict=False)
        try:
            resolved.relative_to(self.workspace_root)
        except ValueError:
            return None
        return resolved


def _group_nodes_by_file(
    nodes: tuple[CodeGraphNode, ...],
    *,
    max_files: int,
) -> list[tuple[str, list[CodeGraphNode]]]:
    grouped: dict[str, list[CodeGraphNode]] = {}
    for node in nodes:
        if node.file_path not in grouped and len(grouped) >= max_files:
            continue
        grouped.setdefault(node.file_path, []).append(node)
    return list(grouped.items())


def rank_context_nodes(
    task: str,
    nodes: tuple[CodeGraphNode, ...],
    *,
    relationships: tuple[dict[str, Any], ...],
) -> tuple[CodeGraphNode, ...]:
    """Return context nodes ordered by task-token relevance and graph proximity."""
    tokens = _task_tokens(task)
    candidate_ids = {node.id for node in nodes}
    relationship_counts = _relationship_endpoint_counts(relationships, candidate_ids=candidate_ids)
    indexed_nodes = tuple(enumerate(nodes))

    return tuple(
        node
        for _index, node in sorted(
            indexed_nodes,
            key=lambda item: _ranking_key(item[0], item[1], tokens, relationship_counts),
        )
    )


def context_search_terms(task: str) -> tuple[str, ...]:
    """Return a deterministic sequence of search terms for a context task."""
    stripped = task.strip()
    terms: dict[str, None] = {}
    if stripped:
        terms[stripped] = None
    for token in _task_tokens(stripped):
        terms.setdefault(token, None)
    return tuple(terms)


def _dominant_language(nodes: list[CodeGraphNode]) -> str | None:
    for node in nodes:
        if node.language:
            return node.language
    return None


def _task_tokens(task: str) -> tuple[str, ...]:
    """Tokenize a task string into deterministic lowercase search terms."""
    seen: dict[str, None] = {}
    for match in _TOKEN_RE.finditer(task.lower()):
        token = match.group(0).strip("_")
        if len(token) >= 2:
            seen.setdefault(token, None)
    return tuple(seen)


def _relationship_endpoint_counts(
    relationships: tuple[dict[str, Any], ...],
    *,
    candidate_ids: set[str],
) -> dict[str, int]:
    """Count candidate ids that participate in candidate-to-candidate relationships."""
    counts: dict[str, int] = {}
    for relationship in relationships:
        source_id = _relationship_endpoint_id(relationship, "source")
        target_id = _relationship_endpoint_id(relationship, "target")
        if source_id not in candidate_ids or target_id not in candidate_ids:
            continue
        counts[source_id] = counts.get(source_id, 0) + 1
        counts[target_id] = counts.get(target_id, 0) + 1
    return counts


def _relationship_endpoint_id(relationship: dict[str, Any], endpoint_name: str) -> str | None:
    endpoint = relationship.get(endpoint_name)
    if not isinstance(endpoint, dict):
        return None
    node_id = endpoint.get("id")
    if not isinstance(node_id, str) or not node_id:
        return None
    return node_id


def _ranking_key(
    original_index: int,
    node: CodeGraphNode,
    tokens: tuple[str, ...],
    relationship_counts: dict[str, int],
) -> tuple[int, int, int]:
    """Build a stable sort key where lower values represent more relevant context."""
    relevance_score = _node_relevance_score(node, tokens)
    relationship_score = relationship_counts.get(node.id, 0)
    return (
        -relevance_score,
        -relationship_score,
        original_index,
    )


def _node_relevance_score(node: CodeGraphNode, tokens: tuple[str, ...]) -> int:
    """Score a node by exact and partial task-token matches in public identity fields."""
    if not tokens:
        return 0
    fields = (
        node.name.lower(),
        node.qualified_name.lower(),
        node.file_path.lower(),
    )
    score = 0
    for token in tokens:
        for field in fields:
            if field == token:
                score += 8
            elif field.endswith(f".{token}") or field.endswith(f"/{token}") or f"/{token}." in field:
                score += 5
            elif token in field:
                score += 2
    return score


# TextIOWrapper handles CR and CRLF. Non-Python files historically used str.splitlines().
_EXTRA_BREAKS = str.maketrans(dict.fromkeys("\v\f\x1c\x1d\x1e\x85\u2028\u2029", "\n"))
_BLOCK_SIZE = 8192


def _read_snippets(
    stream: TextIOWrapper,
    nodes: list[CodeGraphNode],
    budget: _ContextBudget,
    *,
    python: bool,
) -> list[dict[str, Any]]:
    """Read ranked windows without splitting a whole file or joining an oversized span."""
    snippets: list[dict[str, Any]] = []
    # Retain one seek cookie per visited block, so out-of-order windows need not
    # rescan the file. A block can start midway through a physical line.
    bookmarks = {1: 0}
    remaining = budget.remaining
    truncated = False
    for node in nodes:
        first = max(1, int(node.start_line or 1))
        start = max(1, first - _SNIPPET_CONTEXT_LINES)
        end = max(first, int(node.end_line or first)) + _SNIPPET_CONTEXT_LINES
        line = max(key for key in bookmarks if key < start) if start > 1 else 1
        stream.seek(bookmarks[line])
        pieces: list[str] = []
        last_line = line - 1
        # One newline may be the final terminator, so keep two lookahead
        # characters to distinguish an exact fit from an omitted blank line.
        available = remaining + 2
        while available and line <= end:
            chunk = stream.read(_BLOCK_SIZE)
            if not chunk:
                break
            if not python:
                chunk = chunk.translate(_EXTRA_BREAKS)
            next_line = line + chunk.count("\n")
            last_line = next_line - int(chunk.endswith("\n"))
            bookmarks.setdefault(next_line, stream.tell())
            if next_line >= start:
                offset = 0
                while line < start:
                    offset = chunk.index("\n", offset) + 1
                    line += 1
                piece = chunk[offset : offset + available]
                if next_line > end:
                    piece = "\n".join(piece.split("\n", end - line + 1)[: end - line + 1])
                pieces.append(piece)
                available -= len(piece)
            line = next_line
        text = "".join(pieces)
        if line <= end:
            text = text.removesuffix("\n")
        truncated = len(text) > remaining
        text = text[:remaining]
        snippets.append(
            {
                "node_id": node.id,
                "start_line": start if last_line else 1,
                "end_line": start + text.count("\n") if truncated else min(end, last_line),
                "text": text,
                "truncated": truncated,
            }
        )
        remaining -= len(text)
        if truncated:
            break

    # Commit the charge only once the entire file has decoded successfully.
    budget.remaining = remaining
    budget.truncated |= truncated
    return snippets
