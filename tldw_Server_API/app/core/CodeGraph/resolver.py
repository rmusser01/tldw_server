"""Conservative cross-file reference resolution for native CodeGraph indexes."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib.util import resolve_name
from pathlib import PurePosixPath
from typing import Any

from tldw_Server_API.app.core.CodeGraph.models import (
    CodeGraphEdge,
    CodeGraphNode,
    StoredCodeGraphReference,
    make_edge_id,
)
from tldw_Server_API.app.core.DB_Management.codegraph.repository import CodeGraphRepository


@dataclass(frozen=True)
class ResolutionResult:
    """Summary returned by one cross-file resolution pass."""

    resolved_calls: int = 0
    resolved_imports: int = 0
    stale_resolutions_cleared: int = 0
    truncated: bool = False
    import_nodes_scanned: int = 0
    references_scanned: int = 0


@dataclass(frozen=True)
class _ImportBinding:
    """One local import binding in a source file."""

    local_name: str
    target_node: CodeGraphNode | None


_BindingIndex = dict[str, dict[str, _ImportBinding]]


class CodeGraphReferenceResolver:
    """Resolve import-driven references against already indexed workspace nodes."""

    def __init__(self, repository: CodeGraphRepository) -> None:
        self._repository = repository

    def resolve(
        self,
        *,
        source_file_paths: set[str] | frozenset[str] | None = None,
        max_import_nodes: int | None = None,
        max_refs: int | None = None,
        deadline_monotonic: float | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> ResolutionResult:
        """Resolve currently unresolved refs and write deterministic graph edges."""
        clock = monotonic or time.monotonic
        if _deadline_expired(deadline_monotonic, clock):
            return ResolutionResult(truncated=True)

        stale = self._repository.clear_stale_reference_resolutions(file_paths=source_file_paths)
        if _deadline_expired(deadline_monotonic, clock):
            return ResolutionResult(truncated=True, stale_resolutions_cleared=stale)
        import_nodes = self._repository.list_import_nodes(
            file_paths=source_file_paths,
            limit=_limit_plus_one(max_import_nodes),
        )
        # Only cache immutable node lookups during this pass. Each site still gets its own edge.
        lookup_member = cache(self._resolve_target_in_file)
        lookup_module = cache(self._find_module_node)
        lookup_module_for_file = cache(self._repository.find_module_node_for_file)
        lookup_node = cache(self._repository.get_node)

        selected = import_nodes if max_import_nodes is None else import_nodes[: max(1, int(max_import_nodes))]
        bindings, import_edges, evaluated = self._build_import_bindings(
            selected,
            deadline_monotonic=deadline_monotonic,
            monotonic=clock,
            lookup_member=lookup_member,
            lookup_module=lookup_module,
            lookup_module_for_file=lookup_module_for_file,
            lookup_node=lookup_node,
        )
        truncated = evaluated < len(import_nodes)
        # A later import in the same file can shadow an earlier alias. Only resolve
        # calls after seeing that file's complete binding list.
        incomplete_file = import_nodes[evaluated].file_path if truncated else None
        stale += self._repository.reconcile_import_edges(selected[:evaluated], import_edges)

        if _deadline_expired(deadline_monotonic, clock):
            return ResolutionResult(
                resolved_imports=len(import_edges),
                stale_resolutions_cleared=stale,
                truncated=True,
                import_nodes_scanned=evaluated,
            )
        references = self._repository.list_references_for_resolution(
            file_paths=source_file_paths,
            limit=_limit_plus_one(max_refs),
        )
        truncated = truncated or _over_limit(references, max_refs)
        if max_refs is not None:
            references = references[:max_refs]

        resolved_references: list[tuple[int, CodeGraphEdge, str]] = []
        for reference in references:
            if _deadline_expired(deadline_monotonic, clock):
                truncated = True
                break
            if reference.reference_kind != "call" or reference.file_path == incomplete_file:
                continue
            target = self._resolve_call_reference(reference, bindings, lookup_member)
            if target is None:
                continue
            line = int(reference.line or 0)
            column = int(reference.column or 0)
            edge = CodeGraphEdge(
                id=make_edge_id(reference.from_node_id, "calls", target.id, reference.file_path, line, column),
                source=reference.from_node_id,
                target=target.id,
                kind="calls",
                file_path=reference.file_path,
                line=reference.line,
                column=reference.column,
                metadata={"resolved_by": "import_binding"},
                provenance="codegraph_resolver",
            )
            resolved_references.append((reference.id, edge, "import_binding"))

        if resolved_references:
            self._repository.mark_references_resolved(resolved_references)

        return ResolutionResult(
            resolved_calls=len(resolved_references),
            resolved_imports=len(import_edges),
            stale_resolutions_cleared=stale,
            truncated=truncated or _deadline_expired(deadline_monotonic, clock),
            import_nodes_scanned=evaluated,
            references_scanned=len(references),
        )

    def _find_module_node(self, qualified_name: str, language: str | None) -> CodeGraphNode | None:
        return self._repository.find_module_node(qualified_name, language=language)

    def _build_import_bindings(
        self,
        import_nodes: list[CodeGraphNode],
        *,
        deadline_monotonic: float | None,
        monotonic: Callable[[], float],
        lookup_member: Callable[[str, str], CodeGraphNode | None],
        lookup_module: Callable[[str, str | None], CodeGraphNode | None],
        lookup_module_for_file: Callable[[str], CodeGraphNode | None],
        lookup_node: Callable[[str], CodeGraphNode | None],
    ) -> tuple[_BindingIndex, list[CodeGraphEdge], int]:
        """Build bindings and edges for the same fully evaluated prefix of import nodes."""
        by_local_name: _BindingIndex = {}
        plain_python_heads: dict[str, set[str]] = {}
        edges: list[CodeGraphEdge] = []
        evaluated = 0
        for import_node in import_nodes:
            if _deadline_expired(deadline_monotonic, monotonic):
                break
            binding = self._binding_for_import_node(
                import_node,
                lookup_member=lookup_member,
                lookup_module=lookup_module,
                lookup_module_for_file=lookup_module_for_file,
                lookup_node=lookup_node,
            )
            evaluated += 1
            if binding is None:
                continue
            file_bindings = by_local_name.setdefault(import_node.file_path, {})
            # Python binds the head of "import pkg.tools", but a call must match
            # the whole imported path. Multiple modules can share the same head.
            is_unaliased_python_import = (
                import_node.language == "python"
                and import_node.metadata.get("form") == "import"
                and not import_node.metadata.get("alias")
            )
            key = import_node.qualified_name if is_unaliased_python_import else binding.local_name
            if import_node.language == "python":
                file_heads = plain_python_heads.setdefault(import_node.file_path, set())
                head = binding.local_name
                if is_unaliased_python_import:
                    if "." in key and head not in file_heads:
                        file_bindings.pop(head, None)
                    file_heads.add(head)
                else:
                    dotted_prefix = f"{head}."
                    for stale_key in [k for k in file_bindings if k.startswith(dotted_prefix)]:
                        file_bindings.pop(stale_key, None)
                    file_heads.discard(head)
            file_bindings[key] = binding
            target = binding.target_node
            if target is not None:
                edges.append(
                    CodeGraphEdge(
                        id=make_edge_id(
                            import_node.id,
                            "imports",
                            target.id,
                            import_node.file_path,
                            int(import_node.start_line or 0),
                            int(import_node.start_column or 0),
                        ),
                        source=import_node.id,
                        target=target.id,
                        kind="imports",
                        file_path=import_node.file_path,
                        line=import_node.start_line,
                        column=import_node.start_column,
                        metadata={"local_name": binding.local_name},
                        provenance="codegraph_resolver",
                    )
                )
        return by_local_name, edges, evaluated

    def _binding_for_import_node(
        self,
        import_node: CodeGraphNode,
        *,
        lookup_member: Callable[[str, str], CodeGraphNode | None],
        lookup_module: Callable[[str, str | None], CodeGraphNode | None],
        lookup_module_for_file: Callable[[str], CodeGraphNode | None],
        lookup_node: Callable[[str], CodeGraphNode | None],
    ) -> _ImportBinding | None:
        metadata = dict(import_node.metadata)
        if import_node.language == "python":
            return self._python_binding(
                import_node,
                metadata,
                lookup_member=lookup_member,
                lookup_module=lookup_module,
            )
        if import_node.language in {"javascript", "typescript"}:
            return self._js_ts_binding(
                import_node,
                metadata,
                lookup_member=lookup_member,
                lookup_module_for_file=lookup_module_for_file,
                lookup_node=lookup_node,
            )
        return None

    def _python_binding(
        self,
        import_node: CodeGraphNode,
        metadata: dict[str, Any],
        *,
        lookup_member: Callable[[str, str], CodeGraphNode | None],
        lookup_module: Callable[[str, str | None], CodeGraphNode | None],
    ) -> _ImportBinding | None:
        imported = str(metadata.get("imported") or import_node.qualified_name or "").strip()
        if not imported:
            return None
        if imported.startswith("."):
            package = ".".join(PurePosixPath(import_node.file_path).parent.parts)
            try:
                imported = resolve_name(imported, package)
            except ImportError:
                return None
        local_name = str(metadata.get("alias") or import_node.name).strip()
        if not local_name:
            return None
        target = self._resolve_python_import(
            imported,
            module_only=metadata.get("form") == "import",
            lookup_member=lookup_member,
            lookup_module=lookup_module,
        )
        return _ImportBinding(
            local_name=local_name,
            target_node=target,
        )

    def _js_ts_binding(
        self,
        import_node: CodeGraphNode,
        metadata: dict[str, Any],
        *,
        lookup_member: Callable[[str, str], CodeGraphNode | None],
        lookup_module_for_file: Callable[[str], CodeGraphNode | None],
        lookup_node: Callable[[str], CodeGraphNode | None],
    ) -> _ImportBinding | None:
        resolved_path = metadata.get("resolved_path")
        if not isinstance(resolved_path, str) or not resolved_path:
            return None
        imported = str(metadata.get("imported") or import_node.name).strip()
        local_name = str(metadata.get("alias") or import_node.name).strip()
        if not imported or not local_name:
            return None
        if imported in {"namespace", "side_effect", "default"}:
            target = lookup_module_for_file(resolved_path)
            if imported == "default":
                default_id = target.metadata.get("default_export_id") if target else None
                target = lookup_node(default_id) if default_id else None
        else:
            target = lookup_member(resolved_path, imported)
        return _ImportBinding(
            local_name=local_name,
            target_node=target,
        )

    def _resolve_python_import(
        self,
        imported: str,
        *,
        module_only: bool,
        lookup_member: Callable[[str, str], CodeGraphNode | None],
        lookup_module: Callable[[str, str | None], CodeGraphNode | None],
    ) -> CodeGraphNode | None:
        module = lookup_module(imported, "python")
        if module is not None:
            return module

        module_name, _, symbol_name = imported.rpartition(".")
        if module_only or not module_name:
            return None
        module = lookup_module(module_name, "python")
        if module is None:
            return None
        return lookup_member(module.file_path, symbol_name)

    def _resolve_target_in_file(self, file_path: str, imported: str) -> CodeGraphNode | None:
        candidates = self._repository.find_nodes_by_file_and_name(file_path=file_path, name=imported)
        for node in candidates:
            if node.kind not in {"import", "module"} and "exported" in node.flags:
                return node
        for node in candidates:
            if node.kind not in {"import", "module"}:
                return node
        return None

    @staticmethod
    def _resolve_call_reference(
        reference: StoredCodeGraphReference,
        bindings: _BindingIndex,
        lookup_member: Callable[[str, str], CodeGraphNode | None],
    ) -> CodeGraphNode | None:
        names = bindings.get(reference.file_path, {})
        name = reference.reference_name
        binding = names.get(name)
        if binding is not None:
            target = binding.target_node
            return target if target is not None and target.kind != "module" else None

        prefix, _, member = name.rpartition(".")
        while prefix:
            binding = names.get(prefix)
            if binding is not None:
                if binding.target_node is not None:
                    return lookup_member(binding.target_node.file_path, member)
                return None
            prefix = prefix.rpartition(".")[0]
        return None


def _deadline_expired(deadline_monotonic: float | None, monotonic: Callable[[], float]) -> bool:
    """Return whether a caller-provided foreground time budget is exhausted."""
    return deadline_monotonic is not None and monotonic() >= deadline_monotonic


def _limit_plus_one(limit: int | None) -> int | None:
    """Return a SQLite row cap that lets callers detect deterministic truncation."""
    if limit is None:
        return None
    return max(1, int(limit)) + 1


def _over_limit(items: list[object], limit: int | None) -> bool:
    """Return whether a result list includes the extra row used to detect truncation."""
    return limit is not None and len(items) > max(1, int(limit))


__all__ = ["CodeGraphReferenceResolver", "ResolutionResult"]
