"""Inputs that determine whether a stored per-file graph is reusable."""
from __future__ import annotations

import json
import sys
from importlib import metadata
from pathlib import Path

from .extractors.js_ts_imports import load_js_ts_project_config, resolve_js_ts_import_with_config
from .models import ExtractionResult

# Bump when extraction changes the meaning of persisted graph rows.
EXTRACTION_VERSION = 1


def extraction_generation(workspace_key: str, language: str, extractor_version: int = 1) -> str:
    """Include the workspace identity and the parser implementation used to produce node IDs and spans."""
    versions: list[str | None] = [sys.implementation.cache_tag]
    if language != "python":
        grammar = "c_sharp" if language == "csharp" else language
        for package in ("tree-sitter", f"tree-sitter-{grammar}"):
            try:
                versions.append(metadata.version(package))
            except metadata.PackageNotFoundError:
                versions.append(None)
    generation = [EXTRACTION_VERSION, workspace_key, language, versions]
    if extractor_version != 1:
        generation.append(extractor_version)
    return json.dumps(generation)


def imports_match(imports: str, root: Path, path: str) -> bool:
    """Check filesystem-sensitive JS/TS bindings without parsing the source again."""
    if not imports:
        return True
    try:
        previous = json.loads(imports)
        if not isinstance(previous, dict):
            return False
        config = load_js_ts_project_config(root, path)
        for specifier, recorded in previous.items():
            current = resolve_js_ts_import_with_config(root, path, specifier, config)
            if [current.resolution_kind, current.resolved_path, current.reason, list(current.candidates)] != recorded:
                return False
    except (OSError, ValueError, RuntimeError):
        # Let the extractor report inaccessible or invalid configuration through its normal per-file result.
        return False
    return True


def extracted_imports(language: str, result: ExtractionResult) -> str:
    """Remember the resolutions actually seen by the extractor, including missing alias candidates."""
    if language not in {"javascript", "typescript"}:
        return ""
    candidates = {ref.from_node_id: ref.candidates for ref in result.unresolved_refs if ref.reference_kind == "import"}
    bindings = {
        node.metadata["source"]: [
            node.metadata["resolution_kind"], node.metadata.get("resolved_path"),
            node.metadata.get("resolution_reason"), candidates.get(node.id, ()),
        ]
        for node in result.nodes if node.kind == "import" and "resolution_kind" in node.metadata
    }
    return json.dumps(bindings, sort_keys=True)
