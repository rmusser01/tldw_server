"""TASK-13950.222 (I4, N3): the synchronous embedding seams bind the runtime's blocking functions by import alias.

The call-graph scan (``Helper_Scripts/ci/embeddings_call_graph.py``) resolves an import alias but not a module-level
assignment (``create_embedding = rt.create_embedding_for_config_blocking``). Kanban search and persona's vector index
reach the runtime through ``ChromaDB_Library``'s seams, so a seam bound by assignment would hide every on-loop caller
behind it from the scan. Pure ``ast``: no app import.
"""

from __future__ import annotations

import ast
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "app"
RT = "tldw_Server_API.app.core.Embeddings.provider_runtime"
CDL = "tldw_Server_API.app.core.Embeddings.ChromaDB_Library"
CDL_SEAMS = {
    "create_embedding": "create_embedding_for_config_blocking",
    "create_embeddings_batch": "create_embeddings_batch_for_config_blocking",
}


def _imported(node: ast.AST, module: str) -> dict[str, str]:
    """``{bound name: imported name}`` for every ``from <module> import ...`` inside ``node``."""
    bound: dict[str, str] = {}
    for child in ast.walk(node):
        if isinstance(child, ast.ImportFrom) and child.module == module:
            for alias in child.names:
                bound[alias.asname or alias.name] = alias.name
    return bound


def _function(tree: ast.Module, name: str) -> ast.FunctionDef | None:
    return next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name), None)


def chroma_seam_failures(source: str) -> list[str]:
    """Why ``ChromaDB_Library``'s seams are not bound by import alias at module level ([] when they are)."""
    tree = ast.parse(source)
    failures = []
    module_level = [n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    imported: dict[str, str] = {}
    for node in module_level:
        imported.update(_imported(node, RT))
    for seam, sink in CDL_SEAMS.items():
        if imported.get(seam) != sink:
            failures.append(f"{seam} is not imported as `{sink} as {seam}` from {RT}")
    for node in module_level:
        for child in ast.walk(node):
            targets = child.targets if isinstance(child, ast.Assign) else [child.target] if isinstance(child, ast.AnnAssign) else []
            for target in targets:
                if isinstance(target, ast.Name) and target.id in CDL_SEAMS:
                    failures.append(f"{target.id} is rebound by assignment at line {child.lineno}")
    return failures


def test_sync_seams_bind_the_blocking_sinks_by_import_alias():
    chroma = (APP / "core/Embeddings/ChromaDB_Library.py").read_text(encoding="utf-8")
    assert chroma_seam_failures(chroma) == []

    persona = ast.parse((APP / "core/Character_Chat/modules/persona_exemplar_embeddings.py").read_text(encoding="utf-8"))
    loader = _function(persona, "_load_embedding_helpers")
    assert loader is not None
    assert "create_embeddings_batch_for_config_blocking" in _imported(loader, RT).values()

    claims = ast.parse((APP / "core/Claims_Extraction/claim_vector_reconciliation.py").read_text(encoding="utf-8"))
    reconcile = _function(claims, "reconcile_claim")
    assert reconcile is not None
    assert _imported(reconcile, CDL).get("create_embeddings_batch") == "create_embeddings_batch"


def test_seam_lint_flags_an_attribute_assignment():
    by_assignment = (
        f"import {RT} as _rt\n"
        "create_embedding = _rt.create_embedding_for_config_blocking\n"
        "create_embeddings_batch = _rt.create_embeddings_batch_for_config_blocking\n"
    )
    by_alias = (
        "try:\n"
        f"    from {RT} import (\n"
        "        create_embedding_for_config_blocking as create_embedding,\n"
        "        create_embeddings_batch_for_config_blocking as create_embeddings_batch,\n"
        "    )\n"
        "except ImportError:\n"
        "    def create_embedding(*args, **kwargs):\n"
        "        raise RuntimeError('unavailable')\n"
        "    def create_embeddings_batch(*args, **kwargs):\n"
        "        raise RuntimeError('unavailable')\n"
    )

    assert len(chroma_seam_failures(by_assignment)) == 4
    assert chroma_seam_failures(by_alias) == []
