# template_initialization.py
"""
Initialize built-in chunking templates in the database.
This module loads templates from JSON files and seeds them into the database.
"""

import contextlib
import importlib.resources as ires
import json
from collections.abc import Iterator
from pathlib import Path
from sqlite3 import Error as SQLiteError
from typing import Any, Protocol

from loguru import logger

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import (
    MediaDbLike,
    _replace_builtin_template,
    managed_media_database,
)
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError

_TEMPLATE_IO_EXCEPTIONS = (AttributeError, OSError, TypeError, ValueError)
_TEMPLATE_INIT_EXCEPTIONS = (
    DatabaseError,
    LookupError,
    OSError,
    RuntimeError,
    SQLiteError,
    TypeError,
    ValueError,
)


class _TemplateDatabase(MediaDbLike, Protocol):
    def seed_builtin_templates(self, templates: list[dict[str, Any]]) -> int: ...

    def list_chunking_templates(
        self,
        *,
        include_builtin: bool,
        include_custom: bool,
    ) -> list[dict[str, Any]]: ...


def _is_template_database(value: Any) -> bool:
    return value is not None and all(
        callable(getattr(value, method_name, None))
        for method_name in (
            "seed_builtin_templates",
            "list_chunking_templates",
        )
    )


def load_builtin_templates() -> list[dict[str, Any]]:
    """
    Load all built-in templates from the template_library directory.

    Returns:
        Template dictionaries, or an empty list if a resource is unreadable.
    """
    templates: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    def _read_directory(directory: Any) -> None:
        for entry in directory.iterdir():
            if not entry.name.endswith(".json"):
                continue
            with entry.open("r", encoding="utf-8") as stream:
                definition = json.load(stream)
            name = definition.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"Missing template name in {entry.name}")
            if name in seen_names:
                continue
            templates.append(
                {
                    "name": name,
                    "description": definition.get("description", ""),
                    "tags": definition.get("tags", []),
                    "template": definition,
                }
            )
            seen_names.add(name)

    # A broken package must not replace a persisted catalog with a partial
    # selection or the minimal defaults intended for installations without files.
    try:
        directory = ires.files("tldw_Server_API.app.core.Chunking").joinpath("template_library")
    except _TEMPLATE_IO_EXCEPTIONS as exc:
        logger.debug("Using filesystem path for chunking templates: {}", exc)
        directory = Path(__file__).parent / "template_library"
    try:
        if directory.is_dir():
            _read_directory(directory)
        if not templates:
            local = Path(__file__).parent / "template_library"
            if local != directory and local.is_dir():
                _read_directory(local)
    except _TEMPLATE_IO_EXCEPTIONS as exc:
        logger.error("Unable to read the complete chunking template catalog: {}", exc)
        return []

    # Minimal built-ins for installations without packaged JSON files.
    if not templates:
        logger.warning("No built-in chunking templates found via resources or filesystem; using minimal fallbacks")
        minimal: list[dict[str, Any]] = [
            {
                'name': 'academic_paper',
                'description': 'Template for processing academic papers',
                'tags': ['academic', 'research', 'papers'],
                'template': {
                    'name': 'academic_paper',
                    'preprocessing': [
                        {'operation': 'normalize_whitespace', 'config': {'max_line_breaks': 2}},
                        {'operation': 'extract_sections', 'config': {'pattern': r'^#+\s+(.+)$'}},
                    ],
                    'chunking': {'method': 'sentences', 'config': {'max_size': 5, 'overlap': 1}},
                    'postprocessing': [
                        {'operation': 'filter_empty', 'config': {'min_length': 20}},
                        {'operation': 'merge_small', 'config': {'min_size': 200}},
                    ],
                },
            },
            {
                'name': 'code_documentation',
                'description': 'Template for processing code documentation',
                'tags': ['code', 'docs'],
                'template': {
                    'name': 'code_documentation',
                    'preprocessing': [{'operation': 'clean_markdown', 'config': {'remove_images': True}}],
                    'chunking': {
                        'method': 'structure_aware',
                        'config': {'max_size': 500, 'overlap': 50, 'preserve_code_blocks': True, 'preserve_headers': True},
                    },
                    'postprocessing': [{'operation': 'filter_empty', 'config': {'min_length': 50}}],
                },
            },
            {
                'name': 'chat_conversation',
                'description': 'Template for processing chat conversations',
                'tags': ['chat', 'conversation'],
                'template': {
                    'name': 'chat_conversation',
                    'preprocessing': [{'operation': 'normalize_whitespace', 'config': {'max_line_breaks': 1}}],
                    'chunking': {'method': 'sentences', 'config': {'max_size': 10, 'overlap': 2}},
                    'postprocessing': [{'operation': 'add_overlap', 'config': {'size': 100, 'marker': '---'}}],
                },
            },
            {
                'name': 'book_chapters',
                'description': 'Template for processing book chapters',
                'tags': ['books', 'chapters'],
                'template': {
                    'name': 'book_chapters',
                    'preprocessing': [{'operation': 'normalize_whitespace', 'config': {'max_line_breaks': 2}}],
                    'chunking': {'method': 'ebook_chapters', 'config': {'max_size': 1200, 'overlap': 100}},
                    'postprocessing': [{'operation': 'filter_empty', 'config': {'min_length': 50}}],
                },
            },
            {
                'name': 'transcript_dialogue',
                'description': 'Template for processing transcripts and dialogue',
                'tags': ['transcript', 'dialogue', 'audio'],
                'template': {
                    'name': 'transcript_dialogue',
                    'preprocessing': [{'operation': 'normalize_whitespace', 'config': {'max_line_breaks': 1}}],
                    'chunking': {'method': 'sentences', 'config': {'max_size': 8, 'overlap': 2}},
                    'postprocessing': [{'operation': 'merge_small', 'config': {'min_size': 80}}],
                },
            },
            {
                'name': 'legal_document',
                'description': 'Template for processing legal documents',
                'tags': ['legal', 'contracts'],
                'template': {
                    'name': 'legal_document',
                    'preprocessing': [{'operation': 'normalize_whitespace', 'config': {'max_line_breaks': 2}}],
                    'chunking': {'method': 'paragraphs', 'config': {'max_size': 1, 'overlap': 0}},
                    'postprocessing': [{'operation': 'filter_empty', 'config': {'min_length': 50}}],
                },
            },
        ]
        templates.extend(minimal)

    return templates


def _resolve_default_media_db_path() -> str:
    return str(DatabasePaths.get_media_db_path(DatabasePaths.get_single_user_id()))


@contextlib.contextmanager
def _resolve_template_db(
    db_path: str | _TemplateDatabase | None,
    client_id: str,
    db: _TemplateDatabase | None,
) -> Iterator[_TemplateDatabase]:
    if db is None and _is_template_database(db_path):
        db = db_path
    if db is not None:
        yield db
        return

    resolved_db_path = db_path if isinstance(db_path, str) else _resolve_default_media_db_path()
    with managed_media_database(
        client_id=client_id,
        db_path=resolved_db_path,
        initialize=False,
    ) as owned_db:
        yield owned_db


def _current_catalog(db: _TemplateDatabase) -> dict[str, dict[str, Any]]:
    """Index only live built-ins so custom rows cannot satisfy readiness."""
    return {
        row["name"]: row
        for row in db.list_chunking_templates(include_builtin=True, include_custom=False)
        if row["is_builtin"] and not row.get("deleted")
    }


def _matches_package(row: dict[str, Any], packaged: dict[str, Any]) -> bool:
    """Ignore JSON formatting and key order while preserving scalar types."""
    try:
        body = json.loads(row["template_json"])
    except (TypeError, ValueError):
        return False
    return (
        row["description"] == packaged.get("description", "")
        and row["tags"] == packaged.get("tags", [])
        and json.dumps(body, sort_keys=True) == json.dumps(packaged["template"], sort_keys=True)
    )


def _reconcile(
    db: _TemplateDatabase,
    templates: list[dict[str, Any]],
    *,
    create_missing: bool,
    force: bool = False,
) -> int:
    """Only package definitions enter the privileged update path."""
    current = _current_catalog(db)
    missing = []
    changed = 0
    for template in templates:
        existing = current.get(template["name"])
        if existing is None:
            missing.append(template)
        elif force or not _matches_package(existing, template):
            changed += _replace_builtin_template(db, existing, template)
    if create_missing and missing:
        changed += db.seed_builtin_templates(missing)
    return changed


def initialize_chunking_templates(
    db_path: str | None = None,
    client_id: str = "system",
    db: _TemplateDatabase | None = None,
) -> int:
    """Count newly created, restored or upgraded packaged templates."""
    try:
        with _resolve_template_db(db_path=db_path, client_id=client_id, db=db) as resolved_db:
            return _reconcile(resolved_db, load_builtin_templates(), create_missing=True)
    except _TEMPLATE_INIT_EXCEPTIONS as exc:
        logger.error("Error initializing chunking templates: {}", exc)
        return 0


def update_builtin_templates(
    db_path: str | None = None,
    client_id: str = "system",
    force: bool = False,
    db: _TemplateDatabase | None = None,
) -> int:
    """Refresh existing live built-ins. Explicit force also rewrites unchanged rows."""
    try:
        with _resolve_template_db(db_path=db_path, client_id=client_id, db=db) as resolved_db:
            return _reconcile(resolved_db, load_builtin_templates(), create_missing=False, force=force)
    except _TEMPLATE_INIT_EXCEPTIONS as exc:
        logger.error("Error updating built-in templates: {}", exc)
        return 0


def ensure_templates_initialized(
    db_path: str | None = None,
    db: _TemplateDatabase | None = None,
) -> bool:
    """Reconcile at startup and verify every expected definition after the writes commit."""
    try:
        templates = load_builtin_templates()
        if not templates:
            logger.warning("No built-in chunking templates available")
            return False
        with _resolve_template_db(db_path=db_path, client_id="system", db=db) as resolved_db:
            _reconcile(resolved_db, templates, create_missing=True)
            stored = _current_catalog(resolved_db)
            return all(
                template["name"] in stored and _matches_package(stored[template["name"]], template)
                for template in templates
            )
    except _TEMPLATE_INIT_EXCEPTIONS as exc:
        logger.error("Failed to ensure templates initialized: {}", exc)
        return False


if __name__ == "__main__":
    # If run directly, initialize templates
    import sys

    db_path = sys.argv[1] if len(sys.argv) > 1 else None
    count = initialize_chunking_templates(db_path)
    print(f"Initialized {count} templates")
