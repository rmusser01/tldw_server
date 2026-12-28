"""Inheritable ACP config template system.

Three-tier scoping: **system** -> **persona** -> **session**.  Templates stored
in the ``config_templates`` table are resolved via inheritance chains and merged
using :func:`merge_config` from ``merge_utils``.

When no DB templates are found the module falls back to the flat
:data:`PERMISSION_POLICY_TEMPLATES` dict from ``config.py`` so existing
deployments continue to work without migration.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Agent_Client_Protocol.merge_utils import merge_config

# Re-export merge_config for convenience of callers that import from templates.
__all__ = [
    "ACPConfigTemplate",
    "resolve_template_chain",
    "resolve_for_session",
    "seed_system_templates",
]

_MAX_INHERITANCE_DEPTH = 20


@dataclass
class ACPConfigTemplate:
    """A single config template record."""

    id: int | None = None
    name: str = ""
    description: str = ""
    scope: str = "system"  # system | persona | session
    scope_id: str | None = None
    base_template_id: int | None = None
    schema_version: str = "1"
    config: dict[str, Any] = field(default_factory=dict)

    # Timestamps (populated from DB rows)
    created_at: str | None = None
    updated_at: str | None = None


# ---------------------------------------------------------------------------
# Row conversion
# ---------------------------------------------------------------------------


def _row_to_template(row: dict[str, Any], *, strict: bool = False) -> ACPConfigTemplate:
    """Convert a DB row dict to an :class:`ACPConfigTemplate`."""
    config = row.get("config_json", "{}")
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except json.JSONDecodeError:
            config = None
    if not isinstance(config, dict):
        if strict:
            raise ValueError(f"Template {row.get('id')} requires a JSON object config")
        config = {}

    return ACPConfigTemplate(
        id=row.get("id"),
        name=str(row.get("name", "")),
        description=str(row.get("description", "")),
        scope=str(row.get("scope", "system")),
        scope_id=row.get("scope_id"),
        base_template_id=row.get("base_template_id"),
        schema_version=str(row.get("schema_version", "1")),
        config=config,
        created_at=row.get("created_at"),
        updated_at=row.get("updated_at"),
    )


# ---------------------------------------------------------------------------
# Inheritance resolution
# ---------------------------------------------------------------------------


def _resolve_inheritance(
    db: Any,
    template: ACPConfigTemplate,
    *,
    cache: dict[int, ACPConfigTemplate | None] | None = None,
) -> list[ACPConfigTemplate]:
    """Walk the ``base_template_id`` chain, returning templates from root to *template*.

    Cache rows across scopes, but check cycles and depth on every path.
    A missing parent retains the legacy warning and partial chain.
    """
    if cache is None:
        cache = {}
    chain: list[ACPConfigTemplate] = [template]
    seen_ids: set[int] = set()
    if template.id is not None:
        seen_ids.add(template.id)

    current = template
    while current.base_template_id is not None:
        base_id = current.base_template_id
        if base_id in seen_ids:
            raise ValueError(
                f"Circular template inheritance detected: "
                f"template {current.id} references ancestor {base_id} "
                f"which is already in the chain"
            )
        if len(chain) > _MAX_INHERITANCE_DEPTH:
            raise ValueError(f"Template {template.id} exceeds inheritance depth {_MAX_INHERITANCE_DEPTH}")
        seen_ids.add(base_id)
        if base_id not in cache:
            row = db.get_config_template(base_id)
            cache[base_id] = _row_to_template(row, strict=True) if row is not None else None
        parent = cache[base_id]
        if parent is None:
            logger.warning(
                "Template {} references missing base_template_id {}",
                current.id,
                base_id,
            )
            break
        chain.append(parent)
        current = parent

    chain.reverse()  # root-first
    return chain


# ---------------------------------------------------------------------------
# Chain merging
# ---------------------------------------------------------------------------


def resolve_template_chain(templates: list[ACPConfigTemplate]) -> dict[str, Any]:
    """Merge a list of templates (least-to-most specific) using :func:`merge_config`.

    Returns the fully merged config dict.
    """
    merged: dict[str, Any] = {}
    for tpl in templates:
        merged = merge_config(merged, tpl.config)
    return merged


# ---------------------------------------------------------------------------
# Session resolution (full three-tier)
# ---------------------------------------------------------------------------


def resolve_for_session(
    db: Any,
    session_id: str | None,
    persona_id: str | None,
    template_name: str | None,
) -> dict[str, Any] | None:
    """Load and merge templates for a session following system -> persona -> session scoping.

    Returns the merged config dict, or ``None`` if no templates were found
    (caller should fall back to flat ``PERMISSION_POLICY_TEMPLATES``).
    """
    if not template_name:
        return None

    scopes = [("system", None), ("persona", persona_id), ("session", session_id)]
    cache: dict[int, ACPConfigTemplate | None] = {}
    applied: set[int] = set()
    layers: list[ACPConfigTemplate] = []
    for scope, scope_id in scopes:
        if scope != "system" and not scope_id:
            continue
        rows = db.list_config_templates(scope=scope, scope_id=scope_id, name=template_name)
        if not rows:
            continue
        leaf = _row_to_template(rows[0], strict=True)
        if leaf.id is not None:
            cache[leaf.id] = leaf
        for layer in _resolve_inheritance(db, leaf, cache=cache):
            if layer.id is not None:
                if layer.id in applied:
                    continue
                applied.add(layer.id)
            layers.append(layer)

    if not layers:
        return None

    return resolve_template_chain(layers)


# ---------------------------------------------------------------------------
# Seeding from flat PERMISSION_POLICY_TEMPLATES
# ---------------------------------------------------------------------------


def seed_system_templates(db: Any) -> int:
    """Populate the config_templates table from the flat PERMISSION_POLICY_TEMPLATES dict.

    Idempotent: existing templates with the same name and scope='system' are
    skipped.  Returns the number of templates actually inserted.
    """
    from tldw_Server_API.app.core.Agent_Client_Protocol.config import (
        PERMISSION_POLICY_TEMPLATES,
    )

    inserted = 0
    for name, config in PERMISSION_POLICY_TEMPLATES.items():
        existing = db.list_config_templates(scope="system", name=name)
        if existing:
            continue
        db.create_config_template(
            name=name,
            description=config.get("description", ""),
            scope="system",
            scope_id=None,
            base_template_id=None,
            schema_version="1",
            config_json=json.dumps(config),
        )
        inserted += 1
        logger.debug("Seeded system template: {}", name)

    return inserted
