"""
Flashcards Module for Unified MCP

CRUD operations for flashcard decks and cards with SM-2 spaced repetition,
stored in ChaChaNotes DB. Supports deck management, card creation, review
tracking, tags, and export.
"""

import asyncio
import base64
import json
import re
from contextlib import closing
from itertools import chain
from tempfile import SpooledTemporaryFile
from typing import Any

from loguru import logger
from mcp_unified.gateway.protocol_limits import GatewayLimits

from tldw_Server_API.app.core.DB_Management.chacha.flashcard_export_formats import csv_chunks
from tldw_Server_API.app.core.Flashcards import apkg_exporter

from ....DB_Management.backends.base import BackendType
from ....DB_Management.chacha.flashcard_cloze import validate_cloze_front
from ....DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    KeywordPublicationCommittedCleanupError,
)
from ....Utils.keyword_identity import dedupe_keywords
from ..base import BaseModule, create_tool_definition
from ..disk_space import get_free_disk_space_gb

_FLASHCARDS_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
)

_FLASHCARDS_VALIDATION_EXCEPTIONS = (
    AttributeError,
    KeyError,
    TypeError,
    ValueError,
)


class FlashcardsModule(BaseModule):
    """Flashcard management module with spaced repetition for MCP"""

    async def on_initialize(self) -> None:
        logger.info(f"Initializing Flashcards module: {self.name}")

    async def on_shutdown(self) -> None:
        logger.info(f"Shutting down Flashcards module: {self.name}")

    async def check_health(self) -> dict[str, bool]:
        checks = {"initialized": True, "driver_available": False, "disk_space": False}
        checks["driver_available"] = CharactersRAGDB is not None
        try:
            from pathlib import Path
            try:
                from tldw_Server_API.app.core.Utils.Utils import get_project_root
                base = Path(get_project_root())
            except _FLASHCARDS_NONCRITICAL_EXCEPTIONS:
                base = Path(__file__).resolve().parents[5]
            free_gb = get_free_disk_space_gb(base)
            checks["disk_space"] = free_gb > 1
        except _FLASHCARDS_NONCRITICAL_EXCEPTIONS:
            checks["disk_space"] = False
        return checks

    async def get_tools(self) -> list[dict[str, Any]]:
        return [
            # Decks
            create_tool_definition(
                name="flashcards.decks.list",
                description="List flashcard decks.",
                parameters={
                    "properties": {
                        "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 100},
                        "offset": {"type": "integer", "minimum": 0, "default": 0},
                        "include_deleted": {"type": "boolean", "default": False},
                    },
                },
                metadata={"category": "retrieval", "readOnlyHint": True},
            ),
            create_tool_definition(
                name="flashcards.decks.get",
                description="Get a deck by ID.",
                parameters={
                    "properties": {
                        "deck_id": {"type": "integer"},
                    },
                    "required": ["deck_id"],
                },
                metadata={"category": "retrieval", "readOnlyHint": True},
            ),
            create_tool_definition(
                name="flashcards.decks.create",
                description="Create a new flashcard deck.",
                parameters={
                    "properties": {
                        "name": {"type": "string", "minLength": 1, "maxLength": 256},
                        "description": {"type": "string", "maxLength": 2000},
                    },
                    "required": ["name"],
                },
                metadata={"category": "management", "auth_required": True},
            ),
            # Cards
            create_tool_definition(
                name="flashcards.list",
                description="List flashcards with filters.",
                parameters={
                    "properties": {
                        "deck_id": {"type": "integer", "description": "Filter by deck ID"},
                        "tag": {"type": "string", "maxLength": 64, "description": "Filter by tag"},
                        "due_status": {
                            "type": "string",
                            "enum": ["new", "learning", "due", "all"],
                            "default": "all",
                            "description": "Filter by due status",
                        },
                        "q": {"type": "string", "maxLength": 500, "description": "Search query"},
                        "order_by": {
                            "type": "string",
                            "enum": ["due_at", "created_at", "last_modified"],
                            "default": "due_at",
                        },
                        "include_deleted": {"type": "boolean", "default": False},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 100},
                        "offset": {"type": "integer", "minimum": 0, "default": 0},
                    },
                },
                metadata={"category": "retrieval", "readOnlyHint": True},
            ),
            create_tool_definition(
                name="flashcards.get",
                description="Get a flashcard by UUID.",
                parameters={
                    "properties": {
                        "card_uuid": {"type": "string", "description": "Card UUID"},
                    },
                    "required": ["card_uuid"],
                },
                metadata={"category": "retrieval", "readOnlyHint": True},
            ),
            create_tool_definition(
                name="flashcards.create",
                description="Create a flashcard. A workspace requires a deck in that workspace.",
                parameters={
                    "properties": {
                        "deck_id": {"type": "integer", "description": "Target deck ID"},
                        "front": {"type": "string", "minLength": 1, "maxLength": 10000},
                        "back": {"type": "string", "minLength": 1, "maxLength": 10000},
                        "notes": {"type": "string", "maxLength": 5000},
                        "extra": {"type": "string", "maxLength": 5000},
                        "model_type": {
                            "type": "string",
                            "enum": ["basic", "basic_reverse", "cloze"],
                            "default": "basic",
                        },
                        "tags": {"type": "array", "maxItems": 50, "items": {"type": "string", "minLength": 1, "maxLength": 64}},
                    },
                    "required": ["front", "back"],
                },
                metadata={"category": "management", "auth_required": True},
            ),
            create_tool_definition(
                name="flashcards.create_bulk",
                description="Create flashcards together. A workspace requires a deck for each card.",
                parameters={
                    "properties": {
                        "cards": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "deck_id": {"type": "integer"},
                                    "front": {"type": "string", "minLength": 1, "maxLength": 10000},
                                    "back": {"type": "string", "minLength": 1, "maxLength": 10000},
                                    "notes": {"type": "string", "maxLength": 5000},
                                    "extra": {"type": "string", "maxLength": 5000},
                                    "model_type": {"type": "string", "enum": ["basic", "basic_reverse", "cloze"]},
                                    "tags": {"type": "array", "maxItems": 50, "items": {"type": "string", "minLength": 1, "maxLength": 64}},
                                },
                                "required": ["front", "back"],
                            },
                            "minItems": 1,
                            "maxItems": 100,
                        },
                    },
                    "required": ["cards"],
                },
                metadata={"category": "management", "auth_required": True},
            ),
            create_tool_definition(
                name="flashcards.update",
                description="Update a flashcard.",
                parameters={
                    "properties": {
                        "card_uuid": {"type": "string"},
                        "updates": {
                            "type": "object",
                            "properties": {
                                "deck_id": {"type": "integer"},
                                "front": {"type": "string", "maxLength": 10000},
                                "back": {"type": "string", "maxLength": 10000},
                                "notes": {"type": "string", "maxLength": 5000},
                                "extra": {"type": "string", "maxLength": 5000},
                                "model_type": {"type": "string", "enum": ["basic", "basic_reverse", "cloze"]},
                            },
                        },
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "expected_version": {"type": "integer"},
                    },
                    "required": ["card_uuid", "updates"],
                },
                metadata={"category": "management", "auth_required": True},
            ),
            create_tool_definition(
                name="flashcards.delete",
                description="Soft-delete a flashcard.",
                parameters={
                    "properties": {
                        "card_uuid": {"type": "string"},
                        "expected_version": {"type": "integer"},
                    },
                    "required": ["card_uuid", "expected_version"],
                },
                metadata={"category": "management", "auth_required": True},
            ),
            # Spaced Repetition
            create_tool_definition(
                name="flashcards.review",
                description="Record a flashcard review with SM-2 scheduling.",
                parameters={
                    "properties": {
                        "card_uuid": {"type": "string"},
                        "rating": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 5,
                            "description": "Anki-style rating: 0=again, 1=hard, 2=okay, 3=good, 4=easy, 5=perfect",
                        },
                        "answer_time_ms": {"type": "integer", "minimum": 0, "description": "Time to answer in ms"},
                    },
                    "required": ["card_uuid", "rating"],
                },
                metadata={"category": "management", "auth_required": True},
            ),
            # Tags
            create_tool_definition(
                name="flashcards.tags.set",
                description="Set tags on a flashcard (replaces existing).",
                parameters={
                    "properties": {
                        "card_uuid": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["card_uuid", "tags"],
                },
                metadata={"category": "management", "auth_required": True},
            ),
            create_tool_definition(
                name="flashcards.tags.get",
                description="Get tags for a flashcard.",
                parameters={
                    "properties": {
                        "card_uuid": {"type": "string"},
                    },
                    "required": ["card_uuid"],
                },
                metadata={"category": "retrieval", "readOnlyHint": True},
            ),
            # Export
            create_tool_definition(
                name="flashcards.export",
                description="Export flashcards to CSV/TSV or APKG.",
                parameters={
                    "properties": {
                        "deck_id": {"type": "integer", "description": "Filter by deck"},
                        "tag": {"type": "string", "maxLength": 64, "description": "Filter by tag"},
                        "q": {"type": "string", "maxLength": 500, "description": "Search query"},
                        "format": {
                            "type": "string",
                            "enum": ["csv", "tsv", "apkg"],
                            "default": "csv",
                            "description": "Export format",
                        },
                        "include_reverse": {"type": "boolean", "default": False, "description": "Include reverse cards in APKG export"},
                        "include_header": {"type": "boolean", "default": True},
                        "extended_header": {"type": "boolean", "default": False},
                    },
                },
                metadata={"category": "retrieval", "readOnlyHint": True},
            ),
        ]

    def validate_tool_arguments(self, tool_name: str, arguments: dict[str, Any]):
        if tool_name == "flashcards.decks.list":
            limit = int(arguments.get("limit", 100))
            if limit < 1 or limit > 100:
                raise ValueError("limit must be 1..100")
        elif tool_name == "flashcards.decks.get":
            deck_id = arguments.get("deck_id")
            if not isinstance(deck_id, int) or deck_id < 1:
                raise ValueError("deck_id must be a positive integer")
        elif tool_name == "flashcards.decks.create":
            name = arguments.get("name")
            if not isinstance(name, str) or not (1 <= len(name.strip()) <= 256):
                raise ValueError("name must be 1..256 chars")
        elif tool_name == "flashcards.list":
            limit = int(arguments.get("limit", 100))
            if limit < 1 or limit > 200:
                raise ValueError("limit must be 1..200")
            due_status = arguments.get("due_status", "all")
            if due_status not in {"new", "learning", "due", "all"}:
                raise ValueError("due_status must be new, learning, due, or all")
        elif tool_name == "flashcards.get":
            card_uuid = arguments.get("card_uuid")
            if not isinstance(card_uuid, str) or not card_uuid.strip():
                raise ValueError("card_uuid must be a non-empty string")
        elif tool_name == "flashcards.create":
            front = arguments.get("front")
            back = arguments.get("back")
            if not isinstance(front, str) or not (1 <= len(front) <= 10000):
                raise ValueError("front must be 1..10000 chars")
            if not isinstance(back, str) or not (1 <= len(back) <= 10000):
                raise ValueError("back must be 1..10000 chars")
            if "tags" in arguments:
                self._validate_tags(arguments["tags"])
            model_type = arguments.get("model_type", "basic")
            if model_type == "cloze":
                validate_cloze_front("cloze", front)
        elif tool_name == "flashcards.create_bulk":
            cards = arguments.get("cards")
            if not isinstance(cards, list) or not (1 <= len(cards) <= 100):
                raise ValueError("cards must be a list of 1..100 items")
            for i, card in enumerate(cards):
                if not isinstance(card, dict):
                    raise ValueError(f"card[{i}] must be an object")
                front = card.get("front")
                back = card.get("back")
                if not isinstance(front, str) or not (1 <= len(front) <= 10000):
                    raise ValueError(f"card[{i}].front must be 1..10000 chars")
                if not isinstance(back, str) or not (1 <= len(back) <= 10000):
                    raise ValueError(f"card[{i}].back must be 1..10000 chars")
                if "tags" in card:
                    self._validate_tags(card["tags"])
                if card.get("model_type") == "cloze":
                    validate_cloze_front("cloze", front)
        elif tool_name == "flashcards.update":
            card_uuid = arguments.get("card_uuid")
            if not isinstance(card_uuid, str) or not card_uuid.strip():
                raise ValueError("card_uuid must be a non-empty string")
            updates = arguments.get("updates")
            if not isinstance(updates, dict) or not updates:
                raise ValueError("updates must be a non-empty object")
            if "front" in updates:
                front = updates["front"]
                if not isinstance(front, str) or len(front) > 10000:
                    raise ValueError("front must be <= 10000 chars")
            if "model_type" in updates and updates["model_type"] == "cloze":
                front = updates.get("front")
                if front:
                    validate_cloze_front("cloze", front)
        elif tool_name == "flashcards.delete":
            card_uuid = arguments.get("card_uuid")
            if not isinstance(card_uuid, str) or not card_uuid.strip():
                raise ValueError("card_uuid must be a non-empty string")
            ev = arguments.get("expected_version")
            if not isinstance(ev, int) or ev < 1:
                raise ValueError("expected_version must be a positive integer")
        elif tool_name == "flashcards.review":
            card_uuid = arguments.get("card_uuid")
            if not isinstance(card_uuid, str) or not card_uuid.strip():
                raise ValueError("card_uuid must be a non-empty string")
            rating = arguments.get("rating")
            if not isinstance(rating, int) or rating < 0 or rating > 5:
                raise ValueError("rating must be 0..5")
        elif tool_name == "flashcards.tags.set":
            card_uuid = arguments.get("card_uuid")
            if not isinstance(card_uuid, str) or not card_uuid.strip():
                raise ValueError("card_uuid must be a non-empty string")
            tags = arguments.get("tags")
            self._validate_tags(tags)
        elif tool_name == "flashcards.tags.get":
            card_uuid = arguments.get("card_uuid")
            if not isinstance(card_uuid, str) or not card_uuid.strip():
                raise ValueError("card_uuid must be a non-empty string")
        elif tool_name == "flashcards.export":
            fmt = arguments.get("format", "csv")
            if fmt not in {"csv", "tsv", "apkg"}:
                raise ValueError("format must be csv, tsv, or apkg")

    def _validate_tags(self, tags: Any) -> None:
        if not isinstance(tags, list):
            raise ValueError("tags must be a list of strings")
        for t in tags:
            if not isinstance(t, str) or not t.strip():
                raise ValueError("tags must be non-empty strings")
            if len(t.strip()) > 64:
                raise ValueError("each tag must be <= 64 chars")
        if len(tags) > 50:
            raise ValueError("tags must contain <= 50 items")

    async def execute_tool(self, tool_name: str, arguments: dict[str, Any], context: Any = None) -> Any:
        args = self.sanitize_input(arguments)
        try:
            self.validate_tool_arguments(tool_name, args)
        except _FLASHCARDS_VALIDATION_EXCEPTIONS as ve:
            raise ValueError(f"Invalid arguments for {tool_name}: {ve}") from ve

        if tool_name == "flashcards.decks.list":
            return await self._list_decks(args, context)
        if tool_name == "flashcards.decks.get":
            return await self._get_deck(args, context)
        if tool_name == "flashcards.decks.create":
            return await self._create_deck(args, context)
        if tool_name == "flashcards.list":
            return await self._list_cards(args, context)
        if tool_name == "flashcards.get":
            return await self._get_card(args, context)
        if tool_name == "flashcards.create":
            return await self._create_card(args, context)
        if tool_name == "flashcards.create_bulk":
            return await self._create_cards_bulk(args, context)
        if tool_name == "flashcards.update":
            return await self._update_card(args, context)
        if tool_name == "flashcards.delete":
            return await self._delete_card(args, context)
        if tool_name == "flashcards.review":
            return await self._review_card(args, context)
        if tool_name == "flashcards.tags.set":
            return await self._set_tags(args, context)
        if tool_name == "flashcards.tags.get":
            return await self._get_tags(args, context)
        if tool_name == "flashcards.export":
            return await self._export_cards(args, context)
        raise ValueError(f"Unknown tool: {tool_name}")

    def _open_db(self, context: Any) -> CharactersRAGDB:
        if context is None or not getattr(context, "db_paths", None):
            raise ValueError("Missing user context for Flashcards access")
        chacha_path = context.db_paths.get("chacha")
        if not chacha_path:
            raise ValueError("ChaChaNotes DB path not available in context")
        owner = str(getattr(context, "user_id", "") or "").strip()
        db = CharactersRAGDB(db_path=chacha_path, client_id=owner or f"mcp_flashcards_{self.config.name}")
        if not owner and db.backend_type == BackendType.POSTGRESQL:
            db.close_all_connections()
            raise ValueError("Flashcards require a user ID for shared storage")
        return db

    def _workspace_id_from_context(self, context: Any | None) -> str | None:
        metadata = getattr(context, "metadata", None) or {}
        workspace_id = metadata.get("workspace_id")
        if workspace_id is None:
            return None
        text = str(workspace_id).strip()
        return text or None

    def _assert_card_workspace(self, card: dict[str, Any] | None, workspace_id: str | None) -> None:
        if workspace_id is None or card is None:
            return
        if str(card.get("workspace_id") or "").strip() != workspace_id:
            raise PermissionError("Flashcard access denied for workspace")

    def _assert_deck_workspace(self, deck: dict[str, Any] | None, workspace_id: str | None) -> None:
        if workspace_id is None or deck is None:
            return
        if str(deck.get("workspace_id") or "").strip() != workspace_id:
            raise PermissionError("Flashcard access denied for workspace")

    # Decks

    async def _list_decks(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        limit = int(args.get("limit", 100))
        offset = int(args.get("offset", 0))
        include_deleted = bool(args.get("include_deleted", False))
        return await asyncio.to_thread(self._list_decks_sync, context, limit, offset, include_deleted)

    def _list_decks_sync(
        self, context: Any, limit: int, offset: int, include_deleted: bool
    ) -> dict[str, Any]:
        db = self._open_db(context)
        try:
            workspace_id = self._workspace_id_from_context(context)
            decks, total = db.flashcard_store.list_decks_with_total(
                limit=limit,
                offset=offset,
                include_deleted=include_deleted,
                workspace_id=workspace_id,
                include_workspace_items=True,
            )
            page_end = offset + len(decks)
            return {
                "decks": decks,
                "total": total,
                "has_more": page_end < total,
                "next_offset": page_end if page_end < total else None,
            }
        finally:
            try:
                db.close_all_connections()
            except _FLASHCARDS_NONCRITICAL_EXCEPTIONS:
                logger.debug("Failed to close Flashcards DB connections; details redacted")

    async def _get_deck(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        deck_id = args.get("deck_id")
        return await asyncio.to_thread(self._get_deck_sync, context, deck_id)

    def _get_deck_sync(self, context: Any, deck_id: int) -> dict[str, Any]:
        db = self._open_db(context)
        try:
            workspace_id = self._workspace_id_from_context(context)
            deck = db.flashcard_store.get_deck(deck_id)
            self._assert_deck_workspace(deck, workspace_id)
            if not deck:
                raise ValueError(f"Deck not found: {deck_id}")
            return {"deck": deck}
        finally:
            try:
                db.close_all_connections()
            except _FLASHCARDS_NONCRITICAL_EXCEPTIONS:
                logger.debug("Failed to close Flashcards DB connections; details redacted")

    async def _create_deck(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._create_deck_sync, context, args)

    def _create_deck_sync(self, context: Any, args: dict[str, Any]) -> dict[str, Any]:
        db = self._open_db(context)
        try:
            workspace_id = self._workspace_id_from_context(context)
            deck_id = db.flashcard_store.add_deck(
                name=args.get("name"),
                description=args.get("description"),
                workspace_id=workspace_id,
            )
            deck = db.flashcard_store.get_deck(deck_id)
            return {"deck_id": deck_id, "success": True, "deck": deck}
        finally:
            try:
                db.close_all_connections()
            except _FLASHCARDS_NONCRITICAL_EXCEPTIONS:
                logger.debug("Failed to close Flashcards DB connections; details redacted")

    # Cards

    async def _list_cards(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._list_cards_sync, context, args)

    def _list_cards_sync(self, context: Any, args: dict[str, Any]) -> dict[str, Any]:
        db = self._open_db(context)
        try:
            workspace_id = self._workspace_id_from_context(context)
            cards = db.flashcard_store.list_flashcards(
                deck_id=args.get("deck_id"),
                workspace_id=workspace_id,
                include_workspace_items=True,
                tag=args.get("tag"),
                due_status=args.get("due_status", "all"),
                q=args.get("q"),
                include_deleted=bool(args.get("include_deleted", False)),
                limit=int(args.get("limit", 100)),
                offset=int(args.get("offset", 0)),
                order_by=args.get("order_by", "due_at"),
            )
            count = db.flashcard_store.count_flashcards(
                deck_id=args.get("deck_id"),
                workspace_id=workspace_id,
                include_workspace_items=True,
                tag=args.get("tag"),
                due_status=args.get("due_status", "all"),
                q=args.get("q"),
                include_deleted=bool(args.get("include_deleted", False)),
            )
            int(args.get("limit", 100))
            offset = int(args.get("offset", 0))
            has_more = offset + len(cards) < count
            return {
                "cards": cards,
                "total": count,
                "has_more": has_more,
                "next_offset": offset + len(cards) if has_more else None,
            }
        finally:
            try:
                db.close_all_connections()
            except _FLASHCARDS_NONCRITICAL_EXCEPTIONS:
                logger.debug("Failed to close Flashcards DB connections; details redacted")

    async def _get_card(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        card_uuid = args.get("card_uuid")
        return await asyncio.to_thread(self._get_card_sync, context, card_uuid)

    def _get_card_sync(self, context: Any, card_uuid: str) -> dict[str, Any]:
        db = self._open_db(context)
        try:
            workspace_id = self._workspace_id_from_context(context)
            card = db.flashcard_store.get_flashcard(card_uuid)
            self._assert_card_workspace(card, workspace_id)
            if not card:
                raise ValueError(f"Card not found: {card_uuid}")
            return {"card": card}
        finally:
            try:
                db.close_all_connections()
            except _FLASHCARDS_NONCRITICAL_EXCEPTIONS:
                logger.debug("Failed to close Flashcards DB connections; details redacted")

    async def _create_card(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._create_cards_sync, context, [args], bulk=False)

    async def _create_cards_bulk(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._create_cards_sync, context, args["cards"], bulk=True)

    def _create_cards_sync(
        self, context: Any, cards: list[dict[str, Any]], *, bulk: bool,
    ) -> dict[str, Any]:
        """Keep deck checks, card writes and the MCP result on one checkout."""
        workspace_id = self._workspace_id_from_context(context)
        prepared = []
        for card in cards:
            model_type = card.get("model_type", "basic")
            data = {
                "front": card.get("front"),
                "back": card.get("back"),
                "deck_id": card.get("deck_id"),
                "workspace_id": workspace_id,
                "notes": card.get("notes"),
                "extra": card.get("extra"),
                "is_cloze": model_type == "cloze",
                "model_type": model_type,
                "reverse": model_type == "basic_reverse",
            }
            if card.get("tags"):
                data["tags_json"] = json.dumps(card["tags"])
            prepared.append(data)

        db = self._open_db(context)
        result = None
        try:
            tagged = any("tags_json" in data for data in prepared)
            with db._keyword_publication() if tagged else db.transaction():
                store = db.flashcard_store
                for deck_id in dict.fromkeys(data["deck_id"] for data in prepared):
                    if deck_id is None:
                        if workspace_id is not None:
                            raise ValueError("A workspace deck_id is required")
                        continue
                    deck = store.get_deck(deck_id)
                    if not deck or deck.get("deleted"):
                        raise ValueError(f"Deck not found: {deck_id}")
                    self._assert_deck_workspace(deck, workspace_id)
                if bulk:
                    ids = store.add_flashcards_bulk(prepared)
                    if len(ids) != len(prepared) or not all(ids):
                        raise CharactersRAGDBError("Incomplete flashcard creation result")
                    result = {"card_uuids": ids, "count": len(ids), "success": True}
                else:
                    uid = store.add_flashcard(prepared[0])
                    saved = store.get_flashcard(uid) if uid else None
                    if not saved:
                        raise CharactersRAGDBError("Created flashcard not found")
                    result = {"card_uuid": uid, "success": True, "card": saved}
            return result
        except KeywordPublicationCommittedCleanupError:
            if result is None:
                raise
            logger.warning("MCP flashcard creation committed but checkout cleanup failed")
            return result
        finally:
            try:
                db.close_all_connections()
            except _FLASHCARDS_NONCRITICAL_EXCEPTIONS:
                logger.debug("Failed to close Flashcards DB connections; details redacted")

    async def _update_card(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._update_card_sync, context, args)

    def _update_card_sync(self, context: Any, args: dict[str, Any]) -> dict[str, Any]:
        db = self._open_db(context)
        result = None
        try:
            card_uuid = args.get("card_uuid")
            updates = dict(args.get("updates", {}))
            expected_version = args.get("expected_version")
            tags = args.get("tags")
            workspace_id = self._workspace_id_from_context(context)

            tagged = tags is not None or "tags_json" in updates
            with db._keyword_publication() if tagged else db.transaction():
                card = db.flashcard_store.get_flashcard(card_uuid)
                self._assert_card_workspace(card, workspace_id)
                if workspace_id is not None:
                    if not card or (expected_version is not None and expected_version != card["version"]):
                        raise ValueError(f"Card not found or version conflict: {card_uuid}")
                    expected_version = card["version"]

                if "deck_id" in updates and workspace_id is not None:
                    destination_deck = db.flashcard_store.get_deck(updates["deck_id"])
                    if destination_deck is None:
                        raise ValueError(f"Deck not found: {updates['deck_id']}")
                    self._assert_deck_workspace(destination_deck, workspace_id)

                # Handle model_type changes
                if "model_type" in updates:
                    model_type = updates["model_type"]
                    updates["is_cloze"] = model_type == "cloze"
                    updates["reverse"] = model_type == "basic_reverse"

                success = db.flashcard_store.update_flashcard(
                    card_uuid=card_uuid,
                    updates=updates,
                    expected_version=expected_version,
                    tags=tags,
                )
                if not success:
                    raise ValueError(f"Card not found or version conflict: {card_uuid}")
                result = {"card_uuid": card_uuid, "success": True, "updated_fields": list(updates.keys())}
            return result
        except KeywordPublicationCommittedCleanupError:
            if result is None:
                raise
            logger.warning("Flashcard update committed but publication cleanup failed")
            return result
        except ConflictError as exc:
            raise ValueError(str(exc)) from exc
        finally:
            try:
                db.close_all_connections()
            except _FLASHCARDS_NONCRITICAL_EXCEPTIONS:
                logger.debug("Failed to close Flashcards DB connections; details redacted")

    async def _delete_card(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._delete_card_sync, context, args)

    def _delete_card_sync(self, context: Any, args: dict[str, Any]) -> dict[str, Any]:
        db = self._open_db(context)
        try:
            card_uuid = args.get("card_uuid")
            expected_version = args.get("expected_version")
            workspace_id = self._workspace_id_from_context(context)

            card = db.flashcard_store.get_flashcard(card_uuid)
            self._assert_card_workspace(card, workspace_id)
            success = db.flashcard_store.soft_delete_flashcard(card_uuid, expected_version)
            if not success:
                raise ValueError(f"Card not found or version conflict: {card_uuid}")
            return {"card_uuid": card_uuid, "action": "soft_deleted", "success": True}
        except ConflictError as exc:
            raise ValueError(str(exc)) from exc
        finally:
            try:
                db.close_all_connections()
            except _FLASHCARDS_NONCRITICAL_EXCEPTIONS:
                logger.debug("Failed to close Flashcards DB connections; details redacted")

    # Spaced Repetition

    async def _review_card(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._review_card_sync, context, args)

    def _review_card_sync(self, context: Any, args: dict[str, Any]) -> dict[str, Any]:
        db = self._open_db(context)
        try:
            card_uuid = args.get("card_uuid")
            rating = args.get("rating")
            answer_time_ms = args.get("answer_time_ms")
            workspace_id = self._workspace_id_from_context(context)

            card = db.flashcard_store.get_flashcard(card_uuid)
            self._assert_card_workspace(card, workspace_id)
            result = db.flashcard_store.review_flashcard(
                card_uuid=card_uuid,
                rating=rating,
                answer_time_ms=answer_time_ms,
            )
            return {"card_uuid": card_uuid, "review_result": result, "success": True}
        finally:
            try:
                db.close_all_connections()
            except _FLASHCARDS_NONCRITICAL_EXCEPTIONS:
                logger.debug("Failed to close Flashcards DB connections; details redacted")

    # Tags

    async def _set_tags(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._set_tags_sync, context, args)

    def _set_tags_sync(self, context: Any, args: dict[str, Any]) -> dict[str, Any]:
        db = self._open_db(context)
        try:
            card_uuid = args.get("card_uuid")
            tags = args.get("tags", [])
            workspace_id = self._workspace_id_from_context(context)

            norm_tags = dedupe_keywords(tags)[:50]
            saved_tags = None
            try:
                with db._keyword_publication():
                    card = db.flashcard_store.get_flashcard(card_uuid)
                    if not card:
                        raise ValueError(f"Card not found: {card_uuid}")
                    self._assert_card_workspace(card, workspace_id)
                    if not db.flashcard_store.set_flashcard_tags(card_uuid, norm_tags):
                        raise ValueError(f"Card not found: {card_uuid}")
                    updated = db.flashcard_store.get_flashcard(card_uuid)
                    if not updated:
                        raise ValueError(f"Card not found: {card_uuid}")
                    self._assert_card_workspace(updated, workspace_id)
                    # The ordered mirror contains the survivor names, not the requested aliases.
                    saved_tags = json.loads(updated["tags_json"])
            except KeywordPublicationCommittedCleanupError:
                if saved_tags is None:
                    raise
                logger.warning("MCP flashcard tags committed but checkout cleanup failed")
            return {"card_uuid": card_uuid, "tags": saved_tags, "success": True}
        finally:
            try:
                db.close_all_connections()
            except _FLASHCARDS_NONCRITICAL_EXCEPTIONS:
                logger.debug("Failed to close Flashcards DB connections; details redacted")

    async def _get_tags(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._get_tags_sync, context, args)

    def _get_tags_sync(self, context: Any, args: dict[str, Any]) -> dict[str, Any]:
        db = self._open_db(context)
        try:
            card_uuid = args.get("card_uuid")
            workspace_id = self._workspace_id_from_context(context)
            card = db.flashcard_store.get_flashcard(card_uuid)
            self._assert_card_workspace(card, workspace_id)
            keywords = db.flashcard_store.get_keywords_for_flashcard(card_uuid)
            tags = [str(kw["keyword"]) for kw in keywords if kw.get("keyword")]
            return {"card_uuid": card_uuid, "tags": tags}
        finally:
            try:
                db.close_all_connections()
            except _FLASHCARDS_NONCRITICAL_EXCEPTIONS:
                logger.debug("Failed to close Flashcards DB connections; details redacted")

    # Export

    async def _export_cards(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._export_cards_sync, context, args)

    def _export_cards_sync(self, context: Any, args: dict[str, Any]) -> dict[str, Any]:
        db = self._open_db(context)
        try:
            workspace_id = self._workspace_id_from_context(context)
            deck_id = args.get("deck_id")
            tag = args.get("tag")
            q = args.get("q")
            fmt = args.get("format", "csv")
            include_reverse = bool(args.get("include_reverse", False))
            include_header = bool(args.get("include_header", True))
            extended_header = bool(args.get("extended_header", False))

            mime_type = {"apkg": "application/apkg", "tsv": "text/tab-separated-values"}.get(fmt, "text/csv")
            result = {"format": fmt, "mime_type": mime_type, "content_base64": "", "size_bytes": 0, "success": True}
            default_limits = GatewayLimits()
            limit = self.config.settings.get("max_export_result_bytes", default_limits.max_result_bytes)
            # Use the gateway's validated application-result budget, including base64
            # padding and the other JSON fields, before allocating an encoded payload.
            GatewayLimits(max_result_bytes=limit, max_output_line_bytes=max(default_limits.max_output_line_bytes, limit))
            too_large = {"format": fmt, "success": False, "error":
                         f"Base64 export exceeds the {limit}-byte MCP result limit. Use the HTTP flashcard export."}

            def fits(size: int) -> bool:
                result["size_bytes"] = size
                metadata_size = len(json.dumps(result, separators=(",", ":")).encode())
                return metadata_size + 4 * ((size + 2) // 3) <= limit

            with closing(db.flashcard_store.iter_flashcard_export_pages(
                deck_id=deck_id, workspace_id=workspace_id, include_workspace_items=True, tag=tag, q=q,
            )) as pages, SpooledTemporaryFile(max_size=1024 * 1024) as output:
                if fmt == "apkg":
                    first = next(pages, None)
                    if first is None:
                        return {"format": fmt, "success": False, "error": "No flashcards to export"}
                    try:
                        rows = chain(first, chain.from_iterable(pages))
                        apkg_exporter.write_apkg_from_rows(
                            output, rows, include_reverse=include_reverse,
                        )
                    except ValueError as exc:
                        return {"format": fmt, "success": False, "error": str(exc)}
                else:
                    delimiter = "\t" if fmt == "tsv" else ","
                    for chunk in csv_chunks(pages, delimiter, include_header, extended_header):
                        if not fits(output.tell() + len(chunk)):
                            return too_large
                        output.write(chunk)
                if not fits(output.tell()):
                    return too_large
                output.seek(0)
                result["content_base64"] = base64.b64encode(output.read(result["size_bytes"])).decode("ascii")
                return result
        finally:
            try:
                db.close_all_connections()
            except _FLASHCARDS_NONCRITICAL_EXCEPTIONS:
                logger.debug("Failed to close Flashcards DB connections; details redacted")
