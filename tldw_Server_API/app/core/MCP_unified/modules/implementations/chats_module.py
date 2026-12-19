"""
Chats Module for Unified MCP

Search conversations (titles) and messages (content) and retrieve conversation content.
FTS-only search backed by ChaChaNotes DB.
"""

import asyncio
from sqlite3 import Error as SQLiteError
from typing import Any

from loguru import logger

from ....DB_Management.ChaChaNotes_DB import CharactersRAGDB
from ...persona_scope import get_explicit_scope_ids, merge_requested_ids_with_scope
from ..base import BaseModule, create_tool_definition
from ..disk_space import get_free_disk_space_gb

_CHATS_HEALTHCHECK_EXCEPTIONS = (
    OSError,
    RuntimeError,
    SQLiteError,
    TypeError,
    ValueError,
)
_CHATS_CLOSE_EXCEPTIONS = (
    OSError,
    RuntimeError,
    SQLiteError,
    TypeError,
    ValueError,
    AttributeError,
)


class ChatsModule(BaseModule):
    async def on_initialize(self) -> None:
        logger.info(f"Initializing Chats module: {self.name}")

    async def on_shutdown(self) -> None:
        logger.info(f"Shutting down Chats module: {self.name}")

    async def check_health(self) -> dict[str, bool]:
        checks = {"initialized": True, "driver_available": False, "disk_space": False}
        try:
            _ = CharactersRAGDB  # noqa: F401
            checks["driver_available"] = True
        except NameError:
            checks["driver_available"] = False
        try:
            from pathlib import Path
            try:
                from tldw_Server_API.app.core.Utils.Utils import get_project_root
                base = Path(get_project_root())
            except (ImportError, OSError, RuntimeError, TypeError, ValueError):
                base = Path(__file__).resolve().parents[5]
            free_gb = get_free_disk_space_gb(base)
            checks["disk_space"] = free_gb > 1
        except (AttributeError, OSError, TypeError, ValueError):
            checks["disk_space"] = False
        # Optional ephemeral DB write test (heavy) for deeper validation
        try:
            import os
            if str(os.getenv("MCP_HEALTHCHECK_DB_WRITE_TEST", "")).lower() in {"1", "true", "yes"}:
                from tempfile import NamedTemporaryFile
                with NamedTemporaryFile(prefix="mcp_chats_health_", suffix=".db", delete=True) as tf:
                    db = CharactersRAGDB(db_path=tf.name, client_id=f"mcp_chats_{self.config.name}")
                    # Trivial call to ensure DB usable
                    _ = db.search_messages_by_content("ping", conversation_id=None, limit=1)
                checks["ephemeral_db_ok"] = True
        except _CHATS_HEALTHCHECK_EXCEPTIONS:
            checks["ephemeral_db_ok"] = False

        return checks

    async def get_tools(self) -> list[dict[str, Any]]:
        return [
            create_tool_definition(
                name="chats.search",
                description="Search filtered chat titles first, then messages. Continue with next_offset while has_more is true.",
                parameters={
                    "properties": {
                        "query": {"type": "string", "minLength": 1, "maxLength": 1000},
                        "by": {"type": "string", "enum": ["both", "title", "message"], "default": "both"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 10},
                        "offset": {"type": "integer", "minimum": 0, "default": 0},
                        "snippet_length": {"type": "integer", "minimum": 50, "maximum": 2000, "default": 300},
                        "character_id": {"type": "integer"},
                        "sender": {"type": "string"},
                    },
                    "required": ["query"],
                },
                metadata={"category": "search", "readOnlyHint": True},
            ),
            create_tool_definition(
                name="chats.get",
                description=(
                    "Read a text snippet, a full page of up to 1,000 messages, or a window around loc.message_id. "
                    "Use retrieval.offset with next_offset for full pages. A missing, unknown or foreign anchor is an error."
                ),
                parameters={
                    "properties": {
                        "conversation_id": {"type": "string"},
                        "retrieval": {
                            "type": "object",
                            "properties": {
                                "mode": {"type": "string", "enum": ["snippet", "full", "chunk_with_siblings"], "default": "snippet"},
                                "snippet_length": {"type": "integer", "minimum": 50, "maximum": 2000, "default": 300},
                                "offset": {"type": "integer", "minimum": 0, "default": 0},
                                "max_tokens": {"type": "integer"},
                                "chars_per_token": {"type": "integer"},
                                "loc": {"type": "object", "properties": {"message_id": {"type": "string"}}},
                            }
                        }
                    },
                    "required": ["conversation_id"],
                },
                metadata={"category": "retrieval", "readOnlyHint": True},
            ),
        ]

    async def execute_tool(self, tool_name: str, arguments: dict[str, Any], context: Any | None = None) -> Any:
        args = self.sanitize_input(arguments)
        try:
            self.validate_tool_arguments(tool_name, args)
        except (TypeError, ValueError) as ve:
            raise ValueError(f"Invalid arguments for {tool_name}: {ve}") from ve
        if tool_name == "chats.search":
            return await self._search(args, context)
        if tool_name == "chats.get":
            return await self._get(args, context)
        raise ValueError(f"Unknown tool: {tool_name}")

    @staticmethod
    def _owner_id(context: Any | None) -> str | None:
        """Use the authenticated owner before a transport client label."""
        owner = getattr(context, "user_id", None) or getattr(context, "client_id", None)
        return str(owner) if owner is not None else None

    def _open_db(self, context: Any) -> CharactersRAGDB:
        if context is None or not getattr(context, "db_paths", None):
            raise ValueError("Missing user context for Chats access")
        chacha_path = context.db_paths.get("chacha")
        if not chacha_path:
            raise ValueError("ChaChaNotes DB path not available in context")
        owner_id = self._owner_id(context)
        return CharactersRAGDB(db_path=chacha_path, client_id=owner_id or f"mcp_chats_{self.config.name}")

    async def _search(self, args: dict[str, Any], context: Any | None) -> dict[str, Any]:
        query: str = args.get("query")
        by: str = args.get("by", "both")
        limit: int = int(args.get("limit", 10))
        offset: int = int(args.get("offset", 0))
        snippet_len: int = int(args.get("snippet_length", 300))
        character_id = args.get("character_id")
        sender = args.get("sender")
        conversation_ids_filter = args.get("conversation_ids_filter")

        return await asyncio.to_thread(
            self._search_sync,
            context,
            query,
            by,
            limit,
            offset,
            snippet_len,
            character_id,
            sender,
            conversation_ids_filter,
        )

    def validate_tool_arguments(self, tool_name: str, arguments: dict[str, Any]):
        if tool_name == "chats.search":
            q = arguments.get("query")
            if not isinstance(q, str) or not (1 <= len(q) <= 1000):
                raise ValueError("query must be 1..1000 chars")
            by = arguments.get("by", "both")
            if by not in {"both", "title", "message"}:
                raise ValueError("by must be both|title|message")
            limit = int(arguments.get("limit", 10))
            offset = int(arguments.get("offset", 0))
            snip = int(arguments.get("snippet_length", 300))
            if limit < 1 or limit > 100:
                raise ValueError("limit must be 1..100")
            if offset < 0:
                raise ValueError("offset must be >= 0")
            if snip < 50 or snip > 2000:
                raise ValueError("snippet_length must be 50..2000")
            if arguments.get("character_id") is not None and not isinstance(arguments.get("character_id"), int):
                raise ValueError("character_id must be int when provided")
            if arguments.get("sender") is not None and not isinstance(arguments.get("sender"), str):
                raise ValueError("sender must be string when provided")
        elif tool_name == "chats.get":
            cid = arguments.get("conversation_id")
            if not isinstance(cid, str) or not cid:
                raise ValueError("conversation_id must be a non-empty string")
            retrieval = arguments.get("retrieval") or {}
            if not isinstance(retrieval, dict):
                raise ValueError("retrieval must be an object")
            mode = retrieval.get("mode", "snippet")
            if mode not in {"snippet", "full", "chunk_with_siblings"}:
                raise ValueError("retrieval.mode must be snippet|full|chunk_with_siblings")
            snip = int(retrieval.get("snippet_length", 300))
            if snip < 50 or snip > 2000:
                raise ValueError("retrieval.snippet_length must be 50..2000")
            if retrieval.get("chars_per_token") is not None:
                cpt = int(retrieval.get("chars_per_token"))
                if cpt <= 0:
                    raise ValueError("chars_per_token must be a positive integer")
            if retrieval.get("max_tokens") is not None:
                mt = int(retrieval.get("max_tokens"))
                if mt <= 0:
                    raise ValueError("max_tokens must be a positive integer")
            if int(retrieval.get("offset", 0)) < 0:
                raise ValueError("retrieval.offset must be >= 0")
            loc = retrieval.get("loc")
            if loc is not None:
                if not isinstance(loc, dict):
                    raise ValueError("retrieval.loc must be an object")
                if loc.get("message_id") is not None and not isinstance(loc.get("message_id"), str):
                    raise ValueError("retrieval.loc.message_id must be a string if provided")

    async def _get(self, args: dict[str, Any], context: Any | None) -> dict[str, Any]:
        conversation_id: str = args.get("conversation_id")
        retrieval = args.get("retrieval") or {}
        mode = retrieval.get("mode", "snippet")
        snippet_len = int(retrieval.get("snippet_length", 300))
        max_tokens = retrieval.get("max_tokens")
        cpt = int(retrieval.get("chars_per_token", 4))
        conversation_ids_filter = args.get("conversation_ids_filter")
        if cpt <= 0:
            raise ValueError("chars_per_token must be a positive integer")
        if max_tokens is not None:
            mt = int(max_tokens)
            if mt <= 0:
                raise ValueError("max_tokens must be a positive integer")
        loc = retrieval.get("loc") or {}

        return await asyncio.to_thread(
            self._get_sync,
            context,
            conversation_id,
            mode,
            snippet_len,
            max_tokens,
            cpt,
            loc,
            conversation_ids_filter,
            int(retrieval.get("offset", 0)),
        )

    @staticmethod
    def _to_int_set(values: set[str] | None) -> set[int] | None:
        if values is None:
            return None
        out: set[int] = set()
        for value in values:
            try:
                out.add(int(value))
            except (TypeError, ValueError):
                continue
        return out

    def _search_sync(
        self,
        context: Any | None,
        query: str,
        by: str,
        limit: int,
        offset: int,
        snippet_len: int,
        character_id: Any,
        sender: Any,
        conversation_ids_filter: Any,
    ) -> dict[str, Any]:
        db = self._open_db(context)
        try:
            scoped_conv_ids = get_explicit_scope_ids(context, "conversation_id")
            scoped_char_ids_raw = get_explicit_scope_ids(context, "character_id")
            scoped_char_ids = self._to_int_set(scoped_char_ids_raw)

            effective_conv_ids = merge_requested_ids_with_scope(
                conversation_ids_filter,
                scoped_ids=scoped_conv_ids,
            )
            if effective_conv_ids is not None and not effective_conv_ids:
                return {
                    "results": [],
                    "has_more": False,
                    "next_offset": None,
                    "total_estimated": 0,
                }

            if (
                character_id is not None
                and scoped_char_ids is not None
                and int(character_id) not in scoped_char_ids
            ):
                return {
                    "results": [],
                    "has_more": False,
                    "next_offset": None,
                    "total_estimated": 0,
                }

            character_ids = {int(character_id)} if character_id is not None else scoped_char_ids
            client_id = self._owner_id(context) or getattr(db, "client_id", None)
            combined: list[dict[str, Any]] = []
            message_offset = offset

            # A combined page consumes titles before applying any residual offset to messages.
            if by in {"both", "title"}:
                convs = db.conversation_store.search_conversations_by_title(
                    query,
                    character_ids=character_ids,
                    conversation_ids=effective_conv_ids,
                    limit=offset + limit + 1,
                    client_id=client_id,
                )
                message_offset = max(0, offset - len(convs))
                for r in convs[offset:]:
                    combined.append({
                        "id": r.get("id"),
                        "source": "chats",
                        "title": r.get("title"),
                        "snippet": r.get("title"),
                        "uri": f"chats://{r.get('id')}",
                        "score": 1.0,
                        "score_type": "fts",
                        "created_at": r.get("created_at"),
                        "last_modified": r.get("last_modified"),
                        "version": r.get("version"),
                        "tags": None,
                        "conversation_id": r.get("id"),
                        "character_id": r.get("character_id"),
                        "loc": {"conversation_id": r.get("id")},
                    })

            if by in {"both", "message"} and len(combined) <= limit:
                msgs = db.message_store.search_messages_by_content(
                    query,
                    character_ids=character_ids,
                    conversation_ids=effective_conv_ids,
                    sender=sender,
                    client_id=client_id,
                    limit=limit + 1 - len(combined),
                    offset=message_offset,
                )
                for r in msgs:
                    conversation_id = str(r["conversation_id"])
                    content = r.get("content") or ""
                    combined.append(
                        {
                            "id": r.get("id"),
                            "source": "chats",
                            "title": None,
                            "snippet": " ".join(content.split())[:snippet_len],
                            "uri": f"chats://{conversation_id}#{r.get('id')}",
                            "score": 1.0,
                            "score_type": "fts",
                            "created_at": r.get("timestamp"),
                            "last_modified": r.get("last_modified"),
                            "version": r.get("version"),
                            "tags": None,
                            "conversation_id": conversation_id,
                            "message_id": r.get("id"),
                            "sender": r.get("sender"),
                            "character_id": r.get("character_id"),
                            "loc": {"conversation_id": conversation_id, "message_id": r.get("id")},
                        }
                    )

            has_more = len(combined) > limit
            return {
                "results": combined[:limit],
                "has_more": has_more,
                "next_offset": offset + limit if has_more else None,
                "total_estimated": offset + len(combined) if combined else 0,
            }
        finally:
            try:
                close_all = getattr(db, "close_all_connections", None)
                if callable(close_all):
                    close_all()
            except _CHATS_CLOSE_EXCEPTIONS as exc:
                logger.debug("Failed to close ChaChaNotes DB connections after chats search: {}", exc)

    def _get_sync(
        self,
        context: Any | None,
        conversation_id: str,
        mode: str,
        snippet_len: int,
        max_tokens: Any,
        cpt: int,
        loc: dict[str, Any],
        conversation_ids_filter: Any,
        offset: int = 0,
    ) -> dict[str, Any]:
        db = self._open_db(context)
        try:
            scoped_conv_ids = get_explicit_scope_ids(context, "conversation_id")
            effective_conv_ids = merge_requested_ids_with_scope(
                conversation_ids_filter,
                scoped_ids=scoped_conv_ids,
            )
            if effective_conv_ids is not None and conversation_id not in effective_conv_ids:
                raise PermissionError("Conversation access denied by persona scope")

            conv = db.get_conversation_by_id(conversation_id)
            client_id = self._owner_id(context) or getattr(db, "client_id", None)
            if not conv or (client_id is not None and str(conv.get("client_id")) != client_id):
                raise ValueError(f"Conversation not found: {conversation_id}")

            scoped_char_ids = self._to_int_set(get_explicit_scope_ids(context, "character_id"))
            if scoped_char_ids is not None:
                try:
                    conversation_character_id = int(conv.get("character_id"))
                except (TypeError, ValueError):
                    conversation_character_id = None
                if conversation_character_id not in scoped_char_ids:
                    raise PermissionError("Conversation access denied by persona scope")

            meta = {
                "id": conversation_id,
                "source": "chats",
                "title": conv.get("title"),
                "snippet": conv.get("title") or "",
                "uri": f"chats://{conversation_id}",
                "score": 1.0,
                "score_type": "fts",
                "created_at": conv.get("created_at"),
                "last_modified": conv.get("last_modified"),
                "version": conv.get("version"),
                "tags": None,
                "conversation_id": conversation_id,
                "loc": None,
            }

            if mode == "full":
                page_size = 1000
                messages = db.get_messages_for_conversation(conversation_id, limit=page_size, offset=offset)
                # Check for a next row without loading that turn's text or attachments.
                has_more = len(messages) == page_size and bool(
                    db.message_store.message_text_lengths(conversation_id, limit=1, offset=offset + page_size)
                )
                body = "\n".join(f"{m.get('sender')}: {m.get('content', '')}" for m in messages)
                return {
                    "meta": meta,
                    "content": body,
                    "attachments": messages,
                    "has_more": has_more,
                    "next_offset": offset + page_size if has_more else None,
                }

            if mode == "chunk_with_siblings":
                anchor_id = loc.get("message_id")
                if not anchor_id:
                    raise ValueError("retrieval.loc.message_id is required for a message window")
                position = db.message_store.message_position(conversation_id, anchor_id)
                if position is None:
                    raise ValueError("Message not found in conversation")
                budget = int(max_tokens) if max_tokens is not None else None
                # Each turn costs at least one token, including the anchor.
                radius = 5 if budget is None else budget - 1
                start = max(0, position - radius)
                anchor_index = position - start
                count = anchor_index + 1 + radius
                if budget is not None:
                    lengths = db.message_store.message_text_lengths(conversation_id, limit=count, offset=start)
                    if anchor_index >= len(lengths):
                        raise ValueError("Message not found in conversation")
                    costs = [max(1, (length + cpt - 1) // cpt) for length in lengths]
                    remaining = budget - costs[anchor_index]
                    left = right = anchor_index
                    # Expand greedily, preferring the previous turn in a tie.
                    while remaining > 0:
                        before = remaining
                        if left > 0 and costs[left - 1] <= remaining:
                            left -= 1
                            remaining -= costs[left]
                        if right + 1 < len(costs) and costs[right + 1] <= remaining:
                            right += 1
                            remaining -= costs[right]
                        if remaining == before:
                            break
                    start += left
                    count = right - left + 1

                span = db.get_messages_for_conversation(conversation_id, limit=count, offset=start)
                # A concurrent edit can shift the anchor between lookups.
                if position - start >= len(span) or span[position - start]["id"] != anchor_id:
                    raise ValueError("Message not found in conversation")
                body = "\n".join(f"{m.get('sender')}: {m.get('content', '')}" for m in span)
                meta["loc"] = {"conversation_id": conversation_id, "message_index": position, "message_id": anchor_id}
                return {"meta": meta, "content": body, "attachments": span}

            excerpt = db.message_store.first_message_excerpt(conversation_id, snippet_len)
            if excerpt is not None:
                meta["snippet"] = excerpt
            return {"meta": meta, "content": meta["snippet"], "attachments": None}
        finally:
            try:
                close_all = getattr(db, "close_all_connections", None)
                if callable(close_all):
                    close_all()
            except _CHATS_CLOSE_EXCEPTIONS as exc:
                logger.debug("Failed to close ChaChaNotes DB connections after chats get: {}", exc)
