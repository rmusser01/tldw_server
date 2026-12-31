"""
Knowledge Aggregator Module for Unified MCP

Searches replay bounded source pages for each query and offset. Session URI
history records delivered results only and does not filter other searches.
"""

import asyncio
from collections import deque
from datetime import UTC, datetime
from typing import Any, Optional

from loguru import logger

from ...persona_scope import get_persona_scope_payload
from ..base import BaseModule, create_tool_definition
from ..registry import get_module_registry

_SOURCE_RULES = {
    "notes": "note_id",
    "media": "media_id",
    "chats": "conversation_id",
    "characters": "character_id",
    "prompts": "prompt_id",
}
_SOURCE_PAGE_SIZE = 100
_MAX_KNOWLEDGE_OFFSET = 10_000
_MAX_PAGES_PER_SOURCE = 25


def _scope_ids(context: Any | None) -> dict[str, frozenset[str]]:
    """Snapshot explicit rules once. Missing rules allow all, empty rules deny all."""
    scope = get_persona_scope_payload(context) or {}
    return {rule: frozenset(ids) for rule, ids in scope.get("explicit_ids", {}).items()}


def _iso_to_dt(s: Any) -> Optional[datetime]:
    """Treat historical timestamps without a zone as UTC, supporting native PostgreSQL datetimes."""
    try:
        if isinstance(s, datetime):
            return s.astimezone(UTC) if s.tzinfo else s.replace(tzinfo=UTC)
        if not isinstance(s, str) or not s:
            return None
        parsed = datetime.fromisoformat(s)
        return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    except (OverflowError, ValueError):
        return None


def _rank(item: dict[str, Any], order_by: str) -> float | tuple[bool, datetime]:
    if order_by == "recent":
        date = _iso_to_dt(item.get("last_modified"))
        return date is not None, date or datetime.min.replace(tzinfo=UTC)
    return float(item.get("score") or 0.0)


def _has_message_anchor(retrieval: dict[str, Any]) -> bool:
    loc = retrieval.get("loc")
    message_id = loc.get("message_id") if isinstance(loc, dict) else None
    return isinstance(message_id, str) and bool(message_id.strip())


class KnowledgeModule(BaseModule):
    """Aggregator for knowledge search/get"""

    async def on_initialize(self) -> None:
        logger.info(f"Initializing Knowledge module: {self.name}")

    async def on_shutdown(self) -> None:
        logger.info(f"Shutting down Knowledge module: {self.name}")

    async def check_health(self) -> dict[str, bool]:
        return {"initialized": True}

    async def get_tools(self) -> list[dict[str, Any]]:
        return [
            create_tool_definition(
                name="knowledge.search",
                description=(
                    "Unified FTS search across notes, media, chats, characters and prompts. "
                    "Use next_offset with the same search parameters. Results merge ranked source pages. "
                    "Undated rows sort last within recent pages and unzoned dates use UTC. "
                    "total_estimated counts distinct eligible results observed through lookahead."
                ),
                parameters={
                    "properties": {
                        "query": {"type": "string", "minLength": 1, "maxLength": 1000},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                        "offset": {"type": "integer", "minimum": 0, "maximum": _MAX_KNOWLEDGE_OFFSET, "default": 0},
                        "snippet_length": {"type": "integer", "minimum": 50, "maximum": 2000, "default": 300},
                        "order_by": {"type": "string", "enum": ["relevance", "recent"], "default": "relevance"},
                        "sources": {
                            "type": "array",
                            "items": {"type": "string", "enum": ["notes", "media", "chats", "characters", "prompts"]},
                        },
                        "filters": {"type": "object"},
                    },
                    "required": ["query"],
                },
                metadata={"category": "search", "readOnlyHint": True},
            ),
            create_tool_definition(
                name="knowledge.get",
                description=(
                    "Auto uses chunk_with_siblings on media with a token budget, or on chats "
                    "with both a budget and retrieval.loc.message_id. Otherwise auto uses snippet. "
                    "Chat chunk and chunk_with_siblings both retrieve a window around a required "
                    "message_id. Notes use snippet except for full. "
                    "Characters and prompts always return their native item."
                ),
                parameters={
                    "properties": {
                        "source": {"type": "string", "enum": ["notes", "media", "chats", "characters", "prompts"]},
                        "id": {"type": ["string", "number"]},
                        "retrieval": {
                            "type": "object",
                            "properties": {
                                "mode": {
                                    "type": "string",
                                    "enum": ["snippet", "full", "chunk", "chunk_with_siblings", "auto"],
                                    "default": "snippet",
                                },
                                "snippet_length": {"type": "integer", "minimum": 50, "maximum": 2000, "default": 300},
                                "max_tokens": {"type": "integer"},
                                "loc": {
                                    "type": "object",
                                    "description": "Source location, including message_id for chat windows.",
                                },
                                "chars_per_token": {"type": "integer"},
                            },
                        },
                    },
                    "required": ["source", "id"],
                },
                metadata={"category": "retrieval", "readOnlyHint": True},
            ),
        ]

    async def execute_tool(self, tool_name: str, arguments: dict[str, Any], context: Any | None = None) -> Any:
        args = self.sanitize_input(arguments)
        try:
            self.validate_tool_arguments(tool_name, args)
        except (OverflowError, TypeError, ValueError) as ve:
            raise ValueError(f"Invalid arguments for {tool_name}: {ve}") from ve
        if tool_name == "knowledge.search":
            return await self._search(args, context)
        if tool_name == "knowledge.get":
            return await self._get(args, context)
        raise ValueError(f"Unknown tool: {tool_name}")

    async def _call_tool(self, tool: str, arguments: dict[str, Any], context: Any | None) -> Any:
        registry = get_module_registry()
        module = await registry.find_module_for_tool(tool)
        if not module:
            return None
        return await module.execute_with_circuit_breaker(module.execute_tool, tool, arguments, context)

    async def _resolve_tool_write_flag(self, tool: str, module: Any) -> Optional[bool]:
        """Best-effort determination of whether a tool is write-capable."""
        try:
            if module is None:
                return None
            tool_def = None
            try:
                get_def = getattr(module, "get_tool_def", None)
                if callable(get_def):
                    tool_def = await get_def(tool)
            except (AttributeError, RuntimeError, TypeError, ValueError):
                tool_def = None
            if tool_def is None:
                try:
                    tool_defs = await module.get_tools()
                    for _t in tool_defs:
                        if isinstance(_t, dict) and _t.get("name") == tool:
                            tool_def = _t
                            break
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    tool_def = None
            if tool_def is not None:
                return module.is_write_tool_def(tool_def)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return None
        return None

    async def _tool_allowed(self, tool: str, context: Any | None) -> bool:
        """Enforce per-source RBAC for underlying tools."""
        if context is None:
            return False
        try:
            # Use MCPProtocol's permission logic for consistency.
            from tldw_Server_API.app.core.MCP_unified.server import get_mcp_server

            server = get_mcp_server()
            protocol = getattr(server, "protocol", None)
            if protocol is None:
                from tldw_Server_API.app.core.MCP_unified.protocol import MCPProtocol

                protocol = MCPProtocol()
            registry = get_module_registry()
            module = await registry.find_module_for_tool(tool)
            is_write = await self._resolve_tool_write_flag(tool, module)
            return await protocol._has_tool_permission(context, tool, is_write=is_write)  # type: ignore[attr-defined]
        except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
            return False

    def _tool_for_source(self, source: str, action: str) -> Optional[str]:
        """Map knowledge sources to underlying tool names."""
        mapping = {
            "notes": f"notes.{action}",
            "media": f"media.{action}",
            "chats": f"chats.{action}",
            "characters": f"characters.{action}",
            "prompts": f"prompts.{action}",
        }
        return mapping.get(source)

    @staticmethod
    def _update_seen(context: Any | None, new_uris: list[str]) -> None:
        metadata = getattr(context, "metadata", None)
        if isinstance(metadata, dict):
            seen = metadata.get("seen_uris")
            previous = seen if isinstance(seen, list) else []
            metadata["seen_uris"] = list(dict.fromkeys([*(str(uri) for uri in previous), *new_uris]))

    @staticmethod
    def _id_matches_scope(candidate: Any, scoped_ids: frozenset[str] | None) -> bool:
        if scoped_ids is None:
            return True
        return str(candidate or "").strip() in scoped_ids

    def _item_allowed_by_scope(self, item: dict[str, Any], scope: dict[str, frozenset[str]]) -> bool:
        source = str(item.get("source") or "").strip().lower()
        rule = _SOURCE_RULES.get(source)
        if not rule:
            return True
        candidate = item.get("id")
        if source in {"chats", "characters", "prompts"}:
            candidate = item.get(rule) or candidate
        uri = str(item.get("uri") or "")
        if candidate is None and uri.startswith(f"{source}://"):
            candidate = uri.removeprefix(f"{source}://").split("#", 1)[0]
        return self._id_matches_scope(candidate, scope.get(rule))

    async def _merge_pages(
        self,
        requests: dict[str, dict[str, Any]],
        context: Any | None,
        scope: dict[str, frozenset[str]],
        order_by: str,
        offset: int,
        limit: int,
    ) -> dict[str, Any]:
        """Replay a stable merge and count only distinct eligible rows toward offset."""
        offsets = dict.fromkeys(requests, 0)
        source_pages_fetched: dict[str, int] = dict.fromkeys(requests, 0)
        implicit_pages: dict[str, tuple[str, ...]] = {}
        buffers: dict[str, deque[dict[str, Any]]] = {src: deque() for src in requests}
        seen: set[str] = set()
        results = []
        while True:
            # Refill only exhausted buffers, bounded per source to prevent unbounded O(offset^2) scans.
            pending = [
                src
                for src in offsets
                if not buffers[src] and source_pages_fetched[src] < _MAX_PAGES_PER_SOURCE
            ]
            if pending:
                pages = await asyncio.gather(
                    *(
                        self._call_tool(
                            f"{src}.search",
                            {**requests[src], "offset": offsets[src], "limit": _SOURCE_PAGE_SIZE},
                            context,
                        )
                        for src in pending
                    ),
                    return_exceptions=True,
                )
                for src, page in zip(pending, pages, strict=True):
                    start = offsets.pop(src)
                    source_pages_fetched[src] += 1
                    if isinstance(page, BaseException):
                        logger.warning("Knowledge source {} failed: {}", src, type(page).__name__)
                        continue
                    if not isinstance(page, dict) or not isinstance(page.get("results"), list):
                        continue
                    rows = page["results"]
                    if not rows:
                        continue
                    eligible = (r for r in rows if self._item_allowed_by_scope(r, scope))
                    buffers[src].extend(sorted(eligible, key=lambda r: _rank(r, order_by), reverse=True))

                    # characters.search cannot signal more, so probe after a full page.
                    wants_more = bool(page.get("has_more") or (src == "characters" and len(rows) == _SOURCE_PAGE_SIZE))
                    if wants_more and source_pages_fetched[src] >= _MAX_PAGES_PER_SOURCE:
                        logger.warning(
                            "Knowledge source {} reached per-source page limit ({}); results truncated",
                            src,
                            _MAX_PAGES_PER_SOURCE,
                        )
                    elif wants_more:
                        next_offset = page.get("next_offset")
                        if next_offset is None:
                            # A source without cursors may ignore the offset entirely.
                            uris = tuple(str(row.get("uri") or "") for row in rows)
                            if implicit_pages.get(src) == uris:
                                continue
                            implicit_pages[src] = uris
                            next_offset = start + len(rows)
                        if isinstance(next_offset, int) and next_offset > start:
                            offsets[src] = next_offset
                # An entire source page may have been out of scope.
                continue

            available = [buf for buf in buffers.values() if buf]
            if not available:
                break
            item = max(available, key=lambda buf: _rank(buf[0], order_by)).popleft()
            uri = str(item.get("uri") or "")
            if not uri or uri in seen:
                continue
            seen.add(uri)
            if len(seen) > offset + limit:
                break  # One more eligible, unique result is reachable.
            if len(seen) > offset:
                results.append(item)

        self._update_seen(context, [str(item["uri"]) for item in results])
        has_more = len(seen) > offset + limit
        return {
            "results": results,
            "has_more": has_more,
            "next_offset": offset + len(results) if has_more else None,
            "total_estimated": len(seen),
        }

    async def _search(self, args: dict[str, Any], context: Any | None) -> dict[str, Any]:
        query: str = args.get("query")
        limit: int = int(args.get("limit", 20))
        offset: int = int(args.get("offset", 0))
        snippet_len: int = int(args.get("snippet_length", 300))
        order_by: str = args.get("order_by", "relevance")
        sources: list[str] = args.get("sources") or list(_SOURCE_RULES)
        filters: dict[str, Any] = args.get("filters") or {}

        # Apply session defaults
        try:
            if context and getattr(context, "metadata", None):
                sc = context.metadata.get("safe_config") or {}
                if isinstance(sc, dict):
                    snippet_len = int(sc.get("snippet_length", snippet_len))
        except (AttributeError, OverflowError, TypeError, ValueError):
            pass

        scope = _scope_ids(context)

        # Enforce per-source RBAC before fan-out calls
        allowed_sources: list[str] = []
        for src in sources:
            tool = self._tool_for_source(src, "search")
            if tool is None:
                continue
            allowed = await self._tool_allowed(tool, context)
            if allowed:
                allowed_sources.append(src)
            else:
                try:
                    if context and getattr(context, "logger", None):
                        context.logger.debug("Knowledge source filtered by RBAC", source=src, tool=tool)
                except (AttributeError, TypeError, ValueError):
                    pass
        sources = allowed_sources

        if not sources:
            return {"results": [], "has_more": False, "next_offset": None, "total_estimated": 0}

        # A fixed source order resolves ties consistently, even across pages.
        requests = {}
        for source, rule in _SOURCE_RULES.items():
            if source not in sources:
                continue
            ids = scope.get(rule)
            child_args = {
                "query": query,
                "snippet_length": snippet_len,
                f"{rule}s_filter": sorted(ids) if ids is not None else None,
            }
            options = filters.get(source) or {}
            if source == "media":
                child_args.update(
                    media_types=options.get("media_types"),
                    date_from=options.get("date_from"),
                    date_to=options.get("date_to"),
                    order_by=options.get("order_by", order_by),
                )
            elif source == "chats":
                character_filter = options.get("character_id")
                character_ids = scope.get("character_id")
                if character_filter is None and character_ids and len(character_ids) == 1:
                    try:
                        character_filter = int(next(iter(character_ids)))
                    except ValueError:
                        character_filter = None
                child_args.update(
                    by=options.get("by", "both"),
                    character_id=character_filter,
                    sender=options.get("sender"),
                )
            elif source == "prompts":
                child_args["fields"] = options.get("fields")
            requests[source] = child_args

        return await self._merge_pages(requests, context, scope, order_by, offset, limit)

    async def _get(self, args: dict[str, Any], context: Any | None) -> dict[str, Any]:
        source: str = args.get("source")
        idv = args.get("id")
        retrieval: dict[str, Any] = args.get("retrieval") or {}
        mode = retrieval.get("mode", "snippet")
        if source == "notes" and mode != "full":
            mode = "snippet"
        elif mode == "auto":
            has_budget = retrieval.get("max_tokens") is not None
            window = source == "media" or (source == "chats" and _has_message_anchor(retrieval))
            mode = "chunk_with_siblings" if has_budget and window else "snippet"
        elif source == "chats" and mode == "chunk":
            mode = "chunk_with_siblings"
        retrieval = {**retrieval, "mode": mode}

        tool = self._tool_for_source(source, "get")
        if not tool:
            raise ValueError(f"Unsupported source for get: {source}")

        scope = _scope_ids(context)
        scoped_ids = scope.get(_SOURCE_RULES[source])
        # Prompt names only resolve to an ID after the source lookup.
        if source != "prompts" and not self._id_matches_scope(idv, scoped_ids):
            raise PermissionError("Source/id not allowed by persona scope")

        # Enforce per-source RBAC for direct fetch
        allowed = await self._tool_allowed(tool, context)
        if not allowed:
            raise PermissionError(f"Permission denied for source: {source}")

        # Map to source tools
        if source == "notes":
            note_args: dict[str, Any] = {
                "note_id": str(idv),
                "retrieval": retrieval,
            }
            if scoped_ids is not None:
                note_args["note_ids_filter"] = sorted(scoped_ids)
            return await self._call_tool("notes.get", note_args, context)
        if source == "media":
            return await self._call_tool(
                "media.get",
                {"media_id": int(idv), "retrieval": retrieval},
                context,
            )
        if source == "chats":
            chats_args: dict[str, Any] = {
                "conversation_id": str(idv),
                "retrieval": retrieval,
            }
            if scoped_ids is not None:
                chats_args["conversation_ids_filter"] = sorted(scoped_ids)
            return await self._call_tool("chats.get", chats_args, context)
        if source == "characters":
            return await self._call_tool("characters.get", {"character_id": int(idv)}, context)
        if source == "prompts":
            out = await self._call_tool("prompts.get", {"prompt_id_or_name": str(idv)}, context)
            meta = out.get("meta") if isinstance(out, dict) else None
            if isinstance(meta, dict) and not self._item_allowed_by_scope(meta, scope):
                raise PermissionError("Source/id not allowed by persona scope")
            return out
        # Unsupported source
        raise ValueError(f"Unsupported source for get: {source}")

    def validate_tool_arguments(self, tool_name: str, arguments: dict[str, Any]):
        if tool_name == "knowledge.search":
            q = arguments.get("query")
            if not isinstance(q, str) or not (1 <= len(q) <= 1000):
                raise ValueError("query must be 1..1000 chars")
            limit = int(arguments.get("limit", 20))
            offset = int(arguments.get("offset", 0))
            snip = int(arguments.get("snippet_length", 300))
            if limit < 1 or limit > 100:
                raise ValueError("limit must be 1..100")
            if offset < 0 or offset > _MAX_KNOWLEDGE_OFFSET:
                raise ValueError(f"offset must be 0..{_MAX_KNOWLEDGE_OFFSET}")
            if snip < 50 or snip > 2000:
                raise ValueError("snippet_length must be 50..2000")
            sources = arguments.get("sources")
            if sources is not None and (
                not isinstance(sources, list)
                or any(s not in {"notes", "media", "chats", "characters", "prompts"} for s in sources)
            ):
                raise ValueError("sources must be subset of notes|media|chats|characters|prompts")
        elif tool_name == "knowledge.get":
            source = arguments.get("source")
            if source not in {"notes", "media", "chats", "characters", "prompts"}:
                raise ValueError("source invalid")
            if arguments.get("id") is None:
                raise ValueError("id is required")
            retrieval = arguments.get("retrieval") or {}
            if not isinstance(retrieval, dict):
                raise ValueError("retrieval must be an object")
            mode = retrieval.get("mode", "snippet")
            if mode not in {"snippet", "full", "chunk", "chunk_with_siblings", "auto"}:
                raise ValueError("retrieval.mode invalid")
            if source == "chats" and mode in {"chunk", "chunk_with_siblings"} and not _has_message_anchor(retrieval):
                raise ValueError(f"chats retrieval mode {mode} requires retrieval.loc.message_id")
