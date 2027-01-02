"""Request-local chunk planning and execution for process-only media results."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .chunking_options import (
    async_resolve_chunking_for_result,
    attach_chunking_plan_to_result,
    uses_hierarchical_chunking,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Chunking.chunker import Chunker


@dataclass
class BatchResultChunker:
    """Resolve plans sequentially, allowing at most one assisted decision per batch."""

    form_data: Any
    media_type: str
    options: dict[str, Any] | None
    plan: dict[str, Any] | None
    _assisted: bool = field(default=False, init=False)
    _plan_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _hierarchy: Chunker | None = field(default=None, init=False)

    async def resolve(self, result: dict[str, Any]) -> dict[str, Any] | None:
        """Use normalized text for Auto and retain manual/template options."""
        # A second item must wait for the first decision rather than seeing
        # the provisional options while the assistant is still running.
        async with self._plan_lock:
            allow_assist = not self._assisted
            if getattr(self.form_data, "auto_chunking_use_llm", False):
                self._assisted = True
            options, plan = await async_resolve_chunking_for_result(
                self.form_data,
                result,
                media_type=self.media_type,
                default_chunk_options=self.options,
                default_chunking_plan=self.plan,
                allow_llm_assist=allow_assist,
            )
            if self._assisted and plan:
                self.options, self.plan = options, plan
        attach_chunking_plan_to_result(result, plan)
        return dict(options) if options else None

    def chunk(self, text: str, options: dict[str, Any]) -> list[dict[str, Any]]:
        """Run the selected public chunker on a worker thread."""
        if not uses_hierarchical_chunking(options):
            from tldw_Server_API.app.core.Chunking import improved_chunking_process

            return improved_chunking_process(text, options)

        if self._hierarchy is None:
            from tldw_Server_API.app.core.Chunking.chunker import Chunker

            self._hierarchy = Chunker()
        template = options.get("hierarchical_template")
        default_size = 1000 if self.media_type in {"ebook", "email"} else 500
        return self._hierarchy.chunk_text_hierarchical_flat(
            text,
            method=options.get("method") or "sentences",
            max_size=options.get("max_size") or default_size,
            overlap=options["overlap"] if options.get("overlap") is not None else 200,
            language=options.get("language"),
            template=template if isinstance(template, dict) else None,
        )

    def _already_final(self, result: dict[str, Any]) -> bool:
        """Preserve completed PDF work and matching manual per-chunk provider results."""
        chunks = result.get("chunks")
        if self.media_type == "pdf":
            return chunks is not None
        if not chunks or self.plan or uses_hierarchical_chunking(self.options):
            return False
        return any(
            isinstance(chunk, dict)
            and isinstance(chunk.get("metadata"), dict)
            and {"analysis", "summary", "summary_error"}.intersection(chunk["metadata"])
            for chunk in chunks
        )

    async def apply(self, results: list[dict[str, Any]]) -> None:
        """Complete successful text results whose worker did not supply final chunks."""
        for result in results:
            if not isinstance(result, dict) or str(result.get("status", "")).lower() not in {"success", "warning"}:
                continue
            text = result.get("content")
            if not isinstance(text, str) or not text.strip():
                attach_chunking_plan_to_result(result, self.plan)
                continue
            if self._already_final(result):
                continue
            options = await self.resolve(result)
            if options:
                result["chunks"] = await asyncio.to_thread(self.chunk, text, options)
