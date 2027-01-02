"""Optional claims work owned by one streaming RAG response."""

from __future__ import annotations

import asyncio
import concurrent.futures
from collections import deque
from collections.abc import AsyncIterator
from time import monotonic
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Chat.bounded_daemon import await_owned_worker
from tldw_Server_API.app.core.Claims_Extraction.budget_guard import (
    ClaimsBudgetExhaustedError,
    ClaimsJobContext,
    estimate_claims_tokens,
    resolve_claims_job_budget,
)
from tldw_Server_API.app.core.Claims_Extraction.monitoring import estimate_claims_cost
from tldw_Server_API.app.core.Claims_Extraction.runtime_config import claims_llm_scope, resolve_claims_llm_config
from tldw_Server_API.app.core.Usage.llm_call_context import llm_call_context

from .runtime_provider_call import close_provider_stream

OVERLAY_INTERVAL = 0.4
FINAL_OVERLAY_GRACE = 0.4


class StreamClaimsTail:
    """Last completed and current sentence, retaining at most 4,096 code points each."""

    limit = 4096

    def __init__(self) -> None:
        self.current: deque[str] = deque(maxlen=self.limit)
        self.previous: str | None = None
        self.characters = 0
        self._separator = False

    def feed(self, chunk: str) -> None:
        """Consume only new code points, including delimiters spanning chunks."""
        self.characters += len(chunk)
        for ch in chunk:
            if ch.isspace():
                if self._separator:
                    continue
                if self.current and self.current[-1] in ".!?":
                    self.previous = "".join(self.current)
                    self.current.clear()
                    self._separator = True
                    continue
            self._separator = False
            self.current.append(ch)

    def text(self) -> str | None:
        if self.previous is None:
            return None
        return self.previous + " " + "".join(self.current)


async def drain_stream_claims(tasks: set[asyncio.Task]) -> None:
    """Retain request credentials until every admitted optional call has settled."""
    if tasks:
        await await_owned_worker(asyncio.gather(*tasks, return_exceptions=True))


class StreamClaims:
    """One engine, one budget and one coalesced verification task per response."""

    def __init__(self, context: Any, engine_type: type, options: dict[str, Any]):
        from tldw_Server_API.app.core.config import settings

        self.context = context
        self.options = options
        self.provider_config = resolve_claims_llm_config(settings)
        self.provider, self.model, _ = self.provider_config
        self.runtime = getattr(context, "credential_runtime", None)
        self.handle = None
        self._owner_loop = asyncio.get_running_loop()
        self._resolution: asyncio.Task | None = None
        self.used = False
        self.marked = False
        self.failed = False
        self.stopped = False
        self.budget = resolve_claims_job_budget(
            settings=settings,
            max_cost_usd=options.get("claims_budget_usd"),
            max_tokens=options.get("claims_budget_tokens"),
            strict=options.get("claims_budget_strict"),
        )
        user_id = getattr(context, "user_id", None)
        self.job = ClaimsJobContext(
            user_id=int(user_id) if user_id is not None else None,
            request_id=getattr(context, "trace_id", None),
            endpoint="rag_claims_stream",
            account_at_provider=True,
        )
        self.engine = engine_type(self.analyze)
        self.pending: str | None = None
        self.task: asyncio.Task | None = None

    async def _resolve_for_call(self) -> None:
        """Resolve once on the request's event loop for an admitted gateway call."""
        if self.stopped:
            raise asyncio.CancelledError
        if self.runtime is None:
            raise RuntimeError("Claims credential runtime unavailable")
        if self._resolution is None:
            self._resolution = asyncio.create_task(self.runtime.resolve(self.provider, model=self.model))
        self.handle = await self._resolution
        if self.handle is None:
            raise RuntimeError("Claims credentials unavailable")

    def analyze(
        self,
        api_endpoint=None,
        input_data=None,
        prompt=None,
        api_key=None,
        system_message=None,
        temp=None,
        streaming=False,
        recursive_summarization=False,
        chunked_summarization=False,
        chunk_options=None,
        model_override=None,
        response_format=None,
        **kwargs,
    ) -> str:
        """Admit each actual gateway call, including positional APS windows."""
        from tldw_Server_API.app.core.Claims_Extraction.provider_adapter import claims_chat_call

        if self.stopped:
            raise asyncio.CancelledError
        if self.failed:
            raise RuntimeError("Claims provider unavailable")
        if (api_endpoint and api_endpoint != self.provider) or (model_override and model_override != self.model):
            raise RuntimeError("Claims provider configuration changed")
        content = prompt if isinstance(prompt, str) and prompt.strip() else str(input_data or "")
        full_prompt = f"{system_message or ''}\n{content}"
        if self.budget is not None and not self.budget.reserve(
            tokens=estimate_claims_tokens(full_prompt),
            cost_usd=estimate_claims_cost(provider=self.provider, model=self.model or "", text=full_prompt),
        ):
            raise ClaimsBudgetExhaustedError(
                self.budget.exhausted_reason,
                strict=self.budget.strict,
            )
        try:
            # ClaimsEngine runs gateway adapters in owned, bounded worker threads.
            # Local NER/NLI and rejected budget reservations never need a credential.
            if self.runtime is not None and self.handle is None:
                asyncio.run_coroutine_threadsafe(self._resolve_for_call(), self._owner_loop).result()
            if self.stopped:
                raise asyncio.CancelledError
            with llm_call_context(
                records_itself=False,
                operation="rag_claims_stream",
                provider_credentials=self.handle,
                credential_source=getattr(self.handle, "credential_source", None),
            ):
                text = claims_chat_call(
                    provider=self.provider,
                    model=self.model,
                    content=content,
                    system_message=system_message,
                    api_key=api_key,
                    temp=temp,
                    streaming=False,
                    response_format=response_format,
                    max_tokens=kwargs.get("max_tokens", 2000),
                    topp=kwargs.get("topp"),
                    handle=self.handle,
                    surface="rag.auxiliary",
                )
            if not text.strip() or text.lstrip().lower().startswith("error:"):
                raise ValueError("Empty or failed claims reply")
        except concurrent.futures.CancelledError:
            raise asyncio.CancelledError from None
        except Exception:  # noqa: BLE001 - the optional provider boundary exposes a bounded failure
            self.failed = True
            # Shared extractors can log their exception. Keep provider diagnostics private.
            raise RuntimeError("Claims provider unavailable") from None
        if self.budget is not None:
            self.budget.add_usage(tokens=estimate_claims_tokens(text))
        self.used = True
        return text

    def unavailable(self, code: str) -> dict:
        return {
            "claims": [],
            "summary": {"budget": self.budget.snapshot() if self.budget else None},
            "verification_available": False,
            "failure_code": code,
        }

    async def run_pending(self, *, claims_max_cap: int | None = 5) -> None:
        try:
            with (
                claims_llm_scope(self.provider_config),
                llm_call_context(
                    user_id=self.job.user_id,
                    endpoint=self.job.endpoint,
                ),
            ):
                while self.pending is not None and not self.stopped:
                    answer, self.pending = self.pending, None
                    try:
                        output = await self.engine.run(
                            answer=answer,
                            query=self.context.query,
                            documents=self.context.documents,
                            claim_extractor=self.options.get("claim_extractor") or "auto",
                            claim_verifier=self.options.get("claim_verifier") or "hybrid",
                            claims_top_k=self.options.get("claims_top_k") or 3,
                            claims_conf_threshold=self.options.get("claims_conf_threshold", 0.75),
                            claims_max=(
                                min(claims_max_cap, self.options.get("claims_max") or 10)
                                if claims_max_cap is not None
                                else (self.options.get("claims_max") or 20)
                            ),
                            claims_concurrency=self.options.get("claims_concurrency") or 8,
                            nli_model=self.options.get("nli_model"),
                            job_context=self.job,
                            job_budget=self.budget,
                        )
                        # Raw verification dataclasses are for internal reports, not NDJSON.
                        result = {key: value for key, value in output.items() if key != "verifications"}
                        if self.failed:
                            result.update(verification_available=False, failure_code="claims_unavailable")
                        if self.budget and self.budget.exhausted:
                            result.update(verification_available=False, failure_code="claims_budget_exhausted")
                    except Exception:  # noqa: BLE001 - optional enrichment cannot interrupt answer production
                        logger.debug("Claims overlay enrichment failed during streaming generation")
                        result = self.unavailable("claims_unavailable")
                    finally:
                        if self.used and not self.marked and self.handle is not None:
                            persisted = await self.runtime.mark_used(self.handle)
                            self.marked = persisted is not False
                    if not self.stopped:
                        self.context.metadata["claims_overlay"] = result
        except Exception:  # noqa: BLE001 - resolution and usage-mark failures cannot terminate the answer
            if not self.stopped:
                self.context.metadata["claims_overlay"] = self.unavailable("claims_unavailable")

    async def wrap(self, base_stream: AsyncIterator[str]) -> AsyncIterator[str]:
        tail = StreamClaimsTail()
        last_count, last_time = 0, float("-inf")
        owned = getattr(self.context, "claims_tasks", None)
        try:
            async for chunk in base_stream:
                yield chunk
                tail.feed(chunk)
                now = monotonic()
                if (
                    tail.previous is not None
                    and tail.characters - last_count > 200
                    and now - last_time >= OVERLAY_INTERVAL
                ):
                    self.pending = tail.text()
                    last_count, last_time = tail.characters, now
                    if self.task is None or self.task.done():
                        self.task = asyncio.create_task(self.run_pending())
                        if owned is not None:
                            owned.add(self.task)
                            self.task.add_done_callback(owned.discard)
                    # Start enrichment alongside a buffered answer producer.
                    await asyncio.sleep(0)
            if self.task is not None and not self.task.done():
                done, _ = await asyncio.wait({self.task}, timeout=FINAL_OVERLAY_GRACE)
                if not done:
                    self.context.metadata["claims_overlay"] = self.unavailable("claims_timeout")
        finally:
            self.stopped = True
            self.pending = None
            if self._resolution is not None and not self._resolution.done():
                self._resolution.cancel()
            try:
                await close_provider_stream(base_stream)
            finally:
                if self.task is not None and not self.task.done():
                    self.task.cancel()
                    if owned is None:
                        await drain_stream_claims({self.task})
