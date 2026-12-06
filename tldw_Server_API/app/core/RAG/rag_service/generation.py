# generation.py
"""
Response generation strategies for the RAG service.

This module provides LLM integration for generating responses using retrieved context,
with support for multiple providers, streaming, and fallback strategies.
"""

import asyncio
import json
import re
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Optional, Protocol, Union, cast

from loguru import logger

from tldw_Server_API.app.core.Context_Integrity.prompt_loader import load_prompt
from tldw_Server_API.app.core.Context_Integrity.resolver import (
    ContextIntegrityResolver,
    get_global_context_integrity_resolver,
)
from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal, LLMQuotaExceededError
from tldw_Server_API.app.core.LLM_Calls.sse import is_done_line

from .runtime_provider_call import (
    attach_runtime_provider_credentials,
    await_runtime_bound_provider_call,
    close_provider_stream,
)
from .types import Document
from .generation_defaults import resolve_generation_defaults

_STREAM_CONTROL_TOKENS = frozenset({"keepalive", "ping", "pong", "heartbeat"})

if TYPE_CHECKING:
    from .claims import ClaimsEngine as ClaimsEngineType
else:
    ClaimsEngineType = Any

ClaimsEngine: Optional[type[ClaimsEngineType]] = None
try:
    from . import claims as _claims_mod
    ClaimsEngine = cast(Optional[type[ClaimsEngineType]], getattr(_claims_mod, "ClaimsEngine", None))
except ImportError:
    ClaimsEngine = None


def _resolve_claims_engine() -> Optional[type[ClaimsEngineType]]:
    """Recover the real claims engine after an import-order cycle completes."""
    global ClaimsEngine
    if ClaimsEngine is not None:
        return ClaimsEngine
    try:
        from tldw_Server_API.app.core.Claims_Extraction.claims_engine import (
            ClaimsEngine as _RealClaimsEngine,
        )

        from .claims import ClaimsEngine as _CandidateClaimsEngine
    except ImportError:
        return None
    if _CandidateClaimsEngine is _RealClaimsEngine:
        ClaimsEngine = _RealClaimsEngine
    return _CandidateClaimsEngine


class GenerationStrategy(Protocol):
    """Protocol for response generation strategies."""

    async def generate(
        self,
        context: Any,  # RAGPipelineContext
        query: str,
        **kwargs
    ) -> "GenerationResult":
        """Generate a response using the context and query."""
        ...

    def generate_stream(
        self,
        context: Any,
        query: str,
        **kwargs
    ) -> AsyncIterator[str]:
        """Generate a streaming response."""
        ...


@dataclass
class GenerationConfig:
    """Configuration for response generation."""
    provider: str = "openai"
    model: str | None = "gpt-4"
    temperature: float = 0.7
    max_tokens: int = 1024
    streaming: bool = False
    fallback_enabled: bool = True
    prompt_template: str = "default"
    system_prompt: Optional[str] = None
    api_key: Optional[str] = None
    timeout: int = 60
    retry_attempts: int = 3
    retry_delay: int = 2
    enable_citations: bool = False


@dataclass
class GenerationResult:
    """Result from response generation."""
    response: str
    tokens_used: int
    generation_time: float
    provider: str
    model: str | None
    metadata: dict[str, Any] = field(default_factory=dict)


class PromptTemplates:
    """Collection of prompt templates for different use cases."""

    DEFAULT = """You are a helpful AI assistant. Use the following context to answer the user's question.
If the context doesn't contain relevant information, say so clearly.

Context:
{context}

Question: {question}

Answer:"""

    DETAILED = """You are an expert research assistant. Analyze the following context carefully and provide a comprehensive answer to the user's question.

Context Documents:
{context}

User Question: {question}

Instructions:
1. Provide a detailed answer based on the context
2. Cite specific information from the context when possible
3. If information is missing, clearly state what is not available
4. Structure your response with clear sections if appropriate

Answer:"""

    CONCISE = """Based on the context below, provide a brief, direct answer to the question.

Context: {context}

Question: {question}

Brief Answer:"""

    ACADEMIC = """You are an academic researcher. Use the provided sources to answer the question with scholarly precision.

Research Sources:
{context}

Research Question: {question}

Provide a well-referenced answer with clear attribution to sources:"""

    CONVERSATIONAL = """Hey! I've found some information that might help answer your question.

Here's what I found:
{context}

Your question: {question}

Let me explain:"""

    EVIDENCE_GAP_ASSESSMENT = """You are assessing whether the retrieved evidence is sufficient to answer the query.

Query: {question}

Retrieved Evidence:
{context}

Instructions:
1. Determine if the evidence is SUFFICIENT or INSUFFICIENT to answer the query.
2. If INSUFFICIENT, identify 1-3 specific gaps in the evidence.
3. For each gap, generate a focused follow-up query to fill that gap.

Respond in this exact format:
STATUS: [SUFFICIENT or INSUFFICIENT]
REASON: [Brief explanation]
GAP_QUERIES:
- [Follow-up query 1]
- [Follow-up query 2]
- [Follow-up query 3]

If SUFFICIENT, omit the GAP_QUERIES section.
"""

    EVIDENCE_FACT_EXTRACTION = """Extract key facts from the following text that could support answering the query.

Query: {question}

Text:
{context}

Extract 1-5 atomic facts. Each fact should be:
- A single, verifiable statement
- Directly relevant to the query
- Self-contained (understandable without context)

Respond with one fact per line, prefixed with "- ".
"""

    @staticmethod
    def _load_rag_prompt(
        name: str,
        integrity_resolver: ContextIntegrityResolver | None,
    ) -> Optional[str]:
        """Load one prompt against the resolver captured by the caller."""
        try:
            prompt_text = load_prompt(
                "rag",
                name,
                integrity_resolver=integrity_resolver,
            )
        except Exception:  # noqa: BLE001 - prompt loading must remain best-effort
            logger.debug("Prompt loader failed for rag prompt '{}'", name)
            return None
        if isinstance(prompt_text, str) and prompt_text.strip():
            return prompt_text.strip()
        return None

    @staticmethod
    @lru_cache(maxsize=64)
    def _load_rag_prompt_cached(name: str) -> Optional[str]:
        """Cache prompts only while context-integrity enforcement is absent."""
        return PromptTemplates._load_rag_prompt(name, None)

    @classmethod
    def _load_rag_prompt_for_resolver(
        cls,
        name: str,
        integrity_resolver: ContextIntegrityResolver | None,
    ) -> Optional[str]:
        """Load without retaining a mutable integrity resolver in the cache."""
        if integrity_resolver is None:
            return cls._load_rag_prompt_cached(name)
        return cls._load_rag_prompt(name, integrity_resolver)

    @classmethod
    async def warm_template_async(cls, name: str) -> None:
        """Preload a template off the event loop for async request paths."""
        if not isinstance(name, str):
            return
        normalized_name = name.strip()
        if not normalized_name:
            return
        integrity_resolver = get_global_context_integrity_resolver()
        try:
            await asyncio.to_thread(
                cls._load_rag_prompt_for_resolver,
                normalized_name,
                integrity_resolver,
            )
        except Exception as exc:  # noqa: BLE001 - warmup remains best-effort
            logger.debug(
                "Prompt warmup failed for rag prompt '{}': {}",
                normalized_name,
                exc,
            )

    @classmethod
    def get_template(cls, name: str) -> str:
        """Get a template by name."""
        external = cls._load_rag_prompt_for_resolver(
            name,
            get_global_context_integrity_resolver(),
        )
        if external is not None:
            return external

        templates = {
            "default": cls.DEFAULT,
            "detailed": cls.DETAILED,
            "concise": cls.CONCISE,
            "academic": cls.ACADEMIC,
            "evidence_gap_assessment": cls.EVIDENCE_GAP_ASSESSMENT,
            "evidence_fact_extraction": cls.EVIDENCE_FACT_EXTRACTION,
            "conversational": cls.CONVERSATIONAL
        }
        return templates.get(name, cls.DEFAULT)


def _extract_openai_text_content(response: Any) -> Optional[str]:
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        choices = response.get("choices") or []
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    parts = [part.get("text", "") for part in content if isinstance(part, dict)]
                    if parts:
                        return "".join(parts)
            delta = choice.get("delta")
            if isinstance(delta, dict):
                delta_content = delta.get("content")
                if isinstance(delta_content, str):
                    return delta_content
                if isinstance(delta_content, list):
                    parts = [part.get("text", "") for part in delta_content if isinstance(part, dict)]
                    if parts:
                        return "".join(parts)
            text = choice.get("text")
            if isinstance(text, str):
                return text
        content = response.get("content") or response.get("text")
        if isinstance(content, str):
            return content
        return None
    return None


def _extract_openai_content(response: Any) -> str:
    text = _extract_openai_text_content(response)
    if text is not None:
        return text
    return str(response)


def _extract_stream_text(chunk: Any) -> Optional[str]:
    if isinstance(chunk, dict):
        return _extract_openai_text_content(chunk)
    if isinstance(chunk, (bytes, bytearray)):
        try:
            chunk = chunk.decode("utf-8", errors="ignore")
        except UnicodeDecodeError:
            return None
    if isinstance(chunk, str):
        stripped = chunk.strip()
        if not stripped:
            return None
        text_parts: list[str] = []
        for line in stripped.splitlines():
            line = line.strip()
            if not line:
                continue
            lowered = line.lower()
            if (
                line.startswith(":")
                or lowered.startswith(("event:", "id:", "retry:"))
                or lowered in _STREAM_CONTROL_TOKENS
            ):
                continue
            if lowered.startswith("data:"):
                data = line[5:].strip()
                if not data or is_done_line(line):
                    continue
                try:
                    payload = json.loads(data)
                except json.JSONDecodeError:
                    if data.lower() not in _STREAM_CONTROL_TOKENS:
                        text_parts.append(data)
                    continue
                if isinstance(payload, dict):
                    text = _extract_openai_text_content(payload)
                    if text:
                        text_parts.append(text)
                elif (
                    isinstance(payload, str)
                    and payload
                    and payload.strip().lower() not in _STREAM_CONTROL_TOKENS
                ):
                    text_parts.append(payload)
                continue
            text_parts.append(line)
        return "\n".join(text_parts) or None
    try:
        return str(chunk)
    except (TypeError, ValueError):
        return None


def _classify_stream_content(content: Optional[str]) -> tuple[bool, bool]:
    """Return whether valid content precedes a legacy Error sentinel."""
    if not content:
        return False, False

    has_valid_content = False
    for line in content.splitlines():
        normalized = line.strip()
        if not normalized:
            continue
        if normalized.startswith("Error:"):
            return has_valid_content, True
        has_valid_content = True
    return has_valid_content, False


class BaseGenerator(ABC):
    """Base class for response generators."""

    def __init__(self, config: GenerationConfig):
        """Initialize generator with configuration."""
        self.config = config
        self.prompt_template = PromptTemplates.get_template(config.prompt_template)

    def format_context(self, documents: list[Document]) -> str:
        """Format documents into context string."""
        if not documents:
            return "No relevant context found."

        context_parts = []
        for i, doc in enumerate(documents, 1):
            # Format each document with metadata
            source = doc.metadata.get("source", "Unknown")
            title = doc.metadata.get("title", f"Document {i}")

            label = f"[{i}] {title} ({source})" if self.config.enable_citations else f"[Source {i}: {title} ({source})]"
            context_parts.append(label)
            context_parts.append(doc.content)
            context_parts.append("")  # Empty line between documents

        return "\n".join(context_parts)

    def build_prompt(self, context_text: str, query: str) -> str:
        """Build the final prompt from template."""
        prompt = self.prompt_template.format(context=context_text, question=query)
        if self.config.enable_citations:
            prompt += (
                "\n\nUse inline numbered citations such as [1] or [1][2] immediately "
                "after claims supported by the sources. Only cite the provided source numbers, "
                "and only when that source supports the claim. A source title alone is not a "
                "citation. If the sources do not support an answer, say so without inventing citations."
            )
        return prompt

    @abstractmethod
    async def generate(
        self,
        context: Any,
        query: str,
        **kwargs
    ) -> GenerationResult:
        """Generate a response."""
        pass

    async def generate_stream(
        self,
        context: Any,
        query: str,
        **kwargs
    ) -> AsyncGenerator[str, None]:
        """Generate a streaming response."""
        # Default implementation: yield complete response
        result = await self.generate(context, query, **kwargs)
        yield result.response


class LLMGenerator(BaseGenerator):
    """Generator using LLM API calls."""

    async def generate(
        self,
        context: Any,
        query: str,
        **kwargs
    ) -> GenerationResult:
        """Generate response using configured LLM provider."""
        start_time = time.time()

        try:
            # Extract documents from context
            documents = context.documents if hasattr(context, 'documents') else []

            # Format context
            context_text = self.format_context(documents)

            # Build prompt
            prompt = self.build_prompt(context_text, query)

            # Add system prompt if configured
            full_prompt = f"{self.config.system_prompt}\n\n{prompt}" if self.config.system_prompt else prompt

            # Call appropriate LLM provider
            response: Any = await self._call_llm(full_prompt, **kwargs)
            if asyncio.iscoroutine(response):
                response = await response

            # Extract text from response
            response_text = _extract_openai_content(response)
            if isinstance(response, dict):
                tokens_used = response.get("usage", {}).get("total_tokens", 0)
            else:
                tokens_used = len(response_text.split()) * 1.3  # Rough estimate

            generation_time = time.time() - start_time

            logger.info(
                f"Generated response using {self.config.provider}/{self.config.model} "
                f"in {generation_time:.2f}s ({tokens_used} tokens)"
            )

            return GenerationResult(
                response=response_text,
                tokens_used=int(tokens_used),
                generation_time=generation_time,
                provider=self.config.provider,
                model=self.config.model,
                metadata={
                    "prompt_length": len(full_prompt),
                    "context_documents": len(documents)
                }
            )

        except (LLMQuotaExceededError, LLMPolicyRefusal):
            raise  # a refusal or the user's limit: never replaced by a fallback answer (LLM usage accounting spec §4b)
        except Exception:
            logger.error("Error generating response")

            if kwargs.get("credential_runtime") is not None:
                raise

            # Try fallback if enabled
            if self.config.fallback_enabled:
                logger.info("Attempting fallback generation")
                fallback_gen = FallbackGenerator(self.config)
                return await fallback_gen.generate(context, query, **kwargs)

            raise

    async def _call_llm(self, prompt: str, **kwargs) -> Any:
        """Call the appropriate LLM provider via the chat service."""
        # Lazy import to avoid circular dependencies
        from tldw_Server_API.app.core.Chat.chat_service import perform_chat_api_call_async

        provider = (self.config.provider or "").lower()
        streaming = bool(kwargs.get("streaming", self.config.streaming))
        model = kwargs.get("model", self.config.model)
        api_key = kwargs.get("api_key", self.config.api_key)
        temperature = kwargs.get("temperature", self.config.temperature)
        max_tokens = kwargs.get("max_tokens", self.config.max_tokens)
        credential_runtime = kwargs.get("credential_runtime")
        credential_handle = None

        call_kwargs: dict[str, Any] = {
            "api_provider": provider,
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": streaming,
        }
        if credential_runtime is not None:
            stream_credential_runtime = credential_runtime
            credential_handle = await credential_runtime.resolve(provider, model=model)
            call_kwargs.update(
                api_key=credential_handle.api_key,
                app_config=credential_handle.app_config,
                credentials_resolved=True,
            )
            attach_runtime_provider_credentials(call_kwargs, credential_handle)
        elif api_key:
            call_kwargs["api_key"] = api_key

        response = await await_runtime_bound_provider_call(
            perform_chat_api_call_async(**call_kwargs, llm_surface="rag.generation"),
            credential_runtime=credential_runtime,
            credential_handle=credential_handle,
            mark_success=not streaming,
        )
        if credential_handle is None:
            return response
        if not streaming:
            return response

        async def _tracked_stream() -> AsyncIterator[Any]:
            output_emitted = False
            completed = False
            try:
                if hasattr(response, "__aiter__"):
                    async for chunk in response:
                        if not output_emitted:
                            output_emitted, _ = _classify_stream_content(
                                _extract_stream_text(chunk)
                            )
                            if output_emitted:
                                await stream_credential_runtime.mark_used(credential_handle)
                        yield chunk
                else:
                    for chunk in response:
                        if not output_emitted:
                            output_emitted, _ = _classify_stream_content(
                                _extract_stream_text(chunk)
                            )
                            if output_emitted:
                                await stream_credential_runtime.mark_used(credential_handle)
                        yield chunk
                        await asyncio.sleep(0)
                completed = True
            finally:
                try:
                    if completed and not output_emitted:
                        await stream_credential_runtime.mark_used(credential_handle)
                finally:
                    await close_provider_stream(response)

        return _tracked_stream()


class StreamingGenerator(LLMGenerator):
    """Generator with streaming response support."""

    async def generate_stream(
        self,
        context: Any,
        query: str,
        **kwargs
    ) -> AsyncGenerator[str, None]:
        """Generate a streaming response."""
        # Enable streaming in config
        original_streaming = self.config.streaming
        self.config.streaming = True
        response: Any = None

        try:
            # Extract documents from context
            documents = context.documents if hasattr(context, 'documents') else []

            # Format context
            context_text = self.format_context(documents)

            # Build prompt
            prompt = self.build_prompt(context_text, query)

            # Add system prompt if configured
            full_prompt = f"{self.config.system_prompt}\n\n{prompt}" if self.config.system_prompt else prompt

            # Call LLM with streaming
            response = await self._call_llm(full_prompt, **kwargs)

            # Handle streaming response
            if hasattr(response, '__aiter__'):
                # Async iterator
                async for chunk in response:
                    text = _extract_stream_text(chunk)
                    if text:
                        yield text
            elif hasattr(response, '__iter__'):
                # Sync iterator - convert to async
                for chunk in response:
                    text = _extract_stream_text(chunk)
                    if text:
                        yield text
                    await asyncio.sleep(0)  # Allow other tasks
            else:
                # Non-streaming response
                text = _extract_openai_content(response)

                # Simulate streaming by yielding in chunks
                chunk_size = 50  # characters
                for i in range(0, len(text), chunk_size):
                    yield text[i:i+chunk_size]
                    await asyncio.sleep(0.01)  # Small delay for streaming effect

        finally:
            try:
                if response is not None:
                    await close_provider_stream(response)
            finally:
                # Restore original streaming setting
                self.config.streaming = original_streaming


class FallbackGenerator(BaseGenerator):
    """Fallback generator when LLM is unavailable."""

    async def generate(
        self,
        context: Any,
        query: str,
        **kwargs
    ) -> GenerationResult:
        """Generate a simple response without LLM."""
        start_time = time.time()

        # Extract documents from context
        documents = context.documents if hasattr(context, 'documents') else []

        if not documents:
            response = (
                f"I couldn't find any relevant information to answer your question: '{query}'. "
                "Please try rephrasing your question or providing more context."
            )
        else:
            # Build a simple response from the context
            response_parts = [
                f"Based on the available information, here's what I found regarding: '{query}'",
                "",
                "Relevant Information:"
            ]

            for i, doc in enumerate(documents[:3], 1):  # Limit to top 3 documents
                title = doc.metadata.get("title", f"Source {i}")
                content_preview = doc.content[:500] + "..." if len(doc.content) > 500 else doc.content

                response_parts.append(f"\n[{i}] From {title}:")
                response_parts.append(content_preview)

            response_parts.append(
                "\nNote: This is a simplified response. For a more detailed answer, "
                "please ensure the AI service is properly configured."
            )

            response = "\n".join(response_parts)

        generation_time = time.time() - start_time

        logger.info(f"Generated fallback response in {generation_time:.2f}s")

        return GenerationResult(
            response=response,
            tokens_used=len(response.split()),
            generation_time=generation_time,
            provider="fallback",
            model="none",
            metadata={
                "context_documents": len(documents),
                "fallback_reason": "LLM unavailable or error"
            }
        )


def create_generator(config: Union[GenerationConfig, dict[str, Any]]) -> GenerationStrategy:
    """Factory function to create appropriate generator."""
    if isinstance(config, dict):
        config = GenerationConfig(**config)

    if config.streaming:
        logger.debug(f"Creating StreamingGenerator with provider: {config.provider}")
        return StreamingGenerator(config)
    elif config.provider == "fallback":
        logger.debug("Creating FallbackGenerator")
        return FallbackGenerator(config)
    else:
        logger.debug(f"Creating LLMGenerator with provider: {config.provider}")
        return LLMGenerator(config)


def _sanitize_generation_config(config: dict[str, Any]) -> dict[str, Any]:
    """Drop non-GenerationConfig keys before instantiating a generator."""
    allowed_fields = set(GenerationConfig.__dataclass_fields__.keys())
    return {
        key: value
        for key, value in config.items()
        if key in allowed_fields
    }


# Pipeline integration functions

async def generate_response(context: Any, **kwargs) -> Any:
    """Generate response for pipeline context."""
    config_dict = context.config.get("generation", {})

    # Override with kwargs
    config_dict.update(kwargs)

    prompt_name = config_dict.get("prompt_template", "default")
    if isinstance(prompt_name, str):
        await PromptTemplates.warm_template_async(prompt_name)

    # Create generator
    generator = create_generator(_sanitize_generation_config(config_dict))

    # Generate response
    result = await generator.generate(
        context,
        context.query,
        credential_runtime=getattr(context, "credential_runtime", None),
    )

    # Add to context
    context.response = result.response
    context.metadata["generation"] = {
        "provider": result.provider,
        "model": result.model,
        "tokens_used": result.tokens_used,
        "generation_time": result.generation_time
    }

    return context


# Thin wrapper expected by unified_pipeline
class AnswerGenerator:
    """Minimal wrapper to generate answers used by unified_pipeline.

    Provides a simple interface: initialize with optional model/provider and
    call `generate(query=..., context=..., prompt_template=..., max_tokens=...)`.
    Returns a plain string or a dict with an `answer` key for backward compatibility.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        system_prompt: Optional[str] = None,
        credential_runtime: Any = None,
    ):
        # Lazy-configure provider/model from env/config when not provided
        try:
            from tldw_Server_API.app.core.config import load_and_log_configs
            cfg = load_and_log_configs() or {}
        except Exception:  # noqa: BLE001 - config load best-effort
            cfg = {}
        self.provider, self.model = resolve_generation_defaults(cfg, provider, model)
        self.system_prompt = system_prompt or cfg.get("RAG_DEFAULT_SYSTEM_PROMPT")
        self.credential_runtime = credential_runtime

    async def generate(
        self,
        *,
        query: str,
        context: str,
        prompt_template: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Union[str, dict[str, Any]]:
        # Build a minimal GenerationConfig and use LLMGenerator under the hood
        gcfg = GenerationConfig(
            provider=self.provider,
            model=self.model,
            max_tokens=int(max_tokens or 500),
            prompt_template=(prompt_template or "default"),
            system_prompt=self.system_prompt,
        )
        await PromptTemplates.warm_template_async(gcfg.prompt_template)
        gen = LLMGenerator(gcfg)

        # Create a tiny context holder compatible with BaseGenerator expectations
        class _Ctx:
            def __init__(self, documents: list[Document], query: str):
                self.documents = documents
                self.query = query

        # Convert raw context string into a single Document to preserve downstream formatting
        doc = Document(id="ctx", content=context or "", metadata={"source": "context", "title": "Context"})
        ctx = _Ctx([doc], query)
        res = await gen.generate(
            ctx,
            query,
            credential_runtime=self.credential_runtime,
        )
        # Normalize to simple shape
        return {"answer": res.response, "provider": res.provider, "model": res.model, "tokens_used": res.tokens_used, "generation_time": res.generation_time}


async def generate_streaming_response(context: Any, **kwargs) -> Any:
    """Generate streaming response for pipeline context."""
    config_dict = context.config.get("generation", {})
    config_dict["streaming"] = True

    # Override with kwargs
    config_dict.update(kwargs)

    prompt_name = config_dict.get("prompt_template", "default")
    if isinstance(prompt_name, str):
        await PromptTemplates.warm_template_async(prompt_name)

    # Create generator
    generator = create_generator(_sanitize_generation_config(config_dict))

    # Store generator in context for streaming
    stream_kwargs: dict[str, Any] = {}
    credential_runtime = getattr(context, "credential_runtime", None)
    if credential_runtime is not None:
        stream_kwargs["credential_runtime"] = credential_runtime
    base_stream = generator.generate_stream(context, context.query, **stream_kwargs)

    # Optional: streaming claims overlay with slight buffer
    enable_claims = bool(kwargs.get("enable_claims", False))
    claims_top_k = int(kwargs.get("claims_top_k", 3))
    claims_max = int(kwargs.get("claims_max", 10))
    try:
        claims_concurrency = int(kwargs.get("claims_concurrency", 8))
    except (TypeError, ValueError):
        claims_concurrency = 8

    claims_engine_type = _resolve_claims_engine() if enable_claims else None
    if claims_engine_type is not None:
        try:

            def _analyze(*_args: object, **_kwargs: object) -> str:
                # For streaming overlay, avoid heavy LLM calls; use heuristic path via empty analyze
                return "{\"claims\": []}"

            engine = claims_engine_type(_analyze)

            async def _wrapped_stream():
                buffer = ""
                last_emit = 0
                last_emit_time = 0.0
                sentence_re = re.compile(r"(?<=[\.!?])\s+")
                try:
                    async for chunk in base_stream:
                        buffer += chunk
                        # Yield original chunk immediately
                        yield chunk
                        # When buffer has at least two sentences, run lightweight claim extraction
                        parts = sentence_re.split(buffer)
                        if len(parts) >= 2 and len(buffer) - last_emit > 200:
                            # Debounce: limit overlay extraction rate
                            now = time.time()
                            if now - last_emit_time < 0.4:
                                continue
                            tail = " ".join(parts[-2:])
                            try:
                                claims_out = await engine.run(
                                    answer=tail,
                                    query=context.query,
                                    documents=getattr(context, 'documents', []) or [],
                                    claim_extractor="auto",
                                    claim_verifier="hybrid",
                                    claims_top_k=claims_top_k,
                                    claims_conf_threshold=0.75,
                                    claims_max=min(5, claims_max),
                                    retrieve_fn=None,
                                    claims_concurrency=claims_concurrency,
                                )
                                context.metadata["claims_overlay"] = claims_out
                                last_emit = len(buffer)
                                last_emit_time = now
                            except Exception:  # noqa: BLE001 - claims overlay best-effort
                                logger.debug("Claims overlay enrichment failed during streaming generation")
                finally:
                    await close_provider_stream(base_stream)

            context.stream_generator = _wrapped_stream()
        except Exception:  # noqa: BLE001 - fallback to base stream
            context.stream_generator = base_stream
    else:
        context.stream_generator = base_stream
    context.metadata["streaming"] = True

    return context
