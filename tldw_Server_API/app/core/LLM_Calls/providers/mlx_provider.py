"""
MLX-backed local LLM provider (Apple Silicon first).

This adapter mirrors other Chat/Embeddings providers while delegating lifecycle
to an in-process session registry. It keeps a single active model by default,
enforces a small concurrency cap, and provides optional compile/warmup on load
to avoid first-token stalls.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import math
import os
import queue
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.exceptions import (
    ChatBadRequestError,
    ChatProviderError,
    ChatRateLimitError,
)
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import (
    BoundedDaemonPool,
    DaemonCapacityError,
    run_bounded_daemon_with_timeout,
)
from tldw_Server_API.app.core.LLM_Calls.capability_registry import validate_payload
from tldw_Server_API.app.core.LLM_Calls.sse import (
    finalize_stream,
    openai_delta_chunk,
)
from tldw_Server_API.app.core.Metrics.metrics_manager import (
    get_metrics_registry,
    increment_counter,
    observe_histogram,
    set_gauge,
)
from tldw_Server_API.app.core.Utils.common import parse_boolean

from .base import ChatProvider, EmbeddingsProvider, EmbeddingsUpstreamError

_MLX_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)

_MLX_GENERATION_TIMEOUT_SECONDS = 120.0
_MLX_STREAM_TIMEOUT_SECONDS = 120.0
_MLX_EMBEDDINGS_TIMEOUT_SECONDS = 60.0

_WORKER_SUCCESS = "success"
_WORKER_BAD_REQUEST = "bad_request"
_WORKER_RATE_LIMIT = "rate_limit"
_WORKER_PROVIDER_ERROR = "provider_error"


def _resolve_timeout(timeout: float | None, *, default: float) -> float:
    value = default if timeout is None else timeout
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("MLX timeout must be a positive finite number")
    return float(value)


def _safe_worker_outcome(
    call: Callable[[], Any],
    *,
    operation: str,
) -> tuple[str, Any]:
    """Run provider-owned code without retaining or surfacing raw failures."""

    try:
        return _WORKER_SUCCESS, call()
    except ChatRateLimitError:
        return _WORKER_RATE_LIMIT, None
    except ChatBadRequestError:
        return _WORKER_BAD_REQUEST, None
    except Exception as exc:  # noqa: BLE001 - provider callbacks can raise arbitrary exceptions
        logger.error(
            "MLX worker failed operation={} error_type={}",
            operation,
            type(exc).__name__,
        )
        return _WORKER_PROVIDER_ERROR, None


def _unwrap_worker_outcome(outcome: tuple[str, Any]) -> Any:
    kind, value = outcome
    if kind == _WORKER_SUCCESS:
        return value
    if kind == _WORKER_RATE_LIMIT:
        raise ChatRateLimitError(
            provider="mlx",
            message="MLX busy (max concurrency reached)",
        )
    if kind == _WORKER_BAD_REQUEST:
        raise ChatBadRequestError(
            provider="mlx",
            message="MLX model is unavailable for this request",
        )
    raise ChatProviderError(
        provider="mlx",
        message="MLX provider request failed",
    )


def _run_worker_with_deadline(
    registry: MLXSessionRegistry,
    call: Callable[[], Any],
    *,
    operation: str,
    timeout_seconds: float,
    timeout_message: str,
) -> Any:
    capacity_exhausted = False
    try:
        outcome = run_bounded_daemon_with_timeout(
            lambda: _safe_worker_outcome(call, operation=operation),
            pool=_RegistryWorkerPoolView(registry),  # type: ignore[arg-type]
            name=f"mlx-{operation}",
            timeout_seconds=timeout_seconds,
            timeout_message=timeout_message,
        )
    except DaemonCapacityError:
        capacity_exhausted = True
        outcome = None
    if capacity_exhausted:
        raise ChatRateLimitError(
            provider="mlx",
            message="MLX busy (max concurrency reached)",
        )
    return _unwrap_worker_outcome(outcome)


class _RegistryWorkerPoolView:
    """Expose registry-synchronized admission to the generic deadline helper."""

    def __init__(self, registry: MLXSessionRegistry) -> None:
        self._registry = registry

    def start(
        self,
        target: Callable[[], Any],
        *,
        name: str,
        released_event: threading.Event | None = None,
    ) -> threading.Thread:
        return self._registry.start_worker(
            target,
            name=name,
            released_event=released_event,
        )


def _coerce_int(val: str | None, default: int | None = None) -> int | None:
    try:
        if val is None:
            return default
        return int(val)
    except (TypeError, ValueError):
        return default


def _extract_unexpected_kwarg(err: TypeError) -> str | None:
    message = str(err)
    marker = "unexpected keyword argument"
    if marker not in message:
        return None
    try:
        return message.split(marker, 1)[1].strip().strip("'\"")
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def _retry_load_without_unknown_kwargs(load_fn, model_path: str, load_kwargs: dict[str, Any], err: TypeError):
    remaining = dict(load_kwargs)
    current_err: TypeError = err
    while remaining:
        bad_key = _extract_unexpected_kwarg(current_err)
        if not bad_key or bad_key not in remaining:
            break
        remaining.pop(bad_key, None)
        try:
            return load_fn(model_path, **remaining)
        except TypeError as exc:
            current_err = exc
            continue
    raise current_err


def _default_settings() -> dict[str, Any]:
    """Load MLX defaults from env/config shape (env-first)."""
    return {
        "model_path": os.getenv("MLX_MODEL_PATH"),
        "max_seq_len": _coerce_int(os.getenv("MLX_MAX_SEQ_LEN")),
        "max_batch_size": _coerce_int(os.getenv("MLX_MAX_BATCH_SIZE")),
        "device": os.getenv("MLX_DEVICE", "auto"),
        "dtype": os.getenv("MLX_DTYPE"),
        "quantization": os.getenv("MLX_QUANTIZATION"),
        "compile": parse_boolean(os.getenv("MLX_COMPILE"), default=True),
        "prompt_template": os.getenv("MLX_PROMPT_TEMPLATE"),
        "revision": os.getenv("MLX_REVISION"),
        "trust_remote_code": parse_boolean(os.getenv("MLX_TRUST_REMOTE_CODE"), default=False),
        "tokenizer": os.getenv("MLX_TOKENIZER"),
        "adapter": os.getenv("MLX_ADAPTER"),
        "adapter_weights": os.getenv("MLX_ADAPTER_WEIGHTS"),
        "max_kv_cache_size": _coerce_int(os.getenv("MLX_MAX_KV_CACHE_SIZE")),
        "max_concurrent": max(1, _coerce_int(os.getenv("MLX_MAX_CONCURRENT"), default=1) or 1),
        "warmup": parse_boolean(os.getenv("MLX_WARMUP"), default=True),
    }


@dataclass
class MLXSession:
    model_id: str
    model: Any
    tokenizer: Any
    generate_fn: Any
    generate_stream_fn: Any
    embed_fn: Any
    supports_embeddings: bool
    config: dict[str, Any]
    loaded_at: float = field(default_factory=time.time)
    warmup_completed: bool = False


def _keyword_support(fn: Callable[..., Any]) -> tuple[set[str], bool]:
    """Return explicit keyword parameters and whether the callable accepts extra options."""
    try:
        parameters = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        # Opaque extension callables get a single attempt with the requested controls.
        return set(), True
    names = {
        p.name
        for p in parameters
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return names, any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters)


def _generate_once(
    session: MLXSession, prompt: str, *, streaming: bool = False, warmup: bool = False, **controls: Any
) -> Any:
    """Filter before dispatch. A TypeError from generation must never trigger a second run."""
    fn = session.generate_stream_fn if streaming else session.generate_fn
    names, variadic = _keyword_support(fn)
    options = {key: value for key, value in controls.items() if variadic or key in names}
    # Wrappers may forward arbitrary keywords to a narrower sampling function.
    if warmup and "temp" in names:
        options["temp"] = 0.1
    if "verbose" in names:
        options["verbose"] = False
    if not streaming and "stream" in names:
        options["stream"] = False
    return fn(session.model, session.tokenizer, prompt, **options)


class MLXSessionRegistry:
    """Singleton-ish registry holding the active MLX model/session."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._worker_pool_lock = threading.Lock()
        self._sema = threading.BoundedSemaphore(1)
        self._worker_pool = BoundedDaemonPool(1)
        self._max_concurrent: int = 1
        self._session: MLXSession | None = None
        self._inflight: int = 0
        self._metrics_registered = False
        self._load_generation: int = 0

    def _set_concurrency(self, max_concurrent: int) -> None:
        max_concurrent = max(1, int(max_concurrent))
        with self._worker_pool_lock:
            if max_concurrent == self._max_concurrent:
                return
            if self._inflight or self._worker_pool.active_count:
                raise ChatProviderError(
                    provider="mlx",
                    message="MLX concurrency cannot change while requests are active",
                )
            sema = threading.BoundedSemaphore(max_concurrent)
            pool = BoundedDaemonPool(max_concurrent)
            self._max_concurrent = max_concurrent
            self._sema = sema
            self._worker_pool = pool

    def _publish_session_gauges(self) -> None:
        """Publish the current snapshot under the same lock as the lifecycle change."""
        with contextlib.suppress(*_MLX_NONCRITICAL_EXCEPTIONS):
            set_gauge("mlx_active_sessions", float(self._session is not None))
            set_gauge("mlx_requests_inflight", float(self._inflight))
            set_gauge("mlx_max_concurrent", float(self._max_concurrent))
            set_gauge("mlx_queue_depth", 0.0)

    def start_worker(
        self,
        target: Callable[[], Any],
        *,
        name: str,
        released_event: threading.Event | None = None,
    ) -> threading.Thread:
        """Atomically admit work against the same pool generation used by reloads."""

        with self._worker_pool_lock:
            return self._worker_pool.start(
                target,
                name=name,
                released_event=released_event,
            )

    @property
    def worker_pool(self) -> BoundedDaemonPool:
        """Return the capacity pool paired with the active registry limit."""

        return self._worker_pool

    def _ensure_metrics(self) -> None:
        if self._metrics_registered:
            return
        try:
            reg = get_metrics_registry()
            # Histograms and counters for load/chat/embed and gauges for active sessions.
            for metric_def in (
                ("mlx_load_duration_seconds", "histogram", "MLX model load duration", ["model"]),
                ("mlx_load_total", "counter", "Total MLX load attempts", ["model", "status"]),
                ("mlx_chat_latency_seconds", "histogram", "MLX chat latency seconds", ["model", "streaming"]),
                ("mlx_tokens_generated_total", "counter", "Total tokens generated by MLX", ["model", "streaming"]),
                ("mlx_embeddings_requests_total", "counter", "Total MLX embedding requests", ["model"]),
                ("mlx_embeddings_latency_seconds", "histogram", "MLX embedding latency seconds", ["model"]),
            ):
                name, kind, desc, labels = metric_def
                if name in reg.metrics:
                    continue
                from tldw_Server_API.app.core.Metrics.metrics_manager import MetricDefinition, MetricType

                reg.register_metric(
                    MetricDefinition(
                        name=name,
                        type=MetricType.COUNTER if kind == "counter" else MetricType.HISTOGRAM,
                        description=desc,
                        labels=labels,
                    )
                )
            # Gauges
            for name, desc in (
                ("mlx_active_sessions", "Number of active MLX sessions"),
                ("mlx_requests_inflight", "Number of in-flight MLX chat/embedding requests"),
                ("mlx_queue_depth", "MLX request queue depth (always 0 - overflow rejects)"),
                ("mlx_max_concurrent", "Configured MLX max concurrency"),
            ):
                if name not in reg.metrics:
                    from tldw_Server_API.app.core.Metrics.metrics_manager import MetricDefinition, MetricType

                    reg.register_metric(
                        MetricDefinition(
                            name=name,
                            type=MetricType.GAUGE,
                            description=desc,
                            labels=[],
                        )
                    )
            self._metrics_registered = True
        except _MLX_NONCRITICAL_EXCEPTIONS as exc:  # pragma: no cover - metrics must not break flow
            with contextlib.suppress(*_MLX_NONCRITICAL_EXCEPTIONS):
                logger.debug(f"MLX metrics registration failed: {exc}")

    def _import_mlx(self):
        try:
            return importlib.import_module("mlx_lm")
        except ImportError as exc:  # pragma: no cover - env/optional
            raise ChatProviderError(provider="mlx", message="mlx-lm is not installed") from exc

    def load(self, *, model_path: str | None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        """Load or swap the active model. Keeps previous model on failure."""
        if isinstance(model_path, str):
            model_path = model_path.strip() or None
        if not model_path:
            raise ChatBadRequestError(provider="mlx", message="model_path is required")
        with self._lock:
            self._load_generation += 1
            load_generation = self._load_generation
        self._ensure_metrics()
        start = time.time()
        settings = _default_settings()
        if overrides:
            for k, v in overrides.items():
                if v is not None:
                    settings[k] = v

        mlx_mod = self._import_mlx()
        load_fn = getattr(mlx_mod, "load", None)
        if not callable(load_fn):
            raise ChatProviderError(provider="mlx", message="mlx_lm.load not available")
        generate_fn = getattr(mlx_mod, "generate", None)
        generate_stream_fn = getattr(mlx_mod, "generate_stream", None)
        embed_fn = getattr(mlx_mod, "embed", None)

        try:
            # Pass only supported kwargs conservatively
            load_kwargs = {}
            for key in ("max_seq_len", "max_batch_size", "device", "dtype", "revision", "trust_remote_code"):
                if settings.get(key) is not None:
                    load_kwargs[key] = settings[key]
            if settings.get("tokenizer"):
                load_kwargs["tokenizer"] = settings["tokenizer"]
            if settings.get("adapter"):
                load_kwargs["adapter"] = settings["adapter"]
            if settings.get("adapter_weights"):
                load_kwargs["adapter_weights"] = settings["adapter_weights"]
            try:
                model, tokenizer = load_fn(model_path, **load_kwargs)
            except TypeError as exc:
                model, tokenizer = _retry_load_without_unknown_kwargs(load_fn, model_path, load_kwargs, exc)
            session = MLXSession(
                model_id=model_path,
                model=model,
                tokenizer=tokenizer,
                generate_fn=generate_fn,
                generate_stream_fn=generate_stream_fn,
                embed_fn=embed_fn,
                supports_embeddings=callable(embed_fn),
                config=settings,
            )

            if settings.get("compile", True) or settings.get("warmup", True):
                try:
                    self._warmup(session)
                    session.warmup_completed = True
                except Exception as warm_err:
                    logger.warning("MLX warmup failed error_type={}", type(warm_err).__name__)
                    # On warmup failure, keep previous model and surface error
                    raise

            applied = False
            with self._lock:
                if load_generation == self._load_generation:
                    self._set_concurrency(settings.get("max_concurrent", 1))
                    self._session = session
                    self._publish_session_gauges()
                    applied = True
            try:
                duration = time.time() - start
                observe_histogram(
                    "mlx_load_duration_seconds",
                    duration,
                    labels={"model": model_path},
                )
                status = "success" if applied else "superseded"
                increment_counter("mlx_load_total", labels={"model": model_path, "status": status})
            except _MLX_NONCRITICAL_EXCEPTIONS:
                pass
            return self.status()
        except Exception as exc:
            # Nothing was published before load and warmup completed. A failure
            # must never restore a snapshot over a newer load or an unload.
            try:
                duration = time.time() - start
                observe_histogram(
                    "mlx_load_duration_seconds",
                    duration,
                    labels={"model": model_path},
                )
                increment_counter("mlx_load_total", labels={"model": model_path, "status": "failure"})
            except _MLX_NONCRITICAL_EXCEPTIONS:
                pass
            if isinstance(exc, ChatProviderError):
                raise
            raise ChatProviderError(provider="mlx", message=str(exc)) from exc

    def _warmup(self, session: MLXSession) -> None:
        """Best-effort warmup/compile to avoid first-token stalls."""
        if not callable(session.generate_fn):
            return
        _generate_once(session, "Hello", warmup=True, max_tokens=1)

    def unload(self) -> dict[str, Any]:
        """Invalidate pending loads without releasing capacity held by running requests."""
        with self._lock:
            self._load_generation += 1
            self._session = None
            self._publish_session_gauges()
        return {"status": "unloaded"}

    @contextlib.contextmanager
    def session_scope(self) -> Iterator[MLXSession]:
        """Acquire a session and its capacity atomically with respect to model swaps."""
        self._ensure_metrics()
        lease = None
        try:
            with self._lock:
                session = self._session
                if session is None:
                    raise ChatBadRequestError(provider="mlx", message="No active MLX model; load one first")
                if not self._sema.acquire(blocking=False):
                    raise ChatRateLimitError(provider="mlx", message="MLX busy (max concurrency reached)")
                lease = self._sema
                self._inflight += 1
                with contextlib.suppress(*_MLX_NONCRITICAL_EXCEPTIONS):
                    set_gauge("mlx_requests_inflight", float(self._inflight))
            yield session
        finally:
            if lease is not None:
                with self._lock:
                    lease.release()
                    self._inflight -= 1
                    with contextlib.suppress(*_MLX_NONCRITICAL_EXCEPTIONS):
                        set_gauge("mlx_requests_inflight", float(self._inflight))

    def status(self) -> dict[str, Any]:
        with self._lock:
            if not self._session:
                return {
                    "active": False,
                    "model": None,
                    "loaded_at": None,
                    "supports_embeddings": False,
                    "warmup_completed": False,
                    "max_concurrent": self._max_concurrent,
                }
            s = self._session
            unapplied_overrides: dict[str, Any] = {}
            for key in ("quantization", "max_kv_cache_size"):
                value = s.config.get(key)
                if value is not None:
                    unapplied_overrides[key] = value
            config = {
                "device": s.config.get("device"),
                "dtype": s.config.get("dtype"),
                "compile": bool(s.config.get("compile", True)),
                "warmup": bool(s.config.get("warmup", True)),
                "max_seq_len": s.config.get("max_seq_len"),
                "max_batch_size": s.config.get("max_batch_size"),
            }
            if unapplied_overrides:
                config["unapplied_runtime_overrides"] = unapplied_overrides
            return {
                "active": True,
                "model": s.model_id,
                "loaded_at": s.loaded_at,
                "supports_embeddings": s.supports_embeddings,
                "warmup_completed": s.warmup_completed,
                "max_concurrent": self._max_concurrent,
                "config": config,
            }

    def get_active_tokenizer(self, model_id: str | None = None) -> tuple[Any, str] | None:
        with self._lock:
            if not self._session:
                return None
            if model_id and str(model_id).strip() and self._session.model_id != str(model_id).strip():
                return None
            return self._session.tokenizer, self._session.model_id


_registry: MLXSessionRegistry | None = None
_registry_lock = threading.Lock()


def get_mlx_registry() -> MLXSessionRegistry:
    global _registry
    if _registry is None:
        with _registry_lock:
            if _registry is None:
                _registry = MLXSessionRegistry()
    return _registry


def get_active_mlx_tokenizer(model_id: str | None = None) -> tuple[Any, str] | None:
    """Return active tokenizer/model from MLX registry when loaded."""
    return get_mlx_registry().get_active_tokenizer(model_id=model_id)


# Older tokenizers require temporary mutation. Plain renders must use the
# same lock, even when a swap reuses a tokenizer from a previous session.
_LEGACY_TEMPLATE_LOCK = threading.RLock()


def _messages_to_prompt(
    messages: Any,
    tokenizer: Any,
    system_message: str | None,
    template_override: str | None,
) -> str:
    """Convert OpenAI-style messages to a prompt string using tokenizer chat template when available."""
    msgs = messages or []
    if system_message:
        msgs = [{"role": "system", "content": system_message}] + list(msgs)
    try:
        render: Callable[..., str] | None = getattr(tokenizer, "apply_chat_template", None)
        if callable(render):
            names, variadic = _keyword_support(render)
            if "chat_template" in names or (variadic and not hasattr(tokenizer, "chat_template")):
                options = {"chat_template": template_override} if template_override else {}
                return render(msgs, tokenize=False, add_generation_prompt=True, **options)
            with _LEGACY_TEMPLATE_LOCK:
                if not template_override or not hasattr(tokenizer, "chat_template"):
                    return render(msgs, tokenize=False, add_generation_prompt=True)
                original_template = tokenizer.chat_template
                try:
                    tokenizer.chat_template = template_override
                except AttributeError:
                    if variadic:
                        return render(
                            msgs,
                            tokenize=False,
                            add_generation_prompt=True,
                            chat_template=template_override,
                        )
                    raise
                try:
                    return render(msgs, tokenize=False, add_generation_prompt=True)
                finally:
                    tokenizer.chat_template = original_template
    except _MLX_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug(
            "MLX chat template application failed; falling back error_type={}",
            type(exc).__name__,
        )
    # Fallback: naive concatenation
    parts = []
    for m in msgs:
        role = m.get("role") or "user"
        content = m.get("content") or ""
        parts.append(f"[{role}] {content}")
    return "\n".join(parts)


class MLXChatAdapter(ChatProvider):
    name = "mlx"

    def __init__(self) -> None:
        self.registry = None

    def capabilities(self) -> dict[str, Any]:
        status = get_mlx_registry().status()
        return {
            "supports_streaming": True,
            "supports_tools": False,
            "default_timeout_seconds": 120,
            "max_output_tokens_default": status.get("config", {}).get("max_seq_len"),
            "supports_embeddings": status.get("supports_embeddings", False),
        }

    def _generate_kwargs(self, request: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k in ("max_tokens",):
            if request.get(k) is not None:
                out[k] = request[k]
        temp = request.get("temperature")
        if temp is None:
            temp = request.get("temp")
        if temp is not None:
            out["temp"] = temp
        top_p = request.get("top_p")
        if top_p is None:
            top_p = request.get("topp")
        if top_p is not None:
            out["top_p"] = top_p
        top_k = request.get("top_k")
        if top_k is None:
            top_k = request.get("topk")
        if top_k is not None:
            out["top_k"] = top_k
        return out

    def chat(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        request = self._bind_request_credentials(request)
        request = validate_payload(self.name, request or {})
        messages = request.get("messages") or []
        system_message = request.get("system_message")
        prompt_template = request.get("prompt_template")
        generate_kwargs = self._generate_kwargs(request)
        timeout_seconds = _resolve_timeout(
            timeout,
            default=_MLX_GENERATION_TIMEOUT_SECONDS,
        )
        registry = get_mlx_registry()
        del request

        def generate() -> dict[str, Any]:
            with registry.session_scope() as session:
                prompt = _messages_to_prompt(
                    messages,
                    session.tokenizer,
                    system_message,
                    prompt_template or session.config.get("prompt_template"),
                )
                start_time = time.time()
                output = _generate_once(session, prompt, **generate_kwargs)
                content = output if isinstance(output, str) else str(output)
                created = int(time.time())
                tokens = len(str(content).split())
                try:
                    observe_histogram(
                        "mlx_chat_latency_seconds",
                        float(time.time() - start_time),
                        labels={"model": session.model_id, "streaming": "false"},
                    )
                    increment_counter(
                        "mlx_tokens_generated_total",
                        value=float(tokens),
                        labels={"model": session.model_id, "streaming": "false"},
                    )
                except _MLX_NONCRITICAL_EXCEPTIONS:
                    pass
                return {
                    "id": f"chatcmpl-{uuid.uuid4()}",
                    "object": "chat.completion",
                    "created": created,
                    "model": session.model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                }

        return _run_worker_with_deadline(
            registry,
            generate,
            operation="chat-generation",
            timeout_seconds=timeout_seconds,
            timeout_message="MLX generation timed out",
        )

    def stream(self, request: dict[str, Any], *, timeout: float | None = None) -> Iterable[str]:
        request = self._bind_request_credentials(request)
        request = validate_payload(self.name, request or {})
        messages = request.get("messages") or []
        system_message = request.get("system_message")
        prompt_template = request.get("prompt_template")
        generate_kwargs = self._generate_kwargs(request)
        timeout_seconds = _resolve_timeout(
            timeout,
            default=_MLX_STREAM_TIMEOUT_SECONDS,
        )
        registry = get_mlx_registry()
        del request

        items: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)
        stop_event = threading.Event()

        def put_item(kind: str, value: Any = None) -> bool:
            while not stop_event.is_set():
                try:
                    items.put((kind, value), timeout=0.05)
                except queue.Full:
                    continue
                return True
            return False

        def close_stream(stream: Any) -> None:
            close = getattr(stream, "close", None)
            if not callable(close):
                return
            try:
                close()
            except Exception as exc:  # noqa: BLE001 - third-party stream cleanup is best effort
                logger.debug(
                    "MLX stream close failed error_type={}",
                    type(exc).__name__,
                )

        def worker() -> None:
            outcome_kind = _WORKER_SUCCESS
            try:
                with registry.session_scope() as session:
                    prompt = _messages_to_prompt(
                        messages,
                        session.tokenizer,
                        system_message,
                        prompt_template or session.config.get("prompt_template"),
                    )
                    start_time = time.time()
                    if callable(session.generate_stream_fn):
                        stream = None
                        stream_failed = False
                        streamed_any = False
                        try:
                            stream = _generate_once(session, prompt, streaming=True, **generate_kwargs)
                            total_tokens = 0
                            for chunk in stream:
                                if stop_event.is_set():
                                    return
                                if chunk:
                                    text = str(chunk)
                                    total_tokens += len(text.split())
                                    if not put_item("data", openai_delta_chunk(text)):
                                        return
                                    streamed_any = True
                            try:
                                observe_histogram(
                                    "mlx_chat_latency_seconds",
                                    float(time.time() - start_time),
                                    labels={"model": session.model_id, "streaming": "true"},
                                )
                                if total_tokens:
                                    increment_counter(
                                        "mlx_tokens_generated_total",
                                        value=float(total_tokens),
                                        labels={"model": session.model_id, "streaming": "true"},
                                    )
                            except _MLX_NONCRITICAL_EXCEPTIONS:
                                pass
                            for final_chunk in finalize_stream(None):
                                if not put_item("data", final_chunk):
                                    return
                            put_item("done")
                            return
                        except TypeError:
                            # An internal generator error is not a missing streaming capability.
                            raise
                        except _MLX_NONCRITICAL_EXCEPTIONS as exc:
                            stream_failed = True
                            logger.error(
                                "MLX streaming failed phase={} error_type={}",
                                "after_output" if streamed_any else "before_output",
                                type(exc).__name__,
                            )
                        finally:
                            if stream is not None:
                                close_stream(stream)
                        if not stream_failed or stop_event.is_set():
                            return
                        if streamed_any:
                            put_item(_WORKER_PROVIDER_ERROR)
                            return

                    output = _generate_once(session, prompt, **generate_kwargs)
                    content = output if isinstance(output, str) else str(output)
                    tokens = len(content.split())
                    try:
                        observe_histogram(
                            "mlx_chat_latency_seconds",
                            float(time.time() - start_time),
                            labels={"model": session.model_id, "streaming": "true"},
                        )
                        if tokens:
                            increment_counter(
                                "mlx_tokens_generated_total",
                                value=float(tokens),
                                labels={"model": session.model_id, "streaming": "true"},
                            )
                    except _MLX_NONCRITICAL_EXCEPTIONS:
                        pass
                    if not put_item("data", openai_delta_chunk(content)):
                        return
                    for final_chunk in finalize_stream(None):
                        if not put_item("data", final_chunk):
                            return
                    put_item("done")
                    return
            except ChatRateLimitError:
                outcome_kind = _WORKER_RATE_LIMIT
            except ChatBadRequestError:
                outcome_kind = _WORKER_BAD_REQUEST
            except Exception as exc:  # noqa: BLE001 - provider callbacks can raise arbitrary exceptions
                outcome_kind = _WORKER_PROVIDER_ERROR
                logger.error(
                    "MLX worker failed operation=stream error_type={}",
                    type(exc).__name__,
                )
            put_item(outcome_kind)

        capacity_exhausted = False
        try:
            registry.start_worker(worker, name="mlx-stream")
        except DaemonCapacityError:
            capacity_exhausted = True
        if capacity_exhausted:
            raise ChatRateLimitError(
                provider="mlx",
                message="MLX busy (max concurrency reached)",
            )

        deadline = time.monotonic() + timeout_seconds
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("MLX streaming timed out")
                timed_out = False
                try:
                    kind, value = items.get(timeout=remaining)
                except queue.Empty:
                    timed_out = True
                    kind, value = "", None
                if timed_out:
                    raise TimeoutError("MLX streaming timed out")
                if kind == "data":
                    yield value
                elif kind == "done":
                    return
                elif kind == _WORKER_RATE_LIMIT:
                    raise ChatRateLimitError(
                        provider="mlx",
                        message="MLX busy (max concurrency reached)",
                    )
                elif kind == _WORKER_BAD_REQUEST:
                    raise ChatBadRequestError(
                        provider="mlx",
                        message="MLX model is unavailable for this request",
                    )
                else:
                    raise ChatProviderError(
                        provider="mlx",
                        message="MLX provider request failed",
                    )
        finally:
            stop_event.set()


class MLXEmbeddingsAdapter(EmbeddingsProvider):
    name = "mlx-embeddings"

    def __init__(self) -> None:
        self.registry = get_mlx_registry()

    def capabilities(self) -> dict[str, Any]:
        status = self.registry.status()
        return {
            "dimensions_default": None,
            "max_batch_size": status.get("config", {}).get("max_batch_size"),
            "default_timeout_seconds": 60,
            "supports_embeddings": status.get("supports_embeddings", False),
        }

    def embed(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        inputs = request.get("input")
        if inputs is None:
            raise ChatBadRequestError(provider="mlx", message="'input' is required for embeddings")
        timeout_seconds = _resolve_timeout(
            timeout,
            default=_MLX_EMBEDDINGS_TIMEOUT_SECONDS,
        )
        inputs_are_list = isinstance(inputs, list)
        registry = self.registry
        del request

        def create_embeddings() -> tuple[Any, str]:
            with registry.session_scope() as session:
                start_time = time.time()
                if not session.supports_embeddings or not callable(session.embed_fn):
                    raise ChatBadRequestError(
                        provider="mlx",
                        message="Active MLX model does not support embeddings",
                    )
                if isinstance(inputs, list):
                    vectors = [session.embed_fn(session.model, session.tokenizer, text) for text in inputs]
                else:
                    vectors = session.embed_fn(session.model, session.tokenizer, inputs)
                try:
                    observe_histogram(
                        "mlx_embeddings_latency_seconds",
                        float(time.time() - start_time),
                        labels={"model": session.model_id},
                    )
                    increment_counter(
                        "mlx_embeddings_requests_total",
                        labels={"model": session.model_id},
                    )
                except _MLX_NONCRITICAL_EXCEPTIONS:
                    pass
                return vectors, session.model_id

        vectors, model_id = _run_worker_with_deadline(
            registry,
            create_embeddings,
            operation="embeddings",
            timeout_seconds=timeout_seconds,
            timeout_message="MLX embeddings timed out",
        )

        # Normalize to OpenAI-like response shape
        if inputs_are_list:
            data = [{"index": i, "embedding": vec} for i, vec in enumerate(vectors)]  # type: ignore[arg-type]
        else:
            data = [{"index": 0, "embedding": vectors}]  # type: ignore[list-item]
        return {"data": data, "object": "list", "model": model_id}

    async def aembed(self, request: dict[str, Any]) -> dict[str, Any]:
        failed = False
        try:
            result = await super().aembed(request)
            data = result.get("data") if isinstance(result, dict) else None
            if not data:
                raise EmbeddingsUpstreamError(502, "MLX embeddings returned empty data")
            rows = [{"index": i, "embedding": item.get("embedding", [])} for i, item in enumerate(data)]
        except (AttributeError, IndexError, KeyError, OSError, RuntimeError, TimeoutError, TypeError, ValueError):
            failed = True
        if failed:
            raise EmbeddingsUpstreamError(502, "MLX embeddings error")
        return {"data": rows, "object": "list", "model": result.get("model")}


__all__ = [
    "MLXChatAdapter",
    "MLXEmbeddingsAdapter",
    "MLXSessionRegistry",
    "get_mlx_registry",
    "get_active_mlx_tokenizer",
]
