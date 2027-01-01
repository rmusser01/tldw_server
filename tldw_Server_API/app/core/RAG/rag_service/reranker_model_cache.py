"""Process-local ownership of reusable reranking models and concurrent construction."""

from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from functools import partial
from threading import Condition
from typing import Any, TypeVar
from weakref import finalize

_MODEL_CACHE_SIZE = 4
_T = TypeVar("_T")


@dataclass
class LoadedRerankerModel:
    """Own shared weights and a serial executor that starts on first use."""

    value: Any
    _executor: ThreadPoolExecutor = field(
        default_factory=lambda: ThreadPoolExecutor(max_workers=1, thread_name_prefix="rag-rerank")
    )

    def __post_init__(self) -> None:
        # Eviction drops cache ownership. Existing engines may still submit work
        # until the last engine releases the model. Shutdown never joins itself.
        finalize(self, self._executor.shutdown, wait=False)

    def submit(self, fn: Callable[..., _T], /, *args: Any) -> Future[_T]:
        """Serialize native calls from any loop and release cancelled requests promptly."""
        call = partial(copy_context().run, fn, *args)

        def invoke() -> _T:
            return call()

        def release_request(_future: Future[_T]) -> None:
            # Even a cancelled Future stays in ThreadPoolExecutor's work queue
            # until dequeued. Detach its model, context and passages immediately.
            nonlocal call
            del call

        future = self._executor.submit(invoke)
        future.add_done_callback(release_request)
        return future


class CachedRerankerModel:
    """Share one load result per key and retain up to four entries per loader."""

    def __init__(self, loader: Callable[..., Any]) -> None:
        self._loader = loader
        self._changed = Condition()
        self._entries: OrderedDict[tuple, Future[LoadedRerankerModel]] = OrderedDict()
        self._loading = 0

    def __call__(self, *args: Any, **kwargs: Any) -> LoadedRerankerModel:
        key = (args, tuple(sorted(kwargs.items())))
        with self._changed:
            # Concurrent misses occupy slots before weights are allocated. Warm
            # hits and callers joining an existing load do not need another slot.
            while key not in self._entries and self._loading >= _MODEL_CACHE_SIZE:
                self._changed.wait()
            future = self._entries.get(key)
            owner = future is None
            if future is None:
                if len(self._entries) == _MODEL_CACHE_SIZE:
                    oldest = next(k for k, entry in self._entries.items() if entry.done())
                    del self._entries[oldest]
                future = Future()
                self._entries[key] = future
                self._loading += 1
            else:
                self._entries.move_to_end(key)

        if owner:
            try:
                model = LoadedRerankerModel(self._loader(*args, **kwargs))
            except BaseException as exc:
                with self._changed:
                    # An explicit clear can detach this load while it is running.
                    if self._entries.get(key) is future:
                        del self._entries[key]
                    future.set_exception(exc)
                    self._loading -= 1
                    self._changed.notify_all()
                raise
            with self._changed:
                future.set_result(model)
                self._loading -= 1
                self._changed.notify_all()
        return future.result()

    def cache_clear(self) -> None:
        """Forget retained results while existing callers finish their own work."""
        with self._changed:
            self._entries.clear()
            self._changed.notify_all()
