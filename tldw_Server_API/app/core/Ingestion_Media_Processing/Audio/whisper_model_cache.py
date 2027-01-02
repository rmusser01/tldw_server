"""Bounded process-local faster-whisper models with shared cold loads."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, NamedTuple

from loguru import logger


class ModelKey(NamedTuple):
    """Keep strict and offline loads independent from CUDA fallback aliases."""

    name: str
    device: str
    compute_type: str
    local_only: bool
    allow_fallback: bool


@dataclass(eq=False)
class _Slot:
    """One physical model, including its loading and retirement intervals."""

    keys: set[ModelKey]
    result: Future[Any] = field(default_factory=Future)
    users: int = 0
    retired: bool = False
    # An overlapping CPU request may already own the fallback resource.
    fallback: _Slot | None = None


def _dispose(model: Any) -> None:
    """Release native memory once, outside the cache lock."""
    try:
        close = getattr(model, "close", None)
        if callable(close):
            close()
            return
        unload = getattr(getattr(model, "model", None), "unload_model", None)
        if callable(unload):
            unload()
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning("Whisper model cleanup failed ({})", type(exc).__name__)


class WhisperModelCache:
    """Reserve capacity before construction and evict only idle LRU slots."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._slots: list[_Slot] = []

    def __len__(self) -> int:
        with self._lock:
            return len(self._slots)

    def _find(self, key: ModelKey) -> _Slot | None:
        """Search the small LRU in lock order. Aliases belong to their slot."""
        return next((slot for slot in self._slots if key in slot.keys and not slot.retired), None)

    def __contains__(self, key: ModelKey) -> bool:
        with self._lock:
            return self._find(key) is not None

    def _release(self, slot: _Slot) -> None:
        """Finish a load or inference pin, honoring any pending unload."""
        with self._lock:
            slot = slot.fallback or slot
            slot.users -= 1
            if slot.users or not slot.retired:
                return
        self._retire(slot)

    def _retire(self, slot: _Slot) -> None:
        """Keep a retired slot counted until its engine actually exits."""
        try:
            if slot.result.exception() is None:
                _dispose(slot.result.result())
        finally:
            with self._lock:
                self._slots.remove(slot)

    def clear(self) -> None:
        """Retire idle engines and schedule active ones for last-use cleanup."""
        idle = []
        with self._lock:
            for slot in self._slots:
                if not slot.retired:
                    slot.retired = True
                    if not slot.users:
                        idle.append(slot)
        # Every marked slot needs a retirement even if another close raises.
        with ExitStack() as cleanup:
            for slot in reversed(idle):
                cleanup.callback(self._retire, slot)

    def _load_fallback(self, slot: _Slot, key: ModelKey, loader: Callable[[ModelKey], Any]) -> Any:
        """Reuse the CUDA reservation for CPU or join an existing CPU load."""
        with self._lock:
            existing = self._find(key)
            if existing is not None and not slot.retired:
                existing.keys.update(slot.keys)
                existing.users += slot.users
                slot.fallback = existing
                self._slots.remove(slot)
                self._slots.remove(existing)
                self._slots.append(existing)
            else:
                slot.keys.add(key)
        if slot.fallback is not None:
            return slot.fallback.result.result()
        return loader(key)

    def get_or_load(
        self,
        key: ModelKey,
        loader: Callable[[ModelKey], Any],
        *,
        capacity: int,
        lease: ExitStack | None,
    ) -> Any:
        """Join in-flight callers. Never wait on the cache lock during model I/O."""
        victim = None
        with self._lock:
            slot = self._find(key)
            lead = slot is None
            if slot is None:
                if len(self._slots) >= capacity:
                    victim = next((s for s in self._slots if not s.users and not s.retired), None)
                    if victim is None:
                        raise RuntimeError("Whisper model cache at capacity, all slots in use")
                    self._slots.remove(victim)
                slot = _Slot({key})
            else:
                self._slots.remove(slot)
            self._slots.append(slot)
            slot.users += 1

        try:
            if lead:
                try:
                    if victim is not None:
                        _dispose(victim.result.result())
                        del victim
                    try:
                        model = loader(key)
                    except (ValueError, RuntimeError) as exc:
                        if not key.allow_fallback or "cuda" not in str(exc).lower():
                            raise
                        logger.warning("Whisper CUDA initialization failed, retrying on CPU")
                        cpu = key._replace(device="cpu", compute_type="int8", allow_fallback=False)
                        model = self._load_fallback(slot, cpu, loader)
                except BaseException as exc:
                    # All waiters must see the same failure, even on cancellation.
                    with self._lock:
                        slot.retired = True
                    slot.result.set_exception(exc)
                    raise
                slot.result.set_result(model)
            result = slot.result.result()
            if lease is not None:
                lease.callback(self._release, slot)
                return result
        except BaseException:
            self._release(slot)
            raise
        self._release(slot)
        return result
