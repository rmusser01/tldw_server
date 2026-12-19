"""Bounded process-local ownership of the optional VLM provider resources."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Condition, Lock
from typing import Any, TypeVar

_T = TypeVar("_T")
# Keep one default detector and one converter warm per worker.
_CAPACITY = 2
_LOAD_FAILED = object()


@dataclass
class _Entry:
    generation: int
    ready: Future[Any] = field(default_factory=Future)
    inference: Lock = field(default_factory=Lock)
    users: int = 1


_changed = Condition()
_generation = 0
_entries: OrderedDict[tuple, _Entry] = OrderedDict()


def _reserve(key: tuple) -> tuple[_Entry, bool]:
    """Count queued users too, so eviction cannot start a second copy mid-call."""
    with _changed:
        generation = _generation
        while generation == _generation:
            entry = _entries.get(key)
            if entry is not None:
                if entry.generation == generation:
                    _entries.move_to_end(key)
                    entry.users += 1
                    return entry, False
                # A previous lifespan is still finishing this key.
            else:
                if len(_entries) >= _CAPACITY:
                    idle = next((k for k, item in _entries.items() if not item.users), None)
                    if idle is not None:
                        del _entries[idle]
                if len(_entries) < _CAPACITY:
                    entry = _Entry(generation)
                    _entries[key] = entry
                    return entry, True
            _changed.wait()
        raise RuntimeError("VLM shutdown cancelled a pending model load")


@contextmanager
def use_resource(key: tuple, load: Callable[[], _T]) -> Iterator[_T]:
    """Pin a slot through loading, queueing and inference, serializing only peers."""
    entry, owner = _reserve(key)
    try:
        if owner:
            try:
                entry.ready.set_result(load())
            except BaseException:
                # Wake all callers of this attempt, but let the next request retry.
                with _changed:
                    if _entries.get(key) is entry:
                        del _entries[key]
                    _changed.notify_all()
                # A stored exception would pin the failed loader's frames and
                # partially built model, and share its traceback across requests.
                entry.ready.set_result(_LOAD_FAILED)
                raise
        resource = entry.ready.result()
        if resource is _LOAD_FAILED:
            raise RuntimeError("VLM model load failed in another request")
        with entry.inference:
            yield resource
    finally:
        with _changed:
            entry.users -= 1
            if not entry.users:
                if entry.generation != _generation and _entries.get(key) is entry:
                    del _entries[key]
                _changed.notify_all()


def clear_resources() -> None:
    """Drop cache ownership without interrupting active calls or waiting for native code."""
    global _generation
    with _changed:
        _generation += 1
        for key in list(_entries):
            if not _entries[key].users:
                del _entries[key]
        _changed.notify_all()
