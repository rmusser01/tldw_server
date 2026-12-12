"""Coordinate default-character work across threads and event loops for one cached facade."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Future


class DefaultCharacterState:
    """Keep one active worker and a successful ID until the card or schema changes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._worker: Future[int | None] | None = None
        self._invalidated = False
        self._name = ""
        self.character_id: int | None = None

    def start(self, name: str, submit: Callable[[], Future[int | None]]) -> Future[int | None] | None:
        """Claim one attempt. A timed-out writer keeps its slot until the worker exits."""
        with self._lock:
            if self.character_id is not None or self._worker is not None:
                return None
            self._worker = submit()
            self._name = name
            self._invalidated = False
            return self._worker

    def finish(self, worker: Future[int | None], character_id: int | None) -> None:
        """Publish a current success, or wait for a late worker before allowing retries."""
        if not worker.done():
            worker.add_done_callback(lambda completed: self.finish(completed, None))
            return
        with self._lock:
            if self._worker is worker:
                self._worker = None
                if character_id and not self._invalidated:
                    self.character_id = character_id

    def invalidate(self, character_id: int | None = None) -> None:
        """A rename, removal or schema rebuild makes a previously successful seed stale."""
        with self._lock:
            if character_id is None or self.character_id is None or self.character_id == character_id:
                self._invalidated = True
                self.character_id = None

    def verify(self, lookup: Callable[[str], int | None]) -> None:
        """Check for external changes at probe frequency, without locking during I/O."""
        with self._lock:
            character_id, name = self.character_id, self._name
        if character_id is not None and lookup(name) != character_id:
            self.invalidate(character_id)
