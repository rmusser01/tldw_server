"""Single-flight policy refresh for one standalone gateway registration."""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future

from loguru import logger

from .worker_incidents import WorkerIncidents
from .worker_policy import ReloadFailure, Snapshot, WorkerLoader

_Result = Snapshot | tuple[str, str]
_Notification = tuple[str, str, str] | None


class _Flight(Future[_Result]):
    """A queued load may be claimed once, including by a sync pool contender."""

    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Lock()


def _resolve(result: _Result) -> Snapshot:
    """Give each refused caller its own exception, without cached tracebacks."""
    if isinstance(result, tuple):
        raise ReloadFailure(*result)
    return result


class WorkerPolicy:
    """Share a completed snapshot and at most one pending load across loops."""

    def __init__(
        self,
        loader: WorkerLoader | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        incidents: WorkerIncidents | None = None,
    ) -> None:
        self._incidents = WorkerIncidents() if incidents is None else incidents
        self._loader = WorkerLoader() if loader is None else loader
        self._clock = clock
        self._lock = threading.Lock()
        self._flight: _Flight | None = None
        self._next_due = float("-inf")
        self._result: _Result = ("config", "internal")
        self._failed = False
        self._notifications: deque[_Notification] = deque(maxlen=16)
        self._notifying = False

    def prepare(self) -> None:
        """Prepare review storage at startup without reading policy files."""
        try:
            self._incidents.prepare()
        except Exception:  # noqa: BLE001 - storage must not prevent enforcement.
            logger.error("Worker policy incident preparation failed")

    def _claim(self) -> tuple[_Flight | _Result, bool]:
        """Under the state lock, return the shared outcome and loader ownership."""
        if self._flight is not None and not self._flight.done():
            return self._flight, False
        if self._clock() < self._next_due:
            return self._result, False
        self._flight = _Flight()
        return self._flight, True

    def current(self) -> Snapshot:
        """Resolve the current snapshot or refuse until the next retry."""
        with self._lock:
            future, _ = self._claim()
        if not isinstance(future, _Flight):
            return _resolve(future)
        # Never wait for queued work that might need this very pool slot.
        self._refresh(future)
        return _resolve(future.result())

    async def async_current(self) -> Snapshot:
        """Join from any loop without blocking an executor thread per waiter."""
        while not self._lock.acquire(blocking=False):
            await asyncio.sleep(0)
        try:
            future, owner = self._claim()
        finally:
            self._lock.release()
        if not isinstance(future, _Flight):
            return _resolve(future)
        if owner:
            try:
                job = asyncio.get_running_loop().run_in_executor(None, self._refresh, future)
            except Exception:  # noqa: BLE001 - sanitize submission failures like loader failures.
                self._abandon(future)
            else:
                job.add_done_callback(lambda _: self._abandon(future))
        if future.done():
            return _resolve(future.result())
        return _resolve(await asyncio.shield(asyncio.wrap_future(future)))

    def _abandon(self, future: _Flight) -> None:
        """Handle executor rejection or cancellation only if nobody ran the job."""
        if not future.started.acquire(blocking=False):
            return
        self._publish_abandoned(future)

    def _publish_abandoned(self, future: _Flight) -> None:
        """Publish on the loop without waiting for the lock or doing store I/O."""
        if not self._lock.acquire(blocking=False):
            asyncio.get_running_loop().call_soon(self._publish_abandoned, future)
            return
        try:
            result, drain = self._publish(("config", "internal"))
        finally:
            self._lock.release()
        future.set_result(result)
        if drain:
            # The default executor itself is unavailable.
            try:
                threading.Thread(target=self._notify, daemon=True).start()
            except (RuntimeError, OSError):
                self._defer_notifications()
                logger.error("Worker policy incident notification unavailable")

    def _defer_notifications(self) -> None:
        """Keep pending events for the next publisher if no thread can start."""
        if not self._lock.acquire(blocking=False):
            asyncio.get_running_loop().call_soon(self._defer_notifications)
            return
        try:
            self._notifying = False
        finally:
            self._lock.release()

    def _refresh(self, future: _Flight) -> None:
        """Only the flight owner writes policy state; no I/O holds the lock."""
        if not future.started.acquire(blocking=False):
            return
        previous = None if isinstance(self._result, tuple) else self._result
        try:
            outcome: _Result
            try:
                outcome = self._loader.load(previous, force=self._failed)
            except ReloadFailure as error:
                outcome = (error.kind, error.reason)
            except Exception:  # noqa: BLE001 - never expose unexpected loader details.
                outcome = ("config", "internal")

            with self._lock:
                result, drain = self._publish(outcome)
            future.set_result(result)
        finally:
            if not future.done():
                future.set_result(("config", "internal"))

        if drain:
            self._notify()

    def _publish(self, outcome: _Result) -> tuple[_Result, bool]:
        """Commit a completed attempt and its ordered notification under the lock."""
        event: _Notification = None
        if isinstance(outcome, tuple):
            unavailable = isinstance(self._result, tuple)
            if unavailable:
                self._result = outcome
            event = (*outcome, "unavailable" if unavailable else "retained")
        else:
            self._result = outcome
            if outcome.rejects:
                event = ("blocklist", "legacy", "legacy")
        self._failed = isinstance(outcome, tuple)
        self._next_due = self._clock() + 5.0
        self._flight = None
        drain = not self._notifying
        self._notifying = True
        # Under sustained backlog retain the newest distinct transitions.
        if not self._notifications or self._notifications[-1] != event:
            self._notifications.append(event)
        return self._result, drain

    def _notify(self) -> None:
        """A single publisher drains notifications outside the refresh lock."""
        while True:
            with self._lock:
                if not self._notifications:
                    self._notifying = False
                    return
                event = self._notifications.popleft()
            try:
                if event is None:
                    self._incidents.recover()
                else:
                    self._incidents.report(*event)
            except Exception:  # noqa: BLE001 - reporting cannot change the result.
                logger.error("Worker policy incident notification failed")
