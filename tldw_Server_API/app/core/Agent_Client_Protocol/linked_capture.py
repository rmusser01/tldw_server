"""Bounded text capture for one turn on an owner-assigned event stream."""

from __future__ import annotations

from typing import NoReturn

from .linked_models import LinkedACPError

_MAX_EVENTS = 4096


class OrderedTurnCapture:
    """Accept contiguous deltas and release text only after an explicit barrier.

    The owner supplies the first expected sequence and can pin the epoch up
    front. Otherwise the first accepted event pins it for this capture.
    """

    def __init__(self, max_bytes: int, *, epoch: int | None = None, start_sequence: int = 1) -> None:
        if (
            type(max_bytes) is not int
            or max_bytes < 1
            or type(start_sequence) is not int
            or start_sequence < 1
            or (epoch is not None and (type(epoch) is not int or epoch < 1))
        ):
            raise ValueError("invalid turn capture bounds")
        self._remaining = max_bytes
        self._epoch = epoch
        self._start_sequence = start_sequence
        self._parts: list[str] = []
        self._partial = ""
        self._overflowed = False
        self._closed = False

    @property
    def overflowed(self) -> bool:
        """Return True when capture failed because byte or event bounds were exceeded."""
        return self._overflowed

    @property
    def partial_text(self) -> str:
        """Return bounded already-accepted text without bypassing finish() barrier checks."""
        if self._parts:
            return "".join(self._parts)
        return self._partial

    def _fail(self) -> NoReturn:
        if self._parts:
            self._partial = "".join(self._parts)
        self._closed = True
        self._parts.clear()
        raise LinkedACPError("capture_integrity_error") from None

    def accept(self, event_identity: tuple[int, int], text: str) -> bool:
        """Return False only for identical redelivery of an accepted event."""
        if self._closed or not isinstance(event_identity, tuple) or len(event_identity) != 2 or type(text) is not str:
            self._fail()
        epoch, sequence = event_identity
        if (
            type(epoch) is not int
            or epoch < 1
            or (self._epoch is not None and epoch != self._epoch)
            or type(sequence) is not int
        ):
            self._fail()
        index = sequence - self._start_sequence
        if 0 <= index < len(self._parts):
            if self._parts[index] != text:
                self._fail()
            return False

        if index != len(self._parts):
            self._fail()
        if index >= _MAX_EVENTS or len(text) > self._remaining:
            self._overflowed = True
            self._fail()
        try:
            size = len(text.encode("utf-8"))
        except UnicodeEncodeError:
            self._fail()
        if size > self._remaining:
            self._overflowed = True
            self._fail()
        self._remaining -= size
        self._epoch = epoch
        self._parts.append(text)
        return True

    def finish(self, barrier_sequence: int) -> str:
        """Consume the capture once, at the owner's exact end-of-turn sequence."""
        if (
            self._closed
            or type(barrier_sequence) is not int
            or barrier_sequence != self._start_sequence + len(self._parts) - 1
        ):
            self._fail()
        self._closed = True
        result = "".join(self._parts)
        self._parts.clear()
        self._partial = ""
        return result
