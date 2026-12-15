"""Bounded tail capture for local subprocess runners."""

from __future__ import annotations

import os
import selectors
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import BinaryIO


@dataclass
class CapturedStream:
    """Pass writer to Popen and read the retained suffix after context exit."""

    writer: BinaryIO
    data: bytearray = field(default_factory=bytearray)
    truncated: bool = False


@contextmanager
def capture_tail(limit: int) -> Iterator[CapturedStream]:
    """Drain concurrently so either stream can fill without blocking the child."""
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb", buffering=0) as reader, os.fdopen(write_fd, "wb") as writer:
        stream = CapturedStream(writer)
        stopped = threading.Event()
        errors: list[OSError] = []

        def drain() -> None:
            """Consume to EOF, bounding shutdown if descendants inherited the pipe."""
            deadline = None
            try:
                with selectors.DefaultSelector() as selector:
                    selector.register(reader, selectors.EVENT_READ)
                    while True:
                        if stopped.is_set():
                            if deadline is None:
                                deadline = time.monotonic() + 0.25
                            if time.monotonic() >= deadline:
                                stream.truncated = True
                                return
                        if not selector.select(0 if deadline is not None else 0.05):
                            if deadline is not None:
                                return
                            continue
                        chunk = reader.read(64 * 1024)
                        if not chunk:
                            return
                        stream.data.extend(chunk)
                        excess = len(stream.data) - max(0, limit)
                        if excess > 0:
                            del stream.data[:excess]
                            stream.truncated = True
            except OSError as exc:
                errors.append(exc)
                reader.close()

        worker = threading.Thread(target=drain, name="sandbox-output")
        worker.start()
        try:
            yield stream
        finally:
            try:
                writer.close()
            finally:
                stopped.set()
                worker.join()
        if errors:
            raise errors[0]
