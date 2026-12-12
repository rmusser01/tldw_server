"""Source-unit windows shared by the synchronous and asynchronous stream readers."""

import re
import unicodedata
from collections import deque
from collections.abc import Callable, Iterator
from io import StringIO
from typing import Any

from .exceptions import InvalidInputError


class SourceChunkStream:
    """Retain only the source needed for a future window or a whole-input tokenizer."""

    def __init__(
        self,
        method: str,
        size: int,
        overlap: int,
        language: str,
        options: dict[str, Any],
        byte_limit: int,
        sanitize: Callable[[str], str],
    ) -> None:
        self.size = size
        self.overlap = overlap
        self.byte_limit = byte_limit
        self.sanitize = sanitize
        self.method = method
        # These word strategies and options need the tokenizer's whole-input context.
        simple_words = (
            method == "words"
            and language not in {"zh", "zh-cn", "zh-tw", "ja", "ko", "th"}
            and not options.get("min_chunk_size")
            and not options.get("preserve_sentences")
        )
        self.needs_context = method not in {"fixed_size", "paragraphs"} and not simple_words
        self._pending = StringIO()
        self._pending_bytes = 0
        self._units: deque[str] = deque()
        self._window_bytes = 0
        self._new_units = False
        self._joiner = "\n\n" if method == "paragraphs" else " "
        self._newline = False
        self._new_characters = False

    def _check_size(self, size: int) -> None:
        if size > self.byte_limit:
            raise InvalidInputError(f"Stream input requires more than the configured {self.byte_limit} UTF-8 bytes")

    def _append(self, text: str) -> None:
        size = self._pending_bytes + len(text.encode("utf-8", errors="surrogatepass"))
        self._check_size(self._window_bytes + size)
        self._pending.write(text)
        self._pending_bytes = size

    def _take(self) -> str:
        text = self._pending.getvalue()
        self._pending = StringIO()
        self._pending_bytes = 0
        return text

    def _window(self) -> str:
        self._new_units = False
        chunk = self._joiner.join(self._units)
        for _ in range(min(self.size - self.overlap, len(self._units))):
            unit = self._units.popleft()
            self._window_bytes -= len(unit.encode("utf-8", errors="surrogatepass"))
            if self._units:
                self._window_bytes -= len(self._joiner)
        return chunk

    def _finish_unit(self) -> Iterator[str]:
        if not self._pending.tell():
            return
        source = self._take()
        # The facade only applies NFC when it preserves the whole input's length.
        # Defer this window if a later unit could change that decision.
        if not source.isascii() and unicodedata.normalize("NFC", source) != source:
            self.needs_context = True
            self._units.append(source)
            suffix = self._joiner.join(self._units)
            self._units.clear()
            self._window_bytes = 0
            self._append(suffix)
            return
        clean = self.sanitize(source).strip()
        if not clean:
            return
        units = clean.split() if self.method == "words" else [clean]
        for unit in units:
            self._window_bytes += len(unit.encode("utf-8", errors="surrogatepass"))
            if self._units:
                self._window_bytes += len(self._joiner)
            self._check_size(self._window_bytes)
            self._units.append(unit)
            self._new_units = True
            if len(self._units) == self.size:
                yield self._window()

    def feed(self, text: str) -> Iterator[str]:
        """Emit committed windows without reading any additional input."""
        if self.needs_context:
            self._append(text)
        elif self.method == "fixed_size":
            # Keep the normal input checks and audit events, then slice the raw source.
            self.sanitize(text)
            pos = 0
            while pos < len(text):
                end = min(len(text), pos + self.size - self._pending.tell())
                self._append(text[pos:end])
                self._new_characters = True
                pos = end
                if self._pending.tell() == self.size:
                    chunk = self._take()
                    if self.overlap:
                        self._append(chunk[-self.overlap :])
                    self._new_characters = False
                    yield chunk
        elif self.method == "words":
            for match in re.finditer(r"\s+|\S+", text):
                part = match.group()
                if part[0].isspace():
                    yield from self._finish_unit()
                    if self.needs_context:
                        self._append(text[match.start() :])
                        return
                else:
                    self._append(part)
        else:
            for match in re.finditer(r"\n+|[^\n]+", text):
                part = match.group()
                if part[0] == "\n":
                    if self._newline or len(part) > 1:
                        yield from self._finish_unit()
                        self._newline = False
                        if self.needs_context:
                            self._append("\n\n")
                            self._append(text[match.end() :])
                            return
                    else:
                        self._newline = True
                else:
                    if self._newline:
                        self._append("\n")
                        self._newline = False
                    self._append(part)

    def finish(self) -> Iterator[str]:
        """Flush pending source once, following each strategy's final-window convention."""
        if self.needs_context or self.method == "fixed_size":
            if self._pending.tell() and (self.needs_context or self._new_characters):
                yield self._take()
            return
        yield from self._finish_unit()
        if self.needs_context:
            yield self._take()
            return
        if self._new_units:
            yield self._window()
