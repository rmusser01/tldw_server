"""
SSE line helpers and provider line normalization.

Highlights:
- Normalization drops provider control lines (`event:`, `id:`, `retry:`) and comments by default.
- To preserve provider control lines, set the global env `STREAM_PROVIDER_CONTROL_PASSTHRU=1`
  or pass `provider_control_passthru=True` to iterators/streams (per-endpoint override).
- Unknown/dropped control/comment lines are logged at debug level to aid troubleshooting.
- Use `sse_done()` to emit a single terminal `[DONE]` marker; do not forward provider DONE lines.
"""

import codecs
import contextlib
import json
from collections.abc import Iterable
from typing import Any, Callable, Optional

from loguru import logger

# SSE control fields (comments, ":" lines, are handled separately).
SSE_CONTROL_FIELD_PREFIXES = ("event:", "id:", "retry:")


class ProviderStreamDecoder:
    """Decode either plain text fragments or provider SSE lines, including split UTF-8.

    Adapters may omit the delimiter on a complete JSON line. Dispatch those
    eagerly, but retain unfinished lines and possible field prefixes until
    the next chunk. Plain text never goes through splitlines().
    """

    def __init__(self, max_pending: int = 10 * 1024 * 1024, *, strict_utf8: bool = False) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="strict" if strict_utf8 else "replace")
        self._pending = ""
        self._pending_from_bytes = False
        self._framed = False
        self._max_pending = max_pending

    def feed(self, chunk: str | bytes, *, final: bool = False) -> Iterable[tuple[str, bool]]:
        """Return complete (line, framed) pairs and flush any plain tail at EOF."""
        if isinstance(chunk, str):
            is_bytes = False
            decoded = self._decoder.decode(b"", final=True) + chunk
        else:
            is_bytes = True
            decoded = self._decoder.decode(chunk, final=final)
        if not decoded and not final:
            return
        # Some str-yielding adapters emit one complete control field per item without LF.
        # Never split raw byte chunks without a newline (prevents split-comment data: injection).
        if (
            not is_bytes
            and not self._pending_from_bytes
            and self._pending.startswith((":", *SSE_CONTROL_FIELD_PREFIXES))
            and decoded.startswith(("data:", *SSE_CONTROL_FIELD_PREFIXES))
        ):
            # An initial id/retry without a line ending can be literal assistant text.
            yield self._pending, self._framed or not self._pending.startswith(("id:", "retry:"))
            self._pending = ""
            self._pending_from_bytes = False
        text = self._pending + decoded
        self._pending = ""
        self._pending_from_bytes = False
        if not text:
            return
        start = text.lstrip("\ufeff\u200b\u200c\u200d\u2060 \t")
        if self._framed:
            start = start.lstrip("\r\n")
            if not start:
                return
        elif start.startswith(("\r", "\n")):
            stripped = start.lstrip("\r\n")
            if not stripped:
                if not final and len(text) <= self._max_pending:
                    self._pending = text
                    self._pending_from_bytes = is_bytes
                    return
            elif stripped.startswith(("data:", "event:", ":")):
                start = stripped
            elif stripped.startswith(("id:", "retry:")):
                if "\n" in stripped or "\r" in stripped:
                    start = stripped
                elif not final and len(text) <= self._max_pending:
                    self._pending = text
                    self._pending_from_bytes = is_bytes
                    return
            elif not final and len(text) <= self._max_pending and any(
                field.startswith(stripped) for field in ("data:", *SSE_CONTROL_FIELD_PREFIXES)
            ):
                self._pending = text
                self._pending_from_bytes = is_bytes
                return
        if not final and start and any(field.startswith(start) for field in ("data:", *SSE_CONTROL_FIELD_PREFIXES)):
            self._pending = text
            self._pending_from_bytes = is_bytes
            return
        ambiguous = start.startswith(("id:", "retry:"))
        line_ended = "\n" in start or "\r" in start
        if ambiguous and not self._framed and not line_ended and not final and len(text) <= self._max_pending:
            # Wait for a split terminator before deciding this is ordinary text.
            self._pending = text
            self._pending_from_bytes = is_bytes
            return
        if not (
            start.startswith(("data:", "event:", ":"))
            or (ambiguous and (self._framed or line_ended))
        ):
            self._framed = False
            yield text, False
            return
        self._framed = True
        lines = start.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        tail = lines.pop()
        for line in lines:
            if line:
                yield line, True
        if not tail:
            return
        if final or self._complete_data(tail):
            yield tail, True
        elif len(tail) > self._max_pending:
            raise ValueError("Provider stream line exceeds buffer limit")
        else:
            self._pending = tail
            self._pending_from_bytes = is_bytes

    @staticmethod
    def _complete_data(line: str) -> bool:
        if not line.startswith("data:"):
            return False
        payload = line[5:].strip()
        if not payload or "[done]".startswith(payload.lower()):
            return is_done_line(line)
        if not payload.startswith(("{", "[")):
            return False
        if not payload.endswith(("}", "]")):
            return False
        try:
            json.loads(payload)
        except json.JSONDecodeError:
            return False
        return True

    def decode(self, chunks: Iterable[str | bytes]) -> Iterable[tuple[str, bool]]:
        """Adapt a synchronous source, flushing only on normal exhaustion."""
        for chunk in chunks:
            yield from self.feed(chunk)
        yield from self.feed(b"", final=True)


def finalize_stream(response: Optional[Any], done_already: bool = False) -> Iterable[str]:
    """Yield a final DONE (if not already sent) and always close the response safely.

    This is a tiny DRY helper to unify end-of-stream handling across providers.
    """
    try:
        if not done_already:
            yield sse_done()
    finally:
        try:
            if response is not None:
                response.close()
        except Exception as response_close_error:
            logger.debug(
                "SSE finalize_stream failed to close response; error_type={}",
                type(response_close_error).__name__,
            )


def sse_data(payload: dict[str, Any]) -> str:
    """Return an SSE data line with a blank line terminator."""
    return f"data: {json.dumps(payload)}\n\n"


def sse_text(text: str) -> str:
    """Encode a single text event, including leading spaces and trailing empty lines."""
    # SSE normalizes CR and CRLF to LF on the wire.
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "".join(f"data: {line}\n" for line in lines) + "\n"


def sse_event(name: str, payload: dict[str, Any]) -> str:
    """Return a named SSE event frame (``event:`` line plus one data line)."""
    return f"event: {name}\ndata: {json.dumps(payload)}\n\n"


def sse_done() -> str:
    """Return the SSE end-of-stream sentinel."""
    return "data: [DONE]\n\n"


def ensure_sse_line(line: str) -> str:
    """Ensure an incoming data line is terminated as SSE (with a blank line)."""
    if not line.endswith("\n\n"):
        if line.endswith("\n"):
            return line + "\n"
        return line + "\n\n"
    return line


def ensure_sse_control_line(line: str) -> str:
    """Ensure a control line ends with a single newline (no dispatch blank line)."""
    if line.endswith("\n\n"):
        return line
    if line.endswith("\n"):
        return line
    return line + "\n"


def openai_delta_chunk(text: str) -> str:
    """Wrap a plain text delta into an OpenAI-compatible SSE chunk."""
    return sse_data({"choices": [{"delta": {"content": text}}]})


def is_done_line(line: str) -> bool:
    """Return True when the raw line represents the [DONE] sentinel.

    Deliberately case-insensitive and tolerant of any whitespace after ``data:``
    and of leading BOM/zero-width characters: a provider DONE in any spelling
    must be recognised so it is suppressed rather than forwarded next to our own
    terminal ``sse_done()`` (single-terminal-DONE contract, ADR-025).
    """
    s = line.lstrip("\ufeff\u200b\u200c\u200d\u2060").strip().lower()
    return s.startswith("data:") and s[len("data:") :].strip() == "[done]"


def normalize_provider_line(
    line: str,
    *,
    provider_control_passthru: bool = False,
    control_filter: Optional[Callable[[str, str], Optional[tuple[str, str]]]] = None,
) -> Optional[str]:
    """
    Normalize a raw provider SSE line into a chunk we can forward.

    - Ignores control fields such as event:/id:/retry: and comment lines.
    - Preserves proper data frames using SSE framing.
    - Falls back to wrapping unexpected payload lines as OpenAI deltas.
    """
    stripped = line.strip()
    if not stripped:
        return None

    lower = stripped.lower()
    for prefix in SSE_CONTROL_FIELD_PREFIXES:
        if lower.startswith(prefix):
            name, value = stripped.split(":", 1)
            name = name.strip()
            value = value.strip()
            if provider_control_passthru:
                if control_filter is not None:
                    try:
                        mapped = control_filter(name, value)
                    except Exception:
                        mapped = (name, value)
                    if mapped is None:
                        return None
                    name, value = mapped
                # Preserve control line without dispatching a blank line
                return ensure_sse_control_line(f"{name}: {value}")
            with contextlib.suppress(Exception):
                logger.debug("Dropping provider control line ({} characters)", len(stripped))
            return None
    if stripped.startswith(":"):
        with contextlib.suppress(Exception):
            logger.debug("Dropping provider comment line ({} characters)", len(stripped))
        return None

    if stripped.startswith("data:"):
        return ensure_sse_line(stripped)

    return openai_delta_chunk(stripped)
