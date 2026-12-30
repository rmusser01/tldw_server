"""Env-gated real LLM calls for MCP smoke UAT scenarios."""

from __future__ import annotations

import json
import zlib

import httpx

_DEFAULT_BASE_URL = "https://api.openai.com/v1"
_DEFAULT_MODEL = "gpt-4o-mini"
_DEFAULT_TIMEOUT_SECONDS = 15.0
_MAX_RESPONSE_BYTES = 64 * 1024


class InvalidCompletionError(ValueError):
    """A successful provider response did not supply a usable text completion."""


async def call_openai_compatible(
    *,
    api_key: str,
    prompt: str,
    base_url: object | None = None,
    model: object | None = None,
    http_client: httpx.AsyncClient | None = None,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, object]:
    """Call an OpenAI-compatible chat endpoint and return redaction-safe metadata."""

    if not api_key:
        raise ValueError("api_key is required")
    endpoint_root = str(base_url or _DEFAULT_BASE_URL).rstrip("/")
    model_name = str(model or _DEFAULT_MODEL)
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "temperature": 0,
        "max_tokens": 80,
    }
    client = http_client or httpx.AsyncClient(timeout=timeout)
    should_close = http_client is None
    try:
        async with client.stream(
            "POST",
            f"{endpoint_root}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Accept-Encoding": "identity"},
            json=payload,
            timeout=timeout,
        ) as response:
            response.raise_for_status()
            body = await _read_bounded_llm_body(response, max_bytes=_MAX_RESPONSE_BYTES)
            try:
                data = json.loads(body)
            except (ValueError, RecursionError):
                raise InvalidCompletionError("Expected a JSON completion") from None
    finally:
        if should_close:
            await client.aclose()

    response_chars, finish_reason, choice_count = _extract_choice_metadata(data)
    return {
        "provider": "openai-compatible",
        "model": model_name,
        "choice_count": choice_count,
        "finish_reason": finish_reason,
        "response_chars": response_chars,
    }


def _extract_choice_metadata(data: object) -> tuple[int, str | None, int]:
    """Validate the first chat choice without returning provider-supplied text."""
    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise InvalidCompletionError("Expected a first completion choice")
    first = choices[0]
    message = first.get("message")
    text = message.get("content") if isinstance(message, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise InvalidCompletionError("Expected nonblank message content")

    # A provider may put arbitrary text or structured data in this metadata field.
    reason = first.get("finish_reason")
    if reason not in ("stop", "length", "content_filter", "tool_calls", "function_call"):
        reason = None
    return len(text), reason, len(choices)


async def _read_bounded_llm_body(response: httpx.Response, *, max_bytes: int) -> bytearray:
    """Read response body incrementally from raw wire chunks with bounded decompression."""
    raw_encoding = (response.headers.get("content-encoding") or "").strip().lower()
    encodings = [part.strip() for part in raw_encoding.split(",") if part.strip()] if raw_encoding else []
    if not encodings or encodings == ["identity"]:
        content_length = (response.headers.get("content-length") or "").strip()
        if content_length.isdigit() and int(content_length) > max_bytes:
            raise ValueError("real LLM response exceeded size bound")
        body = bytearray()
        async for chunk in response.aiter_raw():
            if len(body) + len(chunk) > max_bytes:
                raise ValueError("real LLM response exceeded size bound")
            body.extend(chunk)
        return body

    if len(encodings) != 1 or encodings[0] not in {"gzip", "deflate"}:
        raise ValueError(f"unsupported real LLM response content-encoding '{raw_encoding}'")

    wbits = 16 + zlib.MAX_WBITS if encodings[0] == "gzip" else zlib.MAX_WBITS
    decompressor = zlib.decompressobj(wbits)
    body = bytearray()
    raw_bytes = 0
    max_raw_bytes = max_bytes + max(1024, max_bytes // 64)
    try:
        async for raw_chunk in response.aiter_raw():
            if not raw_chunk:
                continue
            raw_bytes += len(raw_chunk)
            if raw_bytes > max_raw_bytes:
                raise ValueError("real LLM response exceeded size bound")
            remaining = max_bytes - len(body)
            decoded = decompressor.decompress(raw_chunk, remaining + 1)
            if len(body) + len(decoded) > max_bytes:
                raise ValueError("real LLM response exceeded size bound")
            body.extend(decoded)
            if decompressor.unconsumed_tail:
                raise ValueError("real LLM response exceeded size bound")
        tail = decompressor.flush(max(1, max_bytes - len(body) + 1))
        if len(body) + len(tail) > max_bytes:
            raise ValueError("real LLM response exceeded size bound")
        body.extend(tail)
        if not decompressor.eof:
            raise ValueError(f"truncated {encodings[0]} real LLM response body")
        if decompressor.unused_data:
            raise ValueError(f"trailing data after {encodings[0]} real LLM response body")
    except zlib.error as exc:
        raise ValueError(f"invalid {encodings[0]} real LLM response body") from exc
    return body


__all__ = ["InvalidCompletionError", "call_openai_compatible"]
