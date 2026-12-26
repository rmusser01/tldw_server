"""Pure OCR response decoders. Providers retain their own prompts and result formats."""

from __future__ import annotations

import json
from typing import Any


def extract_message_content(payload: dict[str, Any]) -> str:
    """Read the first OpenAI-style response, retaining only literal and typed text parts."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""

    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        return str(first_choice or "")

    message = first_choice.get("message", {})
    if not isinstance(message, dict):
        return str(message or "")

    content = message.get("content", "")
    if isinstance(content, list):
        pieces: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                pieces.append(str(item.get("text", "")))
            elif isinstance(item, str):
                pieces.append(item)
        return "\n".join(piece for piece in pieces if piece)
    if isinstance(content, str):
        return content
    return str(content or "")


def extract_text_from_json(payload: Any) -> str:
    """Extract text using the CLI providers' key precedence and block whitespace rules."""
    if isinstance(payload, dict):
        for key in ("text", "markdown", "content", "output"):
            value = payload.get(key)
            if isinstance(value, str) and value:
                return value
        blocks = payload.get("blocks")
        if isinstance(blocks, list):
            block_text = [
                str(block.get("text", "")).strip()
                for block in blocks
                if isinstance(block, dict) and str(block.get("text", "")).strip()
            ]
            if block_text:
                return "\n".join(block_text)
    if isinstance(payload, list):
        items = [str(item).strip() for item in payload if str(item).strip()]
        return "\n".join(items)
    if isinstance(payload, str):
        return payload
    return ""


def parse_cli_json(stdout: str) -> Any | None:
    """Try the whole response, then the last independently decodable line."""
    text = stdout.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except (TypeError, ValueError, json.JSONDecodeError):
        pass

    for line in reversed(text.splitlines()):
        candidate = line.strip()
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
    return None


def parse_embedded_json(raw_text: str) -> Any | None:
    """Try the whole response, then its outer object span before its array span."""
    if not raw_text:
        return None
    txt = raw_text.strip()
    if not txt:
        return None

    # Try full string first
    try:
        return json.loads(txt)
    except (TypeError, ValueError, json.JSONDecodeError):
        pass

    # Try to extract a JSON object or array from the output
    obj_start = txt.find("{")
    obj_end = txt.rfind("}")
    if obj_start != -1 and obj_end != -1 and obj_end > obj_start:
        try:
            return json.loads(txt[obj_start : obj_end + 1])
        except (TypeError, ValueError, json.JSONDecodeError):
            pass

    arr_start = txt.find("[")
    arr_end = txt.rfind("]")
    if arr_start != -1 and arr_end != -1 and arr_end > arr_start:
        try:
            return json.loads(txt[arr_start : arr_end + 1])
        except (TypeError, ValueError, json.JSONDecodeError):
            pass

    return None
