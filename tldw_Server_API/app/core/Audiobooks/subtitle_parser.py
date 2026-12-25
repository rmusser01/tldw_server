"""Parse subtitle files into plain text with cue boundaries preserved."""

from __future__ import annotations

import html
import html.entities
import re
from itertools import groupby

_ASS_DIALOGUE_RE = re.compile(r"^dialogue:", re.IGNORECASE)
_ASS_MARKUP_RE = re.compile(r"\\\u2060|\\[{}Nnh]|\{[^}]*\}")
_ASS_ESCAPES = {"\\\u2060": "\\", r"\{": "{", r"\}": "}", r"\N": "\n", r"\n": "\n", r"\h": "\u00a0"}
_SUBTITLE_TIMESTAMP_RE = r"(?:\d+:)?\d{2}:\d{2}[,.]\d{1,3}"
_SRT_VTT_TIMING_RE = re.compile(
    rf"{_SUBTITLE_TIMESTAMP_RE}\s+-->\s+{_SUBTITLE_TIMESTAMP_RE}(?:\s+.*)?"
)
_VTT_HEADER_RE = re.compile(r"WEBVTT(?:[ \t].*)?")
_VTT_CONTROL_RE = re.compile(r"NOTE(?:[ \t].*)?|STYLE|REGION")
_VTT_TAG_RE = re.compile(rf"</?(?:c|i|b|u|ruby|rt|v|lang)(?:[. \t][^<>]*)?>|<{_SUBTITLE_TIMESTAMP_RE}>")
_SRT_TAG_RE = re.compile(r"</?(?:i|u|b|s|font)(?:\s+[^<>]*)?>", re.IGNORECASE)
_ENTITY_RE = re.compile(r"&(?:#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);")


def normalize_subtitle_source(text: str, input_type: str) -> str:
    """Normalize subtitle source text while preserving cue boundaries."""
    kind = (input_type or "").lower()
    if kind in {"srt", "vtt"}:
        return _parse_srt_vtt(text, kind=kind)
    if kind == "ass":
        return _parse_ass(text)
    return text


def _parse_srt_vtt(text: str, *, kind: str) -> str:
    cues: list[str] = []
    lines = (line.strip().lstrip("\ufeff") for line in text.splitlines())
    blocks = (list(group) for nonempty, group in groupby(lines, bool) if nonempty)
    tag_re = _VTT_TAG_RE if kind == "vtt" else _SRT_TAG_RE
    for index, block in enumerate(blocks):
        if kind == "vtt" and index == 0 and _VTT_HEADER_RE.fullmatch(block[0]):
            # Some producers omit the blank line between header metadata and the first cue.
            timing_index = next((i for i, line in enumerate(block) if _SRT_VTT_TIMING_RE.fullmatch(line)), None)
            if timing_index is None:
                continue
            start = timing_index + 1
        elif kind == "vtt" and _VTT_CONTROL_RE.fullmatch(block[0]):
            continue
        elif _SRT_VTT_TIMING_RE.fullmatch(block[0]):
            start = 1
        elif len(block) > 1 and (kind == "vtt" or block[0].isdigit()) and _SRT_VTT_TIMING_RE.fullmatch(block[1]):
            start = 2
        else:
            start = 0
        i = start
        while i < len(block):
            line = block[i]
            i += 1
            # WebVTT readers can start the next cue on timings alone. A spoken
            # timing-shaped line encodes its arrow in the cue payload.
            if kind == "vtt" and _SRT_VTT_TIMING_RE.fullmatch(line):
                continue
            # Some SRT writers omit the blank before a new index and its timings.
            if kind == "srt" and i - 1 > start and line.isdigit() and i < len(block) and _SRT_VTT_TIMING_RE.fullmatch(block[i]):
                i += 1
                start = i
                continue
            # Strip actual markup before decoding entities that represent spoken punctuation.
            line = tag_re.sub("", line)
            cues.append(_ENTITY_RE.sub(_decode_entity, line))
    return "\n".join(cues).strip()


def _decode_entity(match: re.Match[str]) -> str:
    """Decode a complete reference, leaving unrecognized names as spoken text."""
    entity = match[0]
    if entity.startswith("&#"):
        return html.unescape(entity)
    return html.entities.html5.get(entity[1:], entity)


def _parse_ass(text: str) -> str:
    cues: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip().lstrip("\ufeff")
        if not _ASS_DIALOGUE_RE.match(stripped):
            continue
        parts = stripped.split(",", 9)
        if len(parts) == 10:
            payload = _ASS_MARKUP_RE.sub(lambda m: _ASS_ESCAPES.get(m[0], ""), parts[9]).strip()
            if payload:
                cues.append(payload)
    return "\n".join(cues).strip()
