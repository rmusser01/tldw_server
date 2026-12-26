"""The chunker's character replacements, shared with the check that compares stored chunks with their source."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

# Every Unicode control character except newline, tab, carriage return and form feed.
_CONTROL = re.compile("[\x00-\x08\x0b\x0e-\x1f\x7f-\x9f]")
_BIDIRECTIONAL = re.compile("[\u202a-\u202e\u2066-\u2069]")


def replace_unsafe_characters(
    text: str, *, keep_controls: bool = False, report: Callable[[str, str], None] = lambda kind, found: None,
) -> str:
    """Replace characters one for one, so that offsets into ``text`` stay valid.

    ``report`` receives the kind of each finding and the characters found. This function logs nothing.
    """
    if "\x00" in text:
        report("null_bytes", "\x00" * text.count("\x00"))
        if not keep_controls:
            text = text.replace("\x00", " ")
    normalized = unicodedata.normalize("NFC", text)
    if len(normalized) == len(text):
        text = normalized
    else:
        report("unicode_normalization_skipped", "")
    if controls := _CONTROL.findall(text):
        report("control_characters", "".join(controls))
        if not keep_controls:
            text = _CONTROL.sub(" ", text)
    if marks := _BIDIRECTIONAL.findall(text):
        report("bidirectional_override", "".join(marks))
        text = _BIDIRECTIONAL.sub(" ", text)
    return text
