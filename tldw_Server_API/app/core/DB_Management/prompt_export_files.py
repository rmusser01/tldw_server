"""Private scratch files and portable Markdown names for prompt library exports."""

import os
import re
import tempfile
import unicodedata
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from itertools import count
from typing import IO, Any

from loguru import logger


def remove_prompt_export(path: str) -> None:
    """Release the temporary file owned by this invocation."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as error:
        logger.warning("Could not remove temporary prompt export ({})", type(error).__name__)


@contextmanager
def private_export_file(prefix: str, suffix: str, success_message: str, **options: Any) -> Iterator[IO[Any]]:
    """Hand a completed file to the caller, removing an interrupted or failed write."""
    output = tempfile.NamedTemporaryFile(prefix=prefix, suffix=suffix, delete=False, **options)
    try:
        with output:
            yield output
        logger.info(success_message)
    except BaseException:
        remove_prompt_export(output.name)
        raise


def _markdown_name(title: str, suffix: str = "") -> str:
    stem = re.sub(r"[^\w. -]", "_", unicodedata.normalize("NFC", title)).strip()
    if not stem.strip(". "):
        stem = "prompt"
    if re.match(r"(?i)^(?:CON|PRN|AUX|NUL|(?:COM|LPT)[0-9¹²³]) *(?:\.|$)", stem):
        stem = "_" + stem
    # Allow for filesystems that store decomposed Unicode and count UTF-8 bytes.
    ending = suffix + ".md"
    encoded = unicodedata.normalize("NFD", stem).encode("utf-8")[: 255 - len(ending)]
    return unicodedata.normalize("NFC", encoded.decode("utf-8", errors="ignore")) + ending


def _member_key(name: str) -> str:
    return unicodedata.normalize("NFKC", name).casefold()


def markdown_member_names(titles: Iterable[str]) -> Iterator[str]:
    """Keep readable names and disambiguate collisions after sanitization and truncation."""
    names = [_markdown_name(title) for title in titles]
    reserved = {_member_key(name) for name in names}
    next_suffix: dict[str, int] = {}
    for name in names:
        key = _member_key(name)
        if key in next_suffix:
            for number in count(next_suffix[key]):
                candidate = _markdown_name(name[:-3], f"-{number}")
                candidate_key = _member_key(candidate)
                if candidate_key not in reserved:
                    reserved.add(candidate_key)
                    next_suffix[key] = number + 1
                    name = candidate
                    break
        else:
            next_suffix[key] = 2
        yield name
