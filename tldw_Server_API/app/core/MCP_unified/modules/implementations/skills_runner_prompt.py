"""Bounded rendering for a verified single-file Skill, without invoking its executor."""

import re
import shlex
from collections.abc import Iterator

from tldw_Server_API.app.core.MCP_unified.interfaces.model_completion import ModelCompletionRequest
from tldw_Server_API.app.core.Skills.execution_snapshot import SkillRunSnapshot

from .skills_runner_settings import SkillsRunnerSettings

_INDEXED = re.compile(r"\$ARGUMENTS\[(\d+)\]|\$\{(\d+)\}")
_RAW = "$ARGUMENTS"
_USER_PROMPT = "Execute the Skill instructions."


class SkillPromptTooLarge(ValueError):
    """The combined system and user prompts exceed an operator limit."""


def _indexed_parts(content: str, arguments: str) -> Iterator[str]:
    """Stream the executor's indexed pass without expanding the entire document."""
    try:
        words = shlex.split(arguments)
    except ValueError:
        words = arguments.split()

    start = 0
    for match in _INDEXED.finditer(content):
        if start < match.start():
            yield content[start : match.start()]
        start = match.end()
        # Decimal indices may be longer than Python's integer conversion limit.
        index = 0
        for digit in match[1] or match[2]:
            index = index * 10 + int(digit)
            if index >= len(words):
                break
        else:
            yield words[index]
    if start < len(content):
        yield content[start:]


def _rendered_parts(content: str, arguments: str) -> Iterator[str]:
    """Replace raw placeholders once, even across adjacent indexed replacements."""
    pending = ""
    for part in _indexed_parts(content, arguments):
        text = pending + part
        start = 0
        while (pos := text.find(_RAW, start)) != -1:
            if start < pos:
                yield text[start:pos]
            if arguments:
                yield arguments
            start = pos + len(_RAW)

        # Only a trailing prefix of the raw token can match in the next part.
        split = text.rfind("$", max(start, len(text) - len(_RAW) + 1))
        if split < 0 or not _RAW.startswith(text[split:]):
            split = len(text)
        pending = text[split:]
        if start < split:
            yield text[start:split]
    if pending:
        yield pending


def render_skill_request(
    snapshot: SkillRunSnapshot, arguments: str, settings: SkillsRunnerSettings
) -> ModelCompletionRequest:
    """Build one bounded request from an already validated Skill and arguments."""
    prefix = (
        f'You are executing the Skill "{snapshot.name}".\n'
        "Follow the Skill instructions and return the requested result.\n"
        "No tools or supporting files are available.\n\n"
    )
    remaining_chars = settings.max_prompt_chars - len(_USER_PROMPT)
    remaining_bytes = settings.max_prompt_bytes - len(_USER_PROMPT.encode())
    parts: list[str] = []

    def append(text: str) -> None:
        nonlocal remaining_chars, remaining_bytes
        remaining_chars -= len(text)
        if remaining_chars < 0:
            raise SkillPromptTooLarge
        remaining_bytes -= len(text.encode())
        if remaining_bytes < 0:
            raise SkillPromptTooLarge
        parts.append(text)

    append(prefix)
    for part in _rendered_parts(snapshot.content, arguments):
        append(part)

    return ModelCompletionRequest(
        system_prompt="".join(parts),
        user_prompt=_USER_PROMPT,
        max_output_tokens=settings.max_output_tokens,
        max_output_chars=settings.max_output_chars,
        max_output_bytes=settings.max_output_bytes,
        max_provider_response_bytes=settings.max_provider_response_bytes,
    )
