"""LLM helpers shared by the two web search entry points."""

from __future__ import annotations

from collections.abc import Callable, Generator
from typing import Any

_Summary = str | Generator[str, None, None]


def make_summarizer(get_analyzer: Callable[[], Callable[..., _Summary]]) -> Callable[..., _Summary]:
    """Resolve the owning module's analyzer on each call so patches stay local."""

    def summarize(
        input_data: str,
        custom_prompt_arg: str | None = None,
        api_name: str | None = None,
        api_key: str | None = None,
        temp: float = 0.7,
        system_message: str | None = None,
        streaming: bool = False,
        **extra_kwargs: Any,
    ) -> _Summary:
        """Forward the compatibility arguments with the web search surface."""
        extra_kwargs.pop("llm_surface", None)  # R10: no caller-supplied mapping names its surface
        return get_analyzer()(
            input_data=input_data,
            custom_prompt_arg=custom_prompt_arg,
            api_name=api_name,
            api_key=api_key,
            temp=temp,
            system_message=system_message,
            streaming=streaming,
            **extra_kwargs,
            llm_surface="web.search",
        )

    return summarize


def build_messages(
    *,
    system_prompt: str | None,
    user_prompt: str | None,
) -> list[dict[str, str]]:
    """Build the nonempty prompts in system, user order."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if user_prompt:
        messages.append({"role": "user", "content": user_prompt})
    return messages
