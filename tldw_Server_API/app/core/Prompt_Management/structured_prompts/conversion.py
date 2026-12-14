import re
from collections.abc import Mapping

from .models import (
    TEMPLATE_VARIABLE_PATTERN,
    VARIABLE_NAME_PATTERN,
    PromptBlock,
    PromptDefinition,
    PromptVariableDefinition,
)

LEGACY_TEMPLATE_PATTERN = re.compile(
    TEMPLATE_VARIABLE_PATTERN.pattern
    + rf"|\{{({VARIABLE_NAME_PATTERN})\}}|\$({VARIABLE_NAME_PATTERN})\b|<({VARIABLE_NAME_PATTERN})>"
)


def _ordered_variables(pattern: re.Pattern[str], *templates: str | None) -> list[str]:
    """Keep first appearance across the entire input without repeated list searches."""
    return list(
        dict.fromkeys(
            _match_variable_name(match) for template in templates for match in pattern.finditer(template or "")
        )
    )


def extract_template_variables(template: str) -> list[str]:
    """The templates endpoint accepts only double-brace placeholders."""
    return _ordered_variables(TEMPLATE_VARIABLE_PATTERN, template)


def extract_legacy_prompt_variables(*templates: str | None) -> list[str]:
    return _ordered_variables(LEGACY_TEMPLATE_PATTERN, *templates)


def render_legacy_prompt_template(template: str, values: Mapping[str, str], *, preserve_xml_tags: bool = False) -> str:
    """Replace original placeholders once, preserving unknown names and literal input values."""
    # The generator ships XML tags such as <task>{task}</task>. Only the
    # inner placeholder is a variable in a paired element.
    tags = set(re.findall(r"</([a-zA-Z0-9_]+)>", template)) if preserve_xml_tags else set()

    def replace(match: re.Match[str]) -> str:
        if match.group(4) in tags:
            return match.group()
        return values.get(_match_variable_name(match), match.group())

    return LEGACY_TEMPLATE_PATTERN.sub(replace, template)


def normalize_legacy_prompt_template(template: str | None) -> str:
    if not template:
        return ""
    return LEGACY_TEMPLATE_PATTERN.sub(
        lambda match: "{{" + _match_variable_name(match) + "}}",
        template,
    )


def convert_legacy_prompt_to_definition(
    *,
    system_prompt: str | None,
    user_prompt: str | None,
) -> PromptDefinition:
    variables = extract_legacy_prompt_variables(system_prompt, user_prompt)
    blocks: list[PromptBlock] = []

    normalized_system_prompt = normalize_legacy_prompt_template(system_prompt)
    if normalized_system_prompt:
        blocks.append(
            PromptBlock(
                id="legacy_system",
                name="System Instructions",
                role="system",
                kind="instructions",
                content=normalized_system_prompt,
                enabled=True,
                order=10,
                is_template="{{" in normalized_system_prompt,
            )
        )

    normalized_user_prompt = normalize_legacy_prompt_template(user_prompt)
    if normalized_user_prompt:
        blocks.append(
            PromptBlock(
                id="legacy_user",
                name="User Prompt",
                role="user",
                kind="task",
                content=normalized_user_prompt,
                enabled=True,
                order=20,
                is_template="{{" in normalized_user_prompt,
            )
        )

    variable_definitions = [
        PromptVariableDefinition(
            name=variable_name,
            label=variable_name.replace("_", " ").title(),
            required=True,
            input_type="textarea",
        )
        for variable_name in variables
    ]

    return PromptDefinition(
        variables=variable_definitions,
        blocks=blocks,
    )


def _match_variable_name(match: re.Match[str]) -> str:
    for group in match.groups():
        if group:
            return group
    return ""
