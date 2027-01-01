"""Sandboxed Jinja rendering for prompt and workflow templates (TASK-13950.13).

Moved from core/Chat/prompt_template_manager.py, which re-exports both public names, so
that Workflows and other non-chat code can render templates without importing core.Chat.
"""

import functools
import re
from typing import Any, Optional

from jinja2 import Template
from jinja2.sandbox import SandboxedEnvironment
from loguru import logger
from markupsafe import escape as _markup_escape

_SANDBOX = SandboxedEnvironment(
    autoescape=True,                # HTML-safe by default
    enable_async=False,             # no await, no async callables
)

# Precompiled block patterns for syntax normalization (import-time, not per render).
_EXPRESSION_BLOCK_RE = re.compile(re.escape("{{") + r"\s*(.*?)\s*" + re.escape("}}"), re.DOTALL)
_STATEMENT_BLOCK_RE = re.compile(re.escape("{%") + r"\s*(.*?)\s*" + re.escape("%}"), re.DOTALL)

# After normalization every `{{ ... }}` spelling collapses to `{{ inner }}`,
# so a single literal comparison covers all whitespace variants of the identity template.
_IDENTITY_TEMPLATE_SOURCE = "{{ message_content }}"


@functools.lru_cache(maxsize=256)
def _compile_template(normalized_source: str) -> Template:
    """Compile a normalized template inside the sandbox, cached per source string.

    The sandbox remains the only Template instantiation path; cached objects
    originate from the same `_SANDBOX.from_string` call. Compilation errors
    are not cached (lru_cache does not memoize raised exceptions).
    """
    return _SANDBOX.from_string(normalized_source)


def _normalize_template_syntax(template_str: str) -> str:
    """
    Best-effort normalization to support common JS-like operators inside Jinja blocks.
    Converts logical '||' to 'or' and '&&' to 'and' within {{ ... }} or {% ... %} segments.
    Leaves content outside of Jinja blocks untouched.
    """
    def _norm_block(prefix: str, suffix: str, pattern: re.Pattern[str], s: str) -> str:
        def repl(m: re.Match[str]) -> str:
            inner = m.group(1)
            inner = inner.replace("||", " or ").replace("&&", " and ")
            return f"{prefix} {inner} {suffix}"

        return pattern.sub(repl, s)

    # Normalize expression and statement blocks
    out = template_str
    out = _norm_block("{{", "}}", _EXPRESSION_BLOCK_RE, out)
    out = _norm_block("{%", "%}", _STATEMENT_BLOCK_RE, out)
    return out


def safe_render(template_str: str, data: dict[str, Any]) -> str:
    """Render with a locked-down Jinja sandbox (with light syntax normalization)."""
    try:
        normalized = _normalize_template_syntax(template_str)
        if normalized == _IDENTITY_TEMPLATE_SOURCE:
            # Identity passthrough short-circuit: byte-identical to the sandboxed
            # render (which autoescapes variables), without any Jinja involvement.
            return str(_markup_escape(data.get("message_content", "")))
        tmpl = _compile_template(normalized)
        return tmpl.render(**data)
    except Exception as exc:  # noqa: BLE001 - template render boundary (moved from prompt_template_manager)
        logger.error("Template render error {}", exc, exc_info=False)
        return template_str      # fail closed: return raw


def apply_template_to_string(template_string: Optional[str], data: dict[str, Any]) -> Optional[str]:
    """
    Applies data to a template string using Jinja2 safe rendering.
    Missing placeholders will typically render as empty strings by Jinja2 default.
    """
    if template_string is None:
        return "" # Returns an empty string if the template_string itself is None
    try:
        # The original was: template_string = safe_render(template_string, data)
        # This needs to assign to a new variable and return it.
        rendered_string = safe_render(template_string, data)
        return rendered_string
    except KeyError as e: # This exception type might not be commonly raised by Jinja's render for missing vars
        logger.warning(f"Placeholder {e} not found in data for template string: '{template_string}'")
        return template_string # Fallback to original
    except Exception as e:  # noqa: BLE001 - template render boundary (moved from prompt_template_manager)
        logger.error(f"Error applying template string '{template_string}': {e}", exc_info=True)
        return template_string # Return original on error
