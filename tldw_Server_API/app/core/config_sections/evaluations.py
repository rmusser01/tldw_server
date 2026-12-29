"""On-demand experiment limits and availability switches."""

from tldw_Server_API.app.core.testing import is_truthy

from .precedence import resolve


def persona_dialogue_max_work() -> int:
    value = resolve(("EVALUATIONS_PERSONA_DIALOGUE_MAX_WORK",)).value
    try:
        return max(1, int(value)) if value is not None else 4096
    except ValueError:
        return 4096


def prompt_studio_ablation_enabled() -> bool:
    return is_truthy(resolve(("TLDW_PS_ABLATION_ENABLED",)).value)
