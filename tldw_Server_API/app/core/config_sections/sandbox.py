"""Live Sandbox runtime switches shared by policy and execution."""

from tldw_Server_API.app.core.testing import is_truthy

from .precedence import resolve


def lima_fake_execution() -> bool:
    """Use the explicit Lima scaffold switch for both admission and dispatch."""
    return is_truthy(resolve(("TLDW_SANDBOX_LIMA_FAKE_EXEC",)).value)
