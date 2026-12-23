"""Live Sandbox runtime switches shared by policy and execution."""

from tldw_Server_API.app.core.testing import is_truthy

from .precedence import resolve


def lima_fake_execution() -> bool:
    """Use the explicit Lima scaffold switch for both admission and dispatch."""
    return is_truthy(resolve(("TLDW_SANDBOX_LIMA_FAKE_EXEC",)).value)


def firecracker_fake_execution() -> bool:
    return is_truthy(resolve(("TLDW_SANDBOX_FIRECRACKER_FAKE_EXEC",)).value)


def docker_endpoint_identity() -> tuple[str, str]:
    """Return the unmodified host and context for the backend identity digest."""
    return (
        resolve(("DOCKER_HOST",), blank_env=True).value or "",
        resolve(("DOCKER_CONTEXT",), blank_env=True).value or "",
    )
