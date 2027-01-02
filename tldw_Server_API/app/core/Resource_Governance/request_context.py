"""Request-local governor ownership for limiters called without a Request."""

from __future__ import annotations

from contextvars import ContextVar
from typing import NamedTuple

from .governor import ResourceGovernor


class GovernorContext(NamedTuple):
    """The app governor, ingress charge, and validated principal/tenant entities."""

    governor: ResourceGovernor | None
    charged: tuple[str, str] | None
    principal_entity: str | None = None
    tenant_entity: str | None = None


# None indicates a standalone caller. An unavailable HTTP governor must not
# silently switch the request to a private snapshot or a different backend.
request_governor: ContextVar[GovernorContext | None] = ContextVar("request_governor", default=None)
