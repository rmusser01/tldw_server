"""Create one owner-bound ACP session using the runner's declared capabilities."""

import inspect
from typing import Any


async def create_runner_session(
    runner: Any,
    *,
    cwd: str,
    user_id: int,
    agent_type: str | None = None,
    persona_id: str | None = None,
    workspace_id: str | None = None,
    workspace_group_id: str | None = None,
    scope_snapshot_id: str | None = None,
) -> str:
    """Omit absent options and reject a runner that cannot carry the requested isolation context."""
    create = runner.create_session
    signature = inspect.signature(create)
    variadic = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values())
    options = {
        "cwd": cwd,
        "user_id": user_id,
        "agent_type": agent_type,
        "persona_id": persona_id,
        "workspace_id": workspace_id,
        "workspace_group_id": workspace_group_id,
        "scope_snapshot_id": scope_snapshot_id,
    }
    kwargs = {}
    for name, value in options.items():
        if value is None:
            continue
        parameter = signature.parameters.get(name)
        # **kwargs can collect a positional-only name without setting the named argument.
        if parameter is None:
            accepts_keyword = variadic
        else:
            accepts_keyword = parameter.kind not in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.VAR_POSITIONAL,
            )
        if accepts_keyword:
            kwargs[name] = value
        elif name != "agent_type":
            raise TypeError(f"ACP runner cannot accept required session keyword {name}")
    signature.bind(**kwargs)
    session_id: str = await create(**kwargs)
    return session_id
