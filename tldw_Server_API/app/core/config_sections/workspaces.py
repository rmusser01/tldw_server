"""Live workspace PTY policy and the allowlisted child process environment."""

from .precedence import resolve


def workspace_pty_enabled() -> bool:
    """Only an absent or empty primary switch falls through to the legacy switch."""
    value = (
        resolve(("WORKSPACE_PTY_ENABLED",), blank_env=True).value
        or resolve(("TLDW_WORKSPACE_PTY_ENABLED",), blank_env=True).value
        or ""
    )
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _positive_limit(value: str | None, default: int) -> int:
    try:
        return max(1, int(value)) if value else default
    except ValueError:
        return default


def pty_max_per_user(default: int) -> int:
    return _positive_limit(resolve(("WORKSPACE_PTY_MAX_PER_USER",)).value, default)


def pty_max_total(default: int) -> int:
    return _positive_limit(resolve(("WORKSPACE_PTY_MAX_TOTAL",)).value, default)


def pty_shell() -> str:
    return resolve(("SHELL",), blank_env=True).value or "/bin/sh"


def pty_environment(shell: str) -> dict[str, str]:
    """Pass only terminal settings to the child. Never inherit server credentials."""
    safe_keys = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "USER", "LOGNAME", "TMPDIR", "COLORTERM")
    env = {}
    for key in safe_keys:
        value = resolve((key,), blank_env=True).value
        if value is not None:
            env[key] = value
    env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    env.setdefault("TERM", "xterm-256color")
    env["SHELL"] = shell
    return env
