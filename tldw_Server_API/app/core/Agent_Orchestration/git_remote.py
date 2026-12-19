"""Public Git origin metadata for workspace discovery and persistence."""

from __future__ import annotations

from urllib.parse import urlsplit


def public_git_remote(remote: object) -> str | None:
    """Keep repository identity without copying authentication data into workspace metadata."""
    if not isinstance(remote, str) or not remote:
        return None
    # Local paths and scp-style remotes such as git@host:team/repo are not URLs.
    if "://" not in remote and not remote.startswith("//"):
        return remote
    try:
        parts = urlsplit(remote)
    except ValueError:
        return None
    if not parts.hostname and parts.scheme != "file":
        return None

    # Preserve an SSH login name used for routing. HTTP usernames can themselves be tokens.
    authority = parts.netloc
    if parts.scheme not in {"ssh", "git+ssh", "ssh+git"} or parts.password is not None:
        authority = authority.rsplit("@", 1)[-1]
    return parts._replace(netloc=authority, query="", fragment="").geturl()
