"""ACP sandbox host identity from the trusted entrypoint's first stdout line."""

from __future__ import annotations

import base64
from dataclasses import dataclass

_PREFIX = b"TLDW_ACP_SSH_HOST_KEY "
# SSH wire encoding is a length-prefixed algorithm name and a 32-byte public key.
_ED25519_HEADER = b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20"


def valid_host_key(value: object) -> bool:
    """Accept exactly one OpenSSH Ed25519 key, without options, comments or newlines."""
    if not isinstance(value, str) or len(value) > 128 or not value.startswith("ssh-ed25519 "):
        return False
    try:
        blob = base64.b64decode(value.removeprefix("ssh-ed25519 "), validate=True)
    except ValueError:
        return False
    return (
        len(blob) == len(_ED25519_HEADER) + 32
        and blob.startswith(_ED25519_HEADER)
        and value == "ssh-ed25519 " + base64.b64encode(blob).decode("ascii")
    )


@dataclass
class HostKeyPreamble:
    """Consume the optional startup line across frame boundaries before ACP starts."""

    public_key: str | None = None
    _pending: bytes | None = b""

    def consume(self, data: bytes) -> bytes:
        if self._pending is None:
            return data
        data = self._pending + data
        self._pending = None
        if not data.startswith(_PREFIX) and not _PREFIX.startswith(data):
            return data
        line, sep, remainder = data.partition(b"\n")
        if len(line) > 128:
            return data
        if not sep:
            self._pending = line
            return b""
        key = line.removeprefix(_PREFIX).decode("ascii", errors="replace")
        if valid_host_key(key):
            self.public_key = key
        return remainder
