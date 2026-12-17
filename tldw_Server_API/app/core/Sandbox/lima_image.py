"""Boot sources shared by Lima admission and VM configuration."""

from __future__ import annotations

import platform


def resolve_lima_image(requested: str | None) -> dict[str, str]:
    """Resolve a supported Ubuntu alias or the previously admitted native source."""
    machine = platform.machine().lower()
    if machine in {"x86_64", "amd64"}:
        arch, suffix = "x86_64", "amd64"
    elif machine in {"aarch64", "arm64"}:
        arch, suffix = "aarch64", "arm64"
    else:
        raise ValueError("unsupported_lima_architecture")

    location = f"https://cloud-images.ubuntu.com/releases/24.04/release/ubuntu-24.04-server-cloudimg-{suffix}.img"
    if requested not in (None, "ubuntu:24.04", "ubuntu-24.04", location):
        raise ValueError("unsupported_lima_image")
    return {"location": location, "arch": arch}
