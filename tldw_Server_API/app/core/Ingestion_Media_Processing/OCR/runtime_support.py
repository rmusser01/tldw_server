"""Shared helpers for OCR runtime configuration, managed processes, and readiness probes."""

from __future__ import annotations

import base64
import contextlib
import json
import os
import re
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from tldw_Server_API.app.core.exceptions import EgressPolicyError, NetworkError
from tldw_Server_API.app.core.http_client import RetryPolicy, create_client, fetch
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR import managed_processes
from tldw_Server_API.app.core.Security.egress import ConfiguredEndpointScope
from tldw_Server_API.app.core.Utils.Utils import logging

# Preserve the original provider and caller imports while keeping service shutdown lightweight.
ManagedProcessRecord = managed_processes.ManagedProcessRecord
cleanup_managed_process = managed_processes.cleanup_managed_process
clear_managed_process = managed_processes.clear_managed_process
get_managed_process = managed_processes.get_managed_process
get_managed_process_record = managed_processes.get_managed_process_record
is_process_running = managed_processes.is_process_running
managed_process_generation = managed_processes.managed_process_generation
managed_process_running = managed_processes.managed_process_running
register_managed_process = managed_processes.register_managed_process
reset_managed_process_registry = managed_processes.reset_managed_process_registry
shutdown_managed_processes = managed_processes.shutdown_managed_processes
start_managed_process = managed_processes.start_managed_process
terminate_process = managed_processes.terminate_process


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if not normalized:
        return default
    return normalized in {"1", "true", "yes", "on"}


def _parse_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return parsed


def _parse_argv_json(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(str(item) for item in value)
    raw = str(value).strip()
    if not raw:
        return ()
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError):
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(str(item) for item in parsed)


@contextlib.contextmanager
def image_payload(image_bytes: bytes, *, use_data_url: bool) -> Iterator[dict[str, Any]]:
    """The chat-completions ``image_url`` part for ``image_bytes``, valid until exit.

    Either a PNG data URL, or a temp-file path for servers that read local files. The
    file must outlive the request that names it, so it is removed on exit, not before.
    """
    if use_data_url:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        yield {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
        return
    path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            # Record the path before writing, so a failed write can be cleaned up
            # after the handle closes (Windows cannot unlink an open file).
            path = handle.name
            handle.write(image_bytes)
    except BaseException:
        discard_staged_page_image(path)
        raise
    try:
        yield {"type": "image_url", "image_url": {"url": path}}
    finally:
        discard_staged_page_image(path)


def _pick_positive_cap(*caps: int | None) -> int | None:
    values = [cap for cap in caps if isinstance(cap, int) and cap > 0]
    if not values:
        return None
    return min(values)


def effective_page_concurrency(global_cap: int | None, backend_cap: int | None) -> int:
    """
    Resolve the page concurrency budget from the global and backend-specific caps.
    """

    return _pick_positive_cap(global_cap, backend_cap) or 1


def render_argv_template(
    argv: Sequence[str],
    *,
    model_path: str | None = None,
    image_path: str | None = None,
    prompt: str | None = None,
    host: str | None = None,
    port: int | str | None = None,
) -> list[str]:
    """
    Render argv placeholders without invoking a shell.
    """

    pattern = re.compile(r"\{model_path\}|\{image_path\}|\{prompt\}|\{host\}|\{port\}")
    replacements = {
        "{model_path}": "" if model_path is None else str(model_path),
        "{image_path}": "" if image_path is None else str(image_path),
        "{prompt}": "" if prompt is None else str(prompt),
        "{host}": "" if host is None else str(host),
        "{port}": "" if port is None else str(port),
    }

    rendered: list[str] = []
    for part in argv:
        value = str(part)
        rendered.append(pattern.sub(lambda match: replacements[match.group(0)], value))
    return rendered


def is_profile_available(profile: Any, backend_name: str | None = None) -> bool:
    """
    Cheap/local availability check for a runtime profile.

    This only consults in-memory/profile state and never performs reachability
    checks or subprocess probing.
    """

    if profile is None:
        return False

    if hasattr(profile, "is_available"):
        try:
            if backend_name is not None:
                return bool(profile.is_available(backend_name=backend_name))
            return bool(profile.is_available())
        except TypeError:
            return bool(profile.is_available())

    return False


@dataclass(frozen=True, slots=True)
class _BaseOCRProfile:
    mode: str
    allow_managed_start: bool = False
    max_page_concurrency: int | None = None
    argv: tuple[str, ...] = field(default_factory=tuple)

    def normalized_mode(self) -> str:
        return self.mode.strip().lower()


@dataclass(frozen=True, slots=True)
class RemoteOCRProfile(_BaseOCRProfile):
    host: str | None = None
    port: int | None = None
    model_path: str | None = None
    prompt: str | None = None

    def is_available(self) -> bool:
        return self.normalized_mode() == "remote" and bool(self.host) and self.port is not None


@dataclass(frozen=True, slots=True)
class ManagedOCRProfile(_BaseOCRProfile):
    host: str | None = None
    port: int | None = None
    model_path: str | None = None
    prompt: str | None = None

    def is_available(self, backend_name: str | None = None) -> bool:
        if backend_name is not None and get_managed_process(backend_name) is not None:
            return True
        return (
            self.normalized_mode() == "managed"
            and self.allow_managed_start
            and bool(self.argv)
            and isinstance(self.port, int)
            and self.port > 0
        )


@dataclass(frozen=True, slots=True)
class CLIOCRProfile(_BaseOCRProfile):
    model_path: str | None = None
    prompt: str | None = None

    def is_available(self) -> bool:
        return self.normalized_mode() == "cli" and bool(self.argv)


@dataclass(frozen=True, slots=True)
class OCRRuntimeProfiles:
    remote: RemoteOCRProfile
    managed: ManagedOCRProfile
    cli: CLIOCRProfile
    active: _BaseOCRProfile


def wait_for_managed_http_ready(
    *,
    host: str,
    port: int,
    scheme: str = "http",
    timeout_total: float = 30.0,
    interval: float = 0.5,
    paths: tuple[str, ...] = ("/health", "/v1/models"),
) -> bool:
    """Poll the OCR server until a GET on one of ``paths`` returns 2xx, or time runs out.

    ``host`` and ``port`` come from operator config (CHATLLM_OCR_*, LLAMACPP_OCR_*, the OCR
    profile), so each probe goes through ``core.http_client.fetch`` scoped to exactly that
    origin: a local server on any private address and port works, redirects are not
    followed, and an egress refusal (a cloud-metadata or link-local answer) ends the wait.
    """
    scheme = "https" if str(scheme).strip().lower() == "https" else "http"
    authority = f"[{host}]" if ":" in host and not host.startswith("[") else host
    origin = f"{scheme}://{authority}:{port}"
    try:
        scope = ConfiguredEndpointScope.from_url(origin)
    except ValueError:
        logging.warning("Managed OCR readiness probe has an invalid host or port")
        return False
    probe_timeout = min(5.0, max(interval, 0.1))
    deadline = time.monotonic() + max(timeout_total, 0.0)
    # Loopback and LAN probes never go through an env proxy, whatever HTTP_TRUST_ENV says.
    with create_client(timeout=probe_timeout, trust_env=False) as client:
        while time.monotonic() < deadline:
            for path in paths:
                try:
                    response = fetch(
                        method="GET",
                        url=f"{origin}{path}",
                        client=client,
                        timeout=probe_timeout,
                        allow_redirects=False,
                        retry=RetryPolicy(attempts=1),
                        configured_endpoint=scope,
                    )
                except EgressPolicyError:
                    logging.warning("Managed OCR readiness probe refused by the egress policy")
                    return False
                except (NetworkError, OSError):
                    continue
                if 200 <= int(response.status_code) < 300:
                    return True
            time.sleep(max(interval, 0.05))
    return False


def load_ocr_runtime_profiles(
    prefix: str,
    env: Mapping[str, Any] | None = None,
) -> OCRRuntimeProfiles:
    """
    Parse shared OCR runtime configuration for a backend namespace.
    """

    source = os.environ if env is None else env
    normalized_prefix = prefix.strip().upper().rstrip("_")

    def key(suffix: str) -> str:
        return f"{normalized_prefix}_OCR_{suffix}"

    mode = str(source.get(key("MODE"), "cli")).strip().lower() or "cli"
    allow_managed_start = _parse_bool(source.get(key("ALLOW_MANAGED_START")), False)
    max_page_concurrency = _parse_int(source.get(key("MAX_PAGE_CONCURRENCY")))
    if max_page_concurrency is None or max_page_concurrency < 1:
        max_page_concurrency = 1
    argv = _parse_argv_json(source.get(key("ARGV")))
    host = source.get(key("HOST"))
    port = _parse_int(source.get(key("PORT")))
    model_path = source.get(key("MODEL_PATH"))
    prompt = source.get(key("PROMPT"))

    remote = RemoteOCRProfile(
        mode=mode,
        allow_managed_start=allow_managed_start,
        max_page_concurrency=max_page_concurrency,
        argv=argv,
        host=None if host is None else str(host),
        port=port,
        model_path=None if model_path is None else str(model_path),
        prompt=None if prompt is None else str(prompt),
    )
    managed = ManagedOCRProfile(
        mode=mode,
        allow_managed_start=allow_managed_start,
        max_page_concurrency=max_page_concurrency,
        argv=argv,
        host=None if host is None else str(host),
        port=port,
        model_path=None if model_path is None else str(model_path),
        prompt=None if prompt is None else str(prompt),
    )
    cli = CLIOCRProfile(
        mode=mode,
        allow_managed_start=allow_managed_start,
        max_page_concurrency=max_page_concurrency,
        argv=argv,
        model_path=None if model_path is None else str(model_path),
        prompt=None if prompt is None else str(prompt),
    )

    if mode == "remote":
        active: _BaseOCRProfile = remote
    elif mode == "managed":
        active = managed
    else:
        active = cli

    return OCRRuntimeProfiles(remote=remote, managed=managed, cli=cli, active=active)


def discard_staged_page_image(path: str | None) -> None:
    """Remove a staged OCR page image, reporting rather than swallowing failures.

    Backends that hand a filesystem path to an OCR server must create the file with
    ``delete=False``, because the request happens after the file object is closed and
    ``delete=True`` unlinks it first -- the server is then handed a path that no longer
    exists. That makes removal the caller's job, and a silent
    ``contextlib.suppress(OSError)`` around it leaves a per-page leak with no diagnostic
    when deletion fails on permissions, a read-only mount, or an open handle.

    Callers should record the path *before* writing to it, so that a write that fails on
    a full filesystem is still cleaned up by this function.
    """
    if not path:
        return
    try:
        os.unlink(path)
    except FileNotFoundError:
        return
    except OSError as unlink_error:
        logging.warning(
            f"OCR: failed to remove staged page image {path}: {unlink_error}"
        )
