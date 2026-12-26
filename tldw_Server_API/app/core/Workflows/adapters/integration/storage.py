"""Cloud storage integration adapters.

This module includes adapters for cloud storage operations:
- s3_upload: Upload to S3-compatible storage
- s3_download: Download from S3-compatible storage
"""

from __future__ import annotations

import asyncio
import atexit
import contextvars
import io
import math
import os
import stat
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from typing import Any
from urllib.parse import unquote

from loguru import logger

from tldw_Server_API.app.core.Security.egress import is_url_allowed, is_url_allowed_for_tenant
from tldw_Server_API.app.core.Workflows.adapters._common import resolve_workflow_file_path, resolve_workflow_file_uri
from tldw_Server_API.app.core.Workflows.adapters._registry import registry
from tldw_Server_API.app.core.Workflows.adapters.integration._config import S3DownloadConfig, S3UploadConfig

_S3_EXECUTOR_MAX_WORKERS = 8
_S3_EXECUTOR = ThreadPoolExecutor(max_workers=_S3_EXECUTOR_MAX_WORKERS, thread_name_prefix="workflows-s3")
atexit.register(_S3_EXECUTOR.shutdown, wait=False, cancel_futures=True)

_DEFAULT_S3_MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB
_S3_READ_CHUNK_BYTES = 64 * 1024


class _S3PolicyError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _parse_positive_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) and value > 0 else default


def _parse_positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value >= 1 else default


def _validate_s3_endpoint_and_credentials(
    config: dict[str, Any],
    tenant_id: str,
) -> tuple[str | None, str | None, str | None, bool]:
    """Validate explicit endpoint_url against egress policy and block ambient credential fallback on custom endpoints."""
    explicit_endpoint = config.get("endpoint_url")
    if explicit_endpoint is not None:
        endpoint_str = str(explicit_endpoint).strip()
        if not endpoint_str:
            explicit_endpoint = None
        else:
            if not endpoint_str.lower().startswith(("http://", "https://")):
                raise _S3PolicyError("blocked_egress")
            try:
                allowed = is_url_allowed_for_tenant(endpoint_str, tenant_id)
            except Exception:  # noqa: BLE001 -- fail closed to global egress policy if tenant lookup fails
                allowed = is_url_allowed(endpoint_str)
            if not allowed:
                raise _S3PolicyError("blocked_egress")
            explicit_access_key = str(config.get("access_key") or "").strip()
            explicit_secret_key = str(config.get("secret_key") or "").strip()
            if not explicit_access_key or not explicit_secret_key:
                raise _S3PolicyError("missing_credentials")
            return endpoint_str, explicit_access_key, explicit_secret_key, True

    endpoint_url = os.getenv("S3_ENDPOINT_URL")
    access_key = config.get("access_key") or os.getenv("AWS_ACCESS_KEY_ID")
    secret_key = config.get("secret_key") or os.getenv("AWS_SECRET_ACCESS_KEY")
    return endpoint_url, access_key, secret_key, False


def _s3_client(config: dict[str, Any], *, tenant_id: str = "default") -> Any:
    """Construct the optional SDK client in the transfer worker with bounded timeouts and safe egress."""
    import boto3

    endpoint_url, access_key, secret_key, is_custom_endpoint = _validate_s3_endpoint_and_credentials(
        config, tenant_id
    )
    region = config.get("region") or os.getenv("AWS_REGION", "us-east-1")

    client_kwargs: dict[str, Any] = {"region_name": region}
    if endpoint_url:
        client_kwargs["endpoint_url"] = endpoint_url
    if access_key and secret_key:
        client_kwargs["aws_access_key_id"] = access_key
        client_kwargs["aws_secret_access_key"] = secret_key

    try:
        from botocore.config import Config as BotocoreConfig
    except ImportError:
        BotocoreConfig = None

    if BotocoreConfig is not None:
        connect_timeout = _parse_positive_float_env("WORKFLOWS_S3_CONNECT_TIMEOUT", 10.0)
        read_timeout = _parse_positive_float_env("WORKFLOWS_S3_READ_TIMEOUT", 30.0)
        max_attempts = _parse_positive_int_env("WORKFLOWS_S3_MAX_ATTEMPTS", 3)
        cfg_kwargs: dict[str, Any] = {
            "connect_timeout": connect_timeout,
            "read_timeout": read_timeout,
            "retries": {"max_attempts": max_attempts},
        }
        if is_custom_endpoint:
            # Prevent virtual-hosted-style `<bucket>.<endpoint>` host rewriting from bypassing endpoint egress validation.
            cfg_kwargs["s3"] = {"addressing_style": "path"}
        client_kwargs["config"] = BotocoreConfig(**cfg_kwargs)

    return boto3.client("s3", **client_kwargs)


def _resolve_s3_max_download_bytes(config: dict[str, Any]) -> int:
    raw = config.get("max_bytes")
    if raw is None:
        env_raw = os.getenv("WORKFLOWS_S3_MAX_DOWNLOAD_BYTES")
        if env_raw is None:
            return _DEFAULT_S3_MAX_DOWNLOAD_BYTES
        raw = env_raw
    if isinstance(raw, bool):
        raise _S3PolicyError("invalid_max_bytes")
    try:
        limit = int(raw)
    except (TypeError, ValueError) as exc:
        raise _S3PolicyError("invalid_max_bytes") from exc
    if limit < 0:
        raise _S3PolicyError("invalid_max_bytes")
    return limit


def _read_s3_body_bounded(body: Any, max_bytes: int, cancel_event: threading.Event) -> bytes:
    """Read an S3 StreamingBody or file-like body in bounded chunks without unbounded RAM growth."""
    is_streamable = (
        isinstance(body, io.IOBase)
        or any(cls.__name__ == "StreamingBody" for cls in type(body).__mro__)
        or hasattr(type(body), "iter_chunks")
    )
    if not is_streamable:
        if cancel_event.is_set():
            raise _S3PolicyError("cancelled")
        raw = body.read()
        if raw is None:
            return b""
        if len(raw) > max_bytes:
            raise _S3PolicyError("response_too_large")
        return bytes(raw)

    buf = bytearray()
    remaining = max_bytes + 1
    while remaining > 0:
        if cancel_event.is_set():
            raise _S3PolicyError("cancelled")
        chunk = body.read(min(remaining, _S3_READ_CHUNK_BYTES))
        if not chunk:
            break
        buf.extend(chunk)
        remaining -= len(chunk)
        if len(buf) > max_bytes:
            raise _S3PolicyError("response_too_large")
    return bytes(buf)


@registry.register(
    "s3_upload",
    category="integration",
    description="Upload to S3",
    parallelizable=True,
    tags=["integration", "storage"],
    config_model=S3UploadConfig,
)
async def run_s3_upload_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Upload content to S3-compatible storage."""
    from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string

    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    bucket = config.get("bucket")
    key = config.get("key")
    if not bucket or not key:
        return {"error": "missing_bucket_or_key", "uploaded": False}

    # Resolve templates and live context values on the event loop before entering worker threads.
    file_path = config.get("file_path")
    source = file_path or config.get("file_uri")
    is_file_path = bool(file_path)
    resolved_source: Any = source
    inline_content: Any = None
    if source:
        if isinstance(source, str):
            resolved_source = apply_template_to_string(source, context) or source
            if not is_file_path and resolved_source.startswith("file://"):
                resolved_source = "file://" + unquote(resolved_source[len("file://"):])
    else:
        inline_content = config.get("content")
        if inline_content is None:
            prev = context.get("prev") or context.get("last") or {}
            inline_content = prev.get("content") or prev.get("text") or ""

    ctx_snapshot = {
        "user_id": context.get("user_id") if isinstance(context, dict) else None,
        "tenant_id": str(context.get("tenant_id") or "default") if isinstance(context, dict) else "default",
    }
    loop = asyncio.get_running_loop()
    ctx_vars = contextvars.copy_context()
    return await loop.run_in_executor(
        _S3_EXECUTOR,
        ctx_vars.run,
        _upload,
        dict(config),
        ctx_snapshot,
        bucket,
        key,
        resolved_source,
        is_file_path,
        inline_content,
    )


def _upload(
    config: dict[str, Any],
    ctx_snapshot: dict[str, Any],
    bucket: str,
    key: str,
    resolved_source: Any,
    is_file_path: bool,
    inline_content: Any,
) -> dict[str, Any]:
    """Keep the seekable upload stream alive for SDK retries, including after task cancellation."""
    tenant_id = str(ctx_snapshot.get("tenant_id") or "default")
    try:
        with ExitStack() as stack:
            if resolved_source:
                try:
                    resolve = resolve_workflow_file_path if is_file_path else resolve_workflow_file_uri
                    path = resolve(resolved_source, ctx_snapshot, config)
                    pre_stat = path.stat()
                    if not stat.S_ISREG(pre_stat.st_mode):
                        return {"error": "file_read_error", "uploaded": False}
                    content: Any = stack.enter_context(path.open("rb"))
                    fd_stat = os.fstat(content.fileno())
                    if not stat.S_ISREG(fd_stat.st_mode):
                        return {"error": "file_read_error", "uploaded": False}
                    size = fd_stat.st_size
                except Exception:  # noqa: BLE001 -- preserve sanitized file_read_error contract
                    return {"error": "file_read_error", "uploaded": False}
            else:
                content = inline_content
                if isinstance(content, str):
                    content = content.encode("utf-8")
                size = len(content)

            with closing(_s3_client(config, tenant_id=tenant_id)) as client:
                client.put_object(Bucket=bucket, Key=key, Body=content)
        return {"uploaded": True, "bucket": bucket, "key": key, "size_bytes": size}
    except _S3PolicyError as exc:
        return {"error": exc.code, "uploaded": False}
    except ImportError:
        return {"error": "boto3_not_installed", "uploaded": False}
    except Exception as exc:  # noqa: BLE001 -- preserve sanitized S3 upload error contract
        logger.error("S3 upload failed ({})", type(exc).__name__)
        return {"error": "S3 upload failed", "uploaded": False}


@registry.register(
    "s3_download",
    category="integration",
    description="Download from S3",
    parallelizable=True,
    tags=["integration", "storage"],
    config_model=S3DownloadConfig,
)
async def run_s3_download_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Download content from S3-compatible storage."""
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    bucket = config.get("bucket")
    key = config.get("key")
    if not bucket or not key:
        return {"error": "missing_bucket_or_key", "content": None}

    tenant_id = str(context.get("tenant_id") or "default") if isinstance(context, dict) else "default"
    cancel_event = threading.Event()
    loop = asyncio.get_running_loop()
    ctx_vars = contextvars.copy_context()
    try:
        return await loop.run_in_executor(
            _S3_EXECUTOR,
            ctx_vars.run,
            _download,
            dict(config),
            bucket,
            key,
            tenant_id,
            cancel_event,
        )
    except asyncio.CancelledError:
        cancel_event.set()
        raise


def _download(
    config: dict[str, Any],
    bucket: str,
    key: str,
    tenant_id: str,
    cancel_event: threading.Event,
) -> dict[str, Any]:
    """Consume the object up to max_bytes and release its connection."""
    try:
        if cancel_event.is_set():
            raise _S3PolicyError("cancelled")
        max_bytes = _resolve_s3_max_download_bytes(config)
        with closing(_s3_client(config, tenant_id=tenant_id)) as client:
            response = client.get_object(Bucket=bucket, Key=key)
            with closing(response["Body"]) as body:
                content_length = response.get("ContentLength")
                if isinstance(content_length, int) and not isinstance(content_length, bool) and content_length > max_bytes:
                    raise _S3PolicyError("response_too_large")
                raw = _read_s3_body_bounded(body, max_bytes, cancel_event)
        content = raw.decode("utf-8", errors="ignore") if config.get("as_text", True) else raw
        return {"content": content, "bucket": bucket, "key": key, "size_bytes": len(raw)}
    except _S3PolicyError as exc:
        if exc.code == "cancelled":
            return {"__status__": "cancelled"}
        return {"error": exc.code, "content": None}
    except ImportError:
        return {"error": "boto3_not_installed", "content": None}
    except Exception as exc:  # noqa: BLE001 -- preserve sanitized S3 download error contract
        logger.error("S3 download failed ({})", type(exc).__name__)
        return {"error": "S3 download failed", "content": None}
