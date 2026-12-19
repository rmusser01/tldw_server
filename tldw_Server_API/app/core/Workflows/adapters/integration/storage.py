"""Cloud storage integration adapters.

This module includes adapters for cloud storage operations:
- s3_upload: Upload to S3-compatible storage
- s3_download: Download from S3-compatible storage
"""

from __future__ import annotations

import asyncio
import os
from contextlib import ExitStack, closing
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Workflows.adapters._common import resolve_workflow_file_path, resolve_workflow_file_uri
from tldw_Server_API.app.core.Workflows.adapters._registry import registry
from tldw_Server_API.app.core.Workflows.adapters.integration._config import S3DownloadConfig, S3UploadConfig


def _s3_client(config: dict[str, Any]) -> Any:
    """Construct the optional SDK client in the transfer worker."""
    import boto3

    endpoint_url = config.get("endpoint_url") or os.getenv("S3_ENDPOINT_URL")
    access_key = config.get("access_key") or os.getenv("AWS_ACCESS_KEY_ID")
    secret_key = config.get("secret_key") or os.getenv("AWS_SECRET_ACCESS_KEY")
    region = config.get("region") or os.getenv("AWS_REGION", "us-east-1")

    client_kwargs = {"region_name": region}
    if endpoint_url:
        client_kwargs["endpoint_url"] = endpoint_url
    if access_key and secret_key:
        client_kwargs["aws_access_key_id"] = access_key
        client_kwargs["aws_secret_access_key"] = secret_key

    return boto3.client("s3", **client_kwargs)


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
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    bucket = config.get("bucket")
    key = config.get("key")
    if not bucket or not key:
        return {"error": "missing_bucket_or_key", "uploaded": False}

    return await asyncio.to_thread(_upload, config, context, bucket, key)


def _upload(config: dict[str, Any], context: dict[str, Any], bucket: str, key: str) -> dict[str, Any]:
    """Keep the seekable upload stream alive for SDK retries, including after task cancellation."""
    from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string

    try:
        with ExitStack() as stack:
            content = config.get("content")
            file_path = config.get("file_path")
            source = file_path or config.get("file_uri")
            if source:
                try:
                    if isinstance(source, str):
                        source = apply_template_to_string(source, context) or source
                    resolve = resolve_workflow_file_path if file_path else resolve_workflow_file_uri
                    path = resolve(source, context, config)
                    content = stack.enter_context(path.open("rb"))
                    size = os.fstat(content.fileno()).st_size
                except Exception:
                    return {"error": "file_read_error", "uploaded": False}
            else:
                if content is None:
                    prev = context.get("prev") or context.get("last") or {}
                    content = prev.get("content") or prev.get("text") or ""
                if isinstance(content, str):
                    content = content.encode("utf-8")
                size = len(content)

            with closing(_s3_client(config)) as client:
                client.put_object(Bucket=bucket, Key=key, Body=content)
        return {"uploaded": True, "bucket": bucket, "key": key, "size_bytes": size}
    except ImportError:
        return {"error": "boto3_not_installed", "uploaded": False}
    except Exception as exc:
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

    return await asyncio.to_thread(_download, config, bucket, key)


def _download(config: dict[str, Any], bucket: str, key: str) -> dict[str, Any]:
    """Consume the complete object as required by the adapter contract and release its connection."""
    try:
        with closing(_s3_client(config)) as client:
            response = client.get_object(Bucket=bucket, Key=key)
            with closing(response["Body"]) as body:
                raw = body.read()
        content = raw.decode("utf-8", errors="ignore") if config.get("as_text", True) else raw
        return {"content": content, "bucket": bucket, "key": key, "size_bytes": len(raw)}
    except ImportError:
        return {"error": "boto3_not_installed", "content": None}
    except Exception as exc:
        logger.error("S3 download failed ({})", type(exc).__name__)
        return {"error": "S3 download failed", "content": None}
