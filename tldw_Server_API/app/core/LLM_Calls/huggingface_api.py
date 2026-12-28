# huggingface_api.py
"""
HuggingFace API client for browsing and downloading GGUF models.
"""

import asyncio
import contextlib
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from re import fullmatch
from typing import Any, Callable, Optional

from loguru import logger

from tldw_Server_API.app.core.config import load_and_log_configs
from tldw_Server_API.app.core.http_client import create_async_client

try:
    import httpx as _httpx
except ImportError:  # pragma: no cover - optional in some test environments
    _httpx = None  # type: ignore[assignment]

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}

_HF_HTTP_EXCEPTIONS: tuple[type[BaseException], ...] = ()
if _httpx is not None:
    _HF_HTTP_EXCEPTIONS = (
        _httpx.HTTPError,
        _httpx.TimeoutException,
    )

_HF_API_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
) + _HF_HTTP_EXCEPTIONS


def _content_length(headers: Mapping[str, str]) -> Optional[int]:
    """Return a known HTTP representation length, including an explicit zero."""
    value = headers.get("content-length")
    return int(value) if value is not None and value.isascii() and value.isdecimal() else None


def _validate_gguf_model_filename(model_file: str) -> str:
    filename = str(model_file or "").strip()
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or "\x00" in filename
        or Path(filename).name != filename
        or not filename.lower().endswith(".gguf")
    ):
        raise ValueError("model_file must be a GGUF filename without path components")
    return filename


async def _async_retry_sleep(delay: float, attempt: int) -> None:
    if delay > 0:
        await asyncio.sleep(delay * (attempt + 1))


def _is_retryable_status_code(status: Optional[int]) -> bool:
    return status in _RETRYABLE_STATUS


def _has_matching_artifact(
    files: list[dict[str, Any]], quantization: Optional[str], size_range: Optional[tuple[int, int]]
) -> bool:
    """Apply the requested filters to one entire GGUF variant at a time."""
    groups: dict[tuple[str, int], dict[int, Optional[int]]] = {}
    quant = quantization.casefold() if quantization else None
    for item in files:
        path = item.get("path", "")
        if not path.lower().endswith(".gguf") or item.get("type", "file") != "file":
            continue
        parts = path.casefold().split("/")
        if quant and quant not in parts[-1] and quant not in parts[:-1]:
            continue
        shard = fullmatch(r"(.+)-([0-9]{5})-of-([0-9]{5})", path[:-5])
        name, index, count = path, 1, 1
        if shard:
            name, index, count = shard[1], int(shard[2]), int(shard[3])
        if 1 <= index <= count:
            groups.setdefault((name, count), {})[index] = item.get("size")

    for (_, count), sizes in groups.items():
        if len(sizes) != count:
            continue
        if size_range is None:
            return True
        known_sizes = [size for size in sizes.values() if type(size) is int and size > 0]
        if len(known_sizes) == count:
            size_gib = sum(known_sizes) / 1024**3
            if size_range[0] <= size_gib <= size_range[1]:
                return True
    return False


class HuggingFaceAPI:
    """Client for interacting with HuggingFace API."""

    BASE_URL = "https://huggingface.co"
    API_BASE = f"{BASE_URL}/api"

    def __init__(self, token: Optional[str] = None):
        """
        Initialize HuggingFace API client.

        Args:
            token: Optional HuggingFace API token for private repos
        """
        cfg = load_and_log_configs() or {}
        hf_cfg = cfg.get("huggingface_api", {})
        # Prefer config.txt, fallback to env if not provided
        self.token = token or hf_cfg.get("api_key") or os.environ.get("HUGGINGFACE_API_KEY", "")
        self.headers = {}
        if self.token:
            self.headers["Authorization"] = f"Bearer {self.token}"
        # Retry/timeout settings (config.txt only as requested)
        try:
            self.api_retries = int(hf_cfg.get("api_retries", 2))
        except (TypeError, ValueError):
            self.api_retries = 2
        try:
            self.api_retry_delay = float(hf_cfg.get("api_retry_delay", 0.5))
        except (TypeError, ValueError):
            self.api_retry_delay = 0.5
        try:
            self.api_timeout = float(hf_cfg.get("api_timeout", 30.0))
        except (TypeError, ValueError):
            self.api_timeout = 30.0

    async def search_models(
        self,
        query: str = "",
        filter_tags: Optional[list[str]] = None,
        sort: str = "downloads",
        limit: int = 50,
        full_search: bool = False
    ) -> list[dict[str, Any]]:
        """
        Search for models on HuggingFace.

        Args:
            query: Search query string
            filter_tags: List of tags to filter by (e.g., ["gguf", "llama"])
            sort: Sort by "downloads", "likes", "lastModified"
            limit: Maximum number of results
            full_search: If True, search in model card content too

        Returns:
            List of model information dictionaries
        """
        params = {
            "limit": limit,
            "sort": sort,
            "direction": -1,  # Descending order
            "full": full_search
        }

        # Add search query
        if query:
            params["search"] = query

        # Build filter string
        filters = []
        if filter_tags:
            for tag in filter_tags:
                filters.append(tag)

        # Always filter for GGUF models
        filters.append("gguf")

        if filters:
            params["filter"] = filters

        attempts = max(1, int(self.api_retries)) + 1
        backoff_ms = int(self.api_retry_delay * 1000)
        async with create_async_client(timeout=self.api_timeout) as client:
            last_exc: Optional[Exception] = None
            for attempt in range(attempts):
                try:
                    resp = await client.get(
                        f"{self.API_BASE}/models",
                        headers=self.headers,
                        params=params,
                    )
                    resp.raise_for_status()
                    return resp.json()
                except _HF_API_NONCRITICAL_EXCEPTIONS as e:
                    last_exc = e
                    if attempt + 1 >= attempts:
                        break
                    # simple decorrelated backoff
                    delay = max(0.001, (backoff_ms / 1000.0))
                    await asyncio.sleep(delay)
            logger.error(f"Error searching models: {last_exc}")
            return []

    async def get_model_info(self, repo_id: str) -> Optional[dict[str, Any]]:
        """
        Get detailed information about a specific model.

        Args:
            repo_id: Repository ID (e.g., "TheBloke/Llama-2-7B-GGUF")

        Returns:
            Model information dictionary or None if error
        """
        attempts = max(1, int(self.api_retries)) + 1
        backoff_ms = int(self.api_retry_delay * 1000)
        async with create_async_client(timeout=self.api_timeout) as client:
            last_exc: Optional[Exception] = None
            for attempt in range(attempts):
                try:
                    resp = await client.get(
                        f"{self.API_BASE}/models/{repo_id}",
                        headers=self.headers,
                    )
                    resp.raise_for_status()
                    return resp.json()
                except _HF_API_NONCRITICAL_EXCEPTIONS as e:
                    last_exc = e
                    if attempt + 1 >= attempts:
                        break
                    await asyncio.sleep(max(0.001, (backoff_ms / 1000.0)))
            logger.error(f"Error getting model info for {repo_id}: {last_exc}")
            return None

    async def list_model_files(
        self, repo_id: str, path: str = "", *, recursive: bool = False
    ) -> list[dict[str, Any]]:
        """
        List files in a model repository.

        Args:
            repo_id: Repository ID
            path: Path within repository (default is root)
            recursive: Include nested variant directories in the inventory.

        Returns:
            List of file information dictionaries
        """
        attempts = max(1, int(self.api_retries)) + 1
        backoff_ms = int(self.api_retry_delay * 1000)
        async with create_async_client(timeout=self.api_timeout) as client:
            last_exc: Optional[Exception] = None
            for attempt in range(attempts):
                try:
                    tree_url = f"{self.API_BASE}/models/{repo_id}/tree/main"
                    url = tree_url + ("?recursive=true" if recursive else "")
                    visited = set()
                    files: list[dict[str, Any]] = []
                    while url not in visited:
                        visited.add(url)
                        resp = await client.get(url, headers=self.headers)
                        resp.raise_for_status()
                        files.extend(
                            f for f in resp.json()
                            if f.get("path", "").lower().endswith(".gguf") and f["path"].startswith(path)
                        )
                        next_page = resp.links.get("next")
                        if not next_page:
                            return files
                        next_url = resp.url.join(next_page["url"])
                        if str(next_url.copy_with(query=None, fragment=None)) != tree_url:
                            raise ValueError("Unexpected model inventory pagination URL")
                        url = str(next_url)
                    raise ValueError("Repeated model inventory page")
                except _HF_API_NONCRITICAL_EXCEPTIONS as e:
                    last_exc = e
                    if attempt + 1 >= attempts:
                        break
                    await asyncio.sleep(max(0.001, (backoff_ms / 1000.0)))
            logger.error(f"Error listing files for {repo_id}: {last_exc}")
            return []

    async def get_download_url(self, repo_id: str, filename: str, revision: str = "main") -> Optional[str]:
        """
        Get the download URL for a specific file.

        Args:
            repo_id: Repository ID
            filename: Name of the file to download
            revision: Git revision (branch, tag, or commit)

        Returns:
            Download URL or None if error
        """
        return f"{self.BASE_URL}/{repo_id}/resolve/{revision}/{filename}"

    async def download_file(
        self,
        repo_id: str,
        filename: str,
        destination: Path,
        revision: str = "main",
        progress_callback: Optional[Callable[[int, int], None]] = None,
        chunk_size: int = 8192
    ) -> bool:
        """
        Download a file from a HuggingFace repository.

        Args:
            repo_id: Repository ID
            filename: Name of the file to download
            destination: Destination path for the downloaded file
            revision: Git revision
            progress_callback: Optional callback for progress updates (downloaded_bytes, total_bytes)
            chunk_size: Download chunk size in bytes

        Returns:
            True if successful, False otherwise
        """
        url = await self.get_download_url(repo_id, filename, revision)
        if not url:
            return False

        # Ensure destination directory exists
        destination.parent.mkdir(parents=True, exist_ok=True)
        attempts = max(1, int(self.api_retries)) + 1
        headers = {**self.headers, "Accept-Encoding": "identity"}

        try:
            async with create_async_client(timeout=self.api_timeout) as client:
                head_size = None
                head_etag = None
                for attempt in range(attempts):
                    try:
                        head = await client.head(url, headers=headers, follow_redirects=True)
                        if (
                            head.status_code == 200
                            and "content-range" not in head.headers
                            and head.headers.get("content-encoding", "identity").lower() == "identity"
                        ):
                            head_size = _content_length(head.headers)
                            head_etag = head.headers.get("etag")
                        break
                    except _HF_API_NONCRITICAL_EXCEPTIONS as exc:
                        if attempt + 1 == attempts:
                            logger.debug(f"Model size unavailable for {filename}: {exc}")
                        else:
                            await asyncio.sleep(max(0.001, self.api_retry_delay))

                if head_size and destination.is_file() and destination.stat().st_size == head_size:
                    logger.info(f"File {filename} already exists with correct size, skipping download")
                    return True

                with tempfile.TemporaryDirectory(dir=destination.parent) as staging_dir:
                    staging_path = Path(staging_dir) / "model"
                    async with client.stream("GET", url, headers=headers, follow_redirects=True) as resp:
                        resp.raise_for_status()
                        if resp.status_code != 200 or "content-range" in resp.headers:
                            raise ValueError("Expected a complete model response")
                        expected = _content_length(resp.headers)
                        encoded = resp.headers.get("content-encoding", "identity").lower() != "identity"
                        measure_wire = encoded and expected is not None
                        if expected is None and (
                            not head_etag or resp.headers.get("etag", head_etag) == head_etag
                        ):
                            expected = head_size

                        downloaded = 0
                        with staging_path.open("xb") as staged:
                            async for chunk in resp.aiter_bytes(chunk_size):
                                downloaded += staged.write(chunk)
                                count = resp.num_bytes_downloaded if measure_wire else downloaded
                                if progress_callback and expected and count < expected:
                                    with contextlib.suppress(_HF_API_NONCRITICAL_EXCEPTIONS):
                                        progress_callback(count, expected)
                        count = resp.num_bytes_downloaded if measure_wire else downloaded
                        if expected is not None and count != expected:
                            raise ValueError(f"Expected {expected} bytes, received {count}")
                    staging_path.replace(destination)
                if progress_callback and expected:
                    with contextlib.suppress(_HF_API_NONCRITICAL_EXCEPTIONS):
                        progress_callback(expected, expected)
                logger.info(f"Successfully downloaded {filename} to {destination}")
                return True
        except _HF_API_NONCRITICAL_EXCEPTIONS as exc:
            logger.error(f"Error downloading {filename} from {repo_id}: {exc}")
            return False

    async def get_model_readme(self, repo_id: str) -> Optional[str]:
        """
        Get the README content for a model.

        Args:
            repo_id: Repository ID

        Returns:
            README content as string or None if not found
        """
        url = f"{self.BASE_URL}/{repo_id}/raw/main/README.md"

        attempts = max(1, int(self.api_retries)) + 1
        backoff_ms = int(self.api_retry_delay * 1000)
        async with create_async_client(timeout=self.api_timeout) as client:
            # Try README.md
            try:
                resp = await client.get(url, headers=self.headers)
                if resp.status_code < 400:
                    return resp.text
            except _HF_API_NONCRITICAL_EXCEPTIONS:
                pass
            # Fallback README (no extension)
            alt = f"{self.BASE_URL}/{repo_id}/raw/main/README"
            last_exc: Optional[Exception] = None
            for attempt in range(attempts):
                try:
                    resp = await client.get(alt, headers=self.headers)
                    if resp.status_code < 400:
                        return resp.text
                    else:
                        last_exc = Exception(f"status={resp.status_code}")
                except _HF_API_NONCRITICAL_EXCEPTIONS as e:
                    last_exc = e
                if attempt + 1 < attempts:
                    await asyncio.sleep(max(0.001, (backoff_ms / 1000.0)))
            logger.debug(f"No README found for {repo_id}: {last_exc}")
            return None

    async def get_model_config(self, repo_id: str) -> Optional[dict[str, Any]]:
        """
        Get the config.json for a model.

        Args:
            repo_id: Repository ID

        Returns:
            Config dictionary or None if not found
        """
        url = f"{self.BASE_URL}/{repo_id}/raw/main/config.json"

        attempts = max(1, int(self.api_retries)) + 1
        backoff_ms = int(self.api_retry_delay * 1000)
        async with create_async_client(timeout=self.api_timeout) as client:
            last_exc: Optional[Exception] = None
            for attempt in range(attempts):
                try:
                    resp = await client.get(url, headers=self.headers)
                    resp.raise_for_status()
                    return resp.json()
                except _HF_API_NONCRITICAL_EXCEPTIONS as e:
                    last_exc = e
                    if attempt + 1 < attempts:
                        await asyncio.sleep(max(0.001, (backoff_ms / 1000.0)))
            logger.debug(f"No config.json found for {repo_id}: {last_exc}")
            return None

    async def search_gguf_models(
        self,
        query: str = "",
        model_type: Optional[str] = None,
        size_range: Optional[tuple[int, int]] = None,
        quantization: Optional[str] = None,
        limit: int = 20
    ) -> list[dict[str, Any]]:
        """
        Search specifically for GGUF models with additional filters.

        Args:
            query: Search query
            model_type: Filter by model type (e.g., "llama", "mistral", "mixtral")
            size_range: Tuple of (min_size_gb, max_size_gb)
            quantization: Quantization type (e.g., "Q4_K_M", "Q5_K_S")
            limit: Maximum results

        Returns:
            List of matching GGUF models
        """
        # Build filter tags
        filter_tags = ["gguf"]
        if model_type:
            filter_tags.append(model_type.lower())

        # Search models
        models = await self.search_models(
            query=query,
            filter_tags=filter_tags,
            sort="downloads",
            limit=limit * 2  # Get more to filter
        )

        # Further filter results
        filtered_models = []
        for model in models:
            # Get model files to check sizes and quantization
            if quantization or size_range:
                files = await self.list_model_files(model["modelId"], recursive=True)
                if not _has_matching_artifact(files, quantization, size_range):
                    continue

            filtered_models.append(model)

            if len(filtered_models) >= limit:
                break

        return filtered_models


# Utility functions for common operations
async def find_best_gguf_model(
    model_name: str,
    max_size_gb: float = 10.0,
    preferred_quant: Optional[str] = "Q4_K_M"
) -> Optional[dict[str, Any]]:
    """
    Find the best GGUF version of a model based on criteria.

    Args:
        model_name: Name of the model to search for
        max_size_gb: Maximum model size in GB
        preferred_quant: Preferred quantization type

    Returns:
        Best matching model info or None
    """
    api = HuggingFaceAPI()

    # Search for the model
    models = await api.search_gguf_models(
        query=model_name,
        size_range=(0, max_size_gb),
        quantization=preferred_quant,
        limit=5
    )

    if not models:
        # Try without quantization preference
        models = await api.search_gguf_models(
            query=model_name,
            size_range=(0, max_size_gb),
            limit=5
        )

    # Return the most downloaded one
    return models[0] if models else None


async def download_gguf_model(
    repo_id: str,
    model_file: str,
    destination_dir: Path,
    show_progress: bool = True
) -> bool:
    """
    Download a GGUF model file with progress indication.

    Args:
        repo_id: HuggingFace repository ID
        model_file: Name of the GGUF file
        destination_dir: Directory to save the model
        show_progress: Whether to show download progress

    Returns:
        True if successful
    """
    api = HuggingFaceAPI()

    model_file = _validate_gguf_model_filename(model_file)
    destination_root = Path(destination_dir).resolve()
    destination = (destination_root / model_file).resolve()
    if destination.parent != destination_root:
        raise ValueError("model_file destination must remain inside destination_dir")

    last_pct = {"v": -10.0}

    def progress_callback(downloaded: int, total: int):
        if show_progress and total > 0:
            percent = (downloaded * 100) // total
            if percent - last_pct["v"] >= 10.0 or downloaded >= total:
                last_pct["v"] = percent
                mb_downloaded = downloaded / (1024 * 1024)
                mb_total = total / (1024 * 1024)
                logger.info(
                    f"Downloading {model_file}: {percent}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)"
                )

    success = await api.download_file(
        repo_id=repo_id,
        filename=model_file,
        destination=destination,
        progress_callback=progress_callback if show_progress else None
    )

    return success
