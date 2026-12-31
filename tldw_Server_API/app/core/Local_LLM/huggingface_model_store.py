"""Describe and publish local Transformers installations without modifying unowned files."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Event

from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock, LockAcquisitionError
from tldw_Server_API.app.core.Local_LLM.handler_utils import is_relative_file_name
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ModelDownloadError

_MANIFEST = ".tldw-hf-install.json"
_STAGE_PREFIX = ".tldw-hf-stage-"
_LOCK_TIMEOUT_SECONDS = 60.0
_LOCK_POLL_INTERVAL_SECONDS = 0.1


def canonicalize_destination(path: Path) -> Path:
    """Resolve a destination path lexically and through symlinks while preserving a final symlink."""
    try:
        if path.is_symlink():
            return path.parent.resolve() / path.name
        return path.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ModelDownloadError("Model save path must resolve under allowed directories.") from exc


def default_directory(root: Path, source: str) -> Path:
    """Keep the installed directory flat and distinct even on case-insensitive filesystems."""
    leaf = re.sub(r"[^A-Za-z0-9._-]", "_", source.rsplit("/", 1)[-1])[:60]
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    return root / f"hf--{leaf}--{digest}"


def _json_object(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object in the local model configuration.")
    return value


def _relative_file(name: object) -> bool:
    return isinstance(name, str) and bool(name) and is_relative_file_name(name)


def _nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _has_weights(directory: Path) -> bool:
    for name in ("model.safetensors", "pytorch_model.bin"):
        weights = directory / name
        if weights.exists():
            return _nonempty_file(weights)
        index = directory / (name + ".index.json")
        if index.is_file():
            mapping = _json_object(index).get("weight_map")
            return (
                isinstance(mapping, dict)
                and bool(mapping)
                and all(
                    _relative_file(shard)
                    and Path(shard).suffix == Path(name).suffix
                    and _nonempty_file(directory / shard)
                    for shard in set(mapping.values())
                )
            )
    return False


def _has_tokenizer(directory: Path) -> bool:
    vocabulary_names = (
        "tokenizer.json",
        "vocab.txt",
        "tekken.json",
        "tokenizer.model",
        "spiece.model",
        "sentencepiece.bpe.model",
    )
    return any(_nonempty_file(directory / name) for name in vocabulary_names) or (
        _nonempty_file(directory / "vocab.json") and _nonempty_file(directory / "merges.txt")
    )


def installed_model(directory: Path, legacy_tokenizer: Callable[[Path], bool] | None = None) -> tuple[bool, str | None]:
    """Return structural readiness and the source recorded by a completed managed install."""
    if any(part.startswith(_STAGE_PREFIX) for part in directory.parts) or not directory.is_dir():
        return False, None
    try:
        if not (directory / "config.json").is_file() or not _has_weights(directory):
            return False, None
        _json_object(directory / "config.json")
        marker = directory / _MANIFEST
        if not marker.exists():
            ready = _has_tokenizer(directory)
            if not ready and legacy_tokenizer is not None and _nonempty_file(directory / "tokenizer_config.json"):
                ready = legacy_tokenizer(directory)
            return ready, None
        manifest = _json_object(marker)
        source = manifest.get("source")
        files = manifest.get("files")
        if (
            manifest.get("version") != 1
            or not isinstance(source, str)
            or not source
            or not isinstance(files, dict)
            or not files
        ):
            return False, None
        if "config.json" not in files or not (_has_tokenizer(directory) or "tokenizer_config.json" in files):
            return False, None
        for name, size in files.items():
            if not _relative_file(name) or type(size) is not int or size < 0:
                return False, None
            file = directory / name
            if not file.is_file() or file.stat().st_size != size:
                return False, None
        return True, source
    except (OSError, ValueError, TypeError):
        return False, None


def _reuse_destination(source: str, destination: Path) -> bool:
    if not destination.exists():
        return False
    if installed_model(destination) == (True, source):
        return True
    if not destination.is_dir() or destination.is_symlink() or any(destination.iterdir()):
        raise ModelDownloadError("Model destination is occupied by an unverified or different installation.")
    return False


@contextmanager
def _acquire_publish_lock(
    lock_path: Path,
    cancelled: Event,
    *,
    timeout: float = _LOCK_TIMEOUT_SECONDS,
    poll_interval: float = _LOCK_POLL_INTERVAL_SECONDS,
) -> Iterator[bool]:
    """Acquire a destination FileLock without blocking cancellation for the full lock timeout."""
    deadline = time.monotonic() + timeout
    lock = FileLock(lock_path, timeout=0)
    acquired = False
    try:
        while not cancelled.is_set():
            if lock.acquire():
                if cancelled.is_set():
                    lock.release()
                    break
                acquired = True
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LockAcquisitionError(
                    f"Failed to acquire file lock {lock_path} within {timeout}s"
                )
            if cancelled.wait(min(poll_interval, remaining)):
                break
        yield acquired
    finally:
        if acquired:
            lock.release()


def publish_model(
    source: str,
    destination: Path,
    cancelled: Event,
    load_classes: Callable,
) -> str:
    """Build in an owned sibling directory and expose the complete install with one rename."""
    if cancelled.is_set():
        return str(destination)
    destination = canonicalize_destination(destination)
    if any(part.startswith(_STAGE_PREFIX) for part in destination.parts):
        raise ModelDownloadError("The destination uses a reserved temporary directory.")
    # Only a verified hit is conclusive before taking the lock. Another publisher can fill an empty destination.
    if installed_model(destination) == (True, source):
        return str(destination)
    if cancelled.is_set():
        return str(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock_key = hashlib.sha256(os.fsencode(unicodedata.normalize("NFC", destination.name).casefold())).hexdigest()
    lock_path = destination.parent / f".tldw-hf-{lock_key}.lock"
    with _acquire_publish_lock(lock_path, cancelled) as acquired:
        if not acquired or cancelled.is_set() or _reuse_destination(source, destination):
            return str(destination)
        with tempfile.TemporaryDirectory(prefix=_STAGE_PREFIX, dir=destination.parent) as temporary:
            staged = Path(temporary)
            _, model_class, tokenizer_class, _, _ = load_classes()
            tokenizer = tokenizer_class.from_pretrained(source)
            tokenizer.save_pretrained(staged)
            if cancelled.is_set():
                return str(destination)
            if not _has_tokenizer(staged):
                # Some Transformers tokenizers have no external vocabulary or use a custom file format.
                if not _nonempty_file(staged / "tokenizer_config.json"):
                    raise ModelDownloadError("The staged model has no tokenizer artifacts.")
            model = model_class.from_pretrained(source)
            model.save_pretrained(staged)
            if not (staged / "config.json").is_file() or not _has_weights(staged):
                raise ModelDownloadError("The staged model is missing its configuration or complete weights.")
            _json_object(staged / "config.json")
            if cancelled.is_set():
                return str(destination)
            # AutoTokenizer may need the model config to choose the correct tokenizer.
            tokenizer_class.from_pretrained(staged, local_files_only=True)
            artifacts = {p.relative_to(staged).as_posix(): p.stat().st_size for p in staged.rglob("*") if p.is_file()}
            (staged / _MANIFEST).write_text(
                json.dumps({"version": 1, "source": source, "files": artifacts}, sort_keys=True), encoding="utf-8"
            )
            if cancelled.is_set():
                return str(destination)
            # POSIX rename can replace an empty directory atomically. Windows requires an explicit empty rmdir.
            if os.name == "nt" and destination.exists():
                destination.rmdir()
                try:
                    staged.rename(destination)
                except OSError:
                    destination.mkdir(exist_ok=True)
                    raise
            else:
                staged.rename(destination)
    return str(destination)
