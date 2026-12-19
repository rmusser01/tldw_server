"""Checkpoint-based resumption for batch RAG operations.

Provides atomic checkpoint saves (temp file + rename) with progress tracking,
resume capability, and auto-cleanup. Useful for:
- Batch document ingestion
- Bulk re-embedding when switching models
- Batch chunking operations
- Long-running evaluation runs

Ported from RAGnarok-AI's checkpoint system, adapted for tldw_server2.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import ExitStack
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import BaseModel, Field

from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock

from .batch_checkpoint import BatchAccess, owner_key, partition, terminal_results


class CheckpointData(BaseModel):
    """Data stored in a checkpoint file.

    Immutable after creation -- updates create new instances.

    Attributes:
        checkpoint_id: Unique identifier for this checkpoint.
        owner_user_id: Authenticated owner of a partitioned RAG batch.
        task_type: Type of task (e.g., "ingestion", "embedding", "evaluation").
        created_at: ISO timestamp when the checkpoint was created.
        updated_at: ISO timestamp when the checkpoint was last updated.
        total_items: Total number of items to process.
        completed_items: Number of items completed so far.
        results: Results collected so far (list of dicts).
        config: Configuration used for the task.
        metadata: Additional metadata (model name, namespace, etc.).
    """

    model_config = {"frozen": True}

    checkpoint_id: str = Field(..., description="Unique checkpoint identifier")
    owner_user_id: int | None = Field(default=None, gt=0, strict=True)
    task_type: str = Field(..., description="Type of task")
    created_at: str = Field(..., description="Creation timestamp (ISO)")
    updated_at: str = Field(..., description="Last update timestamp (ISO)")
    total_items: int = Field(..., ge=0, description="Total items to process")
    completed_items: int = Field(default=0, ge=0, description="Items completed")
    results: list[dict[str, Any]] = Field(default_factory=list, description="Results so far")
    config: dict[str, Any] = Field(default_factory=dict, description="Task configuration")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata")

    @property
    def is_complete(self) -> bool:
        """Check if the task is complete."""
        return self.completed_items >= self.total_items

    @property
    def progress_percent(self) -> float:
        """Get progress as a percentage."""
        if self.total_items == 0:
            return 100.0
        return (self.completed_items / self.total_items) * 100

    @property
    def remaining_items(self) -> int:
        """Number of items remaining."""
        return max(0, self.total_items - self.completed_items)


# Restrict checkpoint IDs to safe characters for filenames.
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class CheckpointManager:
    """Manages checkpoints for long-running batch operations.

    Provides atomic saves (write to temp file, rename), resume
    capabilities, and auto-cleanup of completed/aged checkpoints.

    Example::

        manager = CheckpointManager()
        checkpoint = manager.create("ingestion", total_items=1000)
        for i, result in enumerate(process_items()):
            checkpoint = manager.save_progress(checkpoint, result)
        manager.cleanup(checkpoint)
    """

    DEFAULT_CHECKPOINT_DIR = ".tldw/checkpoints"

    def __init__(self, checkpoint_dir: Path | str | None = None) -> None:
        """Initialize CheckpointManager.

        Args:
            checkpoint_dir: Directory for storing checkpoints.
                           Defaults to .tldw/checkpoints/
        """
        self.checkpoint_dir = Path(checkpoint_dir or self.DEFAULT_CHECKPOINT_DIR).resolve(strict=False)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def create(
        self,
        task_type: str,
        total_items: int,
        config: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        *,
        owner_user_id: int | None = None,
        execution_stack: ExitStack | None = None,
    ) -> CheckpointData:
        """Create a new checkpoint.

        Args:
            task_type: Type of task (e.g., "ingestion", "embedding", "evaluation").
            total_items: Total number of items to process.
            config: Configuration for the task.
            metadata: Additional metadata.
            owner_user_id: Trusted account for new RAG batches.
            execution_stack: Own the execution lock from before publication until request cleanup.

        Returns:
            New CheckpointData instance.
        """
        now = datetime.now(timezone.utc).isoformat()
        safe_task_type = self._safe_checkpoint_component(task_type, fallback="task")
        checkpoint_id = f"{safe_task_type}_{uuid.uuid4().hex[:8]}"

        if owner_user_id is not None:
            if task_type != "rag_batch":
                raise ValueError("Only RAG batches support owner partitions")
            checkpoint_id = f"rag_batch_{owner_key(owner_user_id)}_{uuid.uuid4().hex}"
        checkpoint = CheckpointData(
            checkpoint_id=checkpoint_id,
            owner_user_id=owner_user_id,
            task_type=task_type,
            created_at=now,
            updated_at=now,
            total_items=total_items,
            completed_items=0,
            results=[],
            config=config or {},
            metadata=metadata or {},
        )

        if execution_stack is not None:
            execution_stack.enter_context(self.execution_lock(checkpoint_id))
        self._save_atomic(checkpoint)
        logger.info(
            f"Created checkpoint {checkpoint_id} for {task_type} "
            f"({total_items} items)"
        )
        return checkpoint

    def save_progress(
        self,
        checkpoint: CheckpointData,
        result: dict[str, Any],
    ) -> CheckpointData:
        """Commit one result using the same write policy as a batch."""
        return self.save_batch_progress(checkpoint, [result])

    def execution_lock(self, checkpoint_id: str) -> FileLock:
        """Exclude other executors while a batch is live. The OS releases this lock on process exit."""
        return FileLock(self._batch_path(checkpoint_id, ".run.lock"), timeout=0)

    def _save_rag_batch(self, checkpoint: CheckpointData, results: list[dict[str, Any]]) -> CheckpointData:
        """Compact the bounded batch (at most 100 queries) into one atomic snapshot."""
        key = checkpoint.checkpoint_id
        with FileLock(self._batch_path(key, ".progress.lock"), timeout=5):
            current = self.load_by_id(key)
            if (
                current.task_type != "rag_batch"
                or current.owner_user_id != checkpoint.owner_user_id
                or current.config != checkpoint.config
                or current.metadata != checkpoint.metadata
                or current.created_at != checkpoint.created_at
            ):
                raise ValueError("Checkpoint identity changed")
            merged = terminal_results(chain(current.results, results), current.total_items)
            if merged == current.results:
                return current
            updated: CheckpointData = current.model_copy(update={
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "completed_items": len(merged),
                "results": merged,
            })
            self._save_atomic(updated)
            return updated

    def save_batch_progress(
        self,
        checkpoint: CheckpointData,
        results: list[dict[str, Any]],
    ) -> CheckpointData:
        """Save progress with multiple results at once.

        RAG batches commit one bounded snapshot. Other tasks keep results
        in the append-only JSONL sidecar to avoid quadratic growth.

        Args:
            checkpoint: Current checkpoint data.
            results: New results to add.

        Returns:
            Updated CheckpointData instance (new object).
        """
        if not results:
            return checkpoint
        if checkpoint.task_type == "rag_batch":
            return self._save_rag_batch(checkpoint, results)

        updated = CheckpointData(
            checkpoint_id=checkpoint.checkpoint_id,
            task_type=checkpoint.task_type,
            created_at=checkpoint.created_at,
            updated_at=datetime.now(timezone.utc).isoformat(),
            total_items=checkpoint.total_items,
            completed_items=checkpoint.completed_items + len(results),
            results=[],
            config=checkpoint.config,
            metadata=checkpoint.metadata,
        )

        self._append_results(checkpoint.checkpoint_id, results)
        self._save_atomic(updated, exclude_results=True)
        return updated

    def load(self, checkpoint_path: Path | str, *, access: BatchAccess | None = None) -> CheckpointData:
        """Load a checkpoint from file.

        If a JSONL results sidecar exists, results are reconstituted from
        it (the main JSON may omit results to save space).

        Args:
            checkpoint_path: Path to checkpoint file. Absolute paths must use
                the configured canonical root's spelling; relative paths are
                resolved under that root without changing filename case.

        Returns:
            Loaded CheckpointData.

        Raises:
            FileNotFoundError: If checkpoint file doesn't exist.
            ValueError: If checkpoint file is invalid.
        """
        path = self._resolve_checkpoint_path(checkpoint_path)
        if not path.exists():
            msg = f"Checkpoint file not found: {path}"
            raise FileNotFoundError(msg)

        try:
            data = json.loads(path.read_text())
        except (json.JSONDecodeError, TypeError) as e:
            msg = f"Invalid checkpoint file: {e}"
            raise ValueError(msg) from e

        if not isinstance(data, dict):
            raise ValueError("Invalid checkpoint file")
        checkpoint_id = data.get("checkpoint_id")
        if not isinstance(checkpoint_id, str) or not _SAFE_ID_RE.fullmatch(checkpoint_id):
            raise ValueError("Invalid checkpoint file identity")
        if path != self._get_checkpoint_path(checkpoint_id):
            raise ValueError("Checkpoint identity does not match its path")
        if access is not None:
            access.authorize(data)
        if data.get("task_type") == "rag_batch":
            config = data.get("config")
            queries = config.get("queries") if isinstance(config, dict) else None
            if not isinstance(queries, list) or len(queries) > 100 or not all(isinstance(q, str) for q in queries):
                raise ValueError("Invalid RAG batch queries")
            inline = data.get("results") or []
            if not isinstance(inline, list):
                raise ValueError("Invalid RAG batch results")
            records = chain(inline, self._read_sidecar(checkpoint_id))
            data["results"] = terminal_results(records, len(queries))
            data["completed_items"] = len(data["results"])
            data["total_items"] = len(queries)
        elif not data.get("results"):
            data["results"] = list(self._read_sidecar(checkpoint_id))

        try:
            return CheckpointData(**data)
        except (TypeError, ValueError) as e:
            msg = f"Invalid checkpoint file: {e}"
            raise ValueError(msg) from e

    def _read_sidecar(self, checkpoint_id: str) -> Iterator[Any]:
        """Read complete historical records, preserving valid lines before a torn tail."""
        sidecar = self._get_results_path(checkpoint_id)
        if sidecar.exists():
            with sidecar.open("rb") as stream:
                for line in stream:
                    try:
                        yield json.loads(line)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue

    def load_by_id(self, checkpoint_id: str, *, access: BatchAccess | None = None) -> CheckpointData:
        """Load a checkpoint by its ID.

        Args:
            checkpoint_id: The checkpoint identifier.

        Returns:
            Loaded CheckpointData.

        Raises:
            FileNotFoundError: If checkpoint doesn't exist.
            ValueError: If checkpoint_id contains unsafe characters.
        """
        if not _SAFE_ID_RE.fullmatch(checkpoint_id) or len(checkpoint_id) > 180:
            raise ValueError(f"Invalid checkpoint ID: {checkpoint_id}")
        if access is not None:
            access.check_partition(checkpoint_id)
        path = self._get_checkpoint_path(checkpoint_id)
        checkpoint = self.load(path, access=access)
        if checkpoint.checkpoint_id != checkpoint_id:
            raise ValueError("Checkpoint ID mismatch")
        return checkpoint

    def exists(self, checkpoint_id: str) -> bool:
        """Check if a checkpoint exists.

        Args:
            checkpoint_id: The checkpoint identifier.

        Returns:
            True if checkpoint exists.
        """
        if not _SAFE_ID_RE.match(checkpoint_id):
            return False
        return self._get_checkpoint_path(checkpoint_id).exists()

    def cleanup(self, checkpoint: CheckpointData) -> None:
        """Remove a checkpoint file and its results sidecar.

        Args:
            checkpoint: The checkpoint to remove.
        """
        path = self._get_checkpoint_path(checkpoint.checkpoint_id)
        sidecar = self._get_results_path(checkpoint.checkpoint_id)
        if path.exists():
            path.unlink()
            logger.debug(f"Cleaned up checkpoint {checkpoint.checkpoint_id}")
        if sidecar.exists():
            sidecar.unlink()

    def cleanup_by_id(self, checkpoint_id: str) -> bool:
        """Remove a checkpoint by ID.

        Args:
            checkpoint_id: The checkpoint identifier.

        Returns:
            True if checkpoint was removed, False if it didn't exist.
        """
        if not _SAFE_ID_RE.match(checkpoint_id):
            return False
        path = self._get_checkpoint_path(checkpoint_id)
        sidecar = self._get_results_path(checkpoint_id)
        if path.exists():
            path.unlink()
            if sidecar.exists():
                sidecar.unlink()
            return True
        return False

    def list_checkpoints(self, task_type: str | None = None) -> list[CheckpointData]:
        """List all checkpoints, optionally filtered by task type.

        Args:
            task_type: Optional filter by task type.

        Returns:
            List of checkpoint data, sorted by most recently updated.
        """
        checkpoints: list[CheckpointData] = []

        for path in chain(self.checkpoint_dir.glob("*.json"), self.checkpoint_dir.glob("owners/*/*.json")):
            try:
                checkpoint = self.load(path)
                if task_type is None or checkpoint.task_type == task_type:
                    checkpoints.append(checkpoint)
            except (ValueError, FileNotFoundError):
                continue

        return sorted(checkpoints, key=lambda c: c.updated_at, reverse=True)

    def cleanup_completed(self) -> int:
        """Remove all completed checkpoints.

        Returns:
            Number of checkpoints removed.
        """
        removed = 0
        for checkpoint in self.list_checkpoints():
            if checkpoint.is_complete:
                self.cleanup(checkpoint)
                removed += 1
        if removed:
            logger.info(f"Cleaned up {removed} completed checkpoint(s)")
        return removed

    def cleanup_older_than(self, days: int) -> int:
        """Remove checkpoints older than specified days.

        Args:
            days: Age threshold in days.

        Returns:
            Number of checkpoints removed.
        """
        removed = 0
        cutoff = datetime.now(timezone.utc)

        for checkpoint in self.list_checkpoints():
            updated = datetime.fromisoformat(checkpoint.updated_at)
            age = (cutoff - updated).days
            if age > days:
                self.cleanup(checkpoint)
                removed += 1

        if removed:
            logger.info(f"Cleaned up {removed} checkpoint(s) older than {days} days")
        return removed

    def get_checkpoint_path(self, checkpoint_id: str) -> Path:
        """Get the file path for a checkpoint (public accessor).

        Args:
            checkpoint_id: The checkpoint identifier.

        Returns:
            Path to the checkpoint file.
        """
        return self._get_checkpoint_path(checkpoint_id)

    def _get_checkpoint_path(self, checkpoint_id: str) -> Path:
        """Get the file path for a checkpoint ID."""
        return self._batch_path(checkpoint_id, ".json")

    def _batch_path(self, checkpoint_id: str, suffix: str) -> Path:
        """Use a fixed partition parsed only from canonical scoped IDs. Reject links between owners."""
        if not _SAFE_ID_RE.fullmatch(checkpoint_id):
            raise ValueError("Invalid checkpoint ID")
        directory = self.checkpoint_dir
        if key := partition(checkpoint_id):
            directory = directory / "owners" / key
        raw = directory / f"{checkpoint_id}{suffix}"
        path = self._resolve_checkpoint_path(raw)
        if path != raw:
            raise ValueError("Checkpoint path must be canonical")
        return path

    def _get_results_path(self, checkpoint_id: str) -> Path:
        """Get the JSONL sidecar path for checkpoint results."""
        return self._batch_path(checkpoint_id, ".results.jsonl")

    @staticmethod
    def _safe_checkpoint_component(value: str, *, fallback: str) -> str:
        """Return a checkpoint file component containing only safe filename characters."""
        safe = "".join(c if c.isalnum() or c in "_.-" else "_" for c in str(value))
        safe = safe.strip("._")
        return safe or fallback

    def _resolve_checkpoint_path(self, path_value: Path | str) -> Path:
        """Resolve a checkpoint path without probing outside the configured root.

        Absolute paths must retain the configured canonical root's spelling.
        Relative paths are joined to that root; filename case is preserved.
        """
        raw_path = Path(path_value)
        candidate = os.path.abspath(
            raw_path if raw_path.is_absolute() else self.checkpoint_dir / raw_path
        )
        root = str(self.checkpoint_dir)
        if candidate == root:
            path = self.checkpoint_dir.resolve(strict=False)
        else:
            if not candidate.startswith(os.path.join(root, "")):
                raise ValueError("checkpoint path escapes checkpoint directory")
            path = Path(candidate).resolve(strict=False)
        canonical_path = str(path)
        if canonical_path != root and not canonical_path.startswith(os.path.join(root, "")):
            raise ValueError("checkpoint path escapes checkpoint directory")
        return path

    def _append_results(
        self, checkpoint_id: str, results: list[dict[str, Any]]
    ) -> None:
        """Append results to the JSONL sidecar file (O(1) per call)."""
        sidecar = self._get_results_path(checkpoint_id)
        with open(sidecar, "a") as f:
            for r in results:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")

    def _save_atomic(
        self, checkpoint: CheckpointData, *, exclude_results: bool = False
    ) -> None:
        """Save checkpoint atomically using temp file + rename.

        This prevents corrupted checkpoint files from partial writes.

        Args:
            checkpoint: The checkpoint data to save.
            exclude_results: If True, omit the ``results`` list from the
                JSON file (results are stored in a JSONL sidecar instead).
        """
        target_path = self._get_checkpoint_path(checkpoint.checkpoint_id)

        target_path.parent.mkdir(parents=True, exist_ok=True)
        data = checkpoint.model_dump()
        if exclude_results:
            data["results"] = []

        # Write to temp file in same directory (for atomic rename on same filesystem)
        fd, temp_path = tempfile.mkstemp(
            suffix=".tmp",
            prefix="checkpoint_",
            dir=target_path.parent,
        )

        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=2)
                if checkpoint.task_type == "rag_batch":
                    f.flush()
                    os.fsync(f.fileno())

            # Atomic rename
            Path(temp_path).replace(target_path)
        except Exception:
            # Clean up temp file on error
            temp_path_obj = Path(temp_path)
            if temp_path_obj.exists():
                temp_path_obj.unlink()
            raise


def get_default_checkpoint_manager() -> CheckpointManager:
    """Get a checkpoint manager with default settings.

    Returns:
        CheckpointManager instance using .tldw/checkpoints/.
    """
    return CheckpointManager()
