"""Batched scheduler writes with graceful draining and emergency recovery."""

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from loguru import logger

from ..base import BufferClosedError, BufferFlushError, Task
from ..base.queue_backend import QueueBackend
from ..config import SchedulerConfig


class SafeWriteBuffer:
    """Serialize additions and flushes, retaining accepted tasks until their write is acknowledged."""

    def __init__(self,
                 backend: QueueBackend,
                 config: SchedulerConfig):
        """
        Initialize the write buffer.

        Args:
            backend: Queue backend for flushing
            config: Scheduler configuration
        """
        self.backend = backend
        self.config = config
        self.flush_size = config.write_buffer_size
        self.flush_interval = config.write_buffer_flush_interval

        self.buffer: list[Task] = []
        self.lock = asyncio.Lock()
        self._batch_persisted = asyncio.Event()
        self._flush_task: Optional[asyncio.Task] = None
        self._closing = False
        self._abandoned = False
        self._wake_timer = asyncio.Event()
        self._needs_reconciliation = False
        self._flush_failures = 0
        self._total_flushed = 0

        logger.info(
            f"SafeWriteBuffer initialized: size={self.flush_size}, "
            f"interval={self.flush_interval}s"
        )

    def pending_flush(self, task_id: str) -> asyncio.Event | None:
        """Capture this batch's notification before a backend lookup can race its commit."""
        if self._abandoned:
            return None
        # All mutations run on this loop and retain the batch during I/O. A
        # synchronous snapshot never has to wait behind a slow database write.
        if any(task.id == task_id for task in self.buffer):
            return self._batch_persisted
        return None

    async def add(self, task: Task) -> str:
        """
        Add task to buffer.

        Performance note: When buffer is full, this method will block
        for the duration of the database flush operation to maintain
        atomicity. This trades latency for absolute data safety.

        Args:
            task: Task to add

        Returns:
            Task ID

        Raises:
            BufferClosedError: If buffer is closing
            BufferFlushError: If flush fails
        """
        if self._closing:
            raise BufferClosedError("Buffer is closing, cannot accept new tasks")

        async with self.lock:
            if self._closing:
                raise BufferClosedError("Buffer is closing, cannot accept new tasks")
            self.buffer.append(task)

            # Start flush timer if not running and buffer has data
            if not self._flush_task and self.buffer:
                self._flush_task = asyncio.create_task(self._flush_timer())

            # Immediate flush if buffer full
            if len(self.buffer) >= self.flush_size:
                # PERFORMANCE NOTE: The lock is held during this flush to ensure
                # absolute atomicity of the buffer state. This can increase the
                # latency of `add` if the database is slow, but prevents complex
                # race conditions. For applications requiring lower latency, consider:
                # 1. Increasing flush_size to reduce flush frequency
                # 2. Using multiple buffers with round-robin distribution
                # 3. Implementing async flush with eventual consistency
                await self._flush_internal()

        return task.id

    async def _flush_internal(self):
        """Flush under the caller's lock. Retain the batch until persistence is acknowledged."""
        if not self.buffer:
            return
        batch = self.buffer.copy()
        try:
            if self._needs_reconciliation:
                # A previous commit may have succeeded before the acknowledgment
                # was interrupted. Never overwrite or re-queue an existing task.
                persisted = await self.backend.existing_task_ids([task.id for task in batch])
                batch = [task for task in batch if task.id not in persisted]
            if batch:
                await self.backend.bulk_enqueue(batch)
        except asyncio.CancelledError:
            self._needs_reconciliation = True
            raise
        except Exception as exc:
            self._needs_reconciliation = True
            self._flush_failures += 1
            logger.warning("Flush of {} tasks failed; retaining batch for retry", len(self.buffer))
            raise BufferFlushError(f"Flush failed: {exc}") from exc

        self._total_flushed += len(self.buffer)
        self.buffer.clear()
        self._batch_persisted.set()
        self._batch_persisted = asyncio.Event()
        self._needs_reconciliation = False

    async def _flush_timer(self):
        """
        Periodic flush timer - only runs when buffer has data.
        Stops automatically when buffer is empty.
        """
        try:
            while not self._closing:
                try:
                    await asyncio.wait_for(self._wake_timer.wait(), timeout=self.flush_interval)
                    return
                except asyncio.TimeoutError:
                    pass

                async with self.lock:
                    if self.buffer:
                        try:
                            await self._flush_internal()
                        except BufferFlushError as e:
                            # Log but continue - tasks are still in buffer
                            logger.warning(f"Periodic flush failed: {e}")
                    else:
                        # Stop timer if buffer is empty
                        self._flush_task = None
                        break

        except asyncio.CancelledError:
            logger.debug("Flush timer cancelled")
        except Exception as e:
            logger.error(f"Flush timer error: {e}")
        finally:
            self._flush_task = None

    async def flush(self):
        """
        Manually trigger a flush of the buffer.
        Useful before shutdown or for testing.
        """
        async with self.lock:
            if self._abandoned or not self.buffer:
                return
            await self._flush_internal()

    async def close(self):
        """
        Graceful shutdown - flush remaining tasks.
        MUST be called before application shutdown to avoid data loss.
        """
        if self._abandoned:
            return
        logger.info("Closing SafeWriteBuffer...")
        self._closing = True

        # Wake a sleeping timer without cancelling its database operation. A
        # caller may cancel close and retry; the timer still owns its write.
        self._wake_timer.set()
        if self._flush_task is not None:
            await asyncio.shield(self._flush_task)

        for attempt in range(3):
            try:
                await self.flush()
                break
            except BufferFlushError:
                if attempt == 2:
                    async with self.lock:
                        await self._emergency_backup()
                        self._abandoned = True
                        self.buffer.clear()
                        self._batch_persisted.set()
                        self._batch_persisted = asyncio.Event()
                    raise
                logger.warning("Final flush attempt {} failed, retrying", attempt + 1)
                await asyncio.sleep(1)

        logger.info(
            f"SafeWriteBuffer closed. Total flushed: {self._total_flushed}, "
            f"Failures: {self._flush_failures}"
        )

    async def _emergency_backup(self):
        """
        Last resort: Save buffer to file if database is unavailable.
        This prevents data loss in catastrophic failure scenarios.
        """
        if not self.buffer:
            return

        backup_path = self.config.emergency_backup_path

        try:
            # Ensure directory exists
            backup_path.parent.mkdir(parents=True, exist_ok=True)

            # Write with timestamp in filename
            timestamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
            final_path = backup_path.parent / f"buffer_backup_{timestamp}.json"

            # Save tasks as JSON
            backup_data = {
                'timestamp': datetime.now(timezone.utc).isoformat(),
                'task_count': len(self.buffer),
                'tasks': [task.to_dict() for task in self.buffer]
            }

            with open(final_path, 'w') as f:
                json.dump(backup_data, f, indent=2)

            logger.critical(f"EMERGENCY: Saved {len(self.buffer)} tasks to {final_path}")

            # Also write a symlink to latest
            latest_link = backup_path.parent / 'latest_backup.json'
            if latest_link.exists():
                latest_link.unlink()
            latest_link.symlink_to(final_path)

        except Exception as e:
            logger.critical(f"Failed to save emergency backup: {e}")
            # At this point we've done everything possible
            # The tasks in self.buffer will be lost

    async def recover_from_backup(self, backup_path: Path) -> int:
        """
        Recover tasks from an emergency backup file.

        Args:
            backup_path: Path to backup file

        Returns:
            Number of tasks recovered
        """
        if not backup_path.exists():
            logger.warning(f"Backup file not found: {backup_path}")
            return 0

        try:
            with open(backup_path) as f:
                backup_data = json.load(f)

            tasks = []
            for task_dict in backup_data['tasks']:
                tasks.append(Task.from_dict(task_dict))

            if tasks:
                # Add recovered tasks to buffer
                async with self.lock:
                    if self._closing:
                        raise BufferClosedError("Buffer is closing, cannot recover tasks")
                    self._needs_reconciliation = True
                    queued_ids = {task.id for task in self.buffer}
                    for task in tasks:
                        if task.id not in queued_ids:
                            self.buffer.append(task)
                            queued_ids.add(task.id)

                # Trigger flush
                await self.flush()

                logger.info(f"Recovered {len(tasks)} tasks from {backup_path}")

                # Rename backup file to indicate it's been processed
                processed_path = backup_path.with_suffix('.processed')
                backup_path.rename(processed_path)

                return len(tasks)

        except Exception as e:
            logger.error(f"Failed to recover from backup: {e}")

        return 0

    def get_status(self) -> dict:
        """
        Get buffer status for monitoring.

        Returns:
            Status dictionary
        """
        return {
            'buffer_size': len(self.buffer),
            'flush_size': self.flush_size,
            'flush_interval': self.flush_interval,
            'total_flushed': self._total_flushed,
            'flush_failures': self._flush_failures,
            'is_closing': self._closing,
            'timer_active': self._flush_task is not None
        }

    def __len__(self) -> int:
        """Get current buffer size"""
        return len(self.buffer)

    def __repr__(self) -> str:
        """String representation"""
        return f"SafeWriteBuffer(size={len(self.buffer)}/{self.flush_size})"
