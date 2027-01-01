"""Distinguish unreadable schedule stores from confirmed absence during a rescan."""

from dataclasses import dataclass, field

from loguru import logger

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.services import _scheduler_common


@dataclass
class ScheduleStoreInventory:
    owners: set[int]
    complete: bool = True
    failed_reads: set[int] = field(default_factory=set)

    def can_remove_missing(self, store_owner: int | None) -> bool:
        """An unknown source can be pruned only after every store was read."""
        if store_owner is None:
            return self.complete and not self.failed_reads
        return store_owner not in self.failed_reads and (self.complete or store_owner in self.owners)


def local_schedule_stores(fixed_owner: int | str | None) -> ScheduleStoreInventory:
    """Keep discovered directories and the fixed owner if scanning is interrupted."""
    inventory = ScheduleStoreInventory(set())
    try:
        if fixed_owner is None:
            inventory.complete = False
        else:
            inventory.owners.add(int(fixed_owner))
    except (TypeError, ValueError):
        inventory.complete = False
    try:
        base_dir = DatabasePaths.get_user_db_base_dir()
        discovered, complete = _scheduler_common.enumerate_user_ids_with_status_cached(base_dir)
        inventory.owners.update(discovered)
        if not complete:
            logger.warning("Recurring schedule owner discovery was incomplete")
            inventory.complete = False
    except (OSError, RuntimeError, ValueError) as exc:
        logger.bind(error_type=type(exc).__name__).warning("Recurring schedule owner discovery was incomplete")
        inventory.complete = False
    return inventory
